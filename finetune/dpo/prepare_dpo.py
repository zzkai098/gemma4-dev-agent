#!/usr/bin/env python3
"""DPO 配对 → 训练用数据：截断 prompt、对齐部署配置、按题划分 train/eval，可选用 tokenizer 预渲染成字符串。

    # Mac 上（无 tokenizer）：只做截断和格式转换，输出对话格式
    python finetune/dpo/prepare_dpo.py \
        --pairs data/dpo/gold_pairs_strict.jsonl data/dpo/oldstring_pairs.jsonl \
        --system-file agent/bundles/a15_e4b_lean/prompts/system.md --no-thinking \
        --max-prompt-chars 24000 --out-dir data/dpo/prepared

    # Colab 上：再加 --tokenizer <path> 预渲染成 prompt/chosen/rejected 字符串（DPOTrainer 最稳的输入格式）

输出：{out_dir}/train.jsonl、eval.jsonl、stats.json。每行：
  对话格式：{"prompt": [...], "chosen": [...], "rejected": [...], "tools": [...], "meta": {...}}
  渲染格式（--tokenizer）：{"prompt": str, "chosen": str, "rejected": str, "meta": {...}}

处理步骤：
1. 只用 oldstring 里 clean=True 的配对（--all-oldstring 可关掉）。
2. --system-file：把 system 换成部署时的 prompt（训练和推理一致）。
3. --no-thinking：删掉所有历史轮次的 reasoning（a15/a16 是 thinking 0，推理时历史里没有思考）。
4. 截断：始终保留 system + 题面 user；"关键工具输出"（包含 chosen 要用的原文的那条）原样保留；
   其余工具输出单条裁到 --max-tool-chars；仍超长时，最早的轮次换成压缩回放（调用参数和结果都截短），
   再不够就从最早的回放步开始丢。最后一步（分叉点之前的那条 tool 结果）永远保留。
5. 按 instance_id 划分 eval（默认 10% 的题），同一道题的配对不会同时出现在 train 和 eval。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from to_chat_format import clip, digest  # noqa: E402

TEMPLATE_KWARGS = {"preserve_thinking": True}


def decoded(text) -> str:
    """工具输出多为 JSON 字符串（引号、换行被转义），先解码再找关键原文。"""
    t = str(text)
    try:
        d = json.loads(t)
        if isinstance(d, dict):
            return t + "\n" + "\n".join(str(v) for v in d.values())
    except Exception:
        pass
    return t


def size(m: dict) -> int:
    return len(json.dumps(m, ensure_ascii=False))


def key_texts(row: dict) -> list[str]:
    """chosen 依赖的原文：fix/gold 型 = chosen 的 old_string（或其中较长的几行）。"""
    out = []
    for c in row["chosen"][0].get("tool_calls", []):
        o = (c["function"].get("arguments") or {}).get("old_string", "")
        lines = [l.strip() for l in o.split("\n") if len(l.strip()) >= 12]
        out += sorted(lines, key=len, reverse=True)[:3]
        if o.strip():
            out.append(o.strip("\n"))
    return out


def strip_msg(m: dict, no_thinking: bool) -> dict:
    m = {k: v for k, v in m.items() if k != "no_loss"}
    if no_thinking:
        m.pop("reasoning", None)
    return m


def strip_graph_section(user: str) -> str:
    a, b = user.find("## Code Intelligence Tools"), user.find("## Workspace Layout")
    return user[:a] + user[b:] if 0 <= a < b else user


def compress(prompt: list[dict], keys: list[str], max_chars: int, max_tool_chars: int) -> tuple[list[dict], dict]:
    head, rest = prompt[:2], prompt[2:]
    info = {"orig_chars": sum(size(m) for m in prompt), "pinned": 0, "digested_steps": 0, "dropped_steps": 0}

    def pinned(m: dict) -> bool:
        return m["role"] == "tool" and any(k in decoded(m.get("content", "")) for k in keys)

    # 1) 单条工具输出裁剪（关键输出和最后一条不裁）
    rest = [dict(m) for m in rest]
    for i, m in enumerate(rest):
        if m["role"] != "tool":
            continue
        if pinned(m):
            info["pinned"] += 1
            continue
        if i != len(rest) - 1:
            m["content"] = clip(str(m.get("content", "")), max_tool_chars)

    # 2) 切成步：assistant + 它后面的 tool/user
    steps, cur = [], []
    for m in rest:
        if m["role"] == "assistant" and cur:
            steps.append(cur); cur = []
        cur.append(m)
    if cur:
        steps.append(cur)

    base = sum(size(m) for m in head)
    total = lambda: base + sum(size(m) for s in steps for m in s)
    # 3) 从最早的非关键步开始换成压缩回放
    k = 0
    while total() > max_chars and k < len(steps) - 1:
        if not any(pinned(m) for m in steps[k]) and not steps[k][0].get("_digest"):
            d = digest([steps[k]])
            for m in d:
                m["_digest"] = True
            steps[k] = d
            info["digested_steps"] += 1
        k += 1
    # 4) 还超长：丢掉最早的回放步（关键步和最后一步不丢）
    k = 0
    while total() > max_chars and k < len(steps) - 1:
        if not any(pinned(m) for m in steps[k]):
            steps.pop(k)
            info["dropped_steps"] += 1
        else:
            k += 1
    msgs = [m for s in steps for m in s]
    for m in msgs:
        m.pop("_digest", None)
        m.pop("no_loss", None)
    while msgs and msgs[0]["role"] == "tool":
        msgs.pop(0)
    out = head + msgs
    info["final_chars"] = sum(size(m) for m in out)
    return out, info


def split_of(iid: str, eval_frac: float) -> str:
    h = int(hashlib.md5(iid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "eval" if h < eval_frac else "train"


def render(tok, row: dict, enable_thinking: bool) -> dict:
    kw = dict(TEMPLATE_KWARGS, enable_thinking=enable_thinking)

    def txt(msgs, gen=False):
        return tok.apply_chat_template(msgs, tools=row["tools"], tokenize=False, add_generation_prompt=gen, **kw)

    p = txt(row["prompt"], gen=True)
    out = {"prompt": p, "meta": row["meta"]}
    for side in ("chosen", "rejected"):
        full = txt(row["prompt"] + row[side])
        n = 0
        for a, b in zip(p, full):
            if a != b:
                break
            n += 1
        # Gemma 4：关思考时生成提示末尾可能多一个空思考通道标记，和完整渲染不同 → 允许少量尾差
        if n < len(p) - 40:
            raise ValueError(f"template not prefix-stable ({n}/{len(p)})")
        out[side] = full[n:]
        # 切分点必须在特殊标记的边界上（回答以 "<|" 开头，或 prompt 以换行 / ">" 结尾）
        if not (out[side].startswith("<|") or p[:n].endswith(("\n", ">"))):
            raise ValueError(f"split inside a token: ...{p[max(0, n - 20):n]!r} | {out[side][:20]!r}")
        if n < len(p):
            out["prompt"] = p[:n]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--system-file", default=None)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--max-prompt-chars", type=int, default=24000)
    ap.add_argument("--max-tool-chars", type=int, default=3000)
    ap.add_argument("--eval-frac", type=float, default=0.1)
    ap.add_argument("--all-oldstring", action="store_true", help="oldstring 里 clean=False 的也用")
    ap.add_argument("--tokenizer", default=None, help="Colab 上给出时预渲染成字符串")
    a = ap.parse_args()

    system = Path(a.system_file).read_text() if a.system_file else None
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {s: open(out_dir / f"{s}.jsonl", "w") for s in ("train", "eval")}
    stats: Counter = Counter()
    chars = {"orig": [], "final": []}
    seen = set()
    for path in a.pairs:
        src = Path(path).stem
        for ln in open(path):
            r = json.loads(ln)
            if "kind" in r and not r.get("clean", True) and not a.all_oldstring:
                stats["skip unclean"] += 1
                continue
            sig = hashlib.md5(json.dumps([r["instance_id"], r["chosen"], r["rejected"]], sort_keys=True).encode()).hexdigest()
            if sig in seen:
                stats["skip duplicate"] += 1
                continue
            seen.add(sig)
            prompt = [strip_msg(m, a.no_thinking) for m in r["prompt"]]
            if system is not None:
                prompt[0] = {"role": "system", "content": system}
            # 部署（a15/a16）没有图工具时 harness 不会生成这一节（a10 的 20 条日志核实）；采集时用的 a04 有图工具
            graph = ("search_similar_code", "get_code_neighbors", "get_code_subgraph")
            if any(c["function"]["name"] in graph for m in prompt for c in (m.get("tool_calls") or [])):
                stats["skip graph-tool history"] += 1
                continue
            prompt[1] = dict(prompt[1], content=strip_graph_section(prompt[1]["content"]))
            prompt, info = compress(prompt, key_texts(r), a.max_prompt_chars, a.max_tool_chars)
            chosen = [strip_msg(m, True) for m in r["chosen"]]
            rejected = [strip_msg(m, True) for m in r["rejected"]]
            # prompt 以模型自己的纯文字消息结尾时，Gemma 模板会把它和下一条工具调用并进同一个 model 轮，
            # prompt / 回答的切分点会落在 <|tool_call> 这种特殊标记中间（Colab dry-run 实测）。
            # 挪进回答也不行：模板把 content 渲染在工具调用之后，等于教模型"调用完再说话"。
            # 部署是 thinking 0、模型直接发工具调用，所以直接丢掉这段文字。
            dropped = 0
            while prompt and prompt[-1]["role"] == "assistant" and not prompt[-1].get("tool_calls"):
                prompt.pop(); dropped += 1
            if dropped:
                stats["dropped trailing assistant text"] += 1
            if json.dumps(chosen, sort_keys=True) == json.dumps(rejected, sort_keys=True):
                stats["skip identical"] += 1
                continue
            kind = r.get("kind") or "gold"
            if kind in ("fix", "gold"):
                # chosen 的 old_string 必须能在（截断后的）prompt 工具输出里找到，否则 chosen 是在编没看过的代码
                tool_txt = "\n".join(decoded(m.get("content", "")) for m in prompt if m["role"] == "tool")
                olds = [(c["function"].get("arguments") or {}).get("old_string", "") for c in chosen[0].get("tool_calls", [])]
                if not all(o.strip("\n") in tool_txt or any(x.strip() in tool_txt for x in o.split("\n") if len(x.strip()) >= 12)
                           for o in olds):
                    stats["skip key text not in prompt"] += 1
                    continue
            meta = {"instance_id": r["instance_id"], "source_file": src, "kind": kind, "error": r.get("error"),
                    **{k: info[k] for k in ("orig_chars", "final_chars", "pinned", "digested_steps", "dropped_steps")}}
            row = {"prompt": prompt, "chosen": chosen, "rejected": rejected, "tools": r["tools"], "meta": meta}
            if tok is not None:
                try:
                    row = render(tok, row, enable_thinking=not a.no_thinking)
                except Exception as e:
                    stats[f"skip render: {type(e).__name__}"] += 1
                    continue
            sp = split_of(r["instance_id"], a.eval_frac)
            files[sp].write(json.dumps(row, ensure_ascii=False) + "\n")
            stats[f"{sp}"] += 1
            stats[f"{sp}:{src}:{kind}"] += 1
            if info["final_chars"] > a.max_prompt_chars:
                stats["over budget after compression"] += 1
            chars["orig"].append(info["orig_chars"])
            chars["final"].append(info["final_chars"])
    for f in files.values():
        f.close()

    def med(x):
        x = sorted(x)
        return x[len(x) // 2] if x else 0

    summary = {"counts": dict(sorted(stats.items())),
               "prompt_chars_median": {"orig": med(chars["orig"]), "final": med(chars["final"])},
               "prompt_chars_max_final": max(chars["final"] or [0]),
               "approx_tokens_median_final": med(chars["final"]) // 3,
               "args": vars(a)}
    (out_dir / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
