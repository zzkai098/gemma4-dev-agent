#!/usr/bin/env python3
"""A13：从真实 agent 轨迹构造"抄写纠错"数据（训练）和 agent 场景抄写评测集（评测）。

上下文完全按 harness 重建（docs/14 第 7 节）：真实工具 JSON（finetune/data/harness/a15_tools.json）、
ADK 身份句、每步调用前的文字作为 reasoning 进历史；用轨迹记录的 prompt_tokens 校验，对不上（压缩过）的状态丢掉。

  训练（--mode train）：每个失败的 edit_file 状态 →
      chosen = 同一文件之后第一次成功的编辑（模型自己后来的正确写法），且它的 old_string 和失败那次的目标区域重叠；
               没有的话，若失败的 old_string 和读过的文本里某段相似度 ≥ 0.9，且 new_string 能干净地迁移 → 修正版
      rejected = 失败的那次调用
      输出 {prompt: messages, tools, chosen: [assistant msg], rejected: [assistant msg], meta}（DPO / SFT 共用；
      SFT 用 chosen，loss_span = [new_string, old_string]）
  评测（--mode eval）：失败和成功的 edit 状态 → {prompt_text（到 `call:edit_file{` 为止）, ref_texts（读过的文本）, ok, meta}

    python finetune/data/build_a13.py --mode train --traces DIR... --out data/a13/train.jsonl
    python finetune/data/build_a13.py --mode eval  --traces DIR... --out data/a13/eval_states.jsonl
"""
from __future__ import annotations

import argparse
import collections
import difflib
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_trace_states import best_block, edit_states, load_trace, read_texts, to_messages  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TOOLS = json.loads((ROOT / "finetune/data/harness/a15_tools.json").read_text())
IDENTITY = 'You are an agent. Your internal name is "swe_agent".'
FORCED = "call:edit_file{"


def harness_messages(steps, upto):
    m = to_messages(steps, upto, "reasoning")
    m[0] = dict(m[0], content=m[0]["content"] + "\n\n" + IDENTITY)
    return m


def asst(text: str, args: dict) -> dict:
    m = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_x", "type": "function", "function": {"name": "edit_file", "arguments": dict(sorted(args.items()))}}]}
    if text:
        m["reasoning"] = text
    return m


def merge3(base: str, a: str, b: str) -> str | None:
    """字符级三方合并：base→a 的改动（抄写纠正）和 base→b 的改动（模型想做的修改）合在一起；有重叠就放弃。"""
    def edits(x, y):
        return [(i1, i2, y[j1:j2]) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
                if t != "equal"]
    ea, eb = edits(base, a), edits(base, b)
    for s1, e1, _ in ea:
        for s2, e2, _ in eb:
            if s1 < e2 and s2 < e1 or (s1 == e1 == s2 == e2) or (s1 == s2 and (s1 == e1 or s2 == e2)):
                return None   # 两边改了同一处 → 分不清是抄错还是想改
    out, pos = [], 0
    for s, e, rep in sorted(ea + eb, key=lambda x: (x[0], x[1])):
        out.append(base[pos:s]); out.append(rep); pos = e
    out.append(base[pos:])
    return "".join(out)


def transfer_new(wrong_old: str, new: str, right_old: str) -> str | None:
    """把模型的 new_string 迁移到真实 old_string 上：wrong_old→right_old 是抄写纠正，wrong_old→new 是想做的修改。"""
    res = merge3(wrong_old, right_old, new)
    if res is None or res == right_old:   # 冲突，或迁移后变成空改动（分不清"抄错"和"想改"）→ 放弃
        return None
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--traces", nargs="+", required=True, help="collect/<arm> 目录（含 traces/）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None, help="给了就用 prompt_tokens 校验重建（丢掉压缩过的状态）")
    ap.add_argument("--exclude-tasks", default=None, help="逗号分隔的 collect.csv：这些题不进训练集（评测题）")
    a = ap.parse_args()

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def ntok(msgs):
        o = tok.apply_chat_template(msgs, tools=TOOLS, tokenize=True, add_generation_prompt=True, enable_thinking=False)
        o = o["input_ids"] if hasattr(o, "keys") else o
        return len(o[0] if o and isinstance(o[0], list) else o)

    excl = set()
    if a.exclude_tasks:
        import csv
        for f in a.exclude_tasks.split(","):
            excl |= {r["task"] for r in csv.DictReader(open(f))}

    st = collections.Counter()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fo:
        for d in a.traces:
            arm = Path(d).name
            for f in sorted(glob.glob(f"{d}/traces/*.json")):
                task = Path(f).stem.replace("trace_", "")
                if a.mode == "train" and task in excl:
                    st["skip_eval_task"] += 1
                    continue
                steps = load_trace(f)
                for s in edit_states(steps):
                    i = s["upto"]
                    if a.mode == "train" and s["ok"]:
                        continue
                    msgs = harness_messages(steps, i)
                    if tok is not None and s["prompt_tokens"]:
                        if abs(ntok(msgs) - s["prompt_tokens"]) > 5:     # 压缩过 / 对不上
                            st["skip_fidelity"] += 1
                            continue
                    meta = {"task": task, "arm": arm, "step": i, "repeat": s["repeat"]}
                    if a.mode == "eval":
                        refs = read_texts(steps, i).get(s["args"].get("filepath"), [])
                        if not refs:
                            st["eval_skip_no_read"] += 1
                            continue
                        # 到 `call:edit_file{` 为止的完整前缀（含模型当时那一步写的 reasoning）
                        full = tok.apply_chat_template(msgs + [asst(s["text"], {"filepath": "", "new_string": "", "old_string": ""})],
                                                       tools=TOOLS, tokenize=False, enable_thinking=False)
                        k = full.rfind(FORCED)
                        fo.write(json.dumps({"prompt_text": full[:k + len(FORCED)], "ref_texts": refs[-3:], "ok": s["ok"],
                                             "orig_args": s["args"], "meta": meta}, ensure_ascii=False) + "\n")
                        st[f"eval_{'ok' if s['ok'] else 'fail'}"] += 1
                        continue
                    # ---- train：找 chosen ----
                    wrong = s["args"]
                    chosen, how = None, None
                    la = s.get("later_ok_args")
                    if la and s.get("block"):
                        overlap = difflib.SequenceMatcher(None, la.get("old_string", ""), s["block"], autojunk=False).ratio()
                        if overlap >= 0.6:   # 后来成功的那次必须改的是同一块（0.5 时混进了改别处的编辑）
                            chosen, how = la, "later_ok"
                    if chosen is None and s.get("block") and s.get("ratio", 0) >= 0.9 and wrong.get("old_string") != s["block"]:
                        nn = transfer_new(wrong.get("old_string", ""), wrong.get("new_string", ""), s["block"])
                        if nn is not None:
                            chosen, how = {"filepath": wrong.get("filepath"), "old_string": s["block"], "new_string": nn}, "repaired"
                    if chosen is None:
                        st["no_chosen"] += 1
                        continue
                    chosen = {k: chosen.get(k, "") for k in ("filepath", "new_string", "old_string")}
                    rej = {k: wrong.get(k, "") for k in ("filepath", "new_string", "old_string")}
                    if chosen == rej:
                        st["chosen_eq_rejected"] += 1
                        continue
                    fo.write(json.dumps({"prompt": msgs, "tools": TOOLS, "chosen": [asst(s["text"], chosen)],
                                         "rejected": [asst(s["text"], rej)], "meta": dict(meta, how=how)},
                                        ensure_ascii=False) + "\n")
                    st[f"train_{how}"] += 1
                    st["train_repeat_state"] += int(s["repeat"])
    print(dict(st))


if __name__ == "__main__":
    main()
