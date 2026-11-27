#!/usr/bin/env python3
"""离线评测：同一批题上比较底座和各个 adapter 的"改代码这一步"（vLLM 批量生成，不跑 agent）。

两个评测集：
  replay   公开的 320 条 E4B 真实 edit_file 调用（ozgung/g4-weight-edit-replay，101 题 / 69 仓库）。
           输入 = 当时的完整 prompt + 模型自己写到 old_string 开头的前缀，让模型续写 old_string，
           看它能不能在当时的文件里命中（底座公开基线：命中 69%，逐字照抄 56%）。
           注意：prompt 里是对方的 system prompt、开思考，和我们 a15 的部署不同 → 只看"抄写能力"本身。
  heldout  我们留出仓库的 a 类样本（edit_convert.py → eval_heldout.jsonl），a15 prompt、thinking 0，
           让模型生成完整的 edit_file，用 edit_reward.score 打分（命中率 / 改后可解析 / 和正确答案相似度）。

    python finetune/eval/offline_edit_eval.py --model /root/autodl-tmp/models/e4b \
        --adapters a5=/root/autodl-tmp/runs/a5_edit_sft a1=outputs/adapters/copyfix_r128 \
        --replay-dir data/external/replay --heldout data/sft_edit/eval_heldout.jsonl --out /root/autodl-tmp/eval/offline.json
每个 adapter 两次采样：greedy（temperature 0）+ 部署温度 0.2。
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_reward import STR, parse_tool_call, score  # noqa: E402

FORCED = "<|tool_call>call:edit_file{"


def load_replay(d: Path) -> list[dict]:
    keys = set((d / "replay_ood/usable_keys.txt").read_text().split())
    rows = []
    for ln in open(d / "replay_ood/calls.jsonl"):
        r = json.loads(ln)
        if r["key"] in keys:
            f = d / "replay_ood/files" / f"{r['file_sha']}.txt"
            r["file"] = f.read_text() if f.exists() else None
            rows.append(r)
    return [r for r in rows if r["file"] is not None]


def replay_score(gen: str, r: dict) -> dict:
    closed = STR in gen
    old = gen.split(STR)[0]
    n = r["file"].count(old) if old else 0
    # harness 命中不了时还会试一次反转义（\\n → 换行等），这里同样算"命中"，但单独统计逐字照抄
    unesc = old.encode().decode("unicode_escape", errors="ignore") if "\\" in old else old
    return {"closed": int(closed), "exact_copy": int(n == 1), "accepted": int(n == 1 or (unesc != old and r["file"].count(unesc) == 1)),
            "same_as_recorded": int(old == r["old_string"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapters", nargs="*", default=[], help="name=path ...")
    ap.add_argument("--replay-dir", default=None)
    ap.add_argument("--heldout", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--limit", type=int, default=0, help="每个评测集最多多少条（调试用）")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer

    arms = [("base", None)] + [tuple(x.split("=", 1)) for x in a.adapters]
    ranks = []
    for _, p in arms[1:]:
        ranks.append(json.loads(Path(p, "adapter_config.json").read_text())["r"])
    llm = LLM(model=a.model, max_model_len=a.max_model_len, enable_lora=bool(ranks), max_lora_rank=max(ranks or [16]),
              max_loras=max(1, len(ranks)), gpu_memory_utilization=0.85, enable_prefix_caching=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    temps = [0.0, 0.2]
    results = collections.defaultdict(dict)

    sets = []
    if a.replay_dir:
        rep = load_replay(Path(a.replay_dir))[: a.limit or None]
        sets.append(("replay", [r["prompt"] + r["prefix"] for r in rep], rep, 512, [STR]))
    if a.heldout:
        ho = [json.loads(l) for l in open(a.heldout)][: a.limit or None]
        prompts = [tok.apply_chat_template(s["messages"][:-1], tools=s["tools"], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for s in ho]
        sets.append(("heldout", prompts, ho, 1024, ["<tool_call|>"]))
        # 强制改代码：预填 edit_file 调用的开头，只测"改的时候抄得对不对"，不受"这一步该不该改"影响
        sets.append(("heldout_forced", [p + FORCED for p in prompts], ho, 1024, ["<tool_call|>"]))
        # 第一步：只给 system + 题目（还没读任何文件），看先探索还是直接改（A5 在 agent 里第一步 edit 51/51 → 全挂）
        first = [tok.apply_chat_template(s["messages"][:2], tools=s["tools"], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for s in ho]
        sets.append(("first_step", first, ho, 512, ["<tool_call|>"]))

    per_item = []
    for set_name, prompts, items, max_tok, stop in sets:
        for i, (arm, path) in enumerate(arms):
            lora = LoRARequest(arm, i, path) if path else None
            for t in temps:
                outs = llm.generate(prompts, SamplingParams(temperature=t, max_tokens=max_tok, stop=stop,
                                                            include_stop_str_in_output=True, seed=0,
                                                            skip_special_tokens=False), lora_request=lora)
                # skip_special_tokens=False：<|"|>、<tool_call|> 是特殊标记，默认会被去掉 → 停不下来、解析不到
                agg = collections.defaultdict(float)
                for it, o in zip(items, outs):
                    g = o.outputs[0].text
                    if set_name == "heldout_forced":
                        g = FORCED + g
                    if set_name == "replay":
                        sc = replay_score(g, it)
                    elif set_name == "first_step":
                        c = parse_tool_call(g)
                        nm = c[0] if c else None
                        sc = {"format_ok": int(c is not None), "edit": int(nm == "edit_file"),
                              "explore": int(nm in ("run_command", "read_file")), "text": int(c is None)}
                    else:
                        tgt = it["messages"][-1]["tool_calls"][0]["function"]["arguments"]
                        sc = score(g, it["_src"], tgt["filepath"], tgt["old_string"], tgt["new_string"])
                    for k, v in sc.items():
                        agg[k] += v
                    per_item.append({"set": set_name, "arm": arm, "temp": t,
                                     "id": it.get("key") or it["meta"]["instance_id"], **sc, "gen": g[:2000]})
                res = {k: round(v / len(items), 4) for k, v in agg.items()}
                results[f"{set_name}@T{t}"][arm] = res
                print(f"[{set_name} T={t}] {arm}: {res}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))
    Path(a.out).with_suffix(".items.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in per_item))
    print("→", a.out)


if __name__ == "__main__":
    main()
