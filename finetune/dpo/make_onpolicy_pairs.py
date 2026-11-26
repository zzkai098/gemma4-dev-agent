#!/usr/bin/env python3
"""A9 用的"在线"偏好对：让 A5 自己在训练题（grpo_train.jsonl，训练仓库）上采样，
把它**真实抄错 old_string** 的回答当 rejected，标准答案当 chosen。

为什么：A6 的 rejected 是规则造的错（corrupt()），A5 已经不怎么犯这些错，
而且 chosen / rejected 只差一行 → DPO 出现"似然位移"，A6 反而更多跳行 / 改错一行（见 docs/13）。
用 A5 自己的错，DPO 压的就是它真正会犯的错。

只收 edit_file、路径对、但 old_string 不唯一命中 / 改完解析失败的回答；不收"没改代码"（读文件等），
因为这些题的正确下一步就是改，收进来会进一步加重"改得过早"。

    $VPY finetune/dpo/make_onpolicy_pairs.py --model /root/autodl-tmp/models/e4b_w4a16 \
        --adapter /root/autodl-tmp/runs/a5_edit_sft --data data/sft_edit/grpo_train.jsonl \
        --out data/sft_edit/pairs_onpolicy.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from edit_reward import parse_tool_call, score  # noqa: E402


def call_msg(args: dict) -> list[dict]:
    # 参数按字母序（和 Gemma 模板渲染 / 训练数据一致）
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_x", "type": "function", "function": {"name": "edit_file", "arguments": dict(sorted(args.items()))}}]}]


def pick_rejected(row: dict, gens: list[str]) -> tuple[dict | None, str]:
    """→ (rejected 的参数, 原因)；没有合格的错误回答时返回 (None, 原因)。"""
    why = "all_correct"
    for g in gens:
        c = parse_tool_call(g)
        if not c:
            why = "format_only"
            continue
        name, args = c
        if name != "edit_file" or args.get("filepath") != row["path"]:
            why = "not_edit_or_path"
            continue
        sc = score(g, row["src"], row["path"], row["gold_old"], row["gold_new"])
        if sc["old_count"] < 1 or sc["parse_ok"] < 1:   # 没唯一命中，或改完解析失败
            if args.get("old_string") == row["gold_old"]:
                continue
            return {k: args.get(k, "") for k in ("filepath", "new_string", "old_string")}, "copy_error"
    return None, why


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4, help="每题采样几次")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    rows = [json.loads(l) for l in open(a.data)][: a.limit or None]
    tok = AutoTokenizer.from_pretrained(a.model)
    prompts = [tok.apply_chat_template(r["prompt"], tools=r["tools"], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) for r in rows]
    r_ = json.loads(Path(a.adapter, "adapter_config.json").read_text())["r"]
    llm = LLM(model=a.model, max_model_len=16384, enable_lora=True, max_lora_rank=max(r_, 16), max_loras=1,
              gpu_memory_utilization=0.85, enable_prefix_caching=True)
    outs = llm.generate(prompts, SamplingParams(n=a.n, temperature=a.temperature, max_tokens=1024, seed=0,
                                                stop=["<tool_call|>"], include_stop_str_in_output=True,
                                                skip_special_tokens=False),
                        lora_request=LoRARequest("a5", 1, a.adapter))
    st = collections.Counter()
    n_ok = 0
    with open(a.out, "w") as f:
        for r, o in zip(rows, outs):
            gens = [x.text for x in o.outputs]
            n_ok += sum(score(g, r["src"], r["path"], r["gold_old"], r["gold_new"])["old_count"] >= 1 for g in gens)
            rej, why = pick_rejected(r, gens)
            st[why] += 1
            if rej is None:
                continue
            chosen = {"filepath": r["path"], "new_string": r["gold_new"], "old_string": r["gold_old"]}
            f.write(json.dumps({"prompt": r["prompt"], "tools": r["tools"], "chosen": call_msg(chosen),
                                "rejected": call_msg(rej),
                                "meta": {"instance_id": r["instance_id"], "source_file": "onpolicy_a5",
                                         "kind": "onpolicy"}}, ensure_ascii=False) + "\n")
    st["samples_hit_rate"] = round(n_ok / (len(rows) * a.n), 4)
    print(json.dumps(st), "→", a.out, flush=True)


if __name__ == "__main__":
    main()
