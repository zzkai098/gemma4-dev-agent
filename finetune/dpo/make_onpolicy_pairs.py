#!/usr/bin/env python3
"""On-policy preference pairs for A9: A5 samples on the training tasks (grpo_train.jsonl, training repos);
answers where it **actually mis-copied old_string** become rejected, and the gold answer becomes chosen.

Why: A6's rejects were rule-generated errors (corrupt()) that A5 rarely makes any more,
and chosen / rejected differed by a single line -> DPO showed "likelihood displacement" and A6 made more skip-line / wrong-line errors (see docs/13).
With A5's own errors, DPO pushes down the mistakes it really makes.

Only edit_file answers with the right path whose old_string does not match uniquely / whose result fails to parse are kept; "no edit" answers (reading files etc.) are not,
because the correct next step on these tasks is to edit, and including them would make "editing too early" worse.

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
    # arguments in alphabetical order (consistent with Gemma template rendering / training data)
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_x", "type": "function", "function": {"name": "edit_file", "arguments": dict(sorted(args.items()))}}]}]


def pick_rejected(row: dict, gens: list[str]) -> tuple[dict | None, str]:
    """-> (rejected arguments, reason); returns (None, reason) when there is no qualifying wrong answer."""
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
        if sc["old_count"] < 1 or sc["parse_ok"] < 1:   # no unique match, or the edited file fails to parse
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
    ap.add_argument("--n", type=int, default=4, help="samples per task")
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
