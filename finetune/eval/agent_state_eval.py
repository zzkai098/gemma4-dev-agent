#!/usr/bin/env python3
"""Copy evaluation in the agent setting: at every edit_file state of real agent trajectories (context rebuilt exactly as the harness does, build_a13.py --mode eval),
the model continues the arguments from `call:edit_file{` and we check whether old_string can be found in the text it had read at that point.

  fail states (this edit failed in the original trajectory): higher found = more errors fixed
  ok states (this edit succeeded in the original trajectory): found must not drop = nothing that already worked was broken
The offline evals (replay / heldout_forced) test the single-turn "edit right after one read" case and could not show that A12a did not improve in the agent; this eval fills that gap.

    $VPY finetune/eval/agent_state_eval.py --model /root/autodl-tmp/models/e4b_w4a16 \
        --states data/a13/eval_states.jsonl --adapters a12a=/root/autodl-tmp/runs/a12a_copyspan_attn --out /root/autodl-tmp/eval/as.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_reward import parse_tool_call  # noqa: E402


def score(gen: str, st: dict) -> dict:
    c = parse_tool_call("<|tool_call>call:edit_file{" + gen)
    args = c[1] if c and c[0] == "edit_file" else None
    old = (args or {}).get("old_string") or ""
    refs = st["ref_texts"]
    found = bool(old) and any(old in t for t in refs)
    return {"format_ok": int(args is not None), "found": int(found),
            "unique_last": int(bool(old) and refs[-1].count(old) == 1),
            "noop": int(bool(args) and (args.get("new_string") == old)),
            "same_as_orig": int(bool(args) and old == (st["orig_args"].get("old_string") or ""))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--adapters", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-model-len", type=int, default=32768)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    states = [json.loads(l) for l in open(a.states)]
    arms = [("base", None)] + [tuple(x.split("=", 1)) for x in a.adapters]
    ranks = [json.loads(Path(p, "adapter_config.json").read_text())["r"] for _, p in arms[1:]]
    llm = LLM(model=a.model, max_model_len=a.max_model_len, enable_lora=bool(ranks), max_lora_rank=max(ranks or [16]),
              max_loras=max(1, len(ranks)), gpu_memory_utilization=0.85, enable_prefix_caching=True)
    prompts = [s["prompt_text"] for s in states]
    res, items = collections.defaultdict(dict), []
    for i, (arm, path) in enumerate(arms):
        lora = LoRARequest(arm, i + 1, path) if path else None
        for t in (0.0, 0.2):
            outs = llm.generate(prompts, SamplingParams(temperature=t, max_tokens=1024, stop=["<tool_call|>"], seed=0,
                                                        include_stop_str_in_output=True, skip_special_tokens=False),
                                lora_request=lora)
            agg = collections.defaultdict(lambda: collections.Counter())
            for st, o in zip(states, outs):
                sc = score(o.outputs[0].text, st)
                grp = ("ok" if st["ok"] else "fail") + ("_repeat" if st["meta"]["repeat"] else "")
                for g in {("ok" if st["ok"] else "fail"), grp}:
                    agg[g]["n"] += 1
                    agg[g].update(sc)
                items.append({"arm": arm, "temp": t, **st["meta"], "ok": st["ok"], **sc, "gen": o.outputs[0].text[:1500]})
            for g, c in sorted(agg.items()):
                r = {k: round(v / c["n"], 4) for k, v in c.items() if k != "n"}
                r["n"] = c["n"]
                res[f"{g}@T{t}"][arm] = r
                print(f"[{g} T={t}] {arm}: {r}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    Path(a.out).with_suffix(".items.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    print("→", a.out)


if __name__ == "__main__":
    main()
