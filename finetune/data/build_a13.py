#!/usr/bin/env python3
"""A13: build "copy-correction" data (training) and the agent-state copy eval set (evaluation) from real agent trajectories.

Context is rebuilt exactly as the harness does (docs/14 section 7): real tool JSON (finetune/data/harness/a15_tools.json),
the ADK identity line, and the pre-call text of each step kept as reasoning in history; validated against the logged prompt_tokens, and mismatching (compacted) states are dropped.

  train (--mode train): for each failed edit_file state ->
      chosen = the first later successful edit of the same file (the model's own later correct version) whose old_string overlaps the failed target region;
               otherwise, if the failed old_string has a >= 0.9 similar span in the text read and new_string transfers cleanly -> a repaired version
      rejected = the failed call
      output {prompt: messages, tools, chosen: [assistant msg], rejected: [assistant msg], meta} (shared by DPO / SFT;
      SFT uses chosen with loss_span = [new_string, old_string])
  eval (--mode eval): failed and successful edit states -> {prompt_text (up to `call:edit_file{`), ref_texts (text read), ok, meta}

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
    """Character-level three-way merge: combine the base->a change (copy correction) with the base->b change (the intended edit); give up on overlap."""
    def edits(x, y):
        return [(i1, i2, y[j1:j2]) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
                if t != "equal"]
    ea, eb = edits(base, a), edits(base, b)
    for s1, e1, _ in ea:
        for s2, e2, _ in eb:
            if s1 < e2 and s2 < e1 or (s1 == e1 == s2 == e2) or (s1 == s2 and (s1 == e1 or s2 == e2)):
                return None   # both sides changed the same spot -> cannot tell a copy error from an intended change
    out, pos = [], 0
    for s, e, rep in sorted(ea + eb, key=lambda x: (x[0], x[1])):
        out.append(base[pos:s]); out.append(rep); pos = e
    out.append(base[pos:])
    return "".join(out)


def transfer_new(wrong_old: str, new: str, right_old: str) -> str | None:
    """Transfer the model's new_string onto the real old_string: wrong_old->right_old is the copy correction, wrong_old->new is the intended edit."""
    res = merge3(wrong_old, right_old, new)
    if res is None or res == right_old:   # conflict, or the transfer becomes a no-op (cannot tell "mis-copied" from "intended") -> give up
        return None
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--traces", nargs="+", required=True, help="collect/<arm> directories (containing traces/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None, help="if given, validate the reconstruction against prompt_tokens (drop compacted states)")
    ap.add_argument("--exclude-tasks", default=None, help="comma-separated collect.csv files: these tasks stay out of the training set (eval tasks)")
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
                        if abs(ntok(msgs) - s["prompt_tokens"]) > 5:     # compacted / mismatched
                            st["skip_fidelity"] += 1
                            continue
                    meta = {"task": task, "arm": arm, "step": i, "repeat": s["repeat"]}
                    if a.mode == "eval":
                        refs = read_texts(steps, i).get(s["args"].get("filepath"), [])
                        if not refs:
                            st["eval_skip_no_read"] += 1
                            continue
                        # the full prefix up to `call:edit_file{` (including the reasoning the model wrote at that step)
                        full = tok.apply_chat_template(msgs + [asst(s["text"], {"filepath": "", "new_string": "", "old_string": ""})],
                                                       tools=TOOLS, tokenize=False, enable_thinking=False)
                        k = full.rfind(FORCED)
                        fo.write(json.dumps({"prompt_text": full[:k + len(FORCED)], "ref_texts": refs[-3:], "ok": s["ok"],
                                             "orig_args": s["args"], "meta": meta}, ensure_ascii=False) + "\n")
                        st[f"eval_{'ok' if s['ok'] else 'fail'}"] += 1
                        continue
                    # ---- train: find chosen ----
                    wrong = s["args"]
                    chosen, how = None, None
                    la = s.get("later_ok_args")
                    if la and s.get("block"):
                        overlap = difflib.SequenceMatcher(None, la.get("old_string", ""), s["block"], autojunk=False).ratio()
                        if overlap >= 0.6:   # the later success must edit the same block (0.5 let in edits elsewhere)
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
