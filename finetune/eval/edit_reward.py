#!/usr/bin/env python3
"""Automatic scoring of a single edit step: offline evaluation and single-step GRPO share the same rules (no agent, no tests).

score(call, src, path, gold_old, gold_new) -> metrics dict, where reward is the scalar used by GRPO:
  malformed / not edit_file / wrong file                     -> -1
  old_string occurs exactly once in the file                 +1      (the core skill: copy verbatim)
  the whole edited file passes ast.parse                     +0.5   (only when old_string matches)
  similarity of new_string to the gold answer (difflib, 0-1) +0.5 × sim
  edited file identical to the gold edited file             +0.5
  old_string == new_string (no change)                      -0.5
parse_tool_call accepts both OpenAI-style dicts (vLLM tool-parser output) and raw Gemma 4 text
(<|tool_call>call:NAME{key:<|"|>value<|"|>,...}<tool_call|>); the raw format is self-checked with the real tokenizer on AutoDL (selftest_render).

    python finetune/eval/edit_reward.py --selftest data/sft_edit/eval_heldout.jsonl
"""
from __future__ import annotations

import ast
import difflib
import json
import re
import sys

STR = '<|"|>'


def _parse_gemma_args(body: str) -> dict:
    """Parse the arguments inside the braces of call:NAME{...}: key:<|"|>string<|"|> or key:number/true/false."""
    out, i, n = {}, 0, len(body)
    while i < n:
        m = re.compile(r"\s*,?\s*([A-Za-z_]\w*)\s*:\s*").match(body, i)
        if not m:
            break
        key, i = m.group(1), m.end()
        if body.startswith(STR, i):
            j = body.find(STR, i + len(STR))
            if j < 0:
                raise ValueError("unterminated string")
            out[key] = body[i + len(STR):j]
            i = j + len(STR)
        else:
            m2 = re.compile(r"[^,}]*").match(body, i)
            raw = m2.group(0).strip()
            i = m2.end()
            out[key] = {"true": True, "false": False}.get(raw, int(raw) if raw.lstrip("-").isdigit() else raw)
    return out


def parse_tool_call(x) -> tuple[str, dict] | None:
    """-> (name, arguments) or None (malformed). Only the first tool call is used."""
    if isinstance(x, dict):   # OpenAI-style message / tool_call
        if "tool_calls" in x:
            x = (x["tool_calls"] or [None])[0]
            if x is None:
                return None
        f = x.get("function", x)
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None
        return (f.get("name"), args) if isinstance(args, dict) else None
    text = str(x)
    m = re.search(r"call:([A-Za-z_]\w*)\s*\{", text)
    if m:
        body = text[m.end():]
        end = body.rfind("}")
        if "<tool_call|>" in body:
            end = body[:body.index("<tool_call|>")].rfind("}")
        if end < 0:
            return None
        try:
            return m.group(1), _parse_gemma_args(body[:end])
        except ValueError:
            return None
    m = re.search(r'\{.*\}', text, re.S)   # fallback: plain JSON
    if m:
        try:
            d = json.loads(m.group(0))
            if "name" in d and isinstance(d.get("arguments"), dict):
                return d["name"], d["arguments"]
        except Exception:
            pass
    return None


def score(call, src: str, path: str, gold_old: str, gold_new: str) -> dict:
    r = {"format_ok": 0, "is_edit": 0, "path_ok": 0, "old_found": 0, "old_count": 0, "parse_ok": 0,
         "sim": 0.0, "exact": 0, "noop": 0, "reward": -1.0}
    p = parse_tool_call(call)
    if p is None:
        return r
    r["format_ok"] = 1
    name, a = p
    if name != "edit_file" or not isinstance(a.get("old_string"), str) or not isinstance(a.get("new_string"), str):
        return r
    r["is_edit"] = 1
    if str(a.get("filepath", "")).lstrip("/").removeprefix("workspace/") != path:
        return r
    r["path_ok"] = 1
    old, new = a["old_string"], a["new_string"]
    reward = 0.0
    if old == new:
        r["noop"] = 1
        reward -= 0.5
    r["old_count"] = src.count(old) if old else 0
    if r["old_count"] == 1:
        r["old_found"] = 1
        reward += 1.0
        patched = src.replace(old, new, 1)
        try:
            ast.parse(patched)
            r["parse_ok"] = 1
            reward += 0.5
        except (SyntaxError, ValueError):
            pass
        r["exact"] = int(patched == src.replace(gold_old, gold_new, 1))
        # similarity compares "what was changed": reduce both sides to the changed span (stripping their shared context)
        r["sim"] = difflib.SequenceMatcher(None, new.strip(), gold_new.strip()).ratio()
        reward += 0.5 * r["sim"] + 0.5 * r["exact"]
    r["reward"] = reward
    return r


def selftest(path: str) -> None:
    """Self-check the scoring rules on the eval set: gold answers should get full marks, E4B-style errors about 0."""
    sys.path.insert(0, "finetune/sft")
    import random
    from make_edit_step_data import corrupt
    rng = random.Random(0)
    good, good_txt, bad = [], [], []
    for ln in open(path):
        s = json.loads(ln)
        if "messages" in s:   # eval_heldout format
            msg = s["messages"][-1]
            a = msg["tool_calls"][0]["function"]["arguments"]
            src = s["_src"]
        else:                 # grpo_train format
            a = {"filepath": s["path"], "old_string": s["gold_old"], "new_string": s["gold_new"]}
            msg = {"tool_calls": [{"function": {"name": "edit_file", "arguments": a}}]}
            src = s["src"]
        s["_src"] = src
        good.append(score(msg, src, a["filepath"], a["old_string"], a["new_string"])["reward"])
        # score the same gold answer again in raw Gemma text format (validates the text parser)
        txt = "<|tool_call>call:edit_file{" + ",".join(f"{k}:{STR}{v}{STR}" for k, v in a.items()) + "}<tool_call|>"
        good_txt.append(score(txt, src, a["filepath"], a["old_string"], a["new_string"])["reward"])
        c = corrupt(a["old_string"], a["new_string"], src, a["filepath"], rng)
        if c:
            gemma_text = "<|tool_call>call:edit_file{" + ",".join(f"{k}:{STR}{v}{STR}" for k, v in c[0].items()) + "}<tool_call|>"
            bad.append(score(gemma_text, s["_src"], a["filepath"], a["old_string"], a["new_string"])["reward"])
    print(f"gold answers: {len(good)}, mean reward {sum(good)/len(good):.3f} (max 2.5)")
    print(f"gold answers (raw Gemma text format): mean reward {sum(good_txt)/len(good_txt):.3f}")
    print(f"E4B-style errors (raw Gemma text format): {len(bad)}, mean reward {sum(bad)/len(bad):.3f}")


def selftest_render(tok, sample: dict) -> None:
    """On AutoDL, render a gold answer with the real tokenizer and parse it back with parse_tool_call to confirm the raw format parses correctly."""
    full = tok.apply_chat_template(sample["messages"], tools=sample["tools"], tokenize=False, enable_thinking=False)
    pre = tok.apply_chat_template(sample["messages"][:-1], tools=sample["tools"], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False)
    completion = full[len(pre):] if full.startswith(pre) else full[-2000:]
    p = parse_tool_call(completion)
    want = sample["messages"][-1]["tool_calls"][0]["function"]
    ok = p is not None and p[0] == want["name"] and all(p[1].get(k) == v for k, v in want["arguments"].items())
    print("rendered completion:", completion[:600])
    print("parse matches:", ok)
    if not ok:
        raise SystemExit("parse_tool_call does not match the real template; fix the parser first")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
