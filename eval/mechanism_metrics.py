#!/usr/bin/env python3
"""每个 arm 的机制指标（docs/16 的 a19b / a19c 假设）：

- compactions：每题上下文压缩次数（相邻两步 prompt_tokens 下降 >3000 记一次）
- first_prompt：首轮 prompt token 数（a19b 去 graph 工具后应变小）
- edit_calls / missing_args：edit_file / write_file 调用数，以及报"缺少参数"的次数（a19c 的目标）
- literal_esc：成功的编辑里 new_string 含字面 \\n 或 \\" 的次数（靠 harness unescape 兜底）
- compact_before_edit：第一次成功编辑前已压缩的次数

    python eval/mechanism_metrics.py outputs/eval/<run> [arm ...]
"""
from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

EDIT = {"edit_file", "write_file"}


def one(t: dict) -> dict:
    steps = [s for s in t.get("steps", []) if s.get("source") == "agent"]
    pt = [(s.get("metrics") or {}).get("prompt_tokens") for s in steps]
    comp, prev, first_edit_comp = 0, None, None
    ec = miss = esc = 0
    for s, p in zip(steps, pt):
        if p is not None:
            if prev is not None and p < prev - 3000:
                comp += 1
            prev = p
        for c in s.get("tool_calls") or []:
            if c.get("function_name") not in EDIT:
                continue
            ec += 1
            obs = json.dumps(s.get("observation") or {})
            if "mandatory input parameters" in obs:
                miss += 1
                continue
            ok = '\\"status\\": \\"ok\\"' in obs
            new = str((c.get("arguments") or {}).get("new_string") or (c.get("arguments") or {}).get("content") or "")
            if ok and ("\\n" in new or '\\"' in new):
                esc += 1
            if ok and first_edit_comp is None:
                first_edit_comp = comp
    return {"compactions": comp, "first_prompt": next((p for p in pt if p), None), "edit_calls": ec,
            "missing_args": miss, "literal_esc": esc, "compact_before_edit": first_edit_comp}


def main() -> None:
    run = Path(sys.argv[1])
    rows = list(csv.DictReader(open(run / "collect.csv")))
    arms = sys.argv[2:] or sorted({r["seed"] for r in rows})
    res = {(r["seed"], r["task"]): r["resolved"] == "True" for r in rows}
    print(f"{'arm':34} {'solved':>6} {'1st_prompt':>10} {'compact/task':>12} {'edits':>6} {'miss_args':>9} {'miss%':>6} {'lit_esc':>7} {'tasks_w_miss':>12}")
    for a in arms:
        ms = []
        for f in sorted((run / "collect" / a / "traces").glob("*.json")):
            ms.append(one(json.load(open(f))))
        if not ms:
            continue
        ec = sum(m["edit_calls"] for m in ms)
        miss = sum(m["missing_args"] for m in ms)
        solved = sum(v for (s, _), v in res.items() if s == a)
        print(f"{a:34} {solved:>6} {st.median([m['first_prompt'] or 0 for m in ms]):>10.0f} "
              f"{st.mean(m['compactions'] for m in ms):>12.2f} {ec:>6} {miss:>9} {100 * miss / max(ec, 1):>5.1f}% "
              f"{sum(m['literal_esc'] for m in ms):>7} {sum(m['missing_args'] > 0 for m in ms):>12}")


if __name__ == "__main__":
    main()
