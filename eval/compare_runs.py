#!/usr/bin/env python3
"""Paired comparison of two local evaluation runs (same tasks): is the difference noise?

    python eval/compare_runs.py outputs/eval/a00_seed1.csv outputs/eval/a01_seed1.csv [--tasks data/competition/tasks.jsonl]

The CSVs need at least the instance_id and resolved columns (the run_local_eval.py output format). Optional columns:
duration_seconds, tool_calls, edit_rejections.

Why paired: running the same config twice flips about 15% of task outcomes, and the same config can differ by 6 tasks on the public LB.
Looking only at totals mistakes noise for progress. This prints:
- solved counts for both sides, and tasks solved only by A / only by B (discordant pairs)
- the p-value of an exact McNemar test (binomial test)
- if tasks.jsonl is given: stratified by repo and by reference-patch size (<=5 / 6-20 / 21-60 / >60 lines)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict


def load(path: str) -> dict[str, dict]:
    with open(path) as f:
        rows = {r["instance_id"]: r for r in csv.DictReader(f)}
    for r in rows.values():
        r["_ok"] = str(r.get("resolved", "")).strip().lower() in ("1", "true", "yes")
    return rows


def exact_mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def patch_size(patch: str) -> int:
    n, in_test = 0, False
    for line in patch.splitlines():
        if line.startswith("diff --git"):
            in_test = bool(re.search(r"(^|/)(tests?|testing)/|test_[^/]*\.py|_test\.py|conftest\.py", line))
        elif not in_test and (line.startswith("+") or line.startswith("-")) and not line.startswith(("+++", "---")):
            n += 1
    return n


def band(n: int) -> str:
    return "≤5" if n <= 5 else "6–20" if n <= 20 else "21–60" if n <= 60 else ">60"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tasks", default=None, help="tasks.jsonl, for stratification (needs repo and patch fields)")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    common = sorted(set(A) & set(B))
    if not common:
        raise SystemExit("the two CSVs share no instance_id")
    only_a = [t for t in common if A[t]["_ok"] and not B[t]["_ok"]]
    only_b = [t for t in common if B[t]["_ok"] and not A[t]["_ok"]]
    both = sum(1 for t in common if A[t]["_ok"] and B[t]["_ok"])
    ra, rb = both + len(only_a), both + len(only_b)
    print(f"common tasks {len(common)}:  A solved {ra}  |  B solved {rb}  |  both solved {both}")
    print(f"only A: {len(only_a)}  only B: {len(only_b)}  -> exact McNemar p = {exact_mcnemar(len(only_a), len(only_b)):.3f}")
    print("  Rule of thumb: a difference of <=3 tasks or p > 0.2 is basically noise; rerun with another seed before concluding.")
    if only_a:
        print("  only A:", ", ".join(only_a[:15]))
    if only_b:
        print("  only B:", ", ".join(only_b[:15]))

    for col in ("duration_seconds", "tool_calls", "edit_rejections"):
        va = [float(A[t][col]) for t in common if A[t].get(col) not in (None, "")]
        vb = [float(B[t][col]) for t in common if B[t].get(col) not in (None, "")]
        if va and vb:
            print(f"{col:>17}: A mean {sum(va)/len(va):.1f}   B mean {sum(vb)/len(vb):.1f}")

    if args.tasks:
        meta = {}
        with open(args.tasks) as f:
            for line in f:
                d = json.loads(line)
                meta[d["instance_id"]] = (d.get("repo", "?"), patch_size(d.get("patch", "") or ""))
        for name, key in (("repo", lambda t: meta.get(t, ("?", 0))[0]),
                          ("reference patch lines", lambda t: band(meta.get(t, ("?", 0))[1]))):
            g = defaultdict(lambda: [0, 0, 0])
            for t in common:
                k = key(t)
                g[k][0] += 1
                g[k][1] += A[t]["_ok"]
                g[k][2] += B[t]["_ok"]
            print(f"\nby {name}:  group | tasks | A | B")
            for k, (n, a, b) in sorted(g.items(), key=lambda x: str(x[0])):
                print(f"  {k:<28} {n:>4} {a:>4} {b:>4}")


if __name__ == "__main__":
    main()
