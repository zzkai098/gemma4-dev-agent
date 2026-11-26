#!/usr/bin/env python3
"""配对比较两次本地评测（同一批任务），判断差异是不是噪声。

    python eval/compare_runs.py outputs/eval/a00_seed1.csv outputs/eval/a01_seed1.csv [--tasks data/competition/tasks.jsonl]

CSV 至少要有 instance_id, resolved 两列（run_local_eval.py 的输出格式）。可选列：
duration_seconds, tool_calls, edit_rejections。

为什么要配对：同一配置跑两次就有约 15% 的任务结果翻转，public LB 上同一配置能差 6 题。
只看总分会把噪声当成进步。这里输出：
- 两边的解决数、只有 A 解决 / 只有 B 解决的任务（discordant pairs）
- 精确 McNemar 检验（二项检验）的 p 值
- 如果给了 tasks.jsonl：按仓库、按参考补丁大小（≤5 / 6–20 / 21–60 / >60 行）分层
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
    ap.add_argument("--tasks", default=None, help="tasks.jsonl，用于分层（需要 repo 和 patch 字段）")
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    common = sorted(set(A) & set(B))
    if not common:
        raise SystemExit("两个 CSV 没有共同的 instance_id")
    only_a = [t for t in common if A[t]["_ok"] and not B[t]["_ok"]]
    only_b = [t for t in common if B[t]["_ok"] and not A[t]["_ok"]]
    both = sum(1 for t in common if A[t]["_ok"] and B[t]["_ok"])
    ra, rb = both + len(only_a), both + len(only_b)
    print(f"共同任务 {len(common)}:  A 解决 {ra}  |  B 解决 {rb}  |  两边都解决 {both}")
    print(f"只有 A: {len(only_a)}  只有 B: {len(only_b)}  → 精确 McNemar p = {exact_mcnemar(len(only_a), len(only_b)):.3f}")
    print("  经验法则：差 ≤3 题或 p > 0.2 基本是噪声；换 seed 再跑一遍再下结论。")
    if only_a:
        print("  只有 A:", ", ".join(only_a[:15]))
    if only_b:
        print("  只有 B:", ", ".join(only_b[:15]))

    for col in ("duration_seconds", "tool_calls", "edit_rejections"):
        va = [float(A[t][col]) for t in common if A[t].get(col) not in (None, "")]
        vb = [float(B[t][col]) for t in common if B[t].get(col) not in (None, "")]
        if va and vb:
            print(f"{col:>17}: A 平均 {sum(va)/len(va):.1f}   B 平均 {sum(vb)/len(vb):.1f}")

    if args.tasks:
        meta = {}
        with open(args.tasks) as f:
            for line in f:
                d = json.loads(line)
                meta[d["instance_id"]] = (d.get("repo", "?"), patch_size(d.get("patch", "") or ""))
        for name, key in (("仓库", lambda t: meta.get(t, ("?", 0))[0]),
                          ("参考补丁行数", lambda t: band(meta.get(t, ("?", 0))[1]))):
            g = defaultdict(lambda: [0, 0, 0])
            for t in common:
                k = key(t)
                g[k][0] += 1
                g[k][1] += A[t]["_ok"]
                g[k][2] += B[t]["_ok"]
            print(f"\n按{name}分层:  组 | 任务数 | A | B")
            for k, (n, a, b) in sorted(g.items(), key=lambda x: str(x[0])):
                print(f"  {k:<28} {n:>4} {a:>4} {b:>4}")


if __name__ == "__main__":
    main()
