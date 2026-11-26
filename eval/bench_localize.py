#!/usr/bin/env python3
"""离线评估定位 skill（不需要 GPU / 模型）：参考补丁改的源文件是否出现在候选列表 top-k 里。

    python eval/bench_localize.py --tasks data/competition/tasks.jsonl --snapshots data/competition/snapshots \
        [--repos requests httpx] [--out outputs/eval/localize_bench.csv]

对比两种方法：
  grep1 : issue 里第一个代码标识符的 git grep 第一个命中文件（论坛基线：30% 命中）
  skill : agent/skills/localize/scripts/rank_files.py 的 top-1/3/5/10（按文件去重）
只评测参考补丁改到的非测试 .py 文件；补丁只改非 .py 文件的任务跳过。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent/skills/localize/scripts"))
from rank_files import identifiers, is_test_path, rank  # noqa: E402


def gold_files(patch: str) -> set[str]:
    files = set(re.findall(r"^\+\+\+ b/(\S+)", patch, re.M)) | set(re.findall(r"^--- a/(\S+)", patch, re.M))
    return {f for f in files if f.endswith(".py") and not is_test_path(f) and f != "/dev/null"}


def grep1(repo: Path, issue: str) -> str | None:
    for ident in identifiers(issue):
        r = subprocess.run(["git", "grep", "-l", "-F", ident, "--", "*.py"], cwd=repo, capture_output=True, text=True)
        hits = [f for f in r.stdout.splitlines() if not is_test_path(f)]
        if hits:
            return hits[0]
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/competition/tasks.jsonl")
    ap.add_argument("--snapshots", default="data/competition/snapshots")
    ap.add_argument("--repos", nargs="*", default=None, help="只评测这些仓库前缀（如 requests httpx）")
    ap.add_argument("--out", default="outputs/eval/localize_bench.csv")
    a = ap.parse_args()
    tasks = [json.loads(l) for l in open(a.tasks)]
    rows = []
    for t in tasks:
        snap = Path(a.snapshots) / f"{t['instance_id']}.tgz"
        if not snap.is_file() or (a.repos and not any(t["instance_id"].startswith(r + "_") for r in a.repos)):
            continue
        gold = gold_files(t["patch"])
        if not gold:
            continue
        with tempfile.TemporaryDirectory() as d:
            with tarfile.open(snap) as tf:
                tf.extractall(d, filter="data") if sys.version_info >= (3, 12) else tf.extractall(d)
            repo = Path(d)
            res = rank(repo, t["problem_statement"][:6000], k=30)
            files = []
            for r in res:
                f = r["location"].rsplit(":", 1)[0]
                if f not in files:
                    files.append(f)
            g1 = grep1(repo, t["problem_statement"])
        hit_rank = next((i + 1 for i, f in enumerate(files) if f in gold), None)
        rows.append({"instance_id": t["instance_id"], "gold": ";".join(sorted(gold)), "grep1_hit": int(g1 in gold),
                     "skill_rank": hit_rank or "", "top1": files[0] if files else "",
                     "n_identifiers": len(identifiers(t["problem_statement"]))})
        print(f"{t['instance_id']:<18} gold={sorted(gold)} grep1={'Y' if g1 in gold else 'n'} skill_rank={hit_rank}")
    if not rows:
        raise SystemExit("没有可评测的任务（检查 --snapshots 路径）")
    n = len(rows)
    def at(k):
        return sum(1 for r in rows if r["skill_rank"] != "" and r["skill_rank"] <= k)
    print(f"\n{n} 个任务: grep1 {sum(r['grep1_hit'] for r in rows)}/{n} | "
          + " | ".join(f"skill@{k} {at(k)}/{n}" for k in (1, 3, 5, 10)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("→", a.out)


if __name__ == "__main__":
    main()
