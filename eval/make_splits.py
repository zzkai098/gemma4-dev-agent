#!/usr/bin/env python3
"""从 tasks.jsonl 生成按仓库分层的 dev / holdout 划分（固定 seed，结果写进 eval/splits/）。

    python eval/make_splits.py --tasks data/competition/tasks.jsonl --dev 40

- dev：日常 A/B 比较用（约 40 题，按仓库比例分层，fastapi/rich 不会占满）
- holdout：只在决定是否花一次提交名额前跑一次
- train：给微调采集轨迹用（--train 题），和 dev/holdout 不重叠
- 公开任务只有 4 个仓库，隐藏任务来自别的仓库 → 本地分数只用来比较自己的变体，不能预测 LB。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/competition/tasks.jsonl")
    ap.add_argument("--dev", type=int, default=40)
    ap.add_argument("--train", type=int, default=50, help="从非 dev 任务里划给微调的数量")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="eval/splits")
    a = ap.parse_args()
    by_repo = defaultdict(list)
    for line in open(a.tasks):
        d = json.loads(line)
        by_repo[d["repo"]].append(d["instance_id"])
    total = sum(map(len, by_repo.values()))
    rng = random.Random(a.seed)
    dev = []
    for repo, ids in sorted(by_repo.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        k = max(1, round(a.dev * len(ids) / total))
        dev += ids[:k]
    dev_set = set(dev)
    rest = sorted(i for ids in by_repo.values() for i in ids if i not in dev_set)
    rng.shuffle(rest)
    train, hold = sorted(rest[: a.train]), sorted(rest[a.train:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev.txt").write_text("\n".join(sorted(dev)) + "\n")
    (out / "holdout.txt").write_text("\n".join(hold) + "\n")
    (out / "train.txt").write_text("\n".join(train) + "\n")
    print(f"dev {len(dev)} / train {len(train)} / holdout {len(hold)}; repos: { {r: len(v) for r, v in by_repo.items()} }")


if __name__ == "__main__":
    main()
