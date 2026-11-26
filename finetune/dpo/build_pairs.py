#!/usr/bin/env python3
"""从同一任务的成功 / 失败轨迹构造 DPO 偏好对。

    python finetune/dpo/build_pairs.py --in data/trajectories/normalized.jsonl --out data/dpo/pairs.jsonl

两种粒度（--mode）：
- trajectory：chosen = 一条 resolved 轨迹的全部 assistant 轮，rejected = 同任务一条失败轨迹。
  简单，但长序列显存大、信号稀疏。
- branch（默认）：找两条轨迹第一次出现不同 tool call 的位置，共享前缀作为 prompt，
  chosen / rejected 只取分叉那一步的 assistant 消息。序列短，适合 Colab。

额外的"坏行为"负样本（不需要成功轨迹也能用）：
  重复发送被拒绝的同一调用、改测试文件、跑全量测试、超过第 14 次调用还没编辑。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from to_chat_format import TOOL_SCHEMAS, to_messages  # noqa: E402


def call_sig(m: dict) -> str:
    return json.dumps([(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls", [])],
                      sort_keys=True, default=str)


def branch_pair(good: dict, bad: dict) -> dict | None:
    g, b = to_messages(good), to_messages(bad)
    for i, (mg, mb) in enumerate(zip(g, b)):
        if mg["role"] == "assistant" and mb["role"] == "assistant" and call_sig(mg) != call_sig(mb):
            return {"prompt": g[:i], "chosen": [mg], "rejected": [mb], "tools": TOOL_SCHEMAS,
                    "instance_id": good["instance_id"], "branch_index": i}
        if mg != mb:
            return None  # 前缀里工具输出就不同了（环境非确定），不可比
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["branch", "trajectory"], default="branch")
    ap.add_argument("--max-per-task", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    by = defaultdict(lambda: {"good": [], "bad": []})
    for line in open(a.inp):
        t = json.loads(line)
        by[t["instance_id"]]["good" if t["resolved"] else "bad"].append(t)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.out, "w") as fo:
        for tid, d in by.items():
            pairs = [(g, b) for g in d["good"] for b in d["bad"]]
            rng.shuffle(pairs)
            k = 0
            for g, b in pairs:
                if k >= a.max_per_task:
                    break
                if a.mode == "branch":
                    row = branch_pair(g, b)
                else:
                    mg, mb = to_messages(g), to_messages(b)
                    row = {"prompt": mg[:2], "chosen": mg[2:], "rejected": mb[2:], "tools": TOOL_SCHEMAS,
                           "instance_id": tid}
                if row:
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
                    k += 1
    print(f"wrote {n} pairs from {len(by)} tasks → {a.out}")


if __name__ == "__main__":
    main()
