#!/usr/bin/env python3
"""A13a 的 SFT 数据：build_a13.py 的纠错对 → {messages, tools}，只在 chosen 的 old_string / new_string 值上算 loss；
可选再混入 A12 的合成样本（--mix，同样只学参数值）。

    python finetune/sft/a13_pairs_to_sft.py data/a13/train.jsonl data/a13/sft_a13.jsonl --mix data/sft_edit/sft_train_a12_sub.jsonl --mix-n 1000
"""
from __future__ import annotations

import argparse
import json
import random


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("out")
    ap.add_argument("--mix", default=None)
    ap.add_argument("--mix-n", type=int, default=0)
    a = ap.parse_args()
    rows = []
    for ln in open(a.pairs):
        p = json.loads(ln)
        msgs = [dict(m, no_loss=True) if m["role"] == "assistant" else m for m in p["prompt"]]
        last = dict(p["chosen"][0], loss_span=["new_string", "old_string"])
        rows.append({"messages": msgs + [last], "tools": p["tools"], "meta": dict(p["meta"], src="a13")})
    n_real = len(rows)
    if a.mix and a.mix_n:
        mix = [json.loads(l) for l in open(a.mix)]
        random.Random(0).shuffle(mix)
        rows += mix[: a.mix_n]
    random.Random(1).shuffle(rows)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows ({n_real} real agent states + {len(rows) - n_real} synthetic)")


if __name__ == "__main__":
    main()
