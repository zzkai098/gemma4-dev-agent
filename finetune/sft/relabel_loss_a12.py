#!/usr/bin/env python3
"""A12「只教抄写、不教动作」：只在最后一次正确 edit_file 的 old_string / new_string 值上算 loss。

A5 的 loss 盖住了 `<|tool_call>call:edit_file{…` 这些"选哪个工具"的 token → 模型学成"每次都 edit"
（agent：第一步 edit 51/51，编辑成功率 1%）。A12 不给任何动作选择 token 计 loss：
  - 所有探索回合、b 类里写错的 edit → no_loss（只作上下文）
  - 最后一次 edit_file → loss_span = [new_string, old_string]（sft_data._arg_spans 定位值的 token 区间，含收尾引号）
  - 最后一步不是 edit_file 的样本（c 类里少量 read 结尾）→ 丢掉

    python finetune/sft/relabel_loss_a12.py data/sft_edit/sft_train.jsonl data/sft_edit/sft_train_a12.jsonl
"""
from __future__ import annotations

import collections
import json
import sys


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    st = collections.Counter()
    with open(dst, "w") as f:
        for ln in open(src):
            s = json.loads(ln)
            asst = [m for m in s["messages"] if m["role"] == "assistant"]
            last = asst[-1]
            tc = last.get("tool_calls") or []
            if not tc or tc[0]["function"]["name"] != "edit_file":
                st["drop_last_not_edit"] += 1
                continue
            for m in asst[:-1]:
                m["no_loss"] = True
                m.pop("loss_span", None)
            last.pop("no_loss", None)
            last["loss_span"] = ["new_string", "old_string"]
            st["kept"] += 1
            st[f"kind_{(s.get('meta') or {}).get('kind') or 'a/b'}"] += 1
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(dict(st))


if __name__ == "__main__":
    main()
