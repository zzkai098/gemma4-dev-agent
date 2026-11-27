#!/usr/bin/env python3
"""A10：重新标 sft_train.jsonl 的 loss 掩码，修 A5 在 agent 里"第一步就 edit_file、失败后重发同一个 edit"的问题。

A5 只在最后一步 edit_file 上算 loss → 模型学到"每次说话都输出 edit_file"（agent 评测：第一步 edit 51/51，编辑成功率 1%）。
A10 规则（每条样本内按顺序）：
  - 改代码之前的探索回合（run_command / read_file）→ 计 loss（教"先 grep / 读再改"）
  - b 类里故意写错的 edit_file（后面紧跟报错的 tool 结果）→ 不计 loss（错误示范不学）
  - 报错之后的重新读取 → 计 loss（教"出错先重读，不要重发"）
  - 最后正确的 edit_file → 计 loss
  - 纯文字回合（c 类里少量）→ 保持原样

    python finetune/sft/relabel_loss_a10.py data/sft_edit/sft_train.jsonl data/sft_edit/sft_train_a10.jsonl
"""
from __future__ import annotations

import collections
import json
import sys


def is_error(tool_msg: dict | None) -> bool:
    if not tool_msg:
        return False
    c = tool_msg.get("content") or ""
    c = c if isinstance(c, str) else json.dumps(c)
    return ('"status": "error"' in c or "FileEditError" in c or "old_string not found" in c
            or c.lstrip().startswith('{"error"'))   # 缺参数：{"error": "Invoking `edit_file()` failed ..."}


def relabel(s: dict, st: collections.Counter) -> dict:
    msgs = s["messages"]
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        tc = m.get("tool_calls") or []
        name = tc[0]["function"]["name"] if tc else None
        nxt = msgs[i + 1] if i + 1 < len(msgs) and msgs[i + 1]["role"] == "tool" else None
        last = all(x["role"] != "assistant" for x in msgs[i + 1:])
        if name is None:
            st["text_kept"] += 1
            continue
        if name == "edit_file" and not last and is_error(nxt):
            m["no_loss"] = True          # 错误示范
            st["wrong_edit_noloss"] += 1
        elif name in ("run_command", "read_file", "edit_file"):
            if m.pop("no_loss", None):
                st[f"{name}_now_loss"] += 1
            else:
                st[f"{name}_loss"] += 1
        else:
            st[f"other_{name}"] += 1
    return s


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    st = collections.Counter()
    n = 0
    with open(dst, "w") as f:
        for ln in open(src):
            s = relabel(json.loads(ln), st)
            # 保险：最后一个 assistant 回合必须计 loss
            last = [m for m in s["messages"] if m["role"] == "assistant"][-1]
            assert not last.get("no_loss"), s.get("meta")
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            n += 1
    print(n, dict(st))


if __name__ == "__main__":
    main()
