#!/usr/bin/env python3
"""规范化轨迹 → HF chat 格式（messages + tools），供 TRL SFTTrainer 使用。

    python finetune/data/to_chat_format.py --in data/trajectories/sft_keep.jsonl --out data/sft/train.jsonl
    python finetune/data/to_chat_format.py --dry-run          # 用内置样例检查输出格式

每行输出：{"messages": [...], "tools": [...], "instance_id": ..., "source": ...}
- assistant 的思考写进 "reasoning" 字段：Gemma 4 模板只认 reasoning / reasoning_content（渲染成 <|channel>thought…<channel|>），
  写成 "thinking" 会被静默丢掉（Kaggle v3 实测）。训练渲染时要传 enable_thinking=True、preserve_thinking=True，
  否则模板只保留最后一条 user 之后的思考，中途有 nudge 时前面的思考会消失（见 sft_data.py）。
  TODO(GPU 上验证): 用 tokenizer.apply_chat_template(messages, tools=tools) 渲染一条，
  对照 vLLM 推理时 harness 实际发给模型的 prompt（开 VLLM 日志），确认 thinking / tool call 的 token 一致。
- tool call 用 OpenAI 风格 {"type":"function","function":{"name","arguments"}}，HF 模板会转成 Gemma 4 原生格式。
- 训练时只对 assistant 轮算 loss（train_sft.py 里 assistant_only_loss=True）。
- 超长轨迹：从后往前保留到 --max-chars（约 4 字符 ≈ 1 token），始终保留 system + 第一条 user。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TOOL_SCHEMAS = [
    {"type": "function", "function": {"name": "run_command", "description": "Executes a shell command in /bin/bash -c inside /workspace.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Reads a file from /workspace with 1-indexed inclusive line slicing.",
     "parameters": {"type": "object", "properties": {"filepath": {"type": "string"}, "start_line": {"type": "integer"},
                                                     "end_line": {"type": "integer"}}, "required": ["filepath"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Replaces old_string with new_string in an existing non-empty file inside /workspace.",
     "parameters": {"type": "object", "properties": {"filepath": {"type": "string"}, "old_string": {"type": "string"},
                                                     "new_string": {"type": "string"}, "allow_multiple": {"type": "boolean"}},
                    "required": ["filepath", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Creates or overwrites a file at /workspace/<filepath>.",
     "parameters": {"type": "object", "properties": {"filepath": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["filepath", "content"]}}},
    {"type": "function", "function": {"name": "get_status", "description": "Returns live budget consumption and patch status.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "submit_patch", "description": "Stages untracked files and captures git diff HEAD from /workspace.",
     "parameters": {"type": "object", "properties": {}}}},
]

SAMPLE = {
    "instance_id": "demo_1", "repo": "psf/requests", "source": "sample", "resolved": True,
    "system": "You fix one issue in the repository at /workspace with the smallest source change.",
    "user": "get_netrc_auth sends an empty Authorization header when ~/.netrc has no matching entry.",
    "turns": [
        {"role": "assistant", "thinking": "The issue names get_netrc_auth; grep for it.", "text": "",
         "tool_calls": [{"id": "c1", "name": "run_command", "args": {"command": "git grep -n 'def get_netrc_auth' -- '*.py'"}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "run_command", "content": "src/requests/utils.py:195:def get_netrc_auth(url, raise_errors=False):"},
        {"role": "assistant", "thinking": "Read the function.", "text": "",
         "tool_calls": [{"id": "c2", "name": "read_file", "args": {"filepath": "src/requests/utils.py", "start_line": 195, "end_line": 240}}]},
        {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": "...\n        if _netrc:\n..."},
        {"role": "assistant", "thinking": "Guard against an all-empty tuple.", "text": "",
         "tool_calls": [{"id": "c3", "name": "edit_file", "args": {"filepath": "src/requests/utils.py",
                                                                   "old_string": "        if _netrc:\n",
                                                                   "new_string": "        if _netrc and any(_netrc):\n"}}]},
        {"role": "tool", "tool_call_id": "c3", "name": "edit_file", "content": "Edited src/requests/utils.py"},
        {"role": "assistant", "thinking": "", "text": "",
         "tool_calls": [{"id": "c4", "name": "submit_patch", "args": {}}]},
        {"role": "tool", "tool_call_id": "c4", "name": "submit_patch", "content": "patch_size=48 files_changed=1"},
        {"role": "assistant", "thinking": "", "text": "Skip netrc credentials when every field is empty.", "tool_calls": []},
    ],
}


def clip(text: str, max_chars: int) -> str:
    """工具输出只保留头尾（不计入 loss，只是上下文）：长序列在 Gemma 4 的 head_dim=512 层上走 O(n²) 注意力，会 OOM。"""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    h = max_chars * 2 // 3
    return text[:h] + f"\n... [{len(text) - max_chars} chars truncated] ...\n" + text[-(max_chars - h):]


def to_messages(t: dict, max_tool_chars: int = 0) -> list[dict]:
    msgs = [{"role": "system", "content": t.get("system", "")}, {"role": "user", "content": t["user"]}]
    for turn in t["turns"]:
        if turn["role"] == "assistant":
            m = {"role": "assistant", "content": turn.get("text", "")}
            if turn.get("thinking"):
                m["reasoning"] = turn["thinking"]
            if turn.get("tool_calls"):
                m["tool_calls"] = [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": c.get("args", {})}}
                                   for c in turn["tool_calls"]]
                if not (turn.get("thinking") or "").strip():
                    m["no_loss"] = True  # 无思考的工具调用步：保留为上下文，不计 loss（见 sft_data.build_example）
            msgs.append(m)
        elif turn["role"] == "user":
            msgs.append({"role": "user", "content": turn.get("content", "")})
        else:
            msgs.append({"role": "tool", "tool_call_id": turn.get("tool_call_id"), "name": turn.get("name"),
                         "content": clip(turn.get("content", ""), max_tool_chars)})
    # Gemma 4 模板：最后一条 user 之前、且没有 tool_calls 的 assistant 消息，思考不会被渲染（preserve_thinking 只管带
    # tool_calls 的）。推理时也是这样，所以这里直接删掉，保证逐条渲染和整体渲染一致（否则掩码无法构造）
    last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    for m in msgs[:last_user]:
        if m["role"] == "assistant" and not m.get("tool_calls"):
            m.pop("reasoning", None)
    return msgs


def truncate(msgs: list[dict], max_chars: int) -> list[dict]:
    head, rest = msgs[:2], msgs[2:]
    size = sum(len(json.dumps(m, ensure_ascii=False)) for m in head)
    kept = []
    for m in reversed(rest):
        s = len(json.dumps(m, ensure_ascii=False))
        if size + s > max_chars:
            break
        kept.append(m)
        size += s
    kept.reverse()
    while kept and kept[0]["role"] == "tool":  # 不能以孤立的 tool 结果开头
        kept.pop(0)
    return head + kept


EDIT_NAMES = ("edit_file", "write_file")


def is_edit_ok(m: dict) -> bool:
    """tool 消息是不是一次成功的源码修改（edit_file / write_file 返回 status ok，或 shell 里 python 替换脚本打印 APPLIED）。"""
    if m.get("role") != "tool":
        return False
    c = str(m.get("content") or "")
    if m.get("name") in EDIT_NAMES:
        return '"status": "ok"' in c
    return m.get("name") == "run_command" and "APPLIED" in c and "NOT APPLIED" not in c


def _clip_args(args, n: int):
    if isinstance(args, dict):
        return {k: (clip(v, n) if isinstance(v, str) else v) for k, v in args.items()}
    return args


def digest(blocks: list[list[dict]], arg_chars: int = 160, result_chars: int = 120) -> list[dict]:
    """更早轮次的压缩回放（r5，2026-11-18）：保留每步的工具调用（参数截断、去掉思考）和截断的工具结果，全部不计 loss。
    r3/r4 的后续窗口看不到更早的编辑，60 个窗口在"窗口里没有编辑"的情况下以"已修复"总结结尾，模型学成了假完成。"""
    out = []
    for b in blocks:
        for m in b:
            if m["role"] == "assistant":
                if not m.get("tool_calls"):
                    continue  # 中途的纯文字回复不回放
                out.append({"role": "assistant", "content": "", "no_loss": True,
                            "tool_calls": [{**c, "function": {**c["function"],
                                                              "arguments": _clip_args(c["function"].get("arguments"), arg_chars)}}
                                           for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({**m, "content": clip(str(m.get("content") or ""), result_chars)})
            else:
                out.append(m)
    return out


def mask_unsupported_final(win: list[dict]) -> None:
    """结尾的纯文字总结只有在窗口（含回放）里能看到成功编辑时才计 loss，否则只当上下文。"""
    if not any(is_edit_ok(m) for m in win):
        for m in win:
            if m["role"] == "assistant" and not m.get("tool_calls"):
                m["no_loss"] = True


def windows(msgs: list[dict], max_chars: int, replay: bool = False) -> list[list[dict]]:
    """超长轨迹切成多个窗口，每个窗口 = system + 第一条 user + 一段连续的轮次（从 assistant 开始、在 tool 结果后结束），
    窗口之间不重叠，所以每条 assistant 消息只在一个窗口里计入 loss。比"只留结尾"好：前面的定位过程也能学到。
    replay=False（r3/r4）：后面的窗口看不到更早的轮次。replay=True（r5）：后面的窗口先放一段更早轮次的压缩回放（不计 loss）。"""
    head, rest = msgs[:2], msgs[2:]
    size = lambda m: len(json.dumps(m, ensure_ascii=False))
    base = sum(size(m) for m in head)
    if base + sum(size(m) for m in rest) <= max_chars:
        return [msgs]
    # 以 assistant 消息为起点切成"块"：assistant + 紧跟的 tool / user 消息
    blocks, cur = [], []
    for m in rest:
        if m["role"] == "assistant" and cur:
            blocks.append(cur); cur = []
        cur.append(m)
    if cur:
        blocks.append(cur)
    out, i = [], 0
    while i < len(blocks):
        prefix = []
        if replay and i:
            # 回放预算：不超过（窗口 − system/user）的一半，且不能挤掉本窗口的第一个块
            budget = min((max_chars - base) // 2, max_chars - base - sum(size(m) for m in blocks[i]))
            units, cur = [], []  # 回放按"步"（assistant 调用 + 它的 tool 结果）为单位
            for m in digest(blocks[:i]):
                if m["role"] == "assistant" and cur:
                    units.append(cur); cur = []
                cur.append(m)
            if cur:
                units.append(cur)
            usize = lambda u: sum(size(m) for m in u)
            while units and sum(usize(u) for u in units) > budget:
                # 先丢最早的非编辑步；只剩成功编辑步时再丢最早的（尽量让模型看到之前改过什么）
                k = next((k for k, u in enumerate(units) if not any(is_edit_ok(m) for m in u)), 0)
                units.pop(k)
            prefix = [m for u in units for m in u]
        win, wsize = [], base + sum(size(m) for m in prefix)
        while i < len(blocks):
            bs = sum(size(m) for m in blocks[i])
            if win and wsize + bs > max_chars:
                break
            win += blocks[i]; wsize += bs; i += 1
        out.append(head + prefix + win)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-chars", type=int, default=60_000, help="≈15k token")
    ap.add_argument("--max-tool-chars", type=int, default=0, help="每条工具输出最多保留的字符（头 2/3 + 尾 1/3），0 = 不裁")
    ap.add_argument("--window", action="store_true", help="超长轨迹切成多个不重叠窗口（每个 ≤ --max-chars），而不是只留结尾")
    ap.add_argument("--replay", action="store_true", help="(r5) 后续窗口前加更早轮次的压缩回放，不计 loss")
    ap.add_argument("--mask-final", action="store_true", help="(r5) 看不到成功编辑的窗口里，结尾总结不计 loss")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        row = {"messages": truncate(to_messages(SAMPLE), a.max_chars), "tools": TOOL_SCHEMAS,
               "instance_id": SAMPLE["instance_id"], "source": SAMPLE["source"]}
        print(json.dumps(row, ensure_ascii=False, indent=1)[:3000])
        roles = [m["role"] for m in row["messages"]]
        assert roles[0] == "system" and roles[1] == "user" and roles[-1] == "assistant", roles
        print("dry-run OK:", roles)
        return
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(a.inp) as fi, open(a.out, "w") as fo:
        for line in fi:
            t = json.loads(line)
            msgs = to_messages(t, a.max_tool_chars)
            parts = windows(msgs, a.max_chars, a.replay) if a.window else [truncate(msgs, a.max_chars)]
            for k, part in enumerate(parts):
                if a.mask_final:
                    mask_unsupported_final(part)
                fo.write(json.dumps({"messages": part, "tools": TOOL_SCHEMAS, "instance_id": t["instance_id"],
                                     "window": k, "source": t.get("source")}, ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} examples → {a.out}")


if __name__ == "__main__":
    main()
