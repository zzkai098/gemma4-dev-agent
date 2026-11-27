#!/usr/bin/env python3
"""把 swegemma 的 ATIF 轨迹重建成 chat messages，并抽出每一次 edit_file 的"状态"（A13 数据 / agent 场景抄写评测）。

    from agent_trace_states import load_trace, to_messages, edit_states

重建要和模型当时真正看到的输入一致：用轨迹里每一步记录的 prompt_tokens 校验（见 check_fidelity）。
注意 harness 开了事件压缩（compaction_interval 15 / token_threshold 14336）：压缩之后模型看到的是摘要，
这些状态重建不出来 → 只保留 prompt_tokens 和重建长度对得上的状态。
"""
from __future__ import annotations

import ast
import difflib
import json
from pathlib import Path


def _parse(x):
    if isinstance(x, (dict, list)) or x is None:
        return x
    try:
        return json.loads(x)
    except Exception:
        try:
            return ast.literal_eval(x)
        except Exception:
            return x


def obs_text(step) -> str | None:
    """工具返回给模型的原始字符串（harness 的 JSON 文本）。"""
    o = _parse(step.get("observation"))
    if isinstance(o, dict) and "results" in o:
        o = o["results"][0]
    if isinstance(o, dict):
        o = o.get("content")
    return o if isinstance(o, str) else None


def load_trace(path: str | Path) -> list[dict]:
    """→ [{kind: system|user|agent, text, calls: [(id, name, args, obs_text)], prompt_tokens}]"""
    out = []
    for s in json.load(open(path))["steps"]:
        calls = []
        for c in _parse(s.get("tool_calls")) or []:
            calls.append((c.get("tool_call_id"), c["function_name"], _parse(c.get("arguments")) or {}, obs_text(s)))
        m = _parse(s.get("metrics")) or {}
        out.append({"kind": s.get("source"), "text": s.get("message") or "", "calls": calls,
                    "prompt_tokens": int(m.get("prompt_tokens") or 0) if isinstance(m, dict) else 0})
    return out


def to_messages(steps: list[dict], upto: int, text_mode: str = "content") -> list[dict]:
    """steps[:upto] → chat messages。text_mode：agent 步的文字放在 content / reasoning / 丢掉（drop）。"""
    msgs = []
    for s in steps[:upto]:
        if s["kind"] in ("system", "user"):
            msgs.append({"role": s["kind"], "content": s["text"]})
            continue
        if s["kind"] != "agent":
            continue
        m = {"role": "assistant", "content": ""}
        if s["text"] and text_mode == "content":
            m["content"] = s["text"]
        elif s["text"] and text_mode == "reasoning":
            m["reasoning"] = s["text"]
        if s["calls"]:
            m["tool_calls"] = [{"id": cid, "type": "function", "function": {"name": n, "arguments": a}}
                               for cid, n, a, _ in s["calls"]]
        msgs.append(m)
        for cid, n, a, o in s["calls"]:
            msgs.append({"role": "tool", "tool_call_id": cid, "name": n, "content": o or ""})
    return msgs


def edit_ok(o: str | None) -> bool:
    return bool(o) and '"status": "ok"' in o and "FileEditError" not in o


def read_texts(steps: list[dict], upto: int) -> dict[str, list[str]]:
    """steps[:upto] 里每个文件被 read_file 读到的内容（按时间顺序）。"""
    out: dict[str, list[str]] = {}
    for s in steps[:upto]:
        for _, n, a, o in s["calls"]:
            if n == "read_file" and o:
                d = _parse(o)
                if isinstance(d, dict) and d.get("content"):
                    out.setdefault(d.get("filepath") or a.get("filepath"), []).append(d["content"])
    return out


def best_block(old: str, texts: list[str]) -> tuple[str | None, float]:
    """在读过的文本里找和 old 最像的连续行块（行数 ±1）。"""
    ol = old.split("\n")
    best: tuple[str | None, float] = (None, 0.0)
    for t in texts:
        tl = t.split("\n")
        for i in range(len(tl)):
            for L in (len(ol) - 1, len(ol), len(ol) + 1):
                if L <= 0 or i + L > len(tl):
                    continue
                blk = "\n".join(tl[i:i + L])
                r = difflib.SequenceMatcher(None, old, blk, autojunk=False).ratio()
                if r > best[1]:
                    best = (blk, r)
    return best


def edit_states(steps: list[dict]) -> list[dict]:
    """每一次 edit_file 调用 → 状态 {upto, args, ok, later_ok_args, block, ratio, repeat}。upto = 该调用所在 agent 步的下标。"""
    out = []
    prev_fail = None
    for i, s in enumerate(steps):
        if s["kind"] != "agent":
            continue
        for _, n, a, o in s["calls"]:
            if n != "edit_file":
                continue
            ok = edit_ok(o)
            st = {"upto": i, "args": a, "ok": ok, "obs": (o or "")[:300], "text": s["text"],
                  "prompt_tokens": s["prompt_tokens"], "repeat": (not ok and prev_fail == json.dumps(a, sort_keys=True))}
            if not ok:
                prev_fail = json.dumps(a, sort_keys=True)
                texts = read_texts(steps, i).get(a.get("filepath"), [])
                st["block"], st["ratio"] = best_block(a.get("old_string") or "", texts[-3:]) if a.get("old_string") and texts else (None, 0.0)
                # 同一文件之后第一次成功的编辑（模型自己后来的正确写法）
                st["later_ok_args"] = None
                for s2 in steps[i + 1:]:
                    for _, n2, a2, o2 in s2["calls"]:
                        if n2 == "edit_file" and edit_ok(o2) and a2.get("filepath") == a.get("filepath") and st["later_ok_args"] is None:
                            st["later_ok_args"] = a2
            else:
                prev_fail = None
            out.append(st)
    return out
