"""统一的轨迹格式（整个微调侧都用它），以及从 ADK 事件转换过来的工具函数。

规范化后的一条轨迹（JSON）:
{
  "instance_id": "fastapi_1234",
  "repo": "fastapi/fastapi",
  "source": "gemma31b_selfplay" | "qwen3.6-27b" | ...,
  "seed": 1,
  "resolved": true,
  "duration_seconds": 211.4,
  "system": "<system prompt>",
  "user": "<issue 文本，harness 发给 agent 的第一条用户消息>",
  "turns": [
    {"role": "assistant", "thinking": "...", "text": "...",
     "tool_calls": [{"id": "c1", "name": "run_command", "args": {"command": "git grep -n ..."}}]},
    {"role": "tool", "tool_call_id": "c1", "name": "run_command", "content": "...", "error": false},
    ...
  ]
}

ADK 的事件结构随版本变化，normalize_adk_events() 是尽力而为的转换：
TODO(GPU 上验证): 用 run_local_eval.py --save-trajectories 存下一条真实轨迹，对照修改字段名。
"""
from __future__ import annotations

import json
from typing import Any

HARNESS_TOOLS = ("run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch",
                 "get_code_neighbors", "search_similar_code", "get_code_subgraph",
                 "run_skill_script", "load_skill_resource")


def _parts(ev: dict) -> list[dict]:
    c = ev.get("content") or {}
    return c.get("parts") or []


def normalize_adk_events(raw: dict, system: str = "", source: str = "gemma31b_selfplay", seed: int = 0) -> dict:
    """把 run_local_eval.dump_trajectory 存下的 payload 转成上面的规范格式。"""
    turns: list[dict[str, Any]] = []
    user = raw.get("problem_statement") or ""
    n_call = 0
    for ev in raw.get("events") or []:
        author = ev.get("author") or (ev.get("content") or {}).get("role")
        parts = _parts(ev)
        if author == "user" and not turns:
            user = "\n".join(p.get("text", "") for p in parts if p.get("text")) or user
            continue
        a_turn = {"role": "assistant", "thinking": "", "text": "", "tool_calls": []}
        tool_turns = []
        for p in parts:
            if p.get("thought") and p.get("text"):
                a_turn["thinking"] += p["text"]
            elif p.get("text"):
                a_turn["text"] += p["text"]
            if p.get("function_call"):
                fc = p["function_call"]
                n_call += 1
                a_turn["tool_calls"].append({"id": fc.get("id") or f"c{n_call}", "name": fc.get("name"),
                                             "args": fc.get("args") or {}})
            if p.get("function_response"):
                fr = p["function_response"]
                resp = fr.get("response")
                content = resp.get("result", resp) if isinstance(resp, dict) else resp
                text = content if isinstance(content, str) else str(content)
                tool_turns.append({"role": "tool", "tool_call_id": fr.get("id"), "name": fr.get("name"),
                                   "content": text, "error": "mandatory input parameters" in text})
        if a_turn["thinking"] or a_turn["text"] or a_turn["tool_calls"]:
            turns.append(a_turn)
        turns += tool_turns
    return {"instance_id": raw.get("instance_id"), "repo": raw.get("repo"), "source": source, "seed": seed,
            "resolved": bool(raw.get("resolved")), "duration_seconds": raw.get("duration_seconds"),
            "system": system, "user": user, "turns": turns}


def normalize_atif(raw: dict, system: str = "", source: str = "gemma31b_selfplay", seed: int = 0) -> dict:
    """解析 harness 写的 ATIF 轨迹（HARNESS_README §9.2：traces/trace_<id>.json，"ATIF-compatible steps,
    thoughts, tool calls, token usage"）。ATIF 的 step 结构：
        {"source": "system"|"user"|"agent", "message": str, "reasoning_content": str,
         "tool_calls": [{"tool_call_id", "function_name", "arguments"}],
         "observation": {"results": [{"source_call_id", "content"}]}}
    TODO(GPU 上验证): 用第一条真实 trace 核对字段名（swegemma 的 SessionTrace 可能有扩展字段）。
    """
    """
    实测格式（swegemma 0.2.11，Kaggle 采集 v2）：每个 step 有 source / message / extra.event_type，
      - system/system_instruction（第 1 步）、user/task_prompt（第 2 步）
      - agent/thinking + 1 个 tool_call + observation={"content": str, "extra": {...}}：message 是思考摘要
      - agent/thinking 无 tool_call（思考后接 final / text 步）、agent/final、agent/text：message 是正文
      - system/continuation_nudge（中途提醒，含 "reached the token limit" 截断提示）→ 当作 user 消息
      - 截断的工具调用：agent 步没有 tool_calls，message 里出现 "<|tool_call>" → 记为格式错误
    trace 里没有 instance_id / resolved：由调用方从文件名和 collect.csv 补上（raw["instance_id"], raw["resolved"]）。
    相邻的 agent 步（思考 → 正文 / 工具调用）合并成一条 assistant 消息。
    """
    atif = raw.get("atif") or raw
    turns: list[dict[str, Any]] = []
    user, sys_prompt = raw.get("problem_statement") or "", system
    pending: dict[str, Any] | None = None  # 还没发出工具调用 / 正文的 assistant 消息

    def flush():
        nonlocal pending
        if pending and (pending["thinking"] or pending["text"] or pending["tool_calls"]):
            turns.append(pending)
        pending = None

    for st in atif.get("steps", []):
        src = st.get("source")
        ev = (st.get("extra") or {}).get("event_type")
        msg = st.get("message") or ""
        if isinstance(msg, list):  # 多段内容
            msg = "\n".join(m.get("text", "") if isinstance(m, dict) else str(m) for m in msg)
        if src == "system" and ev in (None, "system_instruction") and not turns and pending is None:
            sys_prompt = sys_prompt or msg
            continue
        if src == "user" and not turns and pending is None:
            user = msg or user
            continue
        if src in ("system", "user"):  # 中途的 nudge
            flush()
            turns.append({"role": "user", "content": msg, "nudge": ev or src})
            continue
        # agent
        if pending is None:
            pending = {"role": "assistant", "thinking": "", "text": "", "tool_calls": [], "format_error": False}
        calls = st.get("tool_calls") or []
        if ev == "thinking" or (calls and ev is None):
            pending["thinking"] = (pending["thinking"] + "\n\n" + msg).strip() if msg else pending["thinking"]
        else:  # final / text
            pending["text"] = (pending["text"] + "\n\n" + msg).strip() if msg else pending["text"]
        if not calls and "<|tool_call>" in msg:
            pending["format_error"] = True
        if calls:
            for i, c in enumerate(calls):
                pending["tool_calls"].append({"id": c.get("tool_call_id") or f"c{len(turns)}_{i}",
                                              "name": c.get("function_name") or c.get("name"),
                                              "args": c.get("arguments") or {}})
            names = {c["id"]: c["name"] for c in pending["tool_calls"]}
            obs = st.get("observation") or {}
            results = obs.get("results") or ([{"source_call_id": pending["tool_calls"][-1]["id"], "content": obs.get("content")}]
                                             if "content" in obs else [])
            flush()
            for r in results:
                content = r.get("content")
                text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                turns.append({"role": "tool", "tool_call_id": r.get("source_call_id"),
                              "name": names.get(r.get("source_call_id")), "content": text,
                              "error": "mandatory input parameters" in text
                                       or ('"status": "error"' in text and "CommandError" not in text)})
        elif ev in ("final", "text"):
            flush()
    flush()
    return {"instance_id": raw.get("instance_id"), "repo": raw.get("repo"), "source": source, "seed": seed,
            "resolved": bool(raw.get("resolved")), "duration_seconds": raw.get("duration_seconds"),
            "system": sys_prompt, "user": user, "turns": turns}


def normalize_any(raw: dict, system: str = "", source: str = "gemma31b_selfplay", seed: int = 0) -> dict:
    if "turns" in raw:
        return raw
    if "atif" in raw or "steps" in raw:
        return normalize_atif(raw, system, source, seed)
    return normalize_adk_events(raw, system, source, seed)


def stats(traj: dict) -> dict:
    """过滤和偏好对构造要用的统计量。"""
    calls = [c for t in traj["turns"] if t["role"] == "assistant" for c in t.get("tool_calls", [])]
    tool_msgs = [t for t in traj["turns"] if t["role"] == "tool"]
    first_edit = next((i for i, c in enumerate(calls, 1) if c["name"] in ("edit_file", "write_file")
                       or (c["name"] == "run_skill_script" and "replace" in str(c.get("args")))), None)
    sigs = [(c["name"], str(sorted(c.get("args", {}).items()))) for c in calls]
    repeats = sum(1 for a, b in zip(sigs, sigs[1:]) if a == b)
    touched_tests = any(
        c["name"] in ("edit_file", "write_file")
        and not str(c["args"].get("filepath", "")).startswith("/tmp")
        and any(k in str(c["args"].get("filepath", "")) for k in ("tests/", "test_", "conftest.py", "pytest.ini"))
        for c in calls)
    full_suite = any(c["name"] == "run_command" and str(c["args"].get("command", "")).strip() in
                     ("pytest", "pytest .", "python -m pytest") for c in calls)
    # 格式错误：vLLM gemma4 解析器把参数拆坏（"mandatory input parameters are not present"）或工具调用被截断 → SFT 绝不能学
    # 软错误：old_string 没找到、命令超时、/tmp 写入被拒等，模型随后恢复了 → 少量可以接受
    # 环境事件：预算耗尽（不是模型的错）→ 不计
    fmt = sum(1 for t in tool_msgs if "mandatory input parameters" in t.get("content", "")) \
        + sum(t.get("format_error", False) for t in traj["turns"] if t["role"] == "assistant")
    soft = sum(1 for t in tool_msgs if t.get("error") and "mandatory input parameters" not in t.get("content", "")
               and "budget exhausted" not in t.get("content", ""))
    edit_turns = [t for t in traj["turns"] if t["role"] == "assistant" and any(
        c["name"] in ("edit_file", "write_file") for c in t.get("tool_calls", []))]
    edit_think_max = max((len(t.get("thinking") or "") for t in edit_turns), default=0)
    nothink_calls = sum(1 for t in traj["turns"] if t["role"] == "assistant" and t.get("tool_calls")
                        and not (t.get("thinking") or "").strip())
    return {"edit_think_max": edit_think_max, "nothink_calls": nothink_calls,
            "n_calls": len(calls), "first_edit_call": first_edit, "format_errors": fmt, "soft_errors": soft,
            "tool_errors": fmt + soft,
            "nudges": sum(1 for t in traj["turns"] if t["role"] == "user"),
            "repeated_calls": repeats, "touched_tests": touched_tests, "full_suite": full_suite,
            "submitted": any(c["name"] == "submit_patch" for c in calls)}
