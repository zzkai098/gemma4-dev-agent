#!/usr/bin/env python3
"""old_string 纠错配对：edit_file 报 "old_string not found"（或缺参数）的那一步做分叉点。

    python finetune/dpo/mine_oldstring_pairs.py --traj data/trajectories/*_normalized.jsonl --out data/dpo/oldstring_pairs.jsonl

prompt = 出错那一步之前的全部对话（逐字），rejected = 出错的那次 edit_file。
chosen 用模型自己后来的正确动作（同分布、已被工具验证）：
- fix：同一轨迹里之后第一次成功的、改同一文件的 edit_file，且它的 old_string 在 prompt 的工具输出里出现过
  （模型当时已经看得到这段原文，照抄就能成功）。中间不能有其他成功编辑改过这个文件。
- read：没有满足条件的 fix 时，用模型之后第一次对同一文件的 read_file（先看再改）。
chosen / rejected 都去掉 thinking（a15/a16 是 thinking 0）。
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from to_chat_format import TOOL_SCHEMAS, to_messages  # noqa: E402


def calls(turn: dict) -> list[dict]:
    tc = turn.get("tool_calls") or []
    return ast.literal_eval(tc) if isinstance(tc, str) else tc


def decode(s) -> str:
    s = str(s)
    try:
        d = json.loads(s)
        if isinstance(d, dict):
            return "\n".join(str(v) for v in d.values())
    except Exception:
        pass
    return s


def norm_path(p: str) -> str:
    p = (p or "").strip()
    for pre in ("/workspace/", "./"):
        if p.startswith(pre):
            p = p[len(pre):]
    return p.lstrip("/")


def result_of(turns: list[dict], i: int) -> str:
    for y in turns[i + 1:i + 4]:
        if y["role"] == "tool":
            return str(y.get("content", ""))
        if y["role"] == "assistant":
            break
    return ""


def is_err(out: str) -> str | None:
    if "old_string not found" in out:
        return "not_found"
    if "mandatory input parameters" in out:
        return "missing_param"
    return None


def as_msg(turn_calls: list[dict]) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": c.get("id", f"call_{j}"), "type": "function", "function": {"name": c["name"], "arguments": c.get("args", {})}}
        for j, c in enumerate(turn_calls)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-traj", type=int, default=2)
    ap.add_argument("--no-read", action="store_true", help="只要 fix 型")
    a = ap.parse_args()

    why: Counter[str] = Counter()
    kinds: Counter[str] = Counter()
    rows = []
    for f in a.traj:
        for ln in open(f):
            tr = json.loads(ln)
            T = tr["turns"]
            used = 0
            for i, x in enumerate(T):
                if used >= a.max_per_traj:
                    break
                if x["role"] != "assistant":
                    continue
                cs = calls(x)
                ed = [c for c in cs if c["name"] == "edit_file"]
                if not ed or len(cs) != 1:
                    continue
                err = is_err(result_of(T, i))
                if not err:
                    continue
                why["error edits"] += 1
                path = norm_path(ed[0].get("args", {}).get("filepath", ""))
                seen = "\n".join(decode(y.get("content", "")) for y in T[:i] if y["role"] == "tool")

                chosen = None
                kind = None
                for j in range(i + 1, len(T)):
                    y = T[j]
                    if y["role"] != "assistant":
                        continue
                    ycs = calls(y)
                    out = result_of(T, j)
                    for c in ycs:
                        ar = c.get("args", {})
                        same = norm_path(ar.get("filepath", "")) == path
                        if c["name"] == "edit_file" and same and not is_err(out):
                            o = ar.get("old_string", "")
                            if o and o in seen and len(ycs) == 1:
                                chosen, kind = [c], "fix"
                            break
                        if c["name"] in ("edit_file", "write_file") and same and not is_err(out):
                            break  # 文件被别的成功编辑改过，后面的 old_string 不再对应 prompt 时的文件
                        if c["name"] == "read_file" and same and kind is None and not a.no_read and len(ycs) == 1:
                            chosen, kind = [c], "read"
                    else:
                        continue
                    break
                if chosen is None:
                    why["no usable chosen"] += 1
                    continue
                if kind == "read" and a.no_read:
                    continue
                pre = dict(tr, turns=T[:i])
                rows.append({"prompt": to_messages(pre), "chosen": [as_msg(chosen)], "rejected": [as_msg(cs)],
                             "tools": TOOL_SCHEMAS, "instance_id": tr["instance_id"], "source": tr.get("source"),
                             "seed": tr.get("seed"), "step": i, "kind": kind, "error": err,
                             "resolved": bool(tr.get("resolved"))})
                kinds[(kind, err)] += 1
                used += 1

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    for k, v in why.most_common():
        print(f"{v:5d}  {k}")
    for k, v in kinds.most_common():
        print(f"{v:5d}  kept {k}")
    print(f"pairs={len(rows)} tasks={len({r['instance_id'] for r in rows})} → {a.out}")


if __name__ == "__main__":
    main()
