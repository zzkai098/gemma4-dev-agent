#!/usr/bin/env python3
"""反事实 DPO 配对：失败轨迹在第一次编辑处分叉，chosen = 按 gold patch 写的 edit_file，rejected = 模型自己的错误编辑。

    python finetune/dpo/mine_gold_pairs.py --traj data/trajectories/*_normalized.jsonl \
        --tasks data/freshswe/tasks.jsonl --out data/dpo/gold_pairs.jsonl [--repos DIR]

为什么：E4B 失败 98% 是"改了但改法不对"，成败轨迹自然分叉都在第 1 步（ls vs grep），没有信息。
这里前缀逐字相同，差别只在"改法"上，正对失败主因。

筛选：
- 轨迹未解决；第一次编辑是 edit_file，且改的就是 gold 的唯一源文件（之前没有用 run_command/write_file 改过代码）；
- gold 只改 1 个源文件、≤3 个 hunk、改动行 ≤20；
- seen：gold 第一处被删/改的行在前缀的工具输出里出现过（模型看过要改的代码）。默认只保留 seen。
- --repos 给出时，用 `git show base:path` 校验每个 old_string 在原文件里唯一出现。

chosen / rejected 都去掉 thinking（目标配置 a15 是 thinking 0；也避免 chosen 沿用指向错误修法的思考）。
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from to_chat_format import TOOL_SCHEMAS, to_messages  # noqa: E402

EDIT_CMD = re.compile(r"\bsed\s+-i|\bpython3?\s+-\s*<<|open\([^)]*['\"]w|>\s*\S+\.py\b|\bpatch\b|git apply")


def calls(turn: dict) -> list[dict]:
    tc = turn.get("tool_calls") or []
    return ast.literal_eval(tc) if isinstance(tc, str) else tc


def parse_hunks(patch: str) -> dict[str, list[tuple[str, str]]]:
    """{path: [(old_block, new_block), ...]}，block 含上下文行。"""
    out: dict[str, list[tuple[str, str]]] = {}
    path = None
    old: list[str] = []
    new: list[str] = []

    def flush():
        if path and (old or new):
            out.setdefault(path, []).append(("\n".join(old), "\n".join(new)))

    for ln in patch.splitlines():
        if ln.startswith("diff --git"):
            flush(); old, new, path = [], [], None
        elif ln.startswith("+++ "):
            path = ln[6:] if ln.startswith("+++ b/") else None
        elif ln.startswith("--- "):
            continue
        elif ln.startswith("@@"):
            flush(); old, new = [], []
        elif path is not None and (old or new or ln[:1] in (" ", "+", "-")):
            if ln.startswith("\\"):
                continue
            tag, body = ln[:1], ln[1:]
            if tag in (" ", ""):
                old.append(body); new.append(body)
            elif tag == "-":
                old.append(body)
            elif tag == "+":
                new.append(body)
    flush()
    return out


def trim_context(old: str, new: str, keep: int = 2) -> tuple[str, str]:
    """把共同的首尾上下文裁到 keep 行，old_string 更短但仍尽量唯一。"""
    o, n = old.split("\n"), new.split("\n")
    a = 0
    while a < min(len(o), len(n)) and o[a] == n[a]:
        a += 1
    b = 0
    while b < min(len(o), len(n)) - a and o[-1 - b] == n[-1 - b]:
        b += 1
    s = max(0, a - keep)
    eo, en = len(o) - max(0, b - keep), len(n) - max(0, b - keep)
    return "\n".join(o[s:eo]), "\n".join(n[s:en])


def first_changed_line(old: str, new: str) -> str:
    o, n = old.split("\n"), set(new.split("\n"))
    for ln in o:
        if ln not in n and ln.strip():
            return ln.strip()
    return ""


def git_show(repos: str, repo: str, base: str, path: str) -> str | None:
    name = repo.split("/")[-1]
    for cand in (os.path.join(repos, name), os.path.join(repos, repo.replace("/", "__"))):
        if os.path.isdir(os.path.join(cand, ".git")):
            r = subprocess.run(["git", "-C", cand, "show", f"{base}:{path}"], capture_output=True, text=True)
            return r.stdout if r.returncode == 0 else None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", nargs="+", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repos", default=None)
    ap.add_argument("--max-lines", type=int, default=20)
    ap.add_argument("--max-hunks", type=int, default=3)
    ap.add_argument("--max-per-task", type=int, default=3)
    ap.add_argument("--include-unseen", action="store_true")
    a = ap.parse_args()

    tasks = {}
    for ln in (l for p in a.tasks for l in open(p)):
        t = json.loads(ln)
        tasks[t["instance_id"]] = t

    why: Counter[str] = Counter()
    per_task: Counter[str] = Counter()
    rows = []
    for f in a.traj:
        for ln in open(f):
            tr = json.loads(ln)
            iid = tr["instance_id"]
            if tr.get("resolved"):
                continue
            t = tasks.get(iid)
            if not t:
                why["no gold"] += 1; continue
            hunks = parse_hunks(t["patch"])
            if len(hunks) != 1:
                why["gold multi-file"] += 1; continue
            gpath, gh = next(iter(hunks.items()))
            nlines = sum(1 for l in t["patch"].splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))
            if len(gh) > a.max_hunks or nlines > a.max_lines:
                why["gold too big"] += 1; continue

            # 找第一次编辑
            turns = tr["turns"]
            k = None
            bad = False
            for i, x in enumerate(turns):
                if x["role"] != "assistant":
                    continue
                cs = calls(x)
                if any(c["name"] == "run_command" and EDIT_CMD.search(str(c.get("args", {}).get("command", ""))) for c in cs) \
                        or any(c["name"] == "write_file" for c in cs):
                    bad = True; break
                if any(c["name"] == "edit_file" for c in cs):
                    k = i; break
            if bad or k is None:
                why["first edit not edit_file"] += 1; continue
            ecalls = [c for c in calls(turns[k]) if c["name"] == "edit_file"]
            if not all(c["args"].get("filepath", "").lstrip("./").removeprefix("workspace/").lstrip("/") == gpath for c in ecalls):
                why["first edit on other file"] += 1; continue

            chosen_calls = []
            for j, (o, n) in enumerate(gh):
                o2, n2 = trim_context(o, n)
                chosen_calls.append({"id": f"gold_{j}", "name": "edit_file",
                                     "args": {"filepath": gpath, "old_string": o2, "new_string": n2}})
            if any(c["args"]["old_string"] == "" for c in chosen_calls):
                why["pure insertion w/o context"] += 1; continue
            if a.repos:
                src = git_show(a.repos, t["repo"], t["base_commit"], gpath)
                if src is not None and any(src.count(c["args"]["old_string"]) != 1 for c in chosen_calls):
                    why["old_string not unique"] += 1; continue

            prefix_text = "\n".join(str(x.get("content", "")) for x in turns[:k] if x["role"] == "tool")
            key = first_changed_line(*gh[0])
            seen = bool(key) and key in prefix_text
            if not seen and not a.include_unseen:
                why["gold region not seen"] += 1; continue
            # 模型的编辑和 gold 一样就不算负例
            mine = sorted((c["args"].get("old_string", ""), c["args"].get("new_string", "")) for c in ecalls)
            if mine == sorted((c["args"]["old_string"], c["args"]["new_string"]) for c in chosen_calls):
                why["same as gold"] += 1; continue
            if per_task[iid] >= a.max_per_task:
                why["per-task cap"] += 1; continue

            pre = dict(tr, turns=turns[:k])
            msgs = to_messages(pre)
            rej_turn = {"role": "assistant", "content": "", "tool_calls": [
                {"id": c.get("id", f"call_{i}"), "type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                for i, c in enumerate(calls(turns[k]))]}
            cho_turn = {"role": "assistant", "content": "", "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                for c in chosen_calls]}
            rows.append({"prompt": msgs, "chosen": [cho_turn], "rejected": [rej_turn], "tools": TOOL_SCHEMAS,
                         "instance_id": iid, "source": tr.get("source"), "seed": tr.get("seed"),
                         "edit_index": k, "seen": seen, "gold_lines": nlines})
            per_task[iid] += 1
            why["KEPT"] += 1

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    for k_, v in why.most_common():
        print(f"{v:5d}  {k_}")
    print(f"pairs={len(rows)} tasks={len(per_task)} repos={len({tasks[i]['repo'] for i in per_task})} → {a.out}")


if __name__ == "__main__":
    main()
