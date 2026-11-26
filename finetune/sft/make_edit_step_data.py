#!/usr/bin/env python3
"""A5：用程序从公开修 bug 数据集（nebius/SWE-rebench）生成"单步编辑" SFT 样本，不用任何大模型。

每条样本 = 比赛 harness 原样格式的短对话：
  system（a15 prompt）→ user（harness 模板：题面 + 预算 + 目录树）
  →（50%）run_command grep -n 找符号 → read_file 读到要改的那段
  → 目标：一次 edit_file，old_string 从上面 read_file 的输出逐字抄（最短且在文件里唯一），new_string = gold 改法
训练时只对最后一条 assistant（edit_file）算 loss。

    python finetune/sft/make_edit_step_data.py --n 20 --out data/sft_edit/sample20.jsonl
数据来源：HF datasets-server（行数据）、raw.githubusercontent.com（base_commit 的文件）、gh api（目录树）。
排除：比赛的 4 个仓库、FreshSWE 的仓库（我们的评测集）。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DS_API = "https://datasets-server.huggingface.co/rows?dataset=nebius/SWE-rebench&config=default&split=filtered"
EXCLUDE_REPOS = {"fastapi/fastapi", "Textualize/rich", "psf/requests", "encode/httpx"}
TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
# 不是"修 bug 的那处"的文件：示例、文档、打包脚本、基准、版本号
SKIP_RE = re.compile(r"(^|/)(examples?|docs?|doc_src|scripts|benchmarks?|bench|tools|ci)/|(^|/)(setup|noxfile|tasks|_version|version)\.py$")
MAX_READ_LINES, MAX_READ_CHARS = 150, 10000

USER_TMPL = """You are evaluating a software engineering task for repository {repo}.

Problem Statement:
{problem}

## Task Budget (Session terminates when any budget is exhausted)
- Time allowance: 8.0 minutes
- Tool calls allowance: 28 calls
- Max loop iterations: 80 turns

## Execution Environment Rules
- Single command timeout: 240 seconds (commands exceeding this fail without ending the session)
- Command output limit: 5000 characters
- File view limit: 150 lines per read_file call
- File character limit: 10000 characters per read_file call
- Environment is offline (no network/PyPI access). All repository and test dependencies are ALREADY pre-installed. Do NOT attempt to run pip install or download packages.

## Instructions:
0. All source code is under `/workspace`. Do NOT search outside `/workspace` (e.g. `/usr/`, `/wheels/`, system site-packages). If imports fail, the issue is in the source code under `/workspace`, not in missing system packages.
1. Analyze the problem statement and any provided hints carefully to identify all requested script paths, CLI subcommands, or Python modules.
2. Inspect existing codebase conventions and test files before making edits.
3. Verify your implementation using targeted tests or inline assertions before submitting.
4. Call submit_patch only after your implementation is complete and verified.
5. As your final action, you must return a text-only response reporting your completion to terminate the session.
## Code Intelligence Tools
This repository has pre-built code graph and embedding data indexed by dotted symbol path (e.g. `pkg.module.Class.method`). Use these tools for fast, targeted navigation:
- `search_similar_code(query)`: Find functions/classes with similar precomputed embeddings given a symbol name (e.g. `pkg.module.Class.method`, `Class.method`, or `func_name`).
- `get_code_neighbors(node)`: Find callers and callees of a symbol node (e.g. `pkg.module.Class.method` or `Class.method`).
- `get_code_subgraph(nodes)`: Get the induced call subgraph connecting a list of symbol nodes.

## Workspace Layout
The repository is located at `/workspace`. Here is the directory tree (up to 3 levels):
```
{tree}
```
"""


def http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "dataset-builder"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_rows(offset: int, length: int = 100) -> list[dict]:
    d = json.loads(http_get(f"{DS_API}&offset={offset}&length={length}", 60))
    return [x["row"] for x in d["rows"]]


def repo_tree(repo: str, commit: str) -> str | None:
    r = subprocess.run(["gh", "api", f"repos/{repo}/git/trees/{commit}?recursive=1"], capture_output=True, text=True)
    if r.returncode != 0:
        return None
    paths = [t["path"] for t in json.loads(r.stdout).get("tree", [])]
    keep = [p for p in paths if p.count("/") <= 2 and not any(s.startswith(".") for s in p.split("/"))]
    keep.sort(key=lambda p: p.lower())
    return "\n".join("./" + p for p in keep[:400])


def raw_file(repo: str, commit: str, path: str) -> str | None:
    try:
        return http_get(f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}").decode("utf-8")
    except Exception:
        return None


def parse_patch(patch: str) -> list[dict]:
    """→ [{path, old_start, old_lines, new_lines, lines:[(tag, text)]}]，tag ∈ ' ', '-', '+'"""
    hunks, path = [], None
    cur = None
    for ln in patch.split("\n"):
        if ln.startswith("diff --git"):
            path, cur = None, None
        elif ln.startswith("+++ "):
            p = ln[4:].strip()
            path = p[2:] if p.startswith("b/") else (None if p == "/dev/null" else p)
        elif ln.startswith("@@"):
            m = re.match(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", ln)
            cur = {"path": path, "old_start": int(m.group(1)), "lines": []}
            hunks.append(cur)
        elif cur is not None and ln[:1] in (" ", "-", "+"):
            cur["lines"].append((ln[0], ln[1:]))
        elif cur is not None and ln.startswith("\\"):
            continue
    return [h for h in hunks if h["path"]]


def build_edit(h: dict, file_lines: list[str]) -> dict | None:
    """在文件里定位 hunk，取改动行 ± 最少的上下文，扩到 old_string 在文件里唯一。"""
    tags = [t for t, _ in h["lines"]]
    old_seq = [x for t, x in h["lines"] if t != "+"]
    start = h["old_start"] - 1
    if file_lines[start:start + len(old_seq)] != old_seq:   # 校验 base_commit 的文件和 patch 对得上
        return None
    first = next(i for i, t in enumerate(tags) if t != " ")
    last = max(i for i, t in enumerate(tags) if t != " ")
    if sum(t != " " for t in tags) > 20:
        return None
    text = "\n".join(file_lines)
    for pad in range(0, 6):
        lo, hi = max(0, first - pad), min(len(tags), last + 1 + pad)
        seg = h["lines"][lo:hi]
        old = "\n".join(x for t, x in seg if t != "+")
        new = "\n".join(x for t, x in seg if t != "-")
        if old.strip() and text.count(old) == 1 and old.count("\n") + 1 >= min(2, len(old_seq)):
            old_line0 = start + sum(1 for t, _ in h["lines"][:lo] if t != "+")   # 0-based
            return {"old": old, "new": new, "line0": old_line0, "nlines": old.count("\n") + 1}
        if not old.strip() and pad == 5:
            return None
    return None


def enclosing_symbol(file_lines: list[str], line0: int) -> str | None:
    for i in range(line0, -1, -1):
        m = re.match(r"\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)", file_lines[i])
        if m:
            return m.group(1)
    return None


def tc(i: int, name: str, args: dict) -> dict:
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
                                                               "function": {"name": name, "arguments": args}}]}


def tool(i: int, name: str, payload: dict) -> dict:
    return {"role": "tool", "tool_call_id": f"call_{i}", "name": name, "content": json.dumps(payload)}


def make_sample(row: dict, rng: random.Random, system: str, tools: list) -> dict | None:
    hunks = [h for h in parse_patch(row["patch"])
             if h["path"].endswith(".py") and not TEST_RE.search(h["path"]) and not SKIP_RE.search(h["path"])]
    if not hunks or len({x["path"] for x in hunks}) > 3:   # 改了很多文件的大 feature 不要
        return None
    # 选"修 bug 的那处"：优先文件名 / 改动里的标识符出现在题面里的 hunk，其次改动行最多的
    prob = row["problem_statement"]
    def score(x):
        stem = Path(x["path"]).stem
        idents = set(re.findall(r"[A-Za-z_]\w{3,}", " ".join(t for g, t in x["lines"] if g != " ")))
        return (stem in prob) + sum(i in prob for i in idents) * 0.5, sum(g != " " for g, _ in x["lines"])
    h = max(hunks, key=score)
    src = raw_file(row["repo"], row["base_commit"], h["path"])
    if src is None:
        return None
    lines = src.split("\n")
    e = build_edit(h, lines)
    if e is None:
        return None
    tree = repo_tree(row["repo"], row["base_commit"])
    if tree is None:
        return None
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": USER_TMPL.format(repo=row["repo"], problem=row["problem_statement"].strip(), tree=tree)}]
    i = rng.randint(1, 4)
    sym = enclosing_symbol(lines, e["line0"])
    did_grep = bool(sym) and rng.random() < 0.5
    if did_grep:   # 一半样本先 grep 一次（模拟真实的定位步骤，给出行号）
        hits = [f"{k + 1}:{l}" for k, l in enumerate(lines) if sym in l][:30]
        cmd = f'grep -n "{sym}" {h["path"]}'
        msgs += [tc(i, "run_command", {"command": cmd}),
                 tool(i, "run_command", {"status": "ok", "stdout": "\n".join(hits)[:5000] + "\n", "stderr": "", "exit_code": 0})]
        i += rng.randint(1, 3)
    # read_file 窗口：覆盖要改的行，前后随机留白，遵守 150 行 / 10000 字符的限制
    need_lo, need_hi = e["line0"] + 1, e["line0"] + e["nlines"]
    before, after = rng.randint(3, 60), rng.randint(3, 60)
    lo = max(1, need_lo - before)
    hi = min(len(lines), max(need_hi + after, lo + 39), lo + MAX_READ_LINES - 1)
    if hi < need_hi:
        return None
    content = "\n".join(lines[lo - 1:hi])
    if len(content) > MAX_READ_CHARS:
        return None
    msgs += [tc(i, "read_file", {"filepath": h["path"], "start_line": lo, "end_line": hi}),
             tool(i, "read_file", {"status": "ok", "filepath": h["path"], "content": content, "start_line": lo,
                                   "end_line": hi, "total_lines": len(lines), "is_truncated": hi < len(lines)})]
    i += rng.randint(1, 3)
    assert e["old"] in content
    msgs.append(tc(i, "edit_file", {"filepath": h["path"], "old_string": e["old"], "new_string": e["new"]}))
    return {"messages": msgs, "tools": tools,
            "meta": {"instance_id": row["instance_id"], "repo": row["repo"], "path": h["path"],
                     "old_lines": e["nlines"], "read": [lo, hi], "grep": did_grep}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="data/sft_edit/sample20.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0, help="从 SWE-rebench 第几行开始取")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    system = (ROOT / "agent/bundles/a15_e4b_lean/prompts/system.md").read_text()
    tools = json.loads(open(ROOT / "data/dpo/prepared/train.jsonl").readline())["tools"]
    fresh = ROOT / "data/freshswe/tasks.jsonl"
    exclude = set(EXCLUDE_REPOS)
    if fresh.exists():
        exclude |= {json.loads(l).get("repo") for l in open(fresh)}
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    got, seen_repo, off, stats = [], {}, a.offset, {"rows": 0, "excluded": 0, "no_sample": 0}
    while len(got) < a.n:
        rows = fetch_rows(rng.randrange(0, 6400) if a.offset == 0 else off)
        if not rows:
            break
        off += len(rows)
        rng.shuffle(rows)
        for row in rows:
            stats["rows"] += 1
            if row["repo"] in exclude or seen_repo.get(row["repo"], 0) >= 2:   # 每个仓库最多 2 条，保证多样
                stats["excluded"] += 1
                continue
            s = make_sample(row, rng, system, tools)
            if s is None:
                stats["no_sample"] += 1
                continue
            got.append(s)
            seen_repo[row["repo"]] = seen_repo.get(row["repo"], 0) + 1
            print(f"[{len(got)}/{a.n}] {row['instance_id']}  {s['meta']['path']}  old {s['meta']['old_lines']} 行", file=sys.stderr)
            if len(got) >= a.n:
                break
    out.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in got))
    print(json.dumps(stats), "→", out, len(got), "条")


if __name__ == "__main__":
    main()
