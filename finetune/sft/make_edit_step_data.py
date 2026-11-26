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
import ast
import json
import random
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DS_API = "https://datasets-server.huggingface.co/rows?dataset=nebius/SWE-rebench&config=default&split={split}"
EXCLUDE_REPOS = {"fastapi/fastapi", "Textualize/rich", "psf/requests", "encode/httpx"}
TEST_RE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
# 不是"修 bug 的那处"的文件：示例、文档、打包脚本、基准、版本号
SKIP_RE = re.compile(r"(^|/)(examples?|docs?|doc_src|scripts|benchmarks?|bench|tools|ci)/|(^|/)(setup|noxfile|tasks|_version|version)\.py$")
MAX_READ_LINES, MAX_READ_CHARS = 150, 10000
MAX_CHANGED, MAX_NEW_LINES = 10, 12   # 改动行（+/-）上限、new_string 行数上限
MAX_SAMPLE_CHARS = 26000   # ≈ 8k token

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


def fetch_rows(offset: int, length: int = 100, split: str = "filtered") -> list[dict]:
    d = json.loads(http_get(f"{DS_API.format(split=split)}&offset={offset}&length={length}", 60))
    return [x["row"] for x in d["rows"]]


_TREE_CACHE: dict[str, str | None] = {}


def repo_tree(repo: str, commit: str) -> str | None:
    """目录树按仓库缓存（同一仓库不同 commit 的前 3 层目录基本一样），省 GitHub API 配额（5000 次 / 小时）。"""
    if repo in _TREE_CACHE:
        return _TREE_CACHE[repo]
    for attempt in range(3):
        r = subprocess.run(["gh", "api", f"repos/{repo}/git/trees/{commit}?recursive=1"], capture_output=True, text=True)
        if r.returncode == 0:
            break
        if "rate limit" in (r.stderr + r.stdout).lower():
            time.sleep(120)
            continue
        _TREE_CACHE[repo] = None
        return None
    else:
        return None
    paths = [t["path"] for t in json.loads(r.stdout).get("tree", [])]
    keep = [p for p in paths if p.count("/") <= 2 and not any(s.startswith(".") for s in p.split("/"))]
    keep.sort(key=lambda p: p.lower())
    _TREE_CACHE[repo] = "\n".join("./" + p for p in keep[:400])
    return _TREE_CACHE[repo]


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
    if sum(t != " " for t in tags) > MAX_CHANGED:   # 只要小改动：E4B 学得会的是"照抄 + 小改"
        return None
    text = "\n".join(file_lines)
    for pad in range(0, 6):
        lo, hi = max(0, first - pad), min(len(tags), last + 1 + pad)
        seg = h["lines"][lo:hi]
        old = "\n".join(x for t, x in seg if t != "+")
        new = "\n".join(x for t, x in seg if t != "-")
        olines = old.split("\n")
        edge_blank = not olines[0].strip() or not olines[-1].strip()   # 首尾是空行的锚点不自然，再往外扩一行
        if old.strip() and text.count(old) == 1 and len(olines) >= min(2, len(old_seq)) and (not edge_blank or pad == 5):
            old_line0 = start + sum(1 for t, _ in h["lines"][:lo] if t != "+")   # 0-based
            if new.count("\n") + 1 > MAX_NEW_LINES:
                return None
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
    if "\r" in src:   # CRLF 文件少见，直接跳过
        return None
    lines = src.split("\n")
    e = build_edit(h, lines)
    if e is None:
        return None
    # 改前、改后的整个文件都必须是合法的 Python 3（去掉 py2 仓库和改坏的情况）
    try:
        ast.parse(src)
        ast.parse(src.replace(e["old"], e["new"], 1))
    except (SyntaxError, ValueError):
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
    if sum(len(json.dumps(x)) for x in msgs) > MAX_SAMPLE_CHARS:   # 题面特别长的（>约 8k token）不要
        return None
    msgs.append(tc(i, "edit_file", {"filepath": h["path"], "old_string": e["old"], "new_string": e["new"]}))
    return {"messages": msgs, "tools": tools,
            "meta": {"instance_id": row["instance_id"], "repo": row["repo"], "base_commit": row["base_commit"], "path": h["path"],
                     "old_lines": e["nlines"], "read": [lo, hi], "grep": did_grep, "type": "a"}, "_src": src}


# ---------- b 类：出错后恢复（故意写错的 edit_file → 工具报错 → 照原文重新改对）----------
ERR_NOT_FOUND = {"status": "error", "error_type": "FileEditError", "error_message":
                 "Failed to replace: old_string not found. Ensure you're not escaping content incorrectly and check whitespace, indentation, and context."}
ERR_MISSING = {"error": "Invoking `edit_file()` failed as the following mandatory input parameters are not present:\nold_string\n"
                        "You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."}
# 错法和权重按我们 854 次真实 "not found" 的归因（docs/10）+ 268 次缺参数 + 97 次不唯一
CORRUPT_KINDS = [("line_edit", 0.45), ("missing_param", 0.15), ("non_unique", 0.15), ("skip_merge", 0.10), ("indent", 0.10), ("literal_nl", 0.05)]


def _mutate_line(line: str, rng: random.Random) -> str | None:
    """模仿 E4B 凭记忆改写一行：丢词尾 s（QAT 抄写 bug）、换引号、标识符写走样、丢 self.、改空格。"""
    ops = []
    if re.search(r"\b[A-Za-z_]\w{2,}s\b", line):
        ops.append(lambda l: re.sub(r"\b([A-Za-z_]\w{2,})s\b", r"\1", l, count=1))
    if "'" in line and '"' not in line:
        ops.append(lambda l: l.replace("'", '"'))
    if '"' in line and "'" not in line:
        ops.append(lambda l: l.replace('"', "'"))
    ids = re.findall(r"\b[a-z_][a-z0-9_]{3,}\b", line)
    kw = {"self", "return", "import", "from", "lambda", "None", "True", "False", "else", "elif", "while", "with", "async", "await", "raise", "pass", "class"}
    ids = [x for x in ids if x not in kw]
    if ids:
        w = rng.choice(ids)
        alt = rng.choice([w + "s", w[:-1], w.replace("_", "") if "_" in w else w + "_value", w[:-2] if len(w) > 5 else w + "s"])
        ops.append(lambda l, w=w, alt=alt: re.sub(rf"\b{re.escape(w)}\b", alt, l, count=1))
    if "self." in line:
        ops.append(lambda l: l.replace("self.", "", 1))
    if re.search(r"\S=\S", line) or ", " in line:
        ops.append(lambda l: re.sub(r"(\S)=(\S)", r"\1 = \2", l, count=1) if re.search(r"\S=\S", l) else l.replace(", ", ",", 1))
    rng.shuffle(ops)
    for op in ops:
        out = op(line)
        if out != line:
            return out
    return None


def corrupt(old: str, new: str, src: str, path: str, rng: random.Random):
    """→ (错误的 edit_file 参数, 工具返回, 错法) 或 None。保证"错的 old_string"确实不能成功替换。"""
    kinds, w = zip(*CORRUPT_KINDS)
    order = rng.choices(kinds, weights=w, k=1) + [k for k in kinds]   # 抽中的先试，不行再按顺序退
    lines = old.split("\n")
    for kind in order:
        bad = None
        if kind == "missing_param":
            return {"filepath": path, "new_string": new}, ERR_MISSING, kind
        if kind == "non_unique":
            cands = [l for l in lines if l.strip() and len(l.strip()) > 3 and src.count(l) >= 2]
            if cands:
                l = rng.choice(cands)
                err = {"status": "error", "error_type": "FileEditError",
                       "error_message": f"Target string occurs {src.count(l)} times in {path}. Please provide more surrounding context."}
                nl = new.split("\n")
                bad_new = next((x for x in nl if x.strip() and x.strip() != l.strip()), new)
                return {"filepath": path, "old_string": l, "new_string": bad_new}, err, kind
            continue
        if kind == "line_edit":
            idx = [k for k, l in enumerate(lines) if l.strip()]
            rng.shuffle(idx)
            for k in idx:
                m = _mutate_line(lines[k], rng)
                if m is not None:
                    bad = "\n".join(lines[:k] + [m] + lines[k + 1:])
                    break
        elif kind == "skip_merge" and len(lines) >= 3:
            k = rng.randrange(1, len(lines) - 1)
            if rng.random() < 0.5:
                bad = "\n".join(lines[:k] + lines[k + 1:])                                    # 跳过中间一行
            else:
                bad = "\n".join(lines[:k] + [lines[k].rstrip() + " " + lines[k + 1].strip()] + lines[k + 2:])   # 两行并一行
        elif kind == "indent":
            idx = [k for k, l in enumerate(lines) if l.strip()]
            if rng.random() < 0.5 and all(l.startswith("    ") or not l.strip() for l in lines):
                bad = "\n".join(l[4:] if l.strip() else l for l in lines)                       # 整段少一层缩进
            elif idx:
                k = rng.choice(idx)
                bad = "\n".join(lines[:k] + [("    " + lines[k]) if rng.random() < 0.5 or not lines[k].startswith("  ") else lines[k][2:]] + lines[k + 1:])
        elif kind == "literal_nl" and len(lines) >= 2:
            bad = old.replace("\n", "\\n")                                                   # 字面量 \n
            new = new.replace("\n", "\\n")
        if bad and bad != old and bad not in src:
            return {"filepath": path, "old_string": bad, "new_string": new}, ERR_NOT_FOUND, kind
    return None


def to_recovery(s: dict, rng: random.Random) -> dict | None:
    msgs, target = s["messages"][:-1], s["messages"][-1]
    a = target["tool_calls"][0]["function"]["arguments"]
    r = corrupt(a["old_string"], a["new_string"], s["_src"], a["filepath"], rng)
    if r is None:
        return None
    bad_args, err, kind = r
    i = int(target["tool_calls"][0]["id"].split("_")[1])
    msgs = msgs + [tc(i, "edit_file", bad_args), tool(i, "edit_file", err)]
    i += 1
    if kind != "missing_param" and rng.random() < 0.4:   # 一部分样本报错后先重读同一段，再改
        rd = [m for m in msgs if m["role"] == "assistant" and m["tool_calls"][0]["function"]["name"] == "read_file"][-1]
        ra = rd["tool_calls"][0]["function"]["arguments"]
        prev = json.loads(msgs[msgs.index(rd) + 1]["content"])
        msgs += [tc(i, "read_file", ra), tool(i, "read_file", prev)]
        i += 1
    msgs.append(tc(i, "edit_file", dict(a)))
    meta = dict(s["meta"], type="b", corrupt=kind, rejected=bad_args)   # rejected 可直接当 DPO 的负例
    return {"messages": msgs, "tools": s["tools"], "meta": meta, "_src": s["_src"]}


# ---------- c 类：E4B 自己真实轨迹里的纠错（prepare_dpo 的 train 部分，只取 chosen）----------
def load_c(n: int, rng: random.Random) -> list[dict]:
    rows = [json.loads(l) for l in open(ROOT / "data/dpo/prepared/train.jsonl")]
    graph = ("search_similar_code", "get_code_neighbors", "get_code_subgraph")
    rows = [r for r in rows if not any(c["function"]["name"] in graph for m in r["prompt"] for c in (m.get("tool_calls") or []))]
    fix = [r for r in rows if r["meta"]["kind"] == "fix"]
    read = [r for r in rows if r["meta"]["kind"] == "read"]
    rng.shuffle(read)
    pick = (fix + read[:max(0, n - len(fix))])[:n]
    out = []
    for r in pick:
        if "Code Intelligence Tools" in r["prompt"][1]["content"]:   # 旧版 prepare 没删这一节
            a_, b_ = r["prompt"][1]["content"].find("## Code Intelligence Tools"), r["prompt"][1]["content"].find("## Workspace Layout")
            r["prompt"][1] = dict(r["prompt"][1], content=r["prompt"][1]["content"][:a_] + r["prompt"][1]["content"][b_:])
        out.append({"messages": r["prompt"] + r["chosen"], "tools": r["tools"],
                    "meta": {"instance_id": r["meta"]["instance_id"], "repo": "e4b_traj", "type": "c", "kind": r["meta"]["kind"]}})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default="data/sft_edit/sample20.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0, help="从 SWE-rebench 第几行开始取")
    ap.add_argument("--b-frac", type=float, default=0.0, help="多少比例的样本做成 b 类（出错后恢复）")
    ap.add_argument("--c-n", type=int, default=0, help="加多少条 c 类（E4B 真实纠错）")
    ap.add_argument("--split", default="filtered", help="SWE-rebench 子集：filtered（6542）/ test（21336）")
    ap.add_argument("--rows-file", default=None, help="本地 SWE-rebench jsonl（不走 datasets-server）")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--repo-cap", type=int, default=2, help="每个仓库最多几条")
    ap.add_argument("--keep-src", action="store_true", help="把改前的整个文件存进 _src（造配对 / GRPO 打分 / 离线评测要用）")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    system = (ROOT / "agent/bundles/a15_e4b_lean/prompts/system.md").read_text()
    tools = json.loads(open(ROOT / "data/dpo/prepared/train.jsonl").readline())["tools"]
    fresh = ROOT / "data/freshswe/tasks.jsonl"
    exclude = set(EXCLUDE_REPOS)
    if fresh.exists():
        exclude |= {json.loads(l).get("repo") for l in open(fresh)}
    ev = ROOT / "data/external/eval_repos.txt"   # 离线评测（replay 集）/ agent 评测（OOD-C）用到的仓库
    if ev.exists():
        exclude |= set(ev.read_text().split())
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    seen_iid = set()
    got, seen_repo, off, stats = [], {}, a.offset, {"rows": 0, "excluded": 0, "no_sample": 0}
    fout = open(out, "w")   # 边生成边写盘（之前只在最后写，进程被杀就全丢）

    def emit(s):
        if not a.keep_src:
            s = {k: v for k, v in s.items() if k != "_src"}
        fout.write(json.dumps(s, ensure_ascii=False) + "\n")
        fout.flush()

    def row_source():
        if a.rows_file:   # 本地 jsonl（整份 SWE-rebench 下载下来，避免 datasets-server 限流）；按 --shard 切分，分片之间不重复
            rows = [json.loads(l) for k, l in enumerate(open(a.rows_file)) if k % a.nshards == a.shard]
            rng.shuffle(rows)
            yield from rows
            return
        while True:
            total = 21336 if a.split == "test" else 6542
            try:
                rows = fetch_rows(rng.randrange(0, total - 100), split=a.split)
            except Exception as ex:
                print("fetch failed:", ex, file=sys.stderr)
                time.sleep(30)
                continue
            rng.shuffle(rows)
            yield from rows

    for row in row_source():
        if len(got) >= a.n:
            break
        stats["rows"] += 1
        if row["instance_id"] in seen_iid or row["repo"] in exclude or seen_repo.get(row["repo"], 0) >= a.repo_cap:
            stats["excluded"] += 1
            continue
        seen_iid.add(row["instance_id"])
        s = make_sample(row, rng, system, tools)
        if s is None:
            stats["no_sample"] += 1
            continue
        if rng.random() < a.b_frac:
            s = to_recovery(s, rng) or s
        got.append({"meta": s["meta"]})
        emit(s)
        seen_repo[row["repo"]] = seen_repo.get(row["repo"], 0) + 1
        print(f"[{len(got)}/{a.n}] {s['meta']['type']} {row['instance_id']}  {s['meta']['path']}", file=sys.stderr)
    for s in load_c(a.c_n, rng):
        got.append({"meta": s["meta"]})
        emit(s)
    fout.close()
    import collections
    print("类型:", dict(collections.Counter(s["meta"]["type"] for s in got)),
          "b 错法:", dict(collections.Counter(s["meta"].get("corrupt") for s in got if s["meta"]["type"] == "b")))
    print(json.dumps(stats), "→", out, len(got), "条")


if __name__ == "__main__":
    main()
