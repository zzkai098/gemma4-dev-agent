#!/usr/bin/env python3
"""只读的 issue → 源码位置定位：identifier 精确命中 + BM25（函数/类粒度）+ RRF 融合。

设计依据（docs/01_prior_work.md）：
- 129 个公开任务上，issue 首个 identifier 的 grep 只有 30% 命中正确文件；grep + BM25 融合 top10 = 74%。
- 71% 的修复只改一个文件 → 输出前 10 个候选位置（文件:行号 + 符号名）就够了。

只用标准库（比赛沙箱里不保证有 rank_bm25）。不联网、不读测试文件、不写任何文件。

用法（本地）:
    python rank_files.py --repo /workspace --issue "text..." [--k 10]
    python rank_files.py --repo /workspace --issue-file /tmp/issue.txt
在 harness 里通过 run_skill_script(skill_name="localize", script="scripts/rank_files.py", args={...}) 调用；
args 的键名和 argparse 选项一致（query 是 issue 的别名）。
"""
from __future__ import annotations

import argparse
import ast
import math
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

SKIP_DIRS = {".git", ".venv", "venv", "env", "build", "dist", "node_modules", "__pycache__",
             ".tox", ".eggs", "site-packages", ".mypy_cache", ".pytest_cache"}
STOP = set("""a an and are as at be by can could do does for from has have how if in into is it its may might
must no not of on or should so than that the then this to use used uses using was were when which while will
with would you your we our i me my issue bug fix fixes error errors problem expected actual behavior behaviour
please thanks hi hello get set return returns value none true false self cls def class import""".split())
MAX_FILES = 4000
MAX_FILE_BYTES = 400_000


def is_test_path(p: str) -> bool:
    parts = p.replace("\\", "/").split("/")
    name = parts[-1]
    return (name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
            or any(x in ("tests", "test", "testing") for x in parts[:-1]))


def stem(w: str) -> str:
    """极简词干：escaping/escapes/escaped → escape，sequences → sequence。只用于自然语言词。"""
    for suf, rep in (("ing", ""), ("ies", "y"), ("es", "e"), ("ed", ""), ("s", "")):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            base = w[: -len(suf)] + rep
            if suf == "ing" and len(base) > 2 and base[-1] == base[-2]:
                base = base[:-1]  # running → run
            return base
    return w


def clean_issue(text: str) -> str:
    """去掉 PR 模板噪声：勾选框行、URL、HTML 注释、'Fixes #123' 这类无信息内容。"""
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"https?://\S+", " ", text)
    lines = [l for l in text.splitlines() if not re.match(r"^\s*[-*]\s*\[[ xX]\]", l)]
    text = "\n".join(lines)
    text = re.sub(r"(?i)\b(fixes|closes|resolves)\s*#?\d*", " ", text)
    text = re.sub(r"(?im)^#+\s*(type of changes|checklist|description|pull request)\s*$", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    """拆 snake_case / CamelCase / 点号路径，小写，去停用词，加词干形式。"""
    out = []
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        pieces = [w.lower()]
        sub = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", w)
        sub = [s.lower() for s in sub] + [s for s in w.lower().split("_") if s]
        toks = set(pieces + sub)
        toks |= {stem(x) for x in toks}
        for t in toks:
            if len(t) > 1 and t not in STOP:
                out.append(t)
    return out


def identifiers(issue: str) -> list[str]:
    """issue 里像代码标识符的词：反引号内容、CamelCase、snake_case、a.b.c、带括号调用、引号里的报错信息。"""
    ids: list[str] = []
    ids += re.findall(r"`([^`\n]{2,80})`", issue)
    ids += re.findall(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b", issue)
    ids += re.findall(r"\b([a-z0-9]+(?:_[a-z0-9]+)+)\b", issue)
    ids += re.findall(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\b", issue)
    ids += re.findall(r"\b([A-Za-z_]\w*)\(", issue)
    ids += [m for m in re.findall(r"[\"']([^\"'\n]{8,120})[\"']", issue) if " " in m]  # 报错信息原文
    seen, out = set(), []
    for s in ids:
        s = s.strip().strip("()")
        key = s.lower()
        if len(s) >= 3 and key not in seen and key not in STOP:
            seen.add(key)
            out.append(s)
    return out[:40]


def list_py_files(repo: Path) -> list[Path]:
    try:
        r = subprocess.run(["git", "ls-files", "*.py"], cwd=repo, capture_output=True, text=True, timeout=20)
        files = [repo / f for f in r.stdout.splitlines() if f]
    except Exception:
        files = []
    if not files:
        files = []
        for root, dirs, names in os.walk(repo):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
            files += [Path(root) / n for n in names if n.endswith(".py")]
    rel = [f for f in files if not is_test_path(str(f.relative_to(repo))) and f.is_file() and not f.is_symlink()]
    return rel[:MAX_FILES]


def chunks_of(path: Path, rel: str) -> list[tuple[str, int, str]]:
    """把文件切成 (符号名, 起始行, 文本) 块：每个顶层函数/类/方法一块，外加模块头一块。"""
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            return []
        src = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return []
    lines = src.splitlines()
    out = [(rel, 1, rel.replace("/", " ") + "\n" + "\n".join(lines[:40]))]
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return out + [(rel, 1, src[:20000])]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            end = getattr(node, "end_lineno", node.lineno + 30)
            body = "\n".join(lines[node.lineno - 1:min(end, node.lineno + 120)])
            out.append((f"{rel}::{node.name}", node.lineno, f"{node.name} {rel}\n{body}"))
    return out


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avg = sum(map(len, docs)) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in docs]

    def scores(self, q: list[str]) -> list[float]:
        out = []
        for tf, d in zip(self.tf, self.docs):
            s, dl = 0.0, len(d)
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
            out.append(s)
        return out


def grep_hits(repo: Path, ids: list[str]) -> Counter:
    """git grep -F 每个 identifier，按文件计数（只算非测试 .py）。稀有的 identifier 权重更高。"""
    hits: Counter = Counter()
    for ident in ids[:25]:
        try:
            r = subprocess.run(["git", "grep", "-n", "-F", "-I", ident, "--", "*.py"],
                               cwd=repo, capture_output=True, text=True, timeout=10)
        except Exception:
            continue
        files = Counter(line.split(":", 1)[0] for line in r.stdout.splitlines() if ":" in line)
        files = Counter({f: c for f, c in files.items() if not is_test_path(f)})
        if not files or len(files) > 40:  # 太常见的词没有区分度
            continue
        w = 1.0 / math.log(2 + len(files))
        for f in files:
            hits[f] += w
    return hits


def rank(repo: Path, issue: str, k: int = 10) -> list[dict]:
    files = list_py_files(repo)
    chunks = []
    for f in files:
        chunks += chunks_of(f, str(f.relative_to(repo)))
    if not chunks:
        return []
    issue = clean_issue(issue)
    bm = BM25([tokenize(c[2]) for c in chunks])
    q = tokenize(issue)
    ids = identifiers(issue)
    q_ids = tokenize(" ".join(ids))
    # 名字视图：文件名 stem 或符号名（拆词后）和 issue 词精确重合的块
    qset = set(q)
    def name_score(c):
        path, sym = c[0].split("::")[0], c[0].split("::")[-1] if "::" in c[0] else ""
        stem_toks = set(tokenize(Path(path).stem)) if Path(path).stem != "__init__" else set()
        sym_toks = set(tokenize(sym)) if sym else set()
        return 2.0 * len(sym_toks & qset) / (1 + len(sym_toks)) + 1.0 * len(stem_toks & qset)
    views = [bm.scores(q), bm.scores(q_ids) if q_ids else None, [name_score(c) for c in chunks]]
    g = grep_hits(repo, ids)

    # RRF 融合：每个视图给出排名，score = Σ 1/(60+rank)
    fused: Counter = Counter()
    for sc in views:
        if sc is None:
            continue
        order = sorted(range(len(chunks)), key=lambda i: -sc[i])[:200]
        for r, i in enumerate(order):
            if sc[i] > 0:
                fused[i] += 1.0 / (60 + r)
    grep_order = [f for f, _ in g.most_common(50)]
    file_bonus = {f: 1.0 / (60 + r) for r, f in enumerate(grep_order)}
    for i in list(fused):
        fused[i] += file_bonus.get(chunks[i][0].split("::")[0], 0.0)

    results, seen_sym = [], set()
    for i, s in fused.most_common(5 * k):
        name, line, _ = chunks[i]
        if name in seen_sym:
            continue
        seen_sym.add(name)
        results.append({"location": f"{name.split('::')[0]}:{line}", "symbol": name.split("::")[-1]
                        if "::" in name else "<module>", "score": round(s * 1000, 2),
                        "grep": round(g.get(name.split("::")[0], 0.0), 2)})
        if len(results) >= k:
            break
    return results



def find_repo(explicit: str | None) -> Path:
    """仓库位置。ADK 的 run_skill_script 会先 chdir 到 skill 的临时副本再 runpy 执行本脚本，
    原工作目录（= 仓库：Docker 沙箱里是 /workspace，subprocess 沙箱里是 /tmp/swegemma_sandbox_*/workspace）
    保存在包装函数的局部变量 _orig_cwd 里（google/adk/tools/skill_toolset.py _build_wrapper_code）。"""
    cands = [Path(explicit)] if explicit else []
    f = sys._getframe()
    while f is not None:
        if "_orig_cwd" in f.f_locals:
            cands.append(Path(f.f_locals["_orig_cwd"]))
            break
        f = f.f_back
    cands += [Path(os.environ.get("WORKSPACE", "/workspace")), Path.cwd()]
    for c in cands:
        if (c / ".git").exists():
            return c.resolve()
    return cands[0].resolve()


def sandbox_path(p: str, repo: Path) -> Path:
    """subprocess 沙箱只在 shell 命令里把 /tmp 改写成 <sandbox>/tmp；传给脚本的参数不会被改写。"""
    q = Path(p)
    if not q.exists() and p.startswith("/tmp/") and (repo.parent / "tmp").is_dir():
        alt = repo.parent / "tmp" / p[len("/tmp/"):]
        if alt.exists():
            return alt
    return q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None)
    ap.add_argument("--issue", "--query", dest="issue", default=None)
    ap.add_argument("--issue-file", default=None)
    ap.add_argument("--k", type=int, default=10)
    a = ap.parse_args()
    repo = find_repo(a.repo)
    issue = a.issue or (sandbox_path(a.issue_file, repo).read_text() if a.issue_file else "")
    issue = issue[:6000]
    if not issue.strip():
        print("no issue text given; pass args {\"query\": \"<full issue text>\"}")
        return
    res = rank(repo, issue, a.k)
    ids = identifiers(issue)
    print(f"identifiers from issue: {ids[:12]}")
    if not res:
        print("no candidates; fall back to git grep with an exact string from the issue")
        return
    print("rank  location                                   symbol                     score  grep")
    for n, r in enumerate(res, 1):
        print(f"{n:>4}  {r['location']:<42} {r['symbol']:<26} {r['score']:>6} {r['grep']:>5}")
    print("Ranks are hints, not proof. Read the top 1-3 locations before editing.")


if __name__ == "__main__":
    main()
