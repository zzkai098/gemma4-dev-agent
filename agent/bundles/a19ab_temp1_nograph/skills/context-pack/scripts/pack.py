#!/usr/bin/env python3
"""One-call context pack for a bug fix: where the issue's symbols are defined, their bodies,
callers, parallel implementations / exports, and how existing tests use them.

Called by the agent through run_skill_script(skill_name="context-pack", file_path="scripts/pack.py",
args={"symbols": "name1, name2", "text": "exact message"}). ADK turns args into
`--symbols ... --text ...` and runs the script from a temp dir, so the repo path is absolute.

Read-only: runs `git grep` / `git ls-files` and reads files. Never writes anything.
Standard library only. Output is capped at about 7000 characters.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

MAX_OUT = 7000
BODY_LINES = 45


def repo_root(arg: str | None) -> str:
    for cand in (arg, "/workspace", os.getcwd()):
        if cand and os.path.isdir(os.path.join(cand, ".git")):
            return cand
    return arg or "/workspace"


def git(repo: str, *args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=40)
        return r.stdout
    except Exception:
        return ""


def is_test(p: str) -> bool:
    parts = p.split("/")
    name = parts[-1]
    return (name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
            or any(x in ("tests", "test", "testing") for x in parts[:-1]))


def is_noise(p: str) -> bool:
    parts = p.split("/")
    return len(parts) == 1 or any(x in parts[:-1] for x in ("docs", "doc", "examples", "benchmarks", "scripts", "script", "tools", "action", ".github", "bench"))


def parse_symbols(raw: str) -> list[str]:
    out: list[str] = []
    for tok in re.split(r"[,\s;]+", raw or ""):
        tok = tok.strip("`'\"()[]{}<>:")
        if not tok:
            continue
        for part in tok.split("."):
            part = part.strip("`'\"()")
            if re.fullmatch(r"-{0,2}[A-Za-z_][A-Za-z0-9_\-]*", part) and len(part.lstrip("-")) >= 3:
                if part not in out:
                    out.append(part)
    return out[:8]


def grep_lines(repo: str, pattern: str, fixed: bool = True, word: bool = False) -> list[tuple[str, int, str]]:
    args = ["grep", "-n", "-I"]
    args += ["-F"] if fixed else ["-E"]
    if word:
        args += ["-w"]
    args += ["-e", pattern, "--", "*.py"]
    res = []
    for line in git(repo, *args).splitlines():
        m = re.match(r"^([^:]+):(\d+):(.*)$", line)
        if m:
            res.append((m.group(1), int(m.group(2)), m.group(3)))
    return res


def read_lines(repo: str, path: str) -> list[str]:
    try:
        with open(os.path.join(repo, path), encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except Exception:
        return []


def body(repo: str, path: str, lineno: int) -> str:
    lines = read_lines(repo, path)
    if not lines or lineno > len(lines):
        return ""
    start = lineno - 1
    # include decorators directly above
    while start > 0 and lines[start - 1].lstrip().startswith("@"):
        start -= 1
    indent = len(lines[lineno - 1]) - len(lines[lineno - 1].lstrip())
    end = lineno
    while end < len(lines) and end - start < BODY_LINES:
        ln = lines[end]
        if ln.strip() and (len(ln) - len(ln.lstrip())) <= indent and not ln.lstrip().startswith((")", "]", "}")):
            break
        end += 1
    out = [f"{i + 1:5d}  {lines[i]}" for i in range(start, end)]
    if end - start >= BODY_LINES:
        out.append(f"       ... (truncated; read_file {path} {end + 1}-...)")
    return "\n".join(out)


def snippet(repo: str, path: str, lineno: int, before: int = 3, after: int = 5) -> str:
    lines = read_lines(repo, path)
    a, b = max(0, lineno - 1 - before), min(len(lines), lineno + after)
    return "\n".join(f"{i + 1:5d}  {lines[i]}" for i in range(a, b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="", help="exact identifiers from the issue, comma separated")
    ap.add_argument("--text", default="", help="exact message/literal from the issue; separate several with |")
    ap.add_argument("--repo", default=None)
    a, _unknown = ap.parse_known_args()

    repo = repo_root(a.repo)
    syms = parse_symbols(a.symbols)
    texts = [t.strip() for t in (a.text or "").split("|") if len(t.strip()) >= 4][:3]
    if not syms and not texts:
        print("No usable symbols. Pass args {\"symbols\": \"name1, name2\"} with exact identifiers from the issue.")
        return

    out: list[str] = []
    file_hits: Counter[str] = Counter()
    file_syms: dict[str, set[str]] = defaultdict(set)
    defs: dict[str, list[tuple[str, int, str]]] = {}
    refs: dict[str, list[tuple[str, int, str]]] = {}

    for s in syms:
        name = s.lstrip("-")
        rows = grep_lines(repo, s if s.startswith("-") else name, fixed=True, word=not s.startswith("-"))
        refs[s] = rows
        dpat = re.compile(rf"^\s*(async\s+def|def|class)\s+{re.escape(name)}\b|^\s*{re.escape(name)}\s*(:[^=]*)?=[^=]")
        defs[s] = [r for r in rows if not is_test(r[0]) and dpat.search(r[2])]
        for p, _, _ in rows:
            if not is_test(p):
                w = 0.3 if is_noise(p) else 1.0
                file_hits[p] += w
                file_syms[p].add(name)
    for t in texts:
        for p, _, _ in grep_lines(repo, t, fixed=True):
            if not is_test(p):
                file_hits[p] += 3
                file_syms[p].add(f'"{t[:30]}"')

    # rank: number of distinct symbols first, then hit count
    ranked = sorted(file_hits, key=lambda p: (is_noise(p), -len(file_syms[p]), -file_hits[p], len(p)))[:6]
    out.append("== Ranked source files (distinct symbols matched, hits) ==")
    for p in ranked:
        out.append(f"  {p}  [{', '.join(sorted(file_syms[p]))}]  {int(file_hits[p])} hits")
    if not ranked:
        out.append("  (no source matches; try other exact names from the issue with git grep)")

    out.append("\n== Definitions ==")
    shown_bodies = 0
    for s in syms:
        d = sorted(defs[s], key=lambda r: (r[0] not in ranked, is_noise(r[0]), r[0]))
        if not d:
            out.append(f"  {s}: no def/class/assignment found in source")
            continue
        for p, ln, code in d[:3]:
            out.append(f"  {s}: {p}:{ln}: {code.strip()[:120]}")
        if len(d) > 3:
            out.append(f"  {s}: ... {len(d) - 3} more definitions")
        if shown_bodies < 2 and re.match(r"^\s*(async\s+def|def|class)\b", d[0][2]):
            out.append(f"\n-- body of {s} ({d[0][0]}:{d[0][1]}) --")
            out.append(body(repo, d[0][0], d[0][1]))
            shown_bodies += 1

    out.append("\n== Callers / uses in source (not definitions) ==")
    for s in syms:
        dset = {(p, ln) for p, ln, _ in defs[s]}
        uses = [r for r in refs[s] if not is_test(r[0]) and (r[0], r[1]) not in dset and not r[2].lstrip().startswith(("#", "import ", "from "))]
        uses.sort(key=lambda r: (r[0] not in ranked, is_noise(r[0])))
        for p, ln, code in uses[:4]:
            out.append(f"  {s}: {p}:{ln}: {code.strip()[:110]}")
        if len(uses) > 4:
            out.append(f"  {s}: ... {len(uses) - 4} more uses")

    out.append("\n== Parallel implementations and exports (change all that apply) ==")
    found = False
    for s in syms:
        name = s.lstrip("-")
        if len({p for p, _, _ in defs[s]}) > 1:
            out.append(f"  {name} is defined in several files: " + ", ".join(sorted({f'{p}:{ln}' for p, ln, _ in defs[s]})[:5]))
            found = True
        variants = {f"a{name}", f"{name}_async", f"async_{name}", f"Async{name}", f"{name}Async", f"_{name}"}
        if name.startswith("_"):
            variants.add(name.lstrip("_"))
        for v in sorted(variants):
            vrows = [r for r in grep_lines(repo, v, fixed=True, word=True)
                     if not is_test(r[0]) and re.match(rf"^\s*(async\s+def|def|class)\s+{re.escape(v)}\b", r[2])]
            for p, ln, code in vrows[:2]:
                out.append(f"  variant {v}: {p}:{ln}: {code.strip()[:100]}")
                found = True
        ex = [r for r in refs[s] if not is_test(r[0]) and (r[0].endswith("__init__.py") or "__all__" in r[2])]
        for p, ln, code in ex[:3]:
            out.append(f"  export: {p}:{ln}: {code.strip()[:100]}")
            found = True
    if not found:
        out.append("  (none found)")

    out.append("\n== Existing tests (hidden tests usually extend these files; copy their call style, exception types and message format) ==")
    tfiles: Counter[str] = Counter()
    trows: list[tuple[str, int, str]] = []
    for s in syms:
        for r in refs[s]:
            if is_test(r[0]):
                tfiles[r[0]] += 1
                trows.append(r)
    for t in texts:
        for r in grep_lines(repo, t, fixed=True):
            if is_test(r[0]):
                tfiles[r[0]] += 3
                trows.append(r)
    if not tfiles:
        out.append("  (no test references)")
    else:
        out.append("  files: " + ", ".join(f"{p} ({n})" for p, n in tfiles.most_common(3)))
        top = {p for p, _ in tfiles.most_common(2)}
        pref = sorted((r for r in trows if r[0] in top),
                      key=lambda r: (not re.search(r"raises|assert|match=|==", r[2]), r[0], r[1]))
        seen: list[tuple[str, int]] = []
        for p, ln, _ in pref:
            if any(p == q and abs(ln - m) < 10 for q, m in seen):
                continue
            seen.append((p, ln))
            out.append(f"-- {p}:{ln} --")
            out.append(snippet(repo, p, ln))
            if len(seen) >= 3:
                break

    if texts:
        out.append("\n== Exact text matches ==")
        for t in texts:
            rows = grep_lines(repo, t, fixed=True)
            out.append(f'  "{t[:60]}": ' + ("; ".join(f"{p}:{ln}" for p, ln, _ in rows[:6]) or "no match"))

    out.append("\nNext: read only what is still missing (one region), then edit. Do not repeat these searches.")
    text = "\n".join(out)
    if len(text) > MAX_OUT:
        text = text[:MAX_OUT] + "\n... (output truncated)"
    print(text)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # never crash the agent's call
        print(f"context-pack failed: {type(e).__name__}: {e}. Fall back to one git grep -n -F with the exact names.")
        sys.exit(0)
