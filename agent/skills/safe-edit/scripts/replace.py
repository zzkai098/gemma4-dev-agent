#!/usr/bin/env python3
"""edit_file 的后备方案：精确、唯一的文本替换。

为什么需要它：vLLM 的 gemma4 tool-call parser 在参数里含 `\"\"\"` 或以反引号结尾时会把参数拆坏，
论坛统计 234 次 edit_file 里有 60 次被拒，模型还会原样重发（见 docs/01_prior_work.md）。
这个脚本从文件读取 old/new 文本，绕开 tool-call 参数解析。

用法（agent 先用 run_command 把文本写到 /tmp，再调本脚本）:
    python replace.py --file src/pkg/mod.py --old /tmp/old.txt --new /tmp/new.txt
规则：old 必须在文件里恰好出现 1 次，否则不写文件并报告出现次数。替换后对 .py 文件做语法检查，失败则回滚。
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
from pathlib import Path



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


def closest_lines(src: str, old: str, k: int = 3) -> str:
    """old 找不到时：返回文件里最像 old 第一行非空行的几处位置（带行号和上下文），让模型一次改对。
    做法借鉴 Claude Code 的"截断提示即指令"和 robust-edit 的 closest-lines 反馈。"""
    import difflib
    lines = src.splitlines()
    probe = next((l.strip() for l in old.splitlines() if l.strip()), "")
    if not probe or not lines:
        return ""
    scored = sorted(((difflib.SequenceMatcher(None, probe, l.strip()).ratio(), i) for i, l in enumerate(lines)), reverse=True)
    out, used = [], set()
    for score, i in scored:
        if score < 0.5 or len(out) >= k or any(abs(i - j) < 4 for j in used):
            continue
        used.add(i)
        lo, hi = max(0, i - 2), min(len(lines), i + max(3, len(old.splitlines()) + 1))
        out.append(f"--- around line {i + 1} (similarity {score:.2f}):\n" +
                   "\n".join(f"{n + 1:>5}| {lines[n]}" for n in range(lo, hi)))
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--old", default=None, help="path to a file holding the exact old text")
    ap.add_argument("--new", required=True, help="path to a file holding the new text")
    ap.add_argument("--lines", default=None, help="A-B: replace lines A..B (1-based, inclusive) with the new text instead of matching --old")
    ap.add_argument("--repo", default=None)
    a = ap.parse_args()

    repo = find_repo(a.repo)
    target = (repo / a.file).resolve()
    if repo not in target.parents:
        print(f"REFUSED: {a.file} is outside {repo}")
        return 2
    name = target.name
    if name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py" or "tests" in target.parts:
        print("REFUSED: test files must not be edited")
        return 2
    if not target.exists():
        print(f"NOT APPLIED: {a.file} does not exist. Check the path with git ls-files.")
        return 1
    src = target.read_text(encoding="utf-8")
    new = sandbox_path(a.new, repo).read_text(encoding="utf-8")
    if a.lines:  # 按行号替换：old 文本反复对不上时的退路
        try:
            lo, hi = (int(x) for x in a.lines.split("-"))
        except ValueError:
            print("NOT APPLIED: --lines must look like 120-135")
            return 1
        src_lines = src.splitlines(keepends=True)
        if not (1 <= lo <= hi <= len(src_lines)):
            print(f"NOT APPLIED: lines {a.lines} are outside the file (1-{len(src_lines)})")
            return 1
        if new and not new.endswith("\n"):
            new += "\n"
        old = "".join(src_lines[lo - 1:hi])
        out = "".join(src_lines[:lo - 1]) + new + "".join(src_lines[hi:])
    else:
        if not a.old:
            print("NOT APPLIED: give either old (a file with the exact old text) or lines (A-B)")
            return 1
        old = sandbox_path(a.old, repo).read_text(encoding="utf-8")
        # 常见情况：shell heredoc 多出结尾换行
        if src.count(old) == 0 and old.endswith("\n") and src.count(old[:-1]) == 1:
            old, new = old[:-1], new[:-1] if new.endswith("\n") else new
        n = src.count(old)
        if n == 0:
            hint = closest_lines(src, old)
            print(f"NOT APPLIED: old text not found in {a.file}." +
                  (f" Closest lines are below; copy the exact text from them, or use lines A-B:\n{hint}" if hint
                   else " Read the exact region first."))
            return 1
        if n > 1:
            print(f"NOT APPLIED: old text occurs {n} times in {a.file}. Add surrounding lines to make it unique, or use lines A-B.")
            return 1
        out = src.replace(old, new, 1)
    if target.suffix == ".py":
        try:
            ast.parse(out)
        except SyntaxError as e:
            print(f"NOT APPLIED: result has a syntax error at line {e.lineno}: {e.msg}. The file was not changed.")
            return 1
    target.write_text(out, encoding="utf-8")
    print(f"APPLIED: {a.file} ({len(old.splitlines())} -> {len(new.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    main()  # 始终退出码 0：结果写在 stdout（APPLIED / NOT APPLIED / REFUSED），非 0 会让 ADK 把输出当成执行失败
