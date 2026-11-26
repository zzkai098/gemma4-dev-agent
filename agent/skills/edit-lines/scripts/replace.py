#!/usr/bin/env python3
"""Replace lines START..END of a file with new text, without retyping the old code.

Called through run_skill_script(skill_name="edit-lines", file_path="scripts/replace.py",
args={"file": "src/pkg/mod.py", "start": "120", "end": "124", "first": "def foo(x):", "new": "..."}).
ADK passes args as --key value and runs the script from a temp dir, so paths are resolved against /workspace.

Safety: `first` must match line START (whitespace-insensitive); otherwise nothing is written and the real
lines around START are printed with numbers so the next call can use the right range.
After writing: python compile check, then the edited region is printed with line numbers.
Standard library only.
"""
from __future__ import annotations

import argparse
import os
import py_compile
import sys

ROOT = "/workspace"


def resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    for root in (ROOT, os.getcwd()):
        cand = os.path.join(root, path)
        if os.path.exists(cand):
            return cand
    return os.path.join(ROOT, path)


def numbered(lines: list[str], a: int, b: int) -> str:
    a, b = max(1, a), min(len(lines), b)
    return "\n".join(f"{i:5d}| {lines[i - 1].rstrip(chr(10))}" for i in range(a, b + 1))


def norm(s: str) -> str:
    return " ".join(s.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", default="")
    ap.add_argument("--first", default="")
    ap.add_argument("--new", default="")
    a, _ = ap.parse_known_args()

    path = resolve(a.file)
    rel = os.path.relpath(path, ROOT) if path.startswith(ROOT) else path
    base = os.path.basename(path)
    if base.startswith("test_") or base.endswith("_test.py") or base == "conftest.py" or "/tests/" in "/" + rel:
        print(f"Refused: {rel} is a test file. Edit source files only.")
        return
    if not os.path.isfile(path):
        print(f"No such file: {rel}. Use the path printed by git grep.")
        return
    try:
        start = int(str(a.start).strip())
        end = int(str(a.end).strip()) if str(a.end).strip() else start
    except ValueError:
        print("start and end must be line numbers, e.g. \"start\": \"120\", \"end\": \"124\".")
        return
    with open(path, encoding="utf-8") as f:
        lines = f.read().split("\n")
    trailing_nl = lines and lines[-1] == ""
    if trailing_nl:
        lines = lines[:-1]
    if not (1 <= start <= len(lines) + 1) or end < start - 1 or end > len(lines):
        print(f"Line range {start}-{end} is outside {rel} (1-{len(lines)}). Lines near it:")
        print(numbered(lines, min(start, len(lines)) - 5, min(start, len(lines)) + 5))
        return
    if a.first.strip() and start <= len(lines) and norm(lines[start - 1]) != norm(a.first):
        # tolerate an off-by-a-few start: look for `first` nearby
        near = [i for i in range(max(1, start - 5), min(len(lines), start + 5) + 1) if norm(lines[i - 1]) == norm(a.first)]
        if len(near) == 1:
            shift = near[0] - start
            start, end = start + shift, end + shift
            print(f"Note: `first` matched line {start}, not {start - shift}; range shifted to {start}-{end}.")
        else:
            print(f"Nothing written: line {start} of {rel} is not `first`. Actual lines:")
            print(numbered(lines, start - 6, end + 6))
            return

    new = a.new
    if "\n" not in new and "\\n" in new:
        new = new.replace("\\n", "\n").replace("\\t", "\t")
    new_lines = new.split("\n") if new != "" else []
    while new_lines and new_lines[-1] == "" and len(new_lines) > 1:
        new_lines.pop()
    # re-indent if the whole block was given flush-left but the replaced code is indented
    old_block = lines[start - 1:end]
    if old_block and new_lines:
        old_ind = min((len(x) - len(x.lstrip()) for x in old_block if x.strip()), default=0)
        new_ind = min((len(x) - len(x.lstrip()) for x in new_lines if x.strip()), default=0)
        if old_ind > 0 and new_ind == 0:
            pad = old_block[next(i for i, x in enumerate(old_block) if x.strip())][:old_ind] if any(x.strip() for x in old_block) else " " * old_ind
            new_lines = [(pad + x) if x.strip() else x for x in new_lines]
            print(f"Note: new text was re-indented by {old_ind} to match the replaced lines.")

    out = lines[:start - 1] + new_lines + lines[end:]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + ("\n" if trailing_nl else ""))

    print(f"Replaced lines {start}-{end} of {rel} ({len(old_block)} old -> {len(new_lines)} new).")
    if path.endswith(".py"):
        try:
            py_compile.compile(path, doraise=True)
            print("Syntax OK.")
        except py_compile.PyCompileError as e:
            msg = str(e).strip().splitlines()[-1] if str(e).strip() else "syntax error"
            print(f"SYNTAX ERROR after edit: {msg}\nFix it now (same tool, corrected lines).")
    print(numbered(out, start - 3, start + len(new_lines) + 2))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"edit-lines failed: {type(e).__name__}: {e}")
        sys.exit(0)
