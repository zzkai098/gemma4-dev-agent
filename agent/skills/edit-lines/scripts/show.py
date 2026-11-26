#!/usr/bin/env python3
"""Print lines START..END of a file with line numbers (read-only), for use with replace.py.

run_skill_script(skill_name="edit-lines", file_path="scripts/show.py", args={"file": "src/pkg/mod.py", "start": "100", "end": "140"})
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = "/workspace"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--start", default="1")
    ap.add_argument("--end", default="")
    a, _ = ap.parse_known_args()
    path = a.file if os.path.isabs(a.file) else os.path.join(ROOT, a.file)
    if not os.path.isfile(path) and os.path.isfile(a.file):
        path = os.path.abspath(a.file)
    if not os.path.isfile(path):
        print(f"No such file: {a.file}")
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().split("\n")
    try:
        s = max(1, int(str(a.start).strip() or 1))
        e = int(str(a.end).strip()) if str(a.end).strip() else s + 39
    except ValueError:
        print("start and end must be line numbers.")
        return
    e = min(len(lines), e, s + 79)
    for i in range(s, e + 1):
        print(f"{i:5d}| {lines[i - 1]}")
    if e < len(lines):
        print(f"... ({len(lines)} lines total)")


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        print(f"show failed: {type(ex).__name__}: {ex}")
        sys.exit(0)
