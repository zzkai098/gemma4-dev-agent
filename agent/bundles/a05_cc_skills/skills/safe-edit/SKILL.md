---
name: safe-edit
description: Fallback for edit_file. Applies one exact, unique text replacement (or a line-range replacement) read from files, so docstrings, triple quotes and backticks cannot break the tool call. Shows the closest lines when the old text is not found, checks Python syntax, and refuses test files.
---
# safe-edit

Use this after `edit_file` has been rejected twice, after it says mandatory input parameters are missing, or when the old text contains `"""` or ends with a backtick.

1. Write the new text (and, for text matching, the exact old text) to files with one `run_command`:
   `cat > /tmp/old.txt <<'EOF_OLD'` ... `EOF_OLD` and `cat > /tmp/new.txt <<'EOF_NEW'` ... `EOF_NEW`
2. Call `run_skill_script` with skill_name `safe-edit`, file_path `scripts/replace.py`, and args
   - text matching: `{"file": "<path relative to /workspace>", "old": "/tmp/old.txt", "new": "/tmp/new.txt"}`
   - or by line numbers: `{"file": "<path>", "lines": "120-135", "new": "/tmp/new.txt"}` (replaces lines 120 to 135 inclusive)

Results:
- `APPLIED`: done. Continue with verification.
- `NOT APPLIED: old text not found`: the closest lines are printed with line numbers. Copy the exact text from them, or use `lines`.
- `NOT APPLIED: old text occurs N times`: add surrounding lines to make it unique, or use `lines`.
- `NOT APPLIED: syntax error`: fix the new text; the file was not changed.
- `REFUSED`: you targeted a test file or a path outside /workspace.
Do not repeat a call that was not applied without changing it.
