---
name: edit-lines
description: Edit a source file by line numbers instead of retyping the old code. Use it when edit_file says old_string not found. show.py prints numbered lines; replace.py replaces a line range and checks syntax.
---
# edit-lines

Show numbered lines: `run_skill_script` with skill_name `edit-lines`, file_path `scripts/show.py`,
args `{"file": "src/pkg/mod.py", "start": "100", "end": "140"}`.

Replace lines: `run_skill_script` with skill_name `edit-lines`, file_path `scripts/replace.py`,
args `{"file": "src/pkg/mod.py", "start": "120", "end": "124", "first": "<exact text of line 120>", "new": "<the new code for lines 120-124>"}`.

- All values are strings. `new` replaces the whole range, so include every line you want to keep.
- `first` is checked against line `start`; if it does not match, nothing is written and the real lines are printed.
- The result shows a syntax check and the edited lines with numbers.
