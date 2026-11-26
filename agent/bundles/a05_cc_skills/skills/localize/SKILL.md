---
name: localize
description: Read-only localization. Ranks the source functions and classes most likely to need the fix for an issue, using exact identifiers from the issue plus BM25 over the repository. Run once at the start instead of several manual greps.
---
# localize

Call `run_skill_script` with skill_name `localize`, file_path `scripts/rank_files.py`, and args `{"query": "<full issue text>", "k": 10}`.

It prints the identifiers it found in the issue and up to 10 ranked locations as `path:line symbol`.
Tests, caches and build directories are excluded. It reads only the checked-out source and never writes files.

How to use the result:
- Read the top 1 to 3 locations (about 40 lines each) before deciding where to edit.
- The ranks are hints. If none of them matches the issue, run one `git grep -n -F "<exact string from the issue>"` and continue.
- Run it once per task. Do not run it again with a paraphrased query.
