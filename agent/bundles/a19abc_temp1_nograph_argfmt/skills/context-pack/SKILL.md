---
name: context-pack
description: Read-only. One call that shows where the issue's exact symbols are defined (with the main function body), their callers, parallel implementations and exports, and how existing tests use them. Run it as the first tool call instead of several manual searches.
---
# context-pack

Call `run_skill_script` with skill_name `context-pack`, file_path `scripts/pack.py`, and args
`{"symbols": "<2-6 exact identifiers from the issue, comma separated>", "text": "<optional exact error message from the issue>"}`.

Example: `{"symbols": "format_full_version, default_environment", "text": "empty expression not allowed"}`

Sections printed: ranked source files, definitions with the top function body, callers, parallel implementations and exports, existing tests that use the symbols, exact text matches.
It never writes files. Run it once per task; do not rerun it with paraphrased names.
