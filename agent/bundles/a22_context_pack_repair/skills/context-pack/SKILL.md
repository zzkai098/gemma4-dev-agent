---
name: context-pack
description: Read-only source navigation for issues with exact symbols and an unclear source location. Use at most once, after obtaining the actual workspace path with run_command pwd -P. Skip it when the issue already names the source location.
---
# context-pack

Call run_skill_script with skill_name context-pack and file_path scripts/pack.py.
In args, set repo to the exact directory returned by run_command pwd -P, symbols to
2-6 exact identifiers from the issue separated by commas, and text to an optional
exact error message. Do not substitute a guessed /workspace for the actual path.

CONTEXT_PACK_OK identifies a pack with source matches. Its sections show ranked
source files, definitions, callers, parallel implementations, exports and existing tests.
Read only the relevant regions still missing before editing.

On any tool error, CONTEXT_PACK_ERROR or CONTEXT_PACK_EMPTY, use run_command searches
directly. Do not retry the skill, including with changed arguments. An empty result
does not prove the requested behavior is absent from the repository.

The script never writes files. It reports Git execution errors separately from
successful searches with no matches and limits Git search time to 20 seconds.
