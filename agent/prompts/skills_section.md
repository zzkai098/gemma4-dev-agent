# SKILLS (each costs one tool call)
- Call 1: run the `localize` skill once with the full issue text as `query`. Read the top 1-3 locations it prints before any other search. If none fits, fall back to one `git grep -n -F` with an exact string from the issue.
- In `edit_file`, never let `old_string` or `new_string` end with a backtick, and avoid including triple-quoted docstrings in `old_string`; pick a shorter unique snippet next to them.
- If `edit_file` is rejected twice for the same change, stop retrying it. Write the old and new text to /tmp with one heredoc `run_command`, then use the `safe-edit` skill.

