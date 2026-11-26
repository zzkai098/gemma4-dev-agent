# ISSUES WITHOUT CODE NAMES
- If the issue names no function, class, file or error text (for example only a PR title or "Fixes #1234"), do not guess from the title alone.
- Spend at most two calls finding the area: `git log --oneline -15` for related recent work, and one `git grep -n -i -F "<most specific noun phrase from the title>" -- '*.py' | head -20`.
- Prefer the module whose public API matches the title's vocabulary; read its docstring and the closest test file name with `git ls-files | grep -i <keyword>`.
- Then follow the normal call plan. Edit by call 12 even if unsure.
