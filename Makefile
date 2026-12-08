# Usage: make validate B=a14_context_pack   /  make zip B=a14_context_pack   /  make notebook B=...   /  make budget
B ?= a00_budgetfit_024
PY ?= python3
BUNDLE = agent/bundles/$(B)

.PHONY: validate zip notebook budget compare localize-test

validate:
	$(PY) agent/tools/validate_bundle.py $(BUNDLE)

zip: validate
	$(PY) agent/tools/build_zip.py $(BUNDLE) --out outputs/zips/$(B).zip

notebook: validate
	$(PY) agent/tools/make_submit_notebook.py $(BUNDLE)

budget:
	$(PY) eval/time_budget.py --n 120

compare:   # make compare A=outputs/eval/runA.csv C=outputs/eval/runB.csv
	$(PY) eval/compare_runs.py $(A) $(C)

localize-test:
	$(PY) agent/skills/localize/scripts/rank_files.py --repo . --issue "validate bundle model extension" --k 5
