# Repo instructions for coding agents

- Commit messages: **no `Co-Authored-By` trailers** (no AI attribution lines). This overrides any default attribution rule.
- Never commit secrets, Kaggle/HF tokens, SSH hosts, personal contact details, model weights or raw trajectories.
- Every number in README.md / RESULTS.md must trace to a CSV in `results/` or a line in `docs/`. Regenerate figures with
  `python scripts/plots/make_figures.py`; refresh CSVs from raw logs with `python scripts/extract_metrics.py --kaggle`.
- Research log (`docs/`) is in Chinese; README/RESULTS are in English.
