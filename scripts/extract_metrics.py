#!/usr/bin/env python3
"""Extract training curves from the (git-ignored) raw logs into small CSVs under results/.

The raw HF-Trainer / TRL logs live in outputs/ and are not committed (they are large and noisy).
This script is the only bridge between them and the committed numbers, so every curve in the
README can be traced back to a log line.

    python scripts/extract_metrics.py            # writes results/train_curves/*.csv
    python scripts/extract_metrics.py --kaggle   # also refreshes results/kaggle_submissions.csv
"""
from __future__ import annotations

import argparse
import ast
import csv
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "train_curves"

# run name -> (raw log, fields to keep besides step)
RUNS = {
    "sft_r4": ("outputs/colab/train_r4.log", ["epoch", "loss", "grad_norm"]),
    "sft_r5": ("outputs/colab/train_r5.log", ["epoch", "loss", "grad_norm"]),
    "a5_edit_sft": ("outputs/autodl/logs/train_a5_redo.log", ["epoch", "loss", "grad_norm"]),
    "a6_dpo_offpolicy": (
        "outputs/autodl/logs/train_a6.log",
        ["epoch", "loss", "rewards/chosen", "rewards/rejected", "rewards/accuracies", "rewards/margins"],
    ),
    "a9_dpo_onpolicy": (
        "outputs/autodl/logs/train_a9.log",
        ["epoch", "loss", "rewards/chosen", "rewards/rejected", "rewards/accuracies", "rewards/margins"],
    ),
    "a7_grpo": (
        "outputs/autodl/logs/train_a7.log",
        ["epoch", "loss", "reward", "reward_std", "completions/mean_length"],
    ),
}

DICT_RE = re.compile(r"\{'[^{}]*\}")


def parse_log(path: Path, fields: list[str]) -> list[dict]:
    rows = []
    for m in DICT_RE.finditer(path.read_text(errors="ignore")):
        try:
            d = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            continue
        if "loss" not in d or "train_loss" in d or "eval_loss" in d:
            continue  # keep only per-step training logs
        rows.append({"step": len(rows) + 1, **{f: d.get(f, "") for f in fields}})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def refresh_kaggle() -> None:
    raw = subprocess.run(
        [str(ROOT / ".venv/bin/kaggle"), "competitions", "submissions", "-c", "gemma-4-developer-agent", "--csv"],
        check=True, capture_output=True, text=True,
    ).stdout
    rows = []
    for r in csv.DictReader(raw.splitlines()):
        desc = r["description"]
        bundle = desc.split(":")[0].split(" ")[0]
        model = "E4B" if "E4B" in desc or "e4b" in desc else ("31B" if "31B" in desc or bundle.startswith("a0") else "")
        rows.append({
            "ref": r["ref"], "date": r["date"][:16], "bundle": bundle, "model": model,
            "public": r["publicScore"], "private": r["privateScore"], "description": desc,
        })
    rows.reverse()  # chronological
    write_csv(ROOT / "results" / "kaggle_submissions.csv", rows)
    print(f"kaggle_submissions.csv: {len(rows)} rows")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle", action="store_true")
    args = ap.parse_args()
    for name, (log, fields) in RUNS.items():
        p = ROOT / log
        if not p.exists():
            print(f"skip {name}: {log} not found (raw logs are not in git)")
            continue
        rows = parse_log(p, fields)
        write_csv(OUT / f"{name}.csv", rows)
        print(f"{name}: {len(rows)} steps")
    if args.kaggle:
        refresh_kaggle()


if __name__ == "__main__":
    main()
