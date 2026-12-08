#!/usr/bin/env python3
"""Render every README figure from the committed CSVs in results/ (no raw logs needed).

    pip install matplotlib
    python scripts/plots/make_figures.py      # writes assets/*.png
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results", ROOT / "assets"

# Validated categorical palette (slots 1-2) + diverging poles; text never wears series color.
BLUE, ORANGE, RED, GRAY = "#2a78d6", "#eb6834", "#e34948", "#9a9993"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2,
})


def rows(name: str) -> list[dict]:
    with (RES / name).open() as f:
        return list(csv.DictReader(f))


def fnum(x: str) -> float | None:
    return float(x) if x not in ("", None) else None


def smooth(ys: list[float], k: int = 9) -> list[float]:
    out = []
    for i in range(len(ys)):
        w = ys[max(0, i - k + 1): i + 1]
        out.append(sum(w) / len(w))
    return out


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# 1 ── leaderboard timeline ───────────────────────────────────────────────────
def fig_leaderboard() -> None:
    subs = [r for r in rows("kaggle_submissions.csv") if r["bundle"] != "official"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    xs = range(len(subs))
    for i, r in zip(xs, subs):
        pub, prv = fnum(r["public"]), fnum(r["private"])
        if pub is None:
            ax.annotate("timeout", (i, 0.004), ha="center", fontsize=8, color=INK2)
            continue
        ax.plot([i - 0.14, i + 0.14], [pub, prv], color=GRID, lw=2, zorder=1)
        ax.scatter(i - 0.14, pub, s=46, color=BLUE, zorder=3, edgecolor=SURFACE, lw=1.5)
        ax.scatter(i + 0.14, prv, s=46, color=ORANGE, zorder=3, edgecolor=SURFACE, lw=1.5, marker="D")
    seen: set[str] = set()
    labels = []
    for r in subs:
        b = r["bundle"] + ("*" if r["bundle"] in seen else "")
        seen.add(r["bundle"])
        labels.append(f"{b}\n{r['model']}")
    ax.set_xticks(list(xs), labels, fontsize=8)
    fig.text(0.01, -0.03, "* identical zip resubmitted (variance check): public 0.17 → 0.13 for the same file.",
             fontsize=8.5, color=INK2)
    ax.set_ylabel("score (fraction solved)")
    ax.set_ylim(0, 0.2)
    ax.axhline(0.017, color=GRAY, lw=1, ls=":")
    ax.text(len(subs) - 0.5, 0.019, "1 task ≈ 0.017", ha="right", fontsize=8, color=INK2)
    ax.scatter([], [], color=BLUE, label="public (58 tasks)")
    ax.scatter([], [], color=ORANGE, marker="D", label="private (≈58 tasks)")
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.set_title("Every Kaggle submission: 31B (prompt/agent) vs E4B (base or LoRA)")
    save(fig, "leaderboard_timeline.png")


# 2 ── paired evaluation (win/loss) ──────────────────────────────────────────
def fig_paired() -> None:
    data = rows("paired_evals.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
    for ax, track in zip(axes, ["31B", "E4B"]):
        sub = [r for r in data if r["track"] == track][::-1]
        for i, r in enumerate(sub):
            v, b = int(r["variant_only"]), int(r["base_only"])
            ctrl = "control" in r["comparison"]
            ax.barh(i, v, color=GRAY if ctrl else BLUE, height=0.62)
            ax.barh(i, -b, color=GRAY if ctrl else RED, height=0.62)
            ax.text(v + 0.3, i, f"+{v}", va="center", fontsize=8, color=INK2)
            ax.text(-b - 0.3, i, f"−{b}", va="center", ha="right", fontsize=8, color=INK2)
        ax.set_yticks(range(len(sub)), [f"{r['comparison']}  (n={r['n_tasks']})" for r in sub], fontsize=8)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_xlim(-15, 13)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{track}: tasks only one arm solved")
    axes[0].set_xlabel("← baseline only        variant only →")
    axes[1].set_xlabel("← baseline only        variant only →")
    fig.text(0.01, -0.03, "Gray rows = the same config run twice (noise reference). "
             "No variant clears the pre-registered +5/70 bar.", fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, "paired_evals.png")


# 3 ── offline–online gap for E4B adapters ───────────────────────────────────
GAP = [  # variant, offline metric label, base, variant  (values from results/e4b_weight_variants.csv sources)
    ("A5  edit SFT", "forced old_string hit %", 28.7, 83.4),
    ("A12a span-loss SFT", "forced old_string hit %", 28.0, 80.3),
    ("A13a real-state SFT", "fail-state copy found %", 16.1, 22.3),
    ("A13b real-state DPO", "ok-state copy found %", 75.0, 80.2),
]


def fig_gap() -> None:
    agent = {r["variant"]: r for r in rows("e4b_weight_variants.csv")}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for i, (name, _lab, b, v) in enumerate(GAP[::-1]):
        key = name.split()[0]
        ab, av = int(agent[key]["agent_base"]), int(agent[key]["agent_variant"])
        for ax, (x0, x1) in ((a1, (b, v)), (a2, (ab, av))):
            ax.plot([x0, x1], [i, i], color=GRID, lw=3, zorder=1)
            ax.scatter(x0, i, s=50, color=GRAY, zorder=2, edgecolor=SURFACE, lw=1.5)
            ax.scatter(x1, i, s=60, color=BLUE if x1 >= x0 else RED, zorder=3, edgecolor=SURFACE, lw=1.5)
        a1.text(max(b, v) + 2, i, f"{v - b:+.1f}", va="center", fontsize=8, color=INK2)
        a2.text(max(ab, av) + 0.6, i, f"{av - ab:+d}", va="center", fontsize=8, color=INK2)
    a1.set_yticks(range(len(GAP)), [f"{g[0]}\n{g[1]}" for g in GAP[::-1]], fontsize=8.5)
    a1.set_xlim(0, 100)
    a1.set_xlabel("offline copy accuracy (%)  — gray = base")
    a2.set_xlim(0, 30)
    a2.set_xlabel("agent: tasks solved / 80 (same tasks, paired)")
    a1.set_title("Targeted skill (offline): large gains")
    a2.set_title("Multi-turn agent: offline gains do not predict solves")
    a1.grid(axis="y", visible=False)
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "offline_online_gap.png")


# 4 ── GRPO reward hacking ───────────────────────────────────────────────────
def fig_grpo() -> None:
    r = rows("train_curves/a7_grpo.csv")
    steps = [int(x["step"]) for x in r]
    rew = [float(x["reward"]) for x in r]
    length = [float(x["completions/mean_length"]) for x in r]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True)
    a1.plot(steps, rew, color=BLUE, alpha=0.25, lw=1)
    a1.plot(steps, smooth(rew), color=BLUE)
    a1.set_ylabel("train reward")
    a1.set_title("A7 single-step GRPO: reward goes up …")
    a2.plot(steps, length, color=ORANGE, alpha=0.25, lw=1)
    a2.plot(steps, smooth(length), color=ORANGE)
    a2.set_ylabel("completion tokens")
    a2.set_xlabel("GRPO step (8 samples × 4 prompts)")
    a2.set_title("… because the policy learns to copy old_string back unchanged")
    a2.text(0.99, 0.9, "held-out no-op edits: 7.0% → 43.3%\nexact-fix similarity: 0.30 → 0.20",
            transform=a2.transAxes, ha="right", va="top", fontsize=9, color=INK)
    fig.tight_layout()
    save(fig, "grpo_reward_hacking.png")


# 5 ── DPO likelihood displacement ───────────────────────────────────────────
def fig_dpo() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (name, title) in zip(axes, [("a6_dpo_offpolicy", "A6: rule-generated rejects (off-policy)"),
                                        ("a9_dpo_onpolicy", "A9: model's own errors as rejects (on-policy)")]):
        r = rows(f"train_curves/{name}.csv")
        ep = [float(x["epoch"]) for x in r]
        ch = smooth([float(x["rewards/chosen"]) for x in r])
        rj = smooth([float(x["rewards/rejected"]) for x in r])
        ax.plot(ep, ch, color=BLUE)
        ax.plot(ep, rj, color=ORANGE)
        ax.text(ep[-1], ch[-1], "  chosen", va="center", fontsize=8.5, color=INK2)
        ax.text(ep[-1], rj[-1], "  rejected", va="center", fontsize=8.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("epoch")
        ax.set_title(title)
    axes[0].set_ylabel("implicit reward  β·log π/π_ref")
    axes[0].plot([], [], color=BLUE, label="chosen")
    axes[0].plot([], [], color=ORANGE, label="rejected")
    axes[0].legend(loc="lower left", fontsize=8.5)
    fig.text(0.01, -0.04, "Off-policy DPO pushes rejected down while chosen barely moves; held-out copy "
             "accuracy drops 84.7 → 77.1 (McNemar p≈0.04). Swapping in on-policy rejects recovers it (89.2).",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    save(fig, "dpo_likelihood_displacement.png")


# 6 ── SFT loss curves ───────────────────────────────────────────────────────
def fig_sft() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for name, label, color in [("sft_r4", "r4 trajectory SFT (390 windows)", BLUE),
                               ("sft_r5", "r5 trajectory SFT + replay context (670)", ORANGE),
                               ("a5_edit_sft", "A5 single-step edit SFT (4,834)", "#1baf7a")]:
        r = rows(f"train_curves/{name}.csv")
        ax.plot([float(x["epoch"]) for x in r], smooth([float(x["loss"]) for x in r], 5), color=color, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss (smoothed)")
    ax.legend(fontsize=8.5)
    ax.set_title("SFT converges cleanly — the failures are behavioral, not optimization")
    fig.text(0.01, -0.04, "Loss is computed on different token spans per run (whole trajectory vs. edit call only), "
             "so levels are not comparable across runs.", fontsize=8.5, color=INK2)
    save(fig, "sft_loss.png")


if __name__ == "__main__":
    fig_leaderboard()
    fig_paired()
    fig_gap()
    fig_grpo()
    fig_dpo()
    fig_sft()
