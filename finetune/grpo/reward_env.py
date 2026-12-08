"""Skeleton of the multi-turn GRPO reward (design in finetune/grpo/README.md).

One rollout = in a task's sandbox, the current policy follows the harness tool protocol for a full trajectory and produces a patch.
Reward = test outcome + behavior shaping:

    r = 1.0 * resolved
        - 0.1 * (tool_errors > 0)        # malformed tool calls
        - 0.1 * (first_edit_call > 14)   # first edit too late
        - 0.2 * touched_tests            # edited test files (penalized by the competition)
        - 0.05 * max(0, minutes - 5.5)   # over the ~5.5 min per-task Kaggle budget

TODO: a real rollout needs (1) vLLM serving the current LoRA weights with hot reload, (2) parallel swegemma sandboxes,
(3) a multi-turn / environment interface for TRL GRPOTrainer. On a single Colab GPU this is realistic only for E2B/E4B with short budgets (<=12 calls).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from trajectory_schema import stats  # noqa: E402


def shaped_reward(traj: dict) -> float:
    s = stats(traj)
    minutes = (traj.get("duration_seconds") or 0) / 60
    r = 1.0 if traj.get("resolved") else 0.0
    r -= 0.1 if s["tool_errors"] else 0.0
    r -= 0.1 if (s["first_edit_call"] or 99) > 14 else 0.0
    r -= 0.2 if s["touched_tests"] else 0.0
    r -= 0.05 * max(0.0, minutes - 5.5)
    return r


def rollout(task, policy_endpoint: str, bundle_dir: str) -> dict:
    """Run one trajectory in the sandbox and return the normalized trajectory. Can reuse the Evaluator logic from eval/run_local_eval.py."""
    raise NotImplementedError("GRPO rollout not implemented yet: finish SFT first and confirm it helps in local evaluation")
