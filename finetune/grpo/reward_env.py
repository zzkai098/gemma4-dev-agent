"""GRPO 的奖励函数骨架（设计见 finetune/grpo/README.md）。

一个 rollout = 在某个任务的沙箱里，让当前策略按 harness 的工具协议走完一整条轨迹，得到 patch。
奖励 = 测试结果 + 行为塑形：

    r = 1.0 * resolved
        - 0.1 * (tool_errors > 0)        # 工具调用格式错误
        - 0.1 * (first_edit_call > 14)   # 编辑太晚
        - 0.2 * touched_tests            # 改测试文件（比赛里直接判负）
        - 0.05 * max(0, minutes - 5.5)   # 超出 Kaggle 每题约 5.5 min 的预算

TODO：真正的 rollout 需要（1）vLLM 服务当前 LoRA 权重并能热更新，（2）swegemma 沙箱并行执行，
（3）TRL GRPOTrainer 的多轮 / 环境接口。Colab 单卡上只对 E2B/E4B、短预算（≤12 次调用）现实。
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
    """在沙箱里跑一条轨迹并返回规范化轨迹。可复用 eval/run_local_eval.py 的 Evaluator 逻辑。"""
    raise NotImplementedError("GRPO rollout 尚未实现：先完成 SFT，并确认 SFT 在本地评测上有效")
