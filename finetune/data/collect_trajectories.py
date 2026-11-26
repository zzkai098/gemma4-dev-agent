#!/usr/bin/env python3
"""自蒸馏数据采集：同一个 bundle、多个 seed / 更高温度，在训练任务上反复跑，保存全部轨迹。

    python finetune/data/collect_trajectories.py --bundle agent/bundles/a00_budgetfit_024 \
        --data data/competition --split eval/splits/train.txt --seeds 1 2 3 4 --temperature 0.7 \
        --out outputs/trajectories/a00

做法：为每个 seed 复制一份 bundle，只改 configs/sampling.yaml 的 temperature（和 seed，若模板支持），
然后调用 eval/run_local_eval.py。之后用 filter_and_score.py 筛选。

注意：
- 训练任务和 dev/holdout 评测任务必须分开（eval/splits/），否则本地评测会虚高。
- 公开的 129 题只有 4 个仓库；要泛化到隐藏仓库，主要靠外部任务（见 external_sources.md），
  外部任务需要先转换成 swegemma 的 tasks.jsonl + snapshots 格式。
- 31B 在 Colab A100 上约 5 min/题：4 seeds × 300 题 ≈ 100 GPU 小时，先从 E4B 和小规模开始。
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--data", default="data/competition")
    ap.add_argument("--split", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--temperature", type=float, default=0.7, help="比提交时的 0.2 高，增加轨迹多样性")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="透传给 run_local_eval.py 的参数")
    a = ap.parse_args()

    out = Path(a.out)
    for seed in a.seeds:
        tmp = out / f"bundle_seed{seed}"
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(a.bundle, tmp)
        samp = tmp / "configs" / "sampling.yaml"
        text = samp.read_text()
        text = re.sub(r"^temperature:.*$", f"temperature: {a.temperature}", text, flags=re.M)
        if "seed:" not in text:
            text += f"seed: {seed}\n"  # TODO(GPU 上验证): ADK generate_content_config 是否透传 seed 给 vLLM
        samp.write_text(text)
        cmd = [sys.executable, str(ROOT / "eval/run_local_eval.py"), "--bundle", str(tmp), "--data", a.data,
               "--split", a.split, "--out", str(out / f"seed{seed}.csv"),
               "--results-dir", str(out / f"results_seed{seed}"),
               "--save-trajectories", str(out / f"traj_seed{seed}"), *a.extra]
        print("$", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
