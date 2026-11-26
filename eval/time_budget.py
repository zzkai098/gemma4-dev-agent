#!/usr/bin/env python3
"""估算一个配置在 Kaggle 4×L4 上跑完全部隐藏任务要多久（超过 12 h 整份提交报错）。

两种用法：
1) 最坏情况表（每题都跑满时间上限）:
       python eval/time_budget.py --n 120
2) 用本地评测实测的每题时长（run_local_eval.py 输出的 CSV，含 duration_seconds 列）换算:
       python eval/time_budget.py --csv outputs/eval/run.csv --speed-factor 1.30

换算系数（docs/01_prior_work.md，Ayush Thakur 的校准）:
- Kaggle 4×L4 (TP=4, 串行) ≈ 900 s / 百万 token ≈ 1110 tok/s，开 thinking 时约 8.7 s / 次模型调用
- 每题额外约 0.5 min 沙箱启动 + 收尾；整次运行固定约 15 min（vLLM 启动等）
- 本地机器比 Kaggle 快多少要自己测：在 Kaggle L4 notebook 和本地各跑同一批 ~12 题，
  speed_factor = Kaggle 每题时长 / 本地每题时长（Colab A100 大约 1.2–1.6，必须实测）
"""
from __future__ import annotations

import argparse
import csv
import statistics

OVERHEAD_MIN_PER_TASK = 0.5
FIXED_SETUP_MIN = 15
LIMIT_H = 12.0


def worst_case(cap_min: float, n: int) -> float:
    return (n * (cap_min + OVERHEAD_MIN_PER_TASK) + FIXED_SETUP_MIN) / 60


def from_csv(path: str, n: int, speed: float, cap_min: float | None) -> None:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    d = [float(r["duration_seconds"]) / 60 * speed for r in rows if r.get("duration_seconds")]
    if cap_min:
        d = [min(x, cap_min) for x in d]
    if not d:
        raise SystemExit("CSV 里没有 duration_seconds")
    mean, p90 = statistics.mean(d), sorted(d)[int(0.9 * (len(d) - 1))]
    hit_cap = sum(1 for x in d if cap_min and x >= cap_min - 1e-6)
    proj = (n * (mean + OVERHEAD_MIN_PER_TASK) + FIXED_SETUP_MIN) / 60
    # 粗略的上侧区间：按样本标准差估计 n 题总和的波动
    sd = statistics.pstdev(d)
    hi = proj + 1.645 * sd * n ** 0.5 / 60
    print(f"{len(d)} 个任务, 换算系数 {speed}: 平均 {mean:.2f} min/题, P90 {p90:.2f}, 撞上限 {hit_cap} 个")
    print(f"预计 {n} 题总时长 {proj:.2f} h（95% 单侧上界约 {hi:.2f} h）→ "
          f"{'安全' if hi <= LIMIT_H - 0.5 else '危险：降低上限或减少调用'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=120, help="隐藏任务数（约 116–120，取 120 保守）")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--speed-factor", type=float, default=1.0)
    ap.add_argument("--cap-min", type=float, default=None, help="eval_config 里的 max_time_minutes")
    a = ap.parse_args()
    if a.csv:
        from_csv(a.csv, a.n, a.speed_factor, a.cap_min)
        return
    print(f"{'上限(min)':>9} | {'全部跑满(h)':>11} | 能否放进 12h")
    for cap in (a.cap_min,) if a.cap_min else (4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0):
        h = worst_case(cap, a.n)
        print(f"{cap:>9} | {h:>11.1f} | {'可以' if h <= LIMIT_H else '只有多数任务提前结束才行'}")


if __name__ == "__main__":
    main()
