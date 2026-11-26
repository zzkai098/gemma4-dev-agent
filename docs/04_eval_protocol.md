# 04 · 本地评测规范

每天只有 1 次提交，public 只有 58 题且噪声 ±0.08 以上，所以**几乎所有决定都要靠本地评测做**。

## 环境

1. 按 `eval/setup_sandbox.md` 搭 scorer-like 环境。
2. 验收：参考补丁 ≥125/129 通过；空补丁 0/129 通过。达不到就别比较 agent，先修环境。
3. 一个进程只跑一个任务（`run_command` 是同步的，并发会让计时失真）。

## 数据划分（`python eval/make_splits.py`）

| 集合 | 用途 | 大小 |
|---|---|---|
| `dev.txt` | 日常 A/B 比较 | ~40 题，按仓库分层 |
| `holdout.txt` | 决定是否花提交名额前跑一次 | 其余公开任务 |
| `train.txt` | 微调数据采集用，必须和 dev/holdout 不重叠 | 从 holdout 里再划，或用外部任务 |

公开任务只有 4 个仓库；本地分数只用于**比较自己的变体**，不能预测 LB 绝对值。

## 比较两个版本

```bash
python eval/run_local_eval.py --bundle agent/bundles/a00_budgetfit_024 --split eval/splits/dev.txt --out outputs/eval/a00_s1.csv
python eval/run_local_eval.py --bundle agent/bundles/a01_localize_skill --split eval/splits/dev.txt --out outputs/eval/a01_s1.csv
python eval/compare_runs.py outputs/eval/a00_s1.csv outputs/eval/a01_s1.csv --tasks data/competition/tasks.jsonl
```

规则：
- **每个版本至少 2 个 seed**。只看配对比较（只有 A 解决 vs 只有 B 解决），不看总分。
- 净差 ≤3 题或 McNemar p > 0.2 → 当作没区别。
- 看分层：提升集中在 ">60 行" 的大补丁任务上 → 很可能是噪声。
- 同时看 `tool_calls`、`duration_seconds`：解决数一样但更快，也是有价值的改进（可以换成更宽的预算）。

## 时长预估（每次提交前必做）

```bash
python eval/time_budget.py --csv outputs/eval/a01_s1.csv --speed-factor <实测系数> --cap-min 8
```

- 换算系数：在 Kaggle 4×L4 notebook 和本地各跑同一批 ~12 题，系数 = Kaggle 平均时长 / 本地平均时长。
- 要求 95% 单侧上界 ≤ 11.5 h。超过就降低 `max_time_minutes` 或 `max_tool_calls`。
- 加 adapter、换模型、改 thinking budget 之后都必须重新测。

## 提交纪律

- 提交前：`make validate B=...` → `make zip B=...` → 记录 SHA-256。
- 每次提交都记进 `docs/submission_log.md`（日期、bundle、SHA-256、本地 dev 结果、public 分）。
- 偶尔把同一个 bundle 再交一次，估计你自己的 LB 噪声。
- 最终选择时更相信本地多 seed 的结果，而不是最高的那次 public 分（挑最幸运的一次会在 private 上回落）。
