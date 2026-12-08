# 12. 队友指南：31B（a07 / a14）评测

## 先读
- `docs/submission_log.md`：每次提交的配置和公榜分（a07 0.17 / 0.13，a14 0.17）。
- `docs/10_public_insights_1121.md`：31B 的 4 变体评测、a07 vs a13（167 题）、a07 失败归因。结论：prompt 层面已饱和，差异都在噪声内。
- `docs/01_prior_work.md`、`docs/08`–`11`：论坛调研。
- `docs/04_eval_protocol.md`：评测规范（配对比较、噪声）。

## 配置在哪
- `agent/bundles/a07_time_fix/`：31B 基线（thinking 2048，28 calls / 8 min）。
- `agent/bundles/a14_context_pack/`：a07 + `skills/context-pack`（第 1 次调用打包定义 / 函数体 / 调用方 / 导出 / 现有测试）。
- 每个 bundle 的 `NOTES.txt` 写了改动和依据。
- 校验 + 打包：`python agent/tools/validate_bundle.py <bundle>`，`python agent/tools/build_zip.py <bundle>`。

## 怎么在 Kaggle 4×L4 上做配对评测
生成 notebook（会消耗运行者自己的 GPU 配额，约 6 h / 280 次运行）：
```bash
python finetune/kaggle/make_collect_notebook.py --source fresh --fresh-split issue \
  --bundles agent/bundles/a07_time_fix,agent/bundles/a14_context_pack \
  --model gemma-4-31b-it-qat-w4a16-ct --seeds 1 --concurrency 5 --shuffle-seed 1126 --n-tasks 70 \
  --slug <你的用户名>/g4da-eval-31b-a07-a14
```
- 挂载的数据集都是公开的：`metric/gemma-4-developer-agent-wheelhouse`、`zbigniewkirchner/gemma-4-agent-local-eval-wheels`、`zbigniewkirchner/gemma-4-agent-local-eval-pythons`、`moshegolderson/freshswe-py`；模型 `google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2`。参考 `outputs/kernels/g4da-eval-31b-a07-a13/kernel-metadata.json`。
- 题目：FreshSWE（不是比赛的 4 个仓库），`data/freshswe/splits.json` + `fresh_gold_check_*.csv`（gold 能通过的题）。
- 下载结果：`kaggle kernels output <slug> -p outputs/eval/<run>`。
- 分析：`python eval/analyze_failures.py outputs/eval/<run> a07_time_fix a14_context_pack`（需要 `data/freshswe/tasks.jsonl`，56 MB 没进仓库，`kaggle datasets download moshegolderson/freshswe-py` 里有）；配对比较 `python eval/compare_runs.py`。
- 已有结果：`outputs/eval/fresh31b_4arms/`、`outputs/eval/fresh167_a07_a13/`（collect.csv + 每题失败归因）。

## 判断标准
- 同一批题配对比较；相对 a07 净多解 ≥5 / 70 才算候选，并且要复测。a07 自己复测会翻转约 10% 的题。
- 公榜单次差 1–2 题是噪声（同一文件 0.17 / 0.13）。

## 注意
- 团队每天只有 1 次提交、同时只能 1 个排队；提交前在群里说一声。
- 比赛期间仓库是私有的（规则不允许把代码分享给队外的人）；比赛已于 2026-11-30 结束。
