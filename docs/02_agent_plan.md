# 02 · Agent 侧计划

## 分工

- **Agent 侧**：决定模型"看到什么、能用什么工具、有多少预算"——`agent.yaml`、prompt、skill、`eval_config.yaml`、采样参数。
- **微调侧**：改变模型本身（LoRA adapter）。
- 两边共用同一套 bundle 格式（`agent/bundles/`）和同一套本地评测（`eval/`）。微调出的 adapter 最后只是 bundle 里多一个 `adapters/main_lora/` 加一行 `adapter: main_lora`。

## Agent 是怎么工作的（单 agent 循环）

```
issue 文本 ──► Gemma 4（thinking 开） ──► 工具调用 ──► 工具结果 ──► … ──► submit_patch
                     ▲                                     │
                     └──────── 32k 上下文 + 事件压缩 ◄──────┘
预算：每题 28 次工具调用 / 8 分钟 / 单条命令 240 秒；全部任务 12 小时
```

为什么不用多 agent：所有 agent 共享同一个时钟和调用计数；子 agent 增加上下文和轮数，对照实验里没有可测的收益（见 01 §3.2）。

## 阶段 A0：复刻基线（第 1–2 天）

1. 你本人在 Kaggle 上 **Join Competition + 接受规则**（11/25 截止）。
2. `make zip B=a00_budgetfit_024` → `outputs/zips/a00_budgetfit_024.zip`（SHA-256 会打印出来）。
3. 用 `notebooks/kaggle/submit_bundle.ipynb`（CPU、无网络）提交一次，记进 `docs/submission_log.md`。
4. 目的：确认整个提交流程通畅，拿到你自己的一个基线分。预期 0.15–0.24 之间都正常（噪声）。

## 阶段 A1：可信的本地评测（第 2–4 天）

详见 `docs/04_eval_protocol.md` 和 `eval/setup_sandbox.md`。要点：

- Colab A100 上用 vLLM 起服务（31B w4a16 和 E4B 各一套）。
- 按 Kirchner 的方法搭 scorer-like 测试环境，验收标准：**参考补丁 ≥125/129 通过，空补丁 0 通过**。
- `python eval/make_splits.py` 生成 dev（~40 题，按仓库分层）/ holdout。
- a00 在 dev 上跑 2 个 seed，得到基线解决数和"自己和自己比"的噪声水平。
- 在 Kaggle 4×L4 notebook 上跑同样 ~12 题，算出 Colab → Kaggle 的时长换算系数（`eval/time_budget.py --speed-factor`）。

## 阶段 A2：改动清单（按"预期收益 / 成本"排序）

每一项都是一个新的 `agent/bundles/aNN_*` 目录，只改一处，便于归因。

| # | 改动 | 依据 | 风险 | bundle |
|---|---|---|---|---|
| 1 | **定位 skill**：第 1 次调用运行 `localize`，一次给出 top-10 候选位置，代替 3–5 次手动 grep | grep+BM25 top10 命中 74%，单 grep 30% | skill 声明语法未经官方编译器验证；一次 skill 调用也计入预算 | `a01_localize_skill`（已建） |
| 2 | **edit 后备**：prompt 规定 `old_string` 不以反引号结尾、不含 `"""`；被拒两次后用 `safe-edit` skill | 25% 的 edit_file 被拒、反复重发 | 几乎无 | 合在 a01 里 |
| 3 | 精确符号 → `get_code_neighbors`（只在找到候选函数后找调用方 / 并行实现） | 2 跳覆盖 47.9% | 多一次调用 | a02（可选） |
| 4 | 预算再调一个点：32 calls / 7 min | 25 → 50 calls 多 14 题 | 超 12 h | a03（必须过时长预估） |
| 5 | prompt：针对"issue 里没有标识符"的任务（只有 PR 标题），先 `git log -S` / 看 `CHANGELOG` | 35/128 的 issue 没有标识符 | 小 | a04（可选） |

### 定位 skill 的离线评测（`eval/bench_localize.py`，2026-11-10）

指标：参考补丁改到的源文件是否出现在候选列表前 k 个文件里（不需要模型）。对照组 grep1 = 用 issue 里第一个代码标识符 git grep，取第一个命中文件。

| 仓库（任务数） | grep1 | skill@1 | skill@3 | skill@5 | skill@10 | 说明 |
|---|---|---|---|---|---|---|
| requests + httpx (14) | 8 | 13 | 14 | 14 | 14 | 小仓库，偏容易 |
| rich (8) | 3 | 5 | 7 | 8 | 8 | 第一版只有 4/5/5/5；看了失败案例后加了词干化、去 PR 模板噪声、文件名/符号名匹配 → **有调参嫌疑** |
| fastapi (4，留出集) | 0 | 2 | 2 | 2 | 3 | 改进之后才第一次跑，没有调过 |

结论：比单次 grep 好很多，但样本只有 26 题，fastapi（最大的仓库）明显更难。prompt 里应该让 agent 读前 3 个候选，而不是只看第 1 个。
本地只下载了 26 个快照；完整 129 题的评测在 Colab 上跑（`python eval/bench_localize.py`，不需要 GPU）。

**不做的事**：多 agent 编排、温度扫描、加长 prompt、graph 语义搜索。全部有证据表明无效或有害。

### 判定规则
- dev 集 2 个 seed 的配对比较里，新版本相对 a00 **净多 ≥3 题**、且时长预估 ≤11 h，才进入 holdout 验证。
- holdout 上不比 a00 差，才花一次提交名额。

## 阶段 A3：与微调合流

- 微调出的 adapter 放进当时最好的 bundle：复制成 `aNN_<name>_lora`，加 `adapters/main_lora/` 和 `adapter: main_lora`，**其他文件一字不改**。
- 带 adapter 后必须重新测时长（KV cache 会变小、解码可能变慢）。
- 如果 SFT 让模型更快，可以再放宽预算（比如 32 calls），这是微调和 agent 侧最直接的协同点。

## 最终提交（12/2 前选 2 个）

1. 31B 主榜最佳（大概率 = 最佳 agent 配置 + 31B SFT adapter，若 adapter 无效就不带）
2. E4B 最佳（小模型奖）

## 待验证事项

- [x] `skills:` 是 skill 目录相对路径列表（HARNESS_README §2.3 已确认）
- [x] 声明 skills 后 harness 挂上 ADK `SkillToolset`（`load_skill` / `load_skill_resource` / `run_skill_script`），不用在 `tools:` 里列（README §5.3 提到这些工具由 SkillToolset 提供）
- [ ] skill 脚本执行时的工作目录和参数传递方式（`rank_files.py` 默认 `--repo /workspace`；args 怎么映射成命令行参数要在 GPU 上看一次真实调用）
- [ ] 用官方 `adk_submission.validate_directory` / `compile_submission` 编译 a01（需要 wheelhouse，在 Kaggle notebook 里做）
