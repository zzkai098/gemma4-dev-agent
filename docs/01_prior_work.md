# 01 · 前人做过什么：成功经验、失败经验、我的判断

> 来源：按票数排序的前 40 个公开 notebook（精读约 18 个）+ 论坛按票数排序的主要讨论帖。整理于 2026-11-10。
> 所有分数都是作者自己报告的单次结果，我没有复现。注意 public LB 噪声极大（见第 3 节）。

## 1. 公开方案的演进

| 方案 | Public | 结构 | 来源 |
|---|---|---|---|
| 官方 sample submission | ~0.06–0.08 | analyzer 子 agent + coder，带 graph 工具，无预算 | Getting Started (ryanholbrook) |
| romanrozen "LB TOP 1" | 0.12 | analyzer + coder，graph 工具，没有 eval_config | [notebook](https://www.kaggle.com/code/romanrozen/gemma-eda-baseline-for-a-start-lb-top-1) |
| yiyu0716 v19 | 0.17 | analyzer + editor，temp 1.0，7.5 min / 100 calls，带 SEARCH/REPLACE skill | 引自 hitarthjain0 |
| verracodeguacas Budget-Fit | 0.18 | **单 agent**，8 min / 28 calls / 240 s，prompt 要求第 12 次调用前编辑 | [notebook](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent) |
| flexonafft Budget-Aware v2 | 0.22 | Budget-Fit 配置 + 更好的 prompt（批量搜索、复用路径、编辑失败恢复） | [notebook](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2) |
| honghanhhh v6 | **0.24** | 同上配置，prompt 加：保护 conftest/pytest.ini、并行实现都要改、用 `git status --short && git diff` 收尾 | [notebook](https://www.kaggle.com/code/honghanhhh/gemma-4-baseline-lb-0-24) → 本仓库 `agent/bundles/a00_budgetfit_024/` |

**规律：做得越少分越高。** 0.12 → 0.24 的过程是不断删东西：删子 agent、删 graph 工具、加硬性预算、加"早编辑"规则。

## 2. 成功经验（有对照实验支持）

### 2.1 Thinking 必须开，thought summaries 也必须开
Ayush Thakur 在 129 个本地任务上的单变量消融（[讨论 746250](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250)，60 min / 50 calls）：

| 改动 | 解决 / 129 |
|---|---|
| 参考（temp 0.2, thinking 4096, summaries 开） | 48 |
| temp 0.0 / 0.4 / 1.0 | 47 / 51 / 51 |
| top_p 0.8 / 1.0 | 48 / 48 |
| thinking budget 2048 / 6144 | 50 / 48 |
| **关掉 thought summaries** | **35**（相对 51） |
| **关掉 thinking** | **23** |

→ 采样参数只影响 0–3 题（噪声范围），**不要浪费提交名额调温度**。`include_thoughts: true` 必须保留。

### 2.2 预算：调用次数比时间更要紧
- 50 → 25 calls：解决数少 14 题，中位耗时降 29%。
- 时间上限：6 min 37 题 / 10 min 46 / 15 min 54 / 60 min 51（在比 Kaggle 快的 GPU 上）。
- Kaggle 4×L4 实测：约 900 s / 百万 token，开 thinking 约 8.7 s / 次模型调用。成功的轨迹通常 40–50 次 LLM+工具调用、30–35 万 token。
- 公开最优折中：**8 min / 28 calls / 240 s / 80 turns**。有人把上限调低（v5）掉到 0.13。

### 2.3 Prompt 里真正有用的几条
1. **把 issue 当规范**：先列出 issue 里出现的函数名、类名、报错信息、状态码，代码里一字不差地用（隐藏测试会检查原文）。
2. **早编辑**：第 1–8 次调用定位阅读，第 9–12 次必须改代码；第 20 次以后只检查和提交。"只读不改永远 0 分。"
3. **并行实现都改**：sync/async、Client/AsyncClient、多个 backend、typing overloads、`__init__.py` / `__all__`。
4. **保护 diff**：scratch 文件放 `/tmp`；绝不改测试文件、`conftest.py`、`pytest.ini`；最后 `git status --short && git diff`（`git diff` 看不到未跟踪文件，但 `submit_patch` 会把它们带上）。
5. **本地测试只跑一个文件**，失败若来自缺 fixture / import 错误就忽略；不要等测试全绿才提交。

### 2.4 任务长什么样（osama133 的任务解剖 notebook）
- 64% 的修复 ≤20 行，34% ≤5 行，中位数 12 行；71% 只改 1 个源文件。
- 难点是**定位**而不是改：issue 里第一个标识符直接 grep 只有 30% 命中要改的文件；grep + BM25 融合 top5 61%、top10 74%（[hitarthjain0](https://www.kaggle.com/code/hitarthjain0/gemma-4-agent-can-grep-find-the-bug)）。
- 128 个 issue 里有 35 个**完全没有代码标识符**（只有 PR 标题 + 链接，比如 "Fixes #NNNN"）。
- fastapi 任务常常要同时改 `docs_src/` 里的示例代码。

## 3. 失败经验 / 坑

### 3.1 Public LB 噪声巨大，不要用单次分数做决定
- 同一份文件多次提交：4/6/7 题、8/12 题、7/7/9/11/13 题（[dmitriigluzdov](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-public-agent-ideas-and-evidence)）。Budget-Fit 10 次平均 10.0/58。
- 本地两次完全相同的运行，15% 的任务结果翻转（Ruijie Zhu）。
- 58 题时，一次 public 分数的 95% 区间约 ±0.08–0.11。**0.22 和 0.24 无法区分**，有人认为整个 LB 的分布用两个二项分布就能解释。

### 3.2 多 agent / 子 agent 没有收益
analyzer 子 agent：50 → 51 题（噪声内），还更慢。所有 agent 共用一个时钟和调用计数，第一阶段可能把预算用光（两阶段测试里 8 次超时有 7 次来自第一阶段）。`exit_loop` 不在工具注册表里，LoopAgent 只能等到 max_iterations。

### 3.3 Graph / embedding 工具基本没用
- 129 题里只有 21 题调用了 graph 工具，**21 次 semantic search 全部返回空**；31 次 graph 调用没有一次在首次编辑前给出正确文件。
- 原因：embedding 按 node id 存，不能对自由文本编码。
- 唯一值得试的用法（Ali Hassan）：先 grep 出**精确的符号名 / node id**，再喂给 `get_code_neighbors`，2 跳内覆盖 47.9% 的编辑位置（TF-IDF top5 只有 14.5%）。

### 3.4 换小模型会超时
12B 用 31B 的同一套配置**超过 12 小时，0 分**。小模型更少提前结束，更多跑满时间上限。任何换模型 / 加 adapter 的改动都要先测时长。

### 3.5 更强的模型也只多几题
同一 harness、25 min / 50 calls、124 个本地任务（[讨论 747168](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168)）：

| 模型 | 解决 | 中位 min/题 |
|---|---|---|
| Gemma 4 31B（两次） | 54 / 53 | 5.2 |
| DeepSeek V4 Pro | 58 | 3.5 |
| Qwen3.6-27B | 59 | 3.9 |

- Gemma 两次都没解出的 60 题里，两个老师加起来只解出 10 题；48 题谁都解不出。四次运行并集 73/123。
- 结论：瓶颈主要在 harness（32k 上下文 + 压缩、调用预算、issue 描述太简略），不是模型能力。**蒸馏强模型带来的"新能力"有限，但老师明显更快**，在 12 小时预算下速度本身就值钱。

### 3.6 工具调用格式 bug（重要，SFT 能直接针对）
- vLLM 的 gemma4 tool-call parser：`old_string` 里含 `"""`，或某个字符串参数以反引号结尾时，参数会被拆坏，ADK 报 "mandatory input parameters are not present"。
- 一支队伍 104 次运行统计：**234 次 `edit_file` 里 60 次被拒，255 次 `write_file` 里 20 次被拒**，`run_command` 0/1135。64 次被拒是原样重发上一次调用；一个 run 重发 34 次后超时。
- 被拒的调用不计入调用次数上限，但会消耗时间。

### 3.7 LoRA 的坑（按时间顺序）
1. 早期 vLLM 补丁里 Gemma4 的 decoder 层被注册两次，adapter 加载后立刻被清零 → 带 adapter 和不带分数一样。**wheelhouse v23 已修**。
2. 带 adapter 时 vLLM 按 `max_loras=8 × max_lora_rank=128` 预分配，KV cache 从 46k 掉到 7.6k token，长于 7.6k 的请求永远挂起。**已修**：scorer 现在按提交里的 adapter 数量和 rank 配置。
3. 仍有损失：LoRA 模式下 CUDA graph 被捕获两份，KV cache 约 36.4k → 27.7k（0.76×）。
4. 大 adapter（60 层 × 5 个模块）让解码慢约 38%，导致超时。→ **rank 小、模块少**。
5. 官方 sample_submission 自带的 adapter 是全零的占位文件。
6. 公开的 "Gemma 4 E2B LoRA Fine-Tuning" notebook 交的是 ΔW≈3e-6 的 adapter（等于没训），用合成任务"验证"，**没有参考价值**。
7. 论坛上有人"LoRA 能跑通但比 baseline 差"；也有人提交 adapter 后报 "Notebook Threw Exception"。

### 3.8 本地评测环境不对，分数会严重偏低
- 普通 Kaggle notebook 里**连参考补丁都只有 52/129 能通过**（fastapi 10/67），因为缺 `inline_snapshot`、`dirty_equals`、`annotated_doc`、`typing_inspection`、`pytest-httpbin` 等测试依赖，以及老版本 starlette / Pygments。
- Zbigniew Kirchner 按 `Dockerfile.sandbox` 重建 venv 后 **127/129** 通过（[讨论 751487](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751487)，notebook + wheels 数据集均为 Apache 2.0）。剩下 2 题内部矛盾。
- 并发跑多个任务时，`run_command` 是同步的，一个慢命令会卡住同进程所有任务的计时 → **一个进程只跑一个任务**。

### 3.9 平台问题
- "Notebook Threw Exception"：很多是 scorer 端 vLLM 启动超过 1200 s，同一份文件前一天能出分；依然会占掉当天名额。
- 排队 14–33 小时；有提交在排队就不能交新的。
- wheelhouse 会更新（swegemma 0.2.7 → 0.2.10/0.2.11，adk_submission 0.2.12 → 0.2.13），本地校验要跟上。

## 4. 规则相关

- **外部 LLM 生成训练数据**（[讨论 742807](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/742807)）：Kaggle 员工回复，只要遵守该模型自身的 license 条款，且提交物不与比赛规则的 license 要求冲突，就可以用。
- 闭源模型（Claude / GPT 等）的服务条款通常禁止用输出训练竞争模型 → **本项目只用开源权重模型做老师，以及 Gemma 自己的轨迹**。
- 公开任务数据可以随意用（社区共识）。

## 5. 我的判断（决定了本项目的路线）

1. **不微调的天花板大约 0.20–0.24**，论坛多人共识；Ayush Thakur："The gains will come from post training. Data curation and fine tuning should be center of research." 第 17 名则说"顶部队伍里没人靠微调拿到提升"。→ 微调是唯一能拉开差距的方向，但**目前没有人公开证明 LoRA 有效**，机会和风险都很大。
2. 微调最现实的收益不是"让模型变聪明"（强老师都只多 4–5 题），而是：
   - ① **工具调用一次就对**（消掉 25% 的 edit_file 被拒和重发）；
   - ② **更快**：更少的调用、更早编辑、更短的思考 → 同样 12 h 内能放宽每题预算；
   - ③ **稳定的定位流程**。
   这些都很适合用 **Gemma 自己的成功轨迹做 rejection-sampling SFT**（RFT / STaR）：数据在模型自己的分布内，训练稳定，没有 license 风险。
3. Agent 侧只做小而准的改动：定位 skill、edit 后备 skill、预算微调。不做多 agent、不调温度、不写长 prompt。
4. 评测纪律比任何技巧都重要：scorer-like 本地环境 + 固定 dev 集 + 配对比较 + 时长预估，过了再花提交名额。
