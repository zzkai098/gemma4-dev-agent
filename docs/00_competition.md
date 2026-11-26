# 00 · 比赛说明：Google – The Gemma 4 Developer Agent Competition

> 链接：https://www.kaggle.com/competitions/gemma-4-developer-agent
> 论文赛道：https://www.kaggle.com/competitions/gemma-4-developer-agent-paper（截止 11/12，已来不及，不考虑）
> 整理日期：2026-11-10

## 一句话

用**官方固定的 Gemma 4 量化模型**，通过 prompt / skill / 子 agent / **LoRA adapter** 组装一个自动修 bug 的 coding agent。提交的是"agent 配置"（zip），不是预测结果。Kaggle 在 4×L4 上跑你的 agent 修约 120 个真实 Python 仓库的 issue，用隐藏测试判对错。

## 任务与评分

- 每个任务 = 一个开源 Python 项目某个 issue 的文本 + 修复前那一刻的仓库快照（SWE-bench 风格）。
- agent 在 `/workspace` 里改代码，harness 把工作区转成 `git diff`，套到干净的仓库上跑该 issue 的隐藏测试。
- **所有隐藏测试全过才得 1 分**，没有部分分；空 diff 直接 0 分。
- 总分 = 解决率。约 116–120 个隐藏任务；public LB **恰好 58 题**（1 题 ≈ 0.017），private 是另一半。
- 公开给我们开发用的 129 个任务（`tasks.jsonl`，带参考补丁）来自 4 个仓库：fastapi 67、rich 48、requests 13、httpx 1。**隐藏任务来自其他仓库**。

## 时间与算力限制（最关键）

- 所有任务必须在 **12 小时内跑完**（含沙箱启动，不含打分），机器是 4×L4（96 GB 显存），超时整份提交报错，0 分。
- 每题预算由你在 `eval_config.yaml` 里设：`timeout_seconds`（单条命令）、`max_tool_calls`、`max_time_minutes`、`max_turns`。不写的话 harness 默认 60 min / 题，必然超时。
- 经验换算：12 h ÷ 120 题 ≈ 6 min/题，扣掉每题约 0.5 min 的启动和收尾，再扣约 15 min 的 vLLM 启动 → **每题平均约 5.5 min**。8 min 上限能跑完是因为大部分题会提前提交或撞到调用次数上限。

## 可用模型

| 名称 | 说明 |
|---|---|
| `gemma-4-31b-it-qat-w4a16-ct` | 主力，公开高分方案都用它 |
| `gemma-4-12b-it-qat-w4a16-ct` | 用 31B 的配置会超 12 h；本地只解 3–4/31 题（31B 9–11） |
| `gemma-4-e4b-it-qat-w4a16-ct` | 小模型奖资格 |
| `gemma-4-e2b-it-qat-w4a16-ct` | 小模型奖资格 |

- 一个提交里**所有 agent / 子 agent 必须用同一个底座**。
- 可以带一个或多个 PEFT LoRA（`.safetensors`），不同 agent 可以挂不同 adapter。
- 服务端：vLLM 0.19.1（打过补丁），`tool_call_parser=gemma4`、`reasoning_parser=gemma4`，`max_model_len=32768`，TP=4，`gpu_memory_utilization=0.90`（HARNESS_README；论坛有人测到 0.80，以 README 为准，本地两个都试）。

## 提交格式（submission.zip）

```
submission.zip
├── agent.yaml              # 必需，根目录，ADK Agent Config
├── eval_config.yaml        # 强烈建议：每题预算
├── configs/sampling.yaml   # generate_content_config，用 !include 引入
├── prompts/system.md       # instruction，用 !include 引入
├── sub_agents/*.yaml       # 可选：子 agent / AgentTool
├── adapters/<name>/        # 可选：adapter_config.json + adapter_model.safetensors
└── skills/<name>/          # 可选：SKILL.md（frontmatter 里 name 必须等于目录名）+ scripts/ + resources/
```

硬性规则：恰好一个根配置（`agent.yaml` / `agent.yml` / `root_agent.yaml` / `root_agent.yml`）；扩展名只能是 `.yaml .yml .md .txt .py .json .safetensors`；解压后 < 3 GiB；不允许符号链接或 `../` 路径逃逸；**不能写自定义 Python 工具或 callback**，但 skill 可以带 `.py` 脚本，由 agent 通过 `run_skill_script` 在沙箱里执行（耗时计入预算）。

本仓库的 `agent/tools/validate_bundle.py` 实现了以上检查。

## Harness 提供的工具

| 工具 | 作用 |
|---|---|
| `run_command(command)` | 在 `/workspace` 里执行 bash |
| `read_file(filepath, start_line, end_line)` | 读文件（1 起始、闭区间） |
| `edit_file(filepath, old_string, new_string, allow_multiple)` | 字符串替换 |
| `write_file(filepath, content)` | 新建 / 覆盖文件 |
| `get_status()` | 查看预算消耗和 patch 状态 |
| `submit_patch()` | `git add -N .` + `git diff HEAD`，提交后 agent 循环结束 |
| `get_code_neighbors` / `search_similar_code` / `get_code_subgraph` | 预计算代码图和 embedding 上的检索（实测基本没用，见 01） |
| `run_skill_script` / `load_skill_resource` | 声明了 skills 时可用 |

## 时间线

| 日期 (UTC 23:59) | 事件 |
|---|---|
| 2026-09-23 | 开始 |
| 2026-11-12 | 论文赛道截止（可选） |
| **2026-11-25** | **报名 + 接受规则截止；组队截止** |
| **2026-12-02** | **最终提交截止** |

提交限制：**每天 1 次**；同时只能有 1 个提交在排队（上一个没跑完就不能交新的）；排队时间 14–33 小时不等 → 从现在到截止大约只剩 15–20 次提交机会。最终选 2 个提交计 private 分。

## 奖金

- 主赛道：$37k / $18k / $10k
- 小模型奖 $10k：用 E2B 或 E4B 的最高 private 分（必须是两个最终提交之一）
- 论文奖 $35k（单独赛道）

## 当前排行榜（2026-11-10）

第 1 名 Yurnero 0.29；之后 0.24 有十几支队伍并列（公开 notebook 的分数就是 0.24）；0.22 一大片。参赛队伍 5334 支。

## HARNESS_README 要点（官方 harness 说明，已读，2026-11-10）

文件在 `data/competition/HARNESS_README.md`。和写 agent / 做微调直接相关的部分：

**提交编译**
- `agent.yaml` 由沙箱化的 YAML 编译器编译，不执行任何参赛者 Python；`skills:` 是 skill 目录的相对路径列表（已确认）。
- instruction 会经过 ADK 的 session state 模板替换：可用 `{problem_description}`、`{hints}`；**其他 `{xxx}` 会出错**（校验器已加检查）。
- `generate_content_config` 允许：temperature / top_p / top_k / max_output_tokens（≤32768）/ seed / thinking_config 等。
  用 vLLM 时用 `thinking_budget` + `include_thoughts: true`，不要用 `thinking_level`。
- LoRA：`max_lora_rank` ≤ 128；scorer 按提交里实际的 adapter 数量和最大 rank 配置 vLLM。

**Scorer 的 vLLM 参数**：TP=4、`gpu_memory_utilization=0.90`、`max_model_len=32768`、`tool_call_parser=gemma4`、`reasoning_parser=gemma4`。

**每个任务的流程**：容器 A（agent）→ 取 patch → 容器 B（干净环境里套 patch + test_patch 跑 pytest）。
- 容器：**离线、4 GiB 内存、2 vCPU**；Python 3.13（Docker 镜像）。
- 容器启动不计入每题的时间预算，但计入 12 小时总时长。
- agent 收到的第一条消息包含：仓库名 + issue 文本、hints（公开 129 题全部为空）、预算、环境规则（命令超时、输出 5000 字符、read_file 每次 150 行 / 1 万字符）、标准指令、（声明了 graph 工具时）graph 工具说明、`/workspace` 目录树（最多 200 项）。
- `/workspace/pytest.ini` 和 `conftest.py` 是 harness 写的、已提交进 baseline，**不要改**。

**工具细节**
- `submit_patch` 和 `get_status` **不计入**工具调用次数；调用 `submit_patch` 后本轮结束即退出循环。
- 剩余 ≤10 次调用时，每个工具返回都会带 `budget_warning`。
- 模型某一轮没调工具也没提交时，harness 会发"继续"提示，连续 3 次没有工具调用就结束。
- `edit_file` 有三级匹配（精确 → 忽略首尾空白逐行匹配并自动缩进 → 宽松正则），所以被拒多半是**参数解析坏了**，而不是匹配不上。
- `run_command` 超时只返回错误，不结束会话。

**打分细节**
- 不管有没有调用 `submit_patch`，结束时工作区的 diff 都会被收走并打分。
- patch 里改测试文件（`test_*.py`、`*_test.py`、`tests/` 下的 .py）或运行配置（`conftest.py`、`pytest.ini`、**`pyproject.toml`、`setup.cfg`、`tox.ini`**、`*.pth` 等）的部分**会被直接丢弃**。如果修复确实需要改 pyproject.toml（比如加依赖声明），这部分改动不会生效。
- 判定：pytest 退出码 0，且 JUnit 报告里所有 FAIL_TO_PASS / PASS_TO_PASS 测试都**明确通过（不能是 skip）**。
- patch 套用有 4 轮容错（git apply 各种参数 → patch -p1/-p0），格式小问题不致命。

**本地工具**
- 官方 CLI：`swegemma eval --tasks ... --snapshots-dir ... --submission-dir ... --results-dir ... --sandbox subprocess --task-ids ...`
- 结果目录里有 `traces/trace_<id>.json`（ATIF 格式的完整轨迹：思考、工具调用、token 用量）→ 微调数据直接从这里取。

## 数据（已下载到 data/competition/）

- `tasks.jsonl`：129 题，字段 `instance_id, repo, base_commit, patch, test_patch, problem_statement, hints_text, created_at`；`hints_text` 全部为空；issue 文本中位数 418 字符。
- `snapshots/`：每题一个仓库 tgz（含 git 历史），共 21.5 GB（fastapi 16.5 GB、rich 4.5 GB、requests 0.5 GB）。本地只下载了做定位评测用的少量快照；完整数据在 Colab / Kaggle 上用。
- `graphs/`、`embeddings/`（0.9 GB）、`wheels/`（28 MB）：只在 GPU 端需要。
- `sample_submission/`：官方示例。注意它的 adapter 是全零占位（lora_B=0）；它的张量名格式是 `base_model.model.model.language_model.layers.N...`，**我们训练的 adapter 必须是同样的名字**（`check_adapter.py` 会检查，可用 `--fix-prefix` 修正）。
