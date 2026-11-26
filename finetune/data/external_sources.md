# 外部任务和数据来源

公开的 129 个任务只有 4 个仓库，隐藏任务来自其他仓库。想让 SFT 泛化，必须有更多仓库的任务。
下面的来源都需要你自己核对 license 和当前可用性（我没有在本次调研中逐一下载验证）。

## 可执行的任务（能在沙箱里跑测试 → 能做 rejection sampling 和 GRPO）

| 名称 | 内容 | 用法 |
|---|---|---|
| SWE-Gym | 真实 GitHub Python 仓库的 issue + 可执行环境 | 首选：格式和 SWE-bench 接近 |
| SWE-smith | 程序化合成的 bug 任务，仓库多、数量大 | 用来扩充仓库多样性 |
| SWE-rebench（Nebius） | 持续从 GitHub 收集、去污染的任务 | 和隐藏任务分布可能更接近 |
| R2E-Gym | 由提交历史生成的可执行任务 | 备选 |
| SWE-bench / SWE-bench Verified | 经典基准 | **只做评测参考，不要拿来训练**（太常见，且可能和隐藏任务仓库重叠） |

转换要求：每个任务要变成 swegemma 能读的 `tasks.jsonl` 一行（instance_id、repo、base_commit、problem_statement、测试命令 / FAIL_TO_PASS / PASS_TO_PASS 等，具体字段以 `HARNESS_README.md` 和公开 `tasks.jsonl` 为准）+ 对应的仓库快照。
TODO：接受规则、拿到 `tasks.jsonl` 后，写 `finetune/data/convert_external.py`。先转 50–100 个任务验证流程。

## 现成的轨迹（工具协议不同，只能改写后少量使用）

| 名称 | 说明 |
|---|---|
| nebius/SWE-agent-trajectories | SWE-agent 风格的轨迹，带是否解决的标签 |
| SWE-Gym 官方轨迹 | OpenHands 风格 |

改写时要把工具名 / 参数映射到本比赛的 `run_command / read_file / edit_file / write_file / submit_patch`，并去掉无法映射的步骤。优先级低于自蒸馏。

## 防止数据泄漏

- dev / holdout 任务绝不能进入训练集。
- 隐藏任务的仓库未知；不要从网上找"可能的隐藏任务"去训练，这既违背比赛精神，也可能违反规则。
- 外部 LLM：只用开源权重模型，遵守其 license；不用 Claude / GPT 等闭源模型的输出训练。
