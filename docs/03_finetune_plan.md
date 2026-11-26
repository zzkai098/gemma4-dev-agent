# 03 · 微调计划：LoRA + SFT → DPO → GRPO

## 目标（要现实）

强老师模型在这个 harness 里也只比 Gemma 31B 多 4–5 题（01 §3.5），所以 SFT 不指望"教会新本事"，而是改三件事：

| 目标 | 怎么衡量 | 现状 |
|---|---|---|
| ① 工具调用一次就对 | `tool_errors` / 任务 | edit_file 25% 被拒 |
| ② 更快 | 平均调用数、平均时长、撞时间上限的任务比例 | 31B 中位 5.2 min/题，老师 3.5–3.9 |
| ③ 定位稳定、早编辑 | 首次编辑出现在第几次调用 | prompt 硬性要求 ≤12 |

最终指标仍然是 dev / holdout 上的解决数（配对比较）和 12 h 时长预估。

## 总路线

```
F0 冒烟测试 ──► F1 采集数据 ──► F2 SFT（E4B → 31B） ──► F3 DPO ──► F4 GRPO（仅小模型，看时间）
   第2-3天         第3-8天           第6-12天              第12-17天       可选
```

**原则：先在 E4B 上把整条链路跑通，再换配置跑 31B。** E4B 在 Colab A100 上训练和评测都快得多，同时也是小模型奖的参赛模型。

## F0：Adapter 冒烟测试（最先做，不通过就不往下投入）

1. 用 `train_sft.py --max-steps 30` 在几十条样本上训一个 rank-8 adapter（E4B 和 31B 各一个）。
2. `python finetune/export/check_adapter.py <dir>`：lora_B 不能全 0，张量名前缀合理。
3. 在 Kaggle 4×L4 notebook（`notebooks/kaggle/l4_eval.ipynb`）里，按 `finetune/export/smoke_test.md`：
   - vLLM 能加载；`/v1/models` 里能看到 adapter；
   - **同一个 prompt、temperature 0，base 和 adapter 的 logprobs 必须不同**（历史上 adapter 曾被静默清零）；
   - 记录 KV cache 大小和每 token 解码速度，和不带 adapter 比较。
4. 关键未知：比赛给的是 `w4a16` 量化底座，训练时用 bf16（或 QAT 未量化）权重。**需要确认模块名和形状能对上**，否则 vLLM 会忽略 adapter 或报错。
   - 已知（来自官方 sample adapter）：张量名格式是 `base_model.model.model.language_model.layers.N.self_attn.q_proj.lora_A.weight`，
     31B 的 hidden=5376、q_proj 输出 8192。`train_sft.py` 默认用 `AutoModelForImageTextToText` 加载、只对 `language_model` 下的模块加 LoRA，
     训练后自动跑 `check_adapter.py`；名字不对可用 `--fix-prefix` 修正（已在官方 sample 上测过改名，数据字节不变）。

### 在 Kaggle 上做 F0（已准备好）
```bash
bash finetune/kaggle/build_train_wheels.sh --upload                     # 一次性：上传 peft/accelerate 离线 wheel
.venv/bin/python finetune/kaggle/make_kaggle_sft_notebook.py --push     # 4×L4 冒烟：同源检查 + 20 步训练 + vLLM 验证
```
训练底座：`gemma-4-e4b-it-qat-q4_0-unquantized`（QAT 的 bf16 权重）；推理底座：`gemma-4-e4b-it-qat-w4a16-ct`。
Kaggle 4×L4 适合 E4B 训练和所有验证；31B 训练和大规模轨迹采集放 Colab（配额每周 30 h，4×L4 双倍扣）。

## F1：SFT 数据

### 主数据：Gemma 自蒸馏（rejection sampling / RFT）
- 用当前最佳 bundle，在训练任务上每题跑 4 个 seed，温度 0.7（比提交时的 0.2 高，增加多样性）：
  `python finetune/data/collect_trajectories.py --bundle ... --split eval/splits/train.txt --seeds 1 2 3 4`
- 过滤：`python finetune/data/filter_and_score.py`，规则：resolved、零工具错误、没碰测试、调用了 submit_patch、首次编辑 ≤14、无重复调用；同一任务最多留 2 条，优先调用少、耗时短的。
- 转格式：`python finetune/data/to_chat_format.py`（Gemma 4 chat template + 原生 tool call，**保留 thinking**，只对 assistant 轮算 loss，截断到 ≈15k token）。

### 任务从哪来
- 公开 129 题：只有 4 个仓库，隐藏任务来自别的仓库 → 只拿一部分做训练，dev / holdout 不能进训练集。
- 外部 SWE 任务（`finetune/data/external_sources.md`）：SWE-Gym、SWE-smith、SWE-rebench、R2E-Gym 等，挑 Python、能在沙箱里跑测试的，转换成 swegemma 的 `tasks.jsonl + snapshots` 格式。**这一步工作量最大**，先做 50–100 个任务验证流程。
- 已有的开源 SWE-agent 轨迹数据集（如 nebius 的 SWE-agent-trajectories）工具协议不同，只能改写后少量混入，优先级低。

### 可选：开源权重老师
- Qwen3.6-27B 等开源模型通过同一 harness（OpenRouter 或自己部署）生成成功轨迹，主要学它"更快"。
- 只用 license 允许的开源权重模型；**不用 Claude / GPT 等闭源模型的输出训练**。
- 老师的 thinking 格式和 Gemma 不同，需要转换或丢掉 thinking 只保留动作（实验一下哪种好）。

### 规模和成本估计
- 31B 在 Colab A100 上约 5 min/题：300 题 × 4 seed ≈ 100 GPU 小时，太贵 → **31B 先跑 129 题公开任务的训练部分 + 少量外部任务；E4B 跑更多**。
- 解决率约 40% → 每轮大约得到 (任务数 × 4 × 0.4) 条成功轨迹，过滤后留一半左右。目标先有 300–800 条。

## F2：LoRA SFT

| | E4B | 31B |
|---|---|---|
| 配置 | `finetune/sft/configs/e4b_lora.yaml` | `finetune/sft/configs/31b_qlora.yaml` |
| 精度 | bf16 LoRA | QLoRA（nf4 加载底座） |
| rank / alpha | 16 / 32 | 16 / 32 |
| 模块 | q,k,v,o_proj（先不训 MLP，推理更快） | 同左 |
| 序列长度 | 16k | 8k（A100 40GB）/ 16k（80GB） |
| lr | 1e-4 | 5e-5 |
| 显存 | A100 40GB 够 | 40GB 很紧，需要梯度检查点；最好用 Colab Pro+ 的 80GB |

运行：`notebooks/colab/colab_sft.ipynb`（克隆本仓库 → 装依赖 → `train_sft.py --print-sample` 检查格式 → 训练 → `check_adapter.py`）。

评估（必须全部看）：
1. dev 集 2 seed 配对比较：解决数
2. `tool_errors`、平均调用数、平均时长 → `time_budget.py` 预估 12 h 是否安全
3. holdout 一次
4. 通过后才放进 bundle 提交

**过拟合风险**：公开任务只有 4 个仓库，训练集必须混入外部仓库任务，并且只看 holdout / 外部仓库上的表现。

## F3：DPO（SFT 有效之后才做）

- 偏好对：`python finetune/dpo/build_pairs.py --mode branch`——同一任务的成功轨迹和失败轨迹，找到第一次出现不同工具调用的那一步，共享前缀当 prompt，只比较那一步。序列短，适合 Colab。
- 额外负样本：重复发送被拒的调用、改测试文件、跑全量测试、超过第 14 次调用还没编辑。
- 训练：`python finetune/dpo/train_dpo.py`，在 SFT adapter 上继续训，beta 0.1，lr 5e-6。
- 注意 DPO 可能让输出变长 / 变短，必须重新测时长。

## F4：GRPO（看剩余时间，只在 E2B/E4B 上）

- 奖励：测试通过（0/1）+ 工具错误、晚编辑、改测试、超时的惩罚（`finetune/grpo/reward_env.py` 里的 `shaped_reward`）。
- 难点：每个 rollout 都是多轮工具调用 + 跑一次测试，需要 vLLM 热更新 LoRA 权重 + 并行沙箱 + TRL 的多轮环境接口。Colab 单卡上只有 E2B/E4B、短预算（≤12 次调用）现实。
- **31B 在剩下 22 天里做 GRPO 不现实**。这部分主要作为后续研究方向；已写好设计（`finetune/grpo/README.md`）和奖励函数。

## 时间表（今天 11/10，截止 12/2）

| 日期 | 微调侧 | Agent 侧 |
|---|---|---|
| 11/10–11/12 | F0 冒烟测试 | A0 提交基线，A1 搭本地评测 |
| 11/12–11/18 | F1 采集 + 过滤（E4B 为主，31B 少量） | A2 改动 #1 #2 的本地对比 |
| 11/16–11/22 | F2 E4B SFT → 评测 → 提交 | A2 其余改动 |
| 11/20–11/27 | F2 31B SFT → 评测 → 提交 | 合流 |
| 11/25 | **报名截止，必须已接受规则** | |
| 11/27–12/01 | F3 DPO（若 SFT 有效） | 最终两个提交的选择 |
| 12/02 | 截止 | |

## 风险和应对

| 风险 | 应对 |
|---|---|
| adapter 在 scorer 上被忽略 / 报错 | F0 冒烟测试；先交一个"只加了 adapter"的版本确认能出分 |
| adapter 让推理变慢导致超 12 h | 小 rank、只训 attention；提交前用 Kaggle L4 实测时长 |
| Colab 显存不够训 31B | 缩短序列到 8k；用 Colab Pro+ 80GB；或只做 E4B |
| 数据太少 / 只来自 4 个仓库 → 过拟合 | 混入外部任务；只看 holdout 和外部仓库上的结果 |
| SFT 无效 | 退回纯 agent 方案；E4B 的结果仍可冲小模型奖 |

## F0 实测结果（2026-11-12，Kaggle 4×L4，notebook zhankaizhang/g4da-sft-e4b v5）
- 环境：必须固定官方镜像（cp312 wheelhouse；默认镜像已是 py3.13），machine_shape = `NvidiaL4`。peft 0.21 需绕开 torchao 版本检查（镜像 torchao 0.10）。
- 同源：w4a16 反量化 vs qat-q4_0-unquantized cos≈0.998，vs 普通 -it ≈0.992；342 个量化线性层名字/形状全对上。
- 训练：E4B bf16 LoRA r=8，32 条 × 20 步，19 s，loss 0.84→0.31；adapter 张量名直接是官方格式，18.2 MB。
- vLLM（评分端同配置：TP4 / util 0.90 / 32k / LoRA）：**默认会在 CUDA graph 捕获时 OOM**（KV 按 15.4 GiB 分配，未扣 LoRA graph 的 4.5 GiB）。
  设 `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1` 后正常启动；adapter 改变 logprob（max |Δ| 0.038），18k token prompt 6 s 无挂起。
- **未知**：评分端是否也处理了这个 OOM。上正式 LoRA 提交前，先用一次名额提交"a00 + 小 adapter"确认不报错。

## 数据格式要点（2026-11-12，用真实 Gemma 4 模板 + 8 条 E4B 真实轨迹在本地验证）
- Gemma 4 模板的思考字段是 `reasoning` / `reasoning_content`（渲染成 `<|channel>thought\n…<channel|>`）；写成 `thinking` 会被静默丢掉。
- 渲染参数 `enable_thinking=True, preserve_thinking=True`（sft_data.TEMPLATE_KWARGS），否则只保留最后一条 user 之后的思考。
- 最后一条 user（nudge）之前、无 tool_calls 的 assistant 思考，模板本来就不渲染 → to_messages 里删掉。
- 掩码边界用最长公共前缀：工具返回后的生成提示自带 `<|channel>thought\n`；连续两条 assistant 会被并进同一 model 轮。
- ATIF trace（swegemma 0.2.11）：message 是思考摘要（event_type=thinking）或正文（final/text），observation={"content"}；
  没有 instance_id / resolved → filter_and_score.py --results-csv collect.csv 补。
- E4B 试跑（a00 配置，8 道 fastapi train 题）：0/8，单题 65–354 s，并发 6 时 8 题 5.9 min；edit_file 失败主要是 old_string not found。

## F2 第一次真实 SFT（2026-11-12，Kaggle v8）：31B 轨迹 → E4B
- 数据：31B 在 train 划分 50 题 × 2 seed 解出 28 条，过滤后 17 条，切窗（≤50k 字符、工具输出裁到 3000 字符）→ 27 条，
  共 28.7 万 token，计入 loss 8.95 万。数据集 zhankaizhang/g4da-sft-31b-r1 v2。
- 配置：r=16 / alpha 32 / attention 四个投影；seq 14336；3 epoch；累积 2；lr 1e-4 cosine；42 步，35 min（4×L4）。
- 坑：v6 logits_to_keep 张量被 accelerate 挪到 GPU0（改传 list）；v7 23k token 样本在 head_dim=512 层 O(n²) 注意力 OOM（改切窗 + GPU0 少放权重）。
- 结果：各 epoch 平均 loss 0.61 → 0.55 → 0.50；adapter 36 MB、张量名合规；vLLM（评分端配置 + CUDA graph 显存估计）加载正常，
  max |Δlogprob| 0.069，18k prompt 4 s。adapter 存于 outputs/adapters/e4b_sft_31b_r1/。
- 效果未评估：需要在 dev 划分上 E4B base vs E4B+adapter 配对跑（采集 notebook 需加 adapter 支持）。17 条数据预计提升有限。

## FreshSWE-Py 接入（2026-11-12）
- 数据集 moshegolderson/freshswe-py（663 题 / 33 仓库，比赛格式，自带每题依赖锁 + 2.6 GB 离线 wheelhouse）。
- 沙箱：每个 base 提交把锁装到 /tmp/fenv/<sha>（Python 3.13，懒加载、只装一次）+ 每个沙箱 editable 安装（hatch-vcs 生成版本文件，black 需要）。
- CPU gold 检查（finetune/kaggle/make_fresh_gold_notebook.py，不耗 GPU）：issue 划分 167 题，**参考补丁 167/167 通过、空补丁 0/167 通过**，26 个仓库。
  结果：data/freshswe/fresh_gold_check_issue.csv。
- 采集 notebook：make_collect_notebook.py --source fresh --fresh-split issue --fresh-gold-csv data/freshswe/fresh_gold_check_issue.csv
  31B 估算：每题约 7 min（并发 6）→ 167 题 × 1 seed ≈ 3.2 h 实际运行 ≈ 6.5 h 配额（L4×4 双倍）。

## Colab 单卡 L4 采集（2026-11-16）
- 生成器：`finetune/colab/make_colab_collect_notebook.py`（复用 Kaggle 采集代码；Python 3.12 venv + PyPI torch 2.10+cu128 + 官方 wheels --no-deps 覆盖）。
- 冒烟 20 题：E4B 2/20（Kaggle 同 20 题 4/20，做对的 2 题 Kaggle 也做对），8 并发 11.8 分钟；结果 MyDrive/g4da/smoke20/。
- 正式：167 题（issue）× 3 seed（0.2 / 0.7 / 0.7），16 并发（生成 ~530 tok/s，KV 17%，CPU 负载低），预计约 3 小时；MyDrive/g4da/e4b_issue_s3/。
- 坑：① Colab 的 /kaggle/input 是只读挂载 → 全部改到 /content/kg/；② 没有 cell 在运行时约 30 分钟判定闲置、回收运行时（后台 nohup 进程不算活动）→ 最后一个 cell 阻塞式盯进度，别停；
  ③ `pgrep -f` 会匹配到自身 shell；④ EXTRA 的 glob 在 Colab 会先命中 FreshSWE 的 wheelhouse → 固定为 local-eval-wheels；
  ⑤ 比赛完整数据是 22 GB 压缩包，FreshSWE 采集只需 tasks.jsonl / HARNESS_README.md / docker/*.py（`-f` 单文件下载会保留相对路径）。
- FreshSWE 全量 gold 检查：剩余 496 题 495 可用 → 合计 662 题可用，`data/freshswe/fresh_gold_check_full.csv`（--fresh-split full）。

### e4b_issue_s3 结果（2026-11-16 09:20 UTC 完成）
- 501 runs / 160.8 min，errors 0。resolved：seed1 14、seed2 18、seed3 20，共 52 条成功轨迹（10.4%）。
- 去重后 25 道题至少做对一次；其中 16 道题 3 个 seed 有对有错，可直接组 DPO 对；9 道题 3/3 全对。
- 结果在 Drive `MyDrive/g4da/e4b_issue_s3/`（collect.csv + collect/seed*/traces）。

### r3 vs base 配对评测（Colab L4，2026-11-17，run e4b_r3_vs_base80）
- 题：FreshSWE full 减 issue 的 495 题里 shuffle-seed 0 抽 80 题（22 仓库，与 r3 训练题零重合），a04 prompt，各 1 次。
- base：20/80 解决，平均 11.7 调用 / 321 s，无 patch 9，≥480 s 18。
- r3：19/80，16.0 调用 / 377 s，**无 patch 33**，≥480 s 42。每次调用耗时 r3 反而更短（24 s vs 27 s）→ 不是 LoRA 解码慢，是行为变了：探索更多、更晚 / 不改代码。
- 配对：两者都对 13，base 独有 7，r3 独有 6 → 解决数无差别，但"不改代码"翻了 3.7 倍，r1 的毛病没修好。**r3 不能用。**
- 副产品：这 495 题对 E4B base 明显更容易（25% vs issue 划分 10%）。结果 outputs/colab/e4b_r3_vs_base80/collect.csv。

### r3 失败归因（2026-11-17，13 条 r3 无 patch 轨迹，outputs/colab/e4b_r3_vs_base80/lora_nopatch_traces/）
- 训练数据本身是"早编辑"：45 个窗口首次编辑中位第 5 次调用；12 个无编辑窗口都是第二窗口（验证 / 提交段）。不是"数据里没有编辑"。
- 失败形态（可重叠）：
  1. **单次生成失控** 10/13：一条消息 10k–28k 字符、单步耗时 190–380 s，一步吃掉一半预算；其中 1 条把 edit_file 调用写进正文（`<|tool_call>…` 未被解析，疑似撞 max_output_tokens 被截断）。
  2. **同一调用死循环** 4/13：同参数调用重复 13–49 次；black_5479 是先输出 "Target: …" 文本，然后 28 次无思考的相同 grep。
  3. **编辑全部被拒** 4/13。
- 对应到数据：
  - E4B 自蒸馏轨迹的**编辑步思考中位 4,343 字符**（31B 只有约 650）→ adapter 学到"改代码前长考"，在 E4B 上放大成失控生成。
  - E4B 轨迹里有 17 个**无思考的工具调用步**（都在"文字总结之后直接 submit"处）→ 推理时出现"文本后无思考连发调用"→ 死循环。训练数据里连续相同调用 0 次，循环是退化，不是模仿。
- r4 数据改法：编辑步思考 > ~2,000 字符的轨迹不用（或只保留 31B 那种短思考）；无思考的调用步不计 loss 或删掉；保留 thinking 通道（讨论 758968：目标里没有思考会关掉思考）。
- 待确认：base 是否也有同样的长生成（3 条 base 轨迹里 1 条有 197 s 单步）→ 若有，E4B 提交可直接把 max_output_tokens / thinking_budget 调小，属于 agent 侧收益。

### A：E4B base 的长生成（2026-11-17）
- 代理指标（≥450 s 且 ≤12 次调用）：base80 7/80，issue_s3 三个 seed 11/10/16 /167（约 6–10%），这些运行几乎全挂（37 条里只解 1 条）。
- 11 条 seed1 慢运行轨迹（outputs/colab/e4b_issue_s3/base_slow_traces/）：10/11 有一步 150–250 s、消息 13k–16k 字符
  ≈ 4k token，正好撞满 thinking_budget 4096；而且多数**已经改了代码**（2–5 次编辑），是编辑前后的长考吃掉了验证 / 修正的时间。
- 对策：E4B 用 thinking_budget 2048（a07 的采样配置）。Colab notebook g4da_colab_collect_e4b_a07_vs_a04_80.ipynb：
  同 80 题跑 a07（E4B），与已有 a04 base 结果配对比较。

### B：r4 数据管线（2026-11-17）
- filter_and_score.py 加 `--max-edit-think`（编辑步思考字符上限，r4 用 2000）；stats 增加 edit_think_max / nothink_calls。
- to_chat_format.to_messages：无思考的工具调用步标 `no_loss`，sft_data.build_example 跳过它们的 loss（仍保留为上下文）。
- 试跑：issue_s3 seed1 14 条成功 → 保留 5（长考 5、格式错误 2、未 submit 2）。r3 池按新规则：E4B 14 → 4，31B 17 → 13。
  预计 r4（issue_s3 + base80 + 剩余 415 题采集后）约 60–80 条。

### A/B 全量更新（2026-11-17，661 条轨迹，outputs/colab/drive_dl_1117/）
- A：出现过 ≥120 s 单步的运行 —— base issue 23%（解决率 3% vs 其余 12%）、base80 28%（0% vs 34%）、r3 44%（9% vs 36%）。
  相关不等于因果（难题本身会想得久），用 a07（thinking 2048）同 80 题配对测因果：Colab run e4b_a07_vs_a04_80（引导 notebook
  g4da_boot_e4b_a07_vs_a04_80 从 Kaggle 私有数据集 zhankaizhang/g4da-colab-nb 取完整 notebook 执行）。
- B：编辑步思考字符 —— 成功中位 2.9k / 3.6k，带编辑的失败中位 4.5k / 5.4k、q90 10–11k。2000 太严（成功只剩 36%），
  r4 用 4000（留 ~60%）+ 首次编辑 ≤12 + 无思考调用步 no_loss。
- r4：data/trajectories/sft_r4_keep.jsonl = 54 条 / 41 题（Colab E4B issue 18、base80 11、Kaggle E4B 3、31B 22）；
  切窗后 outputs/datasets/g4da-sft-r4/train.jsonl 74 个样本，833 条 assistant 消息里 27 条 no_loss。r3 是 31 条 / 27 题。

### A 结果：E4B 上 a07（thinking 2048）vs a04（同 80 题，2026-11-17）
- a07：15/80 解决，无 patch 6，≥480 s 9，平均 287 s / 12.4 调用；a04：20/80，无 patch 9，≥480 s 18，321 s / 11.7 调用。
- 配对：a07 独有 6，a04 独有 11（符号检验 p≈0.33，不显著，但方向是变差）。
- 结论：思考预算减半确实砍掉了一半超时，但解决数没涨、反而略降 → 长考和失败的关联主要是"难题想得久"，不是长考导致失败。
  **E4B 保持 thinking 4096 / a04 配置**；a07 的提示词改动（第 10 次前必须编辑等）对 E4B 也没有帮助。
  注意 a07 和 a04 不在同一个运行时跑（不同会话），有额外噪声。
- 结果：outputs/colab/e4b_a07_vs_a04_80/collect.csv。

### r4 训练（Colab L4，2026-11-17 07:2x 开始）
- 第一次：seq 8192、24k 字符窗口 → 第 4 步 OOM（loss 位置的 logits 一次性 1.9 GB）。
- 第二次：数据重切 19k 字符（479 个窗口，可训练 390，跳过 89）、max_seq 6144、expandable_segments；越过 OOM 点，显存 21.1/22.5 GB。
  2 epoch、accum 2、r16 attention、lr 1e-4。adapter → Drive g4da/adapters/e4b_sft_r4 + Kaggle 数据集 zhankaizhang/g4da-lora-e4b-sft-r4。

### r4 训练完成（2026-11-17）
- Colab L4，exit 0，train_runtime 6922 s（1.9 h），2 epoch，195 optimizer steps（日志 78 条 loss 记录）。
- 可训练样本 390（跳过 89：多数超长 / 3 条 chat template 前缀不稳定），1.99M tokens，loss tokens 162,819。
- loss：前 10 条均值 0.758 → epoch1 末 0.600 → 最后 10 条 0.508；train_loss 0.581。无发散，grad_norm 0.5–3。
- adapter：r16 alpha32，q/k/v/o（仅 language_model），36.3 MB，264 个张量，lora_B 无全零，check_adapter OK。
- 已存 Drive `g4da/adapters/e4b_sft_r4`，Kaggle 私有数据集 `zhankaizhang/g4da-lora-e4b-sft-r4`（ready）。日志 outputs/colab/train_r4.log。
- Colab runtime 已断开释放（省 CU）。
- 下一步（需用户批准 CU）：r4 vs base 在 80 题上的配对评测（同 r3_vs_base80 notebook，换 adapter 数据集）。

### r4 vs base 配对评测（Colab L4，2026-11-17，run e4b_r4_vs_base_rest 前 80 题）
- 题：FreshSWE full − issue − 已评测 80 题 = 415 题，shuffle-seed 1 取前 80（24 仓库，与 r4 训练题零重合），a04 prompt，各 1 次。
- base：26/80，无 patch 5，≥480 s 9，11.0 调用 / 288 s。
- r4：19/80，**无 patch 21**，≥480 s 13，11.8 调用 / 268 s。
- 配对：都对 17，base 独有 9，r4 独有 2（符号检验 p≈0.065）→ **r4 比 base 差，不能用**。"不改代码"和 r3 一样暴涨（5→21），r4 的数据规则（剔长考、早编辑、no_loss）没治住。
- 剩余 335 题 base 采集继续跑（给后续数据用）。下一步：拉 r4 无 patch 轨迹看它停在哪里（主动结束 / 循环 / 被拒），再决定改 SFT 还是转 DPO。

### r4 无 patch 归因（21 条，outputs/colab/e4b_r4_vs_base_rest/tr/）
- 假完成 ~9：没有任何成功编辑就写"已修复 X"的总结然后结束（packaging_1298 只用 6 次调用 / 83 s；urllib3、black、w3lib_321、typer 是编辑被拒后照样宣布修好）。
- 长生成拖到超时 ~7（单条消息 11–17k 字符）；循环 2（litestar 同一调用 51 次、isort 38 次"再 submit 一次"）；编辑被解析器拆坏 / 被拒 ~3。
- **根因在切窗**：to_chat_format.windows() 让后面的窗口只有 system + user + 一段轮次，看不到更早的编辑。
  r4 的 479 个窗口里：60 个"以总结结尾、但窗口里没有任何 edit 调用"——等于教了 60 次"读几下代码 → 宣布修好"；
  342 个（71%）窗口里完全没有编辑——大量"只探索"的监督。r3 用的是同一切窗，同样症状（无 patch 9→33）。
- r5 要改：① 后续窗口前面加"历史摘要"（之前每步的工具调用 + 截断到 ~200 字符的结果，不计 loss），让模型看到之前已经改过什么；
  ② 结尾总结只在上下文里能看到成功编辑时才计 loss（或直接把结尾换成 a08 的 "Done"）；③ 数据量：剩余 335 题 base 采集完成后再建。

### e4b_r4_vs_base_rest 全部完成（2026-11-18）
- 495 runs，errors 0：base 415 题解 95（22.9%），r4 80 题解 19。结果 outputs/colab/e4b_r4_vs_base_rest/collect.csv；轨迹在 Drive g4da/e4b_r4_vs_base_rest/collect/。
- 跑完后 runtime 因空闲被回收（结果已全部同步到 Drive，无损失）。
- E4B base 在 FreshSWE full−issue 上累计：base80 20/80 + 本次 95/415 → 新增可用成功轨迹候选 95 条（过滤前），可用于 r5。

### r5 数据 + 训练/评测准备（2026-11-18）
- 新池：剩余 335 题 base 采集（colab_e4b_rest）过滤后 44 条；r5 = r4 的各池 + colab_rest，去掉评测 80 题（留出 15 条）→ data/trajectories/sft_r5_keep.jsonl 83 条 / 70 题（r4 54 / 41）。
- to_chat_format 新增 `--replay`（后续窗口先放更早步骤的压缩回放：工具调用参数 ≤160 字符、结果 ≤120 字符、无思考、不计 loss；预算不超过剩余空间一半且不挤掉本窗口首块；优先保留成功编辑步）和 `--mask-final`（窗口里看不到成功编辑时结尾总结不计 loss）。
- 对比（同 83 条）：无回放 643 窗口里"以总结结尾且看不到编辑"88 个都计 loss；r5 792 窗口里这类 30 个全部不计 loss，"总结 + 可见编辑"71 个计 loss；能看到成功编辑的窗口 102 → 358。
- 注意：system + user 就占 ~14k 字符（窗口 19k），约 90 个窗口 >23k 字符会被训练器按 6144 token 跳过。
- 数据集 zhankaizhang/g4da-sft-r5；Colab 一体 notebook finetune/colab/g4da_colab_r5_train_eval.ipynb（训练 2 epoch → adapter 上传 zhankaizhang/g4da-lora-e4b-sft-r5 → 同 80 题只跑 r5，与已有 base 26/80、r4 19/80 比较）。

### r5 训练完成，评测失败（2026-11-19）
- 训练：670 样本（跳过 122），2 epoch，11,660 s（3.2 h），loss 0.708 → 0.459（train_loss 0.495）。adapter 已存 Drive g4da/adapters/e4b_sft_r5 + Kaggle zhankaizhang/g4da-lora-e4b-sft-r5（ready）。日志 outputs/colab/train_r5.log。
- 一体 notebook 的评测段失败：vLLM 启动报 `ImportError: huggingface-hub>=1.5.0,<2.0 is required`——训练段装的 transformers/peft 改了同一环境的 huggingface_hub。之后空闲 30 min 被回收。
- 教训：训练和 vLLM 评测不要在同一个运行时里串；评测用新运行时。
- 重跑评测 notebook：finetune/colab/g4da_colab_collect_e4b_r5_think_80.ipynb（同 80 题：a04+r5 LoRA、a04 thinking 0、a04 thinking 1024；对照已有 base thinking 4096 26/80、r4 19/80）。
