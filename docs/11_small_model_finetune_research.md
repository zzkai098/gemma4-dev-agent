# 11. E4B 小模型微调调研（2026-11-26）

## A. 比赛讨论区（Kaggle）

### 负面证据：LoRA 微调没人公开证明能赢过底座
| 来源 | 模型 | 做法 | 结果 |
|---|---|---|---|
| Japan OpenData Lab（760014） | E4B | 31B 蒸馏 SFT / DPO | SFT 4/20 → 3/20，DPO 1/20，都输给底座 |
| dheerajpiduru | E4B | 31B 轨迹 LoRA | 验证损失 0.49→0.35，但 held-out 3/87 vs 底座 6/87；空 patch 4→56 |
| TTX（750961） | E4B | 170 条老师轨迹，r16 attn+MLP，lr 1e-4，4 epoch | 训练集 2/4→1/4，开发集 1/8→1/8 |
| Munal Singh（751596） | 31B | 314～2000 条老师轨迹 / 自己的成功轨迹 RFT | 98 题上 31–37 vs 底座 38，全部持平或更差 |
| 我们 r3 / r4 | E4B | 自蒸馏 + 31B 轨迹 SFT | 19/80 vs 20/80；19/80 vs 26/80（空 patch 5→21） |
| KochiyaSanaeNya | 31B | LoRA | 定位更快，但空 patch 7→231 |

共同症状：SFT 后模型"读完就宣布修好、不改代码"，空 patch 暴涨。

### LoRA 推理开销
- A100 上开 LoRA 吞吐降 22–25%（Fan Luo，760309）；B 矩阵全零的 adapter 在 129 题上 50 vs 57（单次）。4×L4 上降 10–15%（Ankith Savio）。
- 零权重 LoRA 连交 5 次都是 0.15（759514）。→ adapter 至少要多赢 2–4 题才能抵消变慢。

### E4B 失败方式（多家一致）
- 找到正确文件：60–70%（Deepak Thanam 27–29/40；Arn2011 56/83 的失败改的是正确文件）。
- **约 40% 的 edit_file 因 old_string 不在文件里失败**（Deepak Thanam），我们自己的数据：失败轨迹 43% / 成功 11%。
- 改出语法错误：12/83 失败（Arn2011）；很早就提交（中位 91 s / 11 次调用）。
- pass@1 13%，oracle pass@2 16.7% → best-of-2 上限只有 +2 题。

### 关键发现：E4B QAT 版的"抄写 bug"（753277，michi883）
- QAT 版的 `per_layer_model_proj.weight` 只有标准版的 1/65，后面的 RMSNorm 补不回来 → 抄文本时丢词尾 "s"（directs → direct），正好打坏 edit_file 的精确匹配。
- 修法 1：张量 ×2（llama.cpp 上验证：词 268→1、复数 274→1、代码块 368→15 次失败）。
- 修法 2：**免训练的 rank-128 SVD LoRA**（只挂这一个模块），在 Kaggle vLLM 0.19.1 + w4a16-ct 上验证：18 个抄写输入失败 15→1。adapter：Kaggle 数据集 `michi883/ple-proj-svd-r128`；代码 github.com/michi883/gemma-copying-tensor-fix（Apache-2.0）。
- 7 道手工编程题 1/7 → 5/7（llama.cpp，p=0.125）。
- 公榜：Marco Pereira 说值"约 3 题"（759848，在等主办方裁定手工 adapter 是否合规）；Arn2011 单次 0.06 = 没变化。主办方**尚未裁定**。
- Özgün Genç（758821）用权重编辑修转义错误：转义错误减少，解题数没变。

### 可用的公开评测资源
- `ozgung/g4-weight-edit-replay`：**320 条 held-out 的 E4B edit_file 调用（含 prompt 和文件状态）** → 不跑 agent 就能离线测"old_string 写对率"。
- `ozgung/g4-oodc`：186 道离线 Python 修 bug 任务（148 个仓库，含快照和 wheels，SWE-rebench 来源）。
- 公开 129 题里只有 72–95 题本地可评分（inline_snapshot / dirty_equals / httpbin 缺失）。

## B. 论文

- **SWE-Gym / SWE-smith / SWE-Lego / SWE-Protégé**：小模型 SWE agent 的成功案例都是**全参数** SFT（拒绝采样，几千条轨迹）；SWE-Protégé 报告 LoRA/QLoRA 不如全参。比赛只允许 LoRA。
- **Agentic-DPO（arXiv 2607.10601）**：在老师/正确轨迹的每个状态上，用学生采样 4 个候选动作，去掉无效和等价的，**取学生自己概率最高的错误动作当负例**；DPO + SFT 锚定项；先 SFT 热身。Qwen3.5-9B τ-bench：SFT 21.7% → 41.4%（≈ GRPO 40.0%，成本 1.6× vs 13.6×）。
- **分叉点偏好学习（arXiv 2606.23112）**：161 对 DPO，tau2-bench +5%（相对 +16.8% 含编排）；16 组配置里最好的 checkpoint 指标是 **chosen reward 为正**（chosen 概率没被压低）。
- HPL（ICLR 2026）：步级 DPO 有效但噪声大、数据效率低。
- HF 社区 E4B tool-call 微调（roshangrewal）：试过 DPO，因 PEFT 梯度问题放弃。

## C. 结论
1. 整条轨迹的 SFT（包括蒸馏和 RFT）在这个比赛里证据全是负的，不值得再投。
2. E4B 最确定的缺陷是**抄写**，而且有机理（一个张量）。对症的两条路：免训练 SVD 修复；或者用步级偏好训练专门教"照抄"（我们的 old_string 配对）。
3. 步级 DPO 的做法要升级：加 SFT 锚定项（防 chosen 概率被压低）；负例最好来自模型自己当前的采样（on-policy）；按 chosen reward 为正挑 checkpoint。
4. 本地评测必须配对、多次；离线 replay 集可以先便宜地筛一遍。
