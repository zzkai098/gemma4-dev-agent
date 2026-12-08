# 13. AutoDL 运行记录（E4B 微调横向对比）

机器：AutoDL 西北B区 RTX PRO 6000 Blackwell 96GB ×1，¥8.36/h；镜像 PyTorch 2.8.0 / Python 3.12 / CUDA 12.8。
SSH：密钥登录（主机和端口已从公开版本中删去；重新开机后端口可能变）。
目录：代码 `/root/autodl-tmp/gemma4-dev-agent`（GitHub 只读部署密钥 autodl-readonly），模型 `/root/autodl-tmp/models/{e4b,e4b_w4a16}`，
运行输出 `/root/autodl-tmp/runs/`，日志 `/root/autodl-tmp/logs/`，vLLM 独立环境 `/root/autodl-tmp/venv_vllm`。
授权：用户允许在全部完成或卡住 >1 小时时关机（关机前把 adapter 和评测结果下载回本地）；今晚不上传、不提交 Kaggle。
部署配置：a15（thinking 0、6 工具、a15 system prompt）——训练数据和评测都按 a15。

## 计划
| 步骤 | 内容 | 状态 |
|---|---|---|
| a | 环境 + 底座 | 进行中 |
| b | 底座离线评测（replay 320 条复现公开基线 69% / 56%；留出集） | |
| c | A5 单步编辑 SFT | |
| d | A6（A5→DPO+SFT 锚定）、A8（ORPO） | |
| e | A7（A5→单步 GRPO） | |
| — | A1（copy-fix SVD LoRA）只做离线评测 | |

## 记录
- 11/26 13:00 SSH 连通；torch 2.8+cu128 识别 sm_120；训练依赖 transformers 5.13.1 / peft 0.21.2 / trl 1.19.0 / accelerate 1.15.0。
- Kaggle 换令牌接口 429（Too Many Requests）→ 底座改从 ModelScope 下载同名官方模型
  `google/gemma-4-e4b-it-qat-q4_0-unquantized`（model.safetensors 15,882,477,468 字节）和 `google/gemma-4-e4b-it-qat-w4a16-ct`。
  待办：Kaggle 恢复后核对两边文件哈希。速度约 7 MB/s。
- 13:30 两个模型下载完（e4b 15.9 GB、e4b_w4a16 11 GB）。用真实 tokenizer 验证 parse_tool_call：渲染出的回答
  `<|tool_call>call:edit_file{filepath:<|"|>…<|"|>,new_string:…,old_string:…}<tool_call|><|tool_response>` 解析一致 ✅。
- SFT 冒烟（63 条测试样本，3 步）：loss 只算最后那次 edit_file（73/5185 token）✅；adapter 格式检查 OK。
  速度：开梯度检查点 69 s / 48 条，关掉 54 s / 48 条（快 21%，96 GB 不 OOM）→ 正式训练关掉梯度检查点。约 1.1 s / 条。
- 本地批量生成第一次卡死：4 个进程并发请求 HF datasets-server 被 429 限流，且失败后无等待重试，每个进程停在约 860 条，
  结果只在内存里 → 全丢。修复：整份 SWE-rebench（test，21,336 条）一次性下载成本地 jsonl、按 --shard 切分（分片不重复）、
  边生成边写盘、GitHub 目录树按仓库缓存（省 API 配额）、限流时等待。重启后约 4 条 / 秒。
- 时间预算：按 1.1 s / 条，A5 改成约 6000 条 a/b + 约 290 条 c、1 个 epoch（约 2 小时），给 A6 / A8 / A7 留时间。
- vLLM 在独立 venv 里安装中（下载新版 torch，aliyun 镜像较慢）。
- 14:00 vLLM 0.34.0（独立 venv，自带 torch 2.14+cu130）在 Blackwell 上加载 w4a16-ct 正常（11.9 GiB）。
  坑：`<|"|>`、`<tool_call|>` 是特殊标记，vLLM 默认 skip_special_tokens=True 会把它们去掉 → 停不下来、解析不到（第一次结果 0.9%）。已修。
- 数据：4 分片合并去重后 5068 条（a 3489 / b 1426 / c 153，2135 个仓库），抽 800 条独立核验全部通过；
  转换后 sft_train 4840、pairs_train 4687、grpo_train 3332、eval_heldout 157（留出仓库）。
  上传坑：Mac→服务器 rsync 只有约 40 KB/s → 改为 xz 压缩（280 MB→27 MB）推到 GitHub 分支 data-sft-edit，服务器用学术加速拉取，几秒完成。

### 第 b 步结果：底座离线评测（w4a16-ct，vLLM）
| replay（320 条真实调用） | 命中（含反转义） | 逐字照抄 |
|---|---|---|
| 公开基线（16 位权重） | 69.4% | 55.9% |
| 我们的底座 T=0 | 66.3% | 54.4% |
| A1 copy-fix SVD LoRA T=0 | 66.3% | 54.7% |
→ 评测流程复现了公开基线（差 1.5–3 个点，量化 vs 16 位）。**A1 没有效果**（可能 vLLM 没把 LoRA 挂到 per_layer_model_projection，或在 w4a16 上无效），不再投入。

留出集（157 条，a15 格式，读完一次文件后的下一步）：底座只有 5/157 直接 edit_file，其余：再读 69、文字/思考 50、跑命令 30、格式坏 3。
→ "现在改不改"和"改得对不对"混在一起；新增 heldout_forced（预填 `<|tool_call>call:edit_file{`）专门测抄写质量。
风险记录：A5 的数据都是"读一次就改"，可能让模型改得过早——离线评测看不出，要靠 agent 评测。

### 训练
- A5（单步编辑 SFT）：4834 条、19.1M token（计 loss 0.70M），r8 attention，lr 1e-4，1 epoch，303 步，约 16 s/步（~80 分钟），显存 95 GB。
- 夜间接力脚本 finetune/autodl/run_chain.sh（硬截止北京时间 23:30）：A5 → 评测 → A6（A5→DPO+SFT 锚定，1552 对：
  单步配对抽 1200 + E4B 真实配对 353，lr 5e-6，β 0.1）→ 评测 → A8（ORPO，同数据，lr 2e-5）→ 评测 → A7（A5→单步 GRPO，步数按剩余时间）→ 评测。

### 夜间接力结果（第一次）
- **A5 第 19/303 步 OOM 崩溃**（14:53）：关掉梯度检查点后，长样本（~10k token）显存冲到 95 GB。接力脚本因此跳过 A6 / A7，只跑了 A8。
- **A8（ORPO，底座起步，1552 对）比底座差**：
  | 指标 T=0 | 底座 | A8 |
  |---|---|---|
  | replay 命中 / 逐字照抄 | 66.6% / 54.7% | 65.0% / 53.1% |
  | heldout 直接 edit_file | 8.9% | 3.2% |
  | heldout_forced 命中 old_string | 29.3% | 12.1% |
  | heldout_forced 空改动（noop） | 8.9% | 20.4% |
  | heldout_forced reward | 0.30 | −0.21 |
  → ORPO 直接在底座上做，抄写能力和格式都变差，**弃用**。
- 16:17 接力结束后机器空转到 20:31（等待脚本没有及时提醒，浪费约 ¥35）。
- 20:31 重跑 A5：打开梯度检查点 + expandable_segments，显存约 20 GB，约 20 s/步，预计 22:15 训完，随后评测 A5 和 A8。
  A6 / A7 每个要 ≥2 小时，今晚赶不上 23:30 截止。

### A5 结果（重跑，22:16 训完，104 分钟，train_loss 0.214，loss 0.34→0.22）
| 指标 T=0 | 底座 | **A5** | A8 |
|---|---|---|---|
| replay 逐字照抄（E4B 真实调用，分布外） | 54.4% | **60.9%** | 53.1% |
| replay 命中（含反转义） | 66.3% | **67.2%** | 65.0% |
| heldout 直接 edit_file | 9.6% | **97.5%** | 3.2% |
| heldout old_string 命中 | 8.3% | **84.7%** | 1.3% |
| heldout_forced old_string 命中 | 28.7% | **83.4%** | 12.1% |
| heldout_forced 改后可解析 | 27.4% | **80.9%** | 10.8% |
| heldout_forced 和正确答案完全一致 | 2.5% | 6.4% | 1.9% |
| heldout_forced reward | 0.28 | **1.35** | −0.22 |
T=0.2 结论相同（replay 逐字 61.3%，heldout_forced 命中 80.9%）。
解读：
- 抄写能力真实提升：分布外 replay 逐字照抄 +6.5 个点（同一 prompt 前缀续写，和我们的数据格式无关）。
- 留出集提升很大，但它和训练数据同一生成方式（不同仓库），会高估。
- heldout 直接改代码 10%→97%：A5 学会了"读一次就改"。agent 里可能**改得过早**，必须做真实 agent 评测确认。
- "完全一致"只有 6%：命中了但改法和标准答案不同，属于正常（离线评测不判断改得对不对）。
→ A5 是目前最好的小模型 adapter。22:29 开始 A6（194 步，约 30 s/步，预计 00:10 训完）。

### A6 结果（A5→DPO+SFT 锚定，194 步，22:29–00:00）
训练末 rewards/accuracies 0.94、chosen +0.04 / rejected −0.39；eval_loss 0.785。
| 指标 T=0 | A5 | A6 |
|---|---|---|
| replay 逐字照抄 | 60.9% | 61.9% |
| replay 命中 | 67.2% | 65.9% |
| heldout old_string 命中 | 84.7% | 77.1% |
| heldout_forced old_string 命中 | 83.4% | 75.8% |
| heldout_forced reward | 1.35 | 1.24 |
→ replay 持平（±1 点在噪声内），留出集掉 7–8 个点。**DPO 没有在 A5 上带来提升，A5 仍是最好的。**
- 00:08 A7（A5→单步 GRPO，150 步）开始：约 64 s/步，预计 02:50 训完、03:05 出评测。第 1 步 reward −0.42（std 1.12，采样温度较高）。

### A6 为什么比 A5 差（本地逐条对比，heldout T=0）
- 逐条：A5 对 / A6 错 20 条，A6 对 / A5 错 8 条（McNemar p≈0.04）；T=0.2 是 16 vs 12（不显著）。
- A6 的失败类型：跳行 / 拼接（行都在文件里但不连续）10→15，改错一行 4→8，改错多行 2→5，没改代码 7→5。
- 恰好是训练里被当成 rejected 的错法（line_edit、skip_merge）反而变多 → DPO 的"似然位移"：chosen 和 rejected 只差一行，
  DPO 把 rejected 压下去（−0.39），chosen 几乎没升（+0.04），概率流到了别的错误抄法上。
- 另一个原因：rejected 是规则造的错，不是 A5 自己会犯的错（off-policy）。
### A9（排在 A7 之后）：A5 → DPO + SFT 锚定，rejected 换成 A5 自己的真实错误
- finetune/dpo/make_onpolicy_pairs.py：A5 在 grpo_train（训练仓库 3332 题）上每题采样 4 次（T 0.8），
  只收 edit_file + 路径对 + old_string 没唯一命中或改完解析失败的回答当 rejected，标准答案当 chosen。
  在留出集的 A5 输出上测试：157 题里 42 题有真实抄错 → 估计约 1000 对。
- 超参和 A6 完全一样（lr 5e-6、β 0.1、sft 权重 1.0、1 epoch），只换数据 → 差别可归因到数据。

### A7 结果（A5→单步 GRPO，150 步，00:14–03:22）：**奖励被钻空子，弃用**
训练 reward −0.46 → 约 −0.05，生成长度 143 → 84 token。
| 指标 T=0 | A5 | A7 |
|---|---|---|
| replay 逐字照抄 | 60.9% | 60.6% |
| heldout old_string 命中 | 84.7% | 79.6% |
| heldout 改后可解析 | 80.9% | 72.6% |
| heldout 和正确答案相似度 | 0.30 | 0.20 |
| **heldout 空改动（new_string == old_string）** | 7.0% | **43.3%** |
| heldout reward | 1.37 | 1.07 |
原因：edit_reward 里空改动只扣 0.5，但仍拿"唯一命中 +1、可解析 +0.5"，净得约 +1；真改代码抄错是 −1 → 模型学会"原样抄回去"。
修法（下次）：noop 直接 −1 / 总分清零；"唯一命中"的分只在有真实改动时给。checkpoint-25/50 未评测（省钱）。
- 03:29 A9 开始采样。

### A9 结果（A5→DPO+SFT 锚定，A5 在线采样的真实错误，2714 对，340 步，03:42–06:06）
| 指标 T=0 | A5 | A6（规则造的错） | **A9（A5 自己的错）** |
|---|---|---|---|
| replay 逐字照抄 | 60.9% | 61.9% | 61.6% |
| replay 命中 | 67.2% | 65.9% | 66.3% |
| heldout old_string 命中 | 84.7% | 77.1% | **89.2%** |
| heldout 改后可解析 | 80.9% | 73.3% | 82.2% |
| heldout 和答案相似度 | 0.30 | 0.27 | 0.29 |
| heldout 完全一致 | 6.4% | 5.7% | 3.2% |
| heldout 空改动 | 7.0% | 5.1% | 10.2% |
| heldout reward | 1.37 | 1.26 | 1.41 |
逐条配对（McNemar）A5 vs A9：heldout 命中 A9 多对 15、少对 8（p=0.21）；空改动 A9 多 9、少 4（p=0.27）；
完全一致 A5 多 5、A9 多 0（p=0.06）；replay 全部 p>0.4。T=0.2 也全部不显著。
→ **只换数据就把 A6 的退步修回来了**（A6 比 A5 差 7–8 点 → A9 持平略好），证实 A6 的问题在 off-policy 数据。
  但 A9 相对 A5 没有显著提升，且空改动略多、完全一致略少。

## 最终结论（11/27 06:15）
| 版本 | 做法 | 结论 |
|---|---|---|
| A1 | copy-fix SVD LoRA | 无效 |
| **A5** | 单步编辑 SFT | **最好之一**，replay 逐字照抄 +6.5 点（分布外，最可信） |
| A6 | A5 + DPO（规则造的 rejected） | 比 A5 差（似然位移） |
| A7 | A5 + 单步 GRPO | reward hacking：空改动 43% |
| A8 | 底座 ORPO | 比底座差 |
| **A9** | A5 + DPO（A5 自己的错） | 和 A5 持平，命中略高、空改动略多，差别不显著 |
下一步（需要用户）：a15 + A5 和 a15 + A9 的真实 agent 评测（对比 a15 底座），重点看"改得过早"和空改动；再决定上传哪个。
本地文件：outputs/autodl/{a5_edit_sft,a6_dpo,a7_grpo,a8_orpo,a9_dpo_onpolicy}（最终 adapter，r8 attention，各 18 MB）、
outputs/autodl/eval/（全部评测 json + 逐条结果）、outputs/autodl/logs/（训练日志）。服务器上还有全部 checkpoint。
- 备份：A5、A9 最终 adapter 和评测 json 推到 GitHub 分支 `adapters`。sha256：
  a5_edit_sft 598309fc…c7f990，a9_dpo_onpolicy 1aff05ed…cfc0bc。

## Agent 评测（AutoDL，11/27 10:13–10:42，打分端同款 vLLM 0.19.1 + swegemma 沙箱，FreshSWE full−issue 80 题，并发 16）
| 组 | 解决 | 无 patch | 平均调用 | 第一步动作 | edit 成功率 | 首次编辑（中位调用序号） |
|---|---|---|---|---|---|---|
| a15 底座 | **20/80** | 4 | 9.2 | run_command 47 / read_file 4 | 55% | 第 4–5 次 |
| a15 + A5 | 1/80 | 65 | 26.8 | **edit_file 51/51** | 1% | 第 1 次 |
| a15 + A9 | 1/80 | 68 | 27.6 | **edit_file 52/53** | 1% | 第 1 次 |
结果：outputs/autodl_agent/e4b_a15_a5_a9_80/（collect.csv + traces.tgz）。

### 根因
- A5 只在最后一步 edit_file 算 loss → 学到"每次说话都输出 edit_file"：第一步没读文件就凭空写 old_string；
  失败后去读文件，读完仍原样重发自己上一次的错误调用（47/51 运行在循环），撞满 28 次调用。A9 继承。
- 离线评测的题全是"刚读完文件"的那一步，测不到"该不该改"和"失败后怎么办"→ 离线 +6.5 点、agent −19 题。
- prompt / 工具格式已核对与 agent 完全一致（system 只差末尾 1 个换行），不是格式问题。

### 上限分析：抄写修好了最多能涨多少？（底座 80 条轨迹）
| 底座结局 | 运行数 |
|---|---|
| 解决，编辑全部成功 | 19 |
| 解决，有编辑失败但重试成功 | 1 |
| 失败，**编辑全部成功**（改错了 / 改错地方） | **42** |
| 失败，有编辑失败但最终改上了 | 14 |
| 失败，编辑全部失败（抄写直接导致没 patch） | 4 |
- 60 次失败里 42 次编辑都成功了 → 主要瓶颈是**定位 / 修法不对**，不是抄写。
- 抄写直接卡死的只有 4/80；另 14 次靠重试改上了（浪费调用和时间）。即使抄写 100% 修好，上限约 +2–5 题 / 80，
  落到 LB（E4B 约 3/58）大概 0–1 题，在噪声内。
- 底座编辑成功后的下一步：run_command 75（跑测试 / 验证）、edit 18、read 13、submit 1 —— 合成数据完全没有覆盖"改完之后"。
