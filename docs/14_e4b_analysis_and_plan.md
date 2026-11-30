# 14. E4B 深度分析与微调方案（2026-11-27）

## 1. 我们自己的证据
| 来源 | 结果 |
|---|---|
| LB | a06 0.03、a15 **0.05**、a16 0.03（全部在 E4B 的 0.01–0.06 噪声带里） |
| AutoDL agent 评测（FreshSWE 80 题，打分端同款 vLLM 0.19.1） | a15 底座 20/80；+A5 1/80；+A9 1/80 |
| A5/A9 失败机理 | 只在 edit 步算 loss → 第一步就 edit（51/51），失败后重发同一调用；离线评测只测"读完之后"那一步，测不出来 |
| 底座 60 次失败的分解 | 42 次编辑全部成功但改错（定位 / 修法）；14 次编辑失败后重试改上；**4 次因抄写失败没有 patch** |
| 底座编辑成功率 | 55%（132 次 edit 里 72 次成功）；首次编辑中位第 4 次调用；编辑后 75/109 次接着跑测试 |
| A1（copy-fix SVD LoRA） | 只在 vLLM 0.34 上离线测过 → 无变化；**没在打分端的 vLLM 0.19.1 上测过** |

## 2. 讨论区的证据（截至 11/27）
| 帖子 | 关键结论 |
|---|---|
| Japan OpenData Lab 760014（1800+ 次试验，E4B） | zero-think 底座 16/114 是最强的；9 代自研系统最好 15/114；31B 蒸馏 SFT 4/20→3/20、加 DPO 1/20；同配置 10 次 11–15（SD 1.5）；pass@5 22.8% vs pass@1 12.9%；`include_thoughts: false` 让工具 JSON 错误 3→132；`max_output_tokens` 4096→2560 让编辑错误 53→121 |
| Deepak Thanam 761941（1 天前） | E4B 架构改动（fixer+reviewer、先定位、先复现、两次+评审）都不超过底座；找对文件 27–29/40，**约 40% 的 edit_file 因 old_string 不在文件里失败**；T 0 会重复同一个失败编辑；best-of-2 上限约 +2 题；没 submit 也按工作区 diff 评分 |
| Arn2011 760595 | 83 次失败里 56 次改对了文件；改坏代码 12；py_compile + 相关测试的机械检查本地 8→11（p≈0.45），LB 0.06→0.03（噪声）；copy-fix LoRA 单次 LB 0.06 = 没变化 |
| Adam Johnson（760595 评论） | ~2000 次 E4B 运行：所有权重侧改动净增约 4 题；prompt 里要求 py_compile 只有 24% 遵守 |
| Michi 753277 | QAT 版 `per_layer_model_projection` 只有标准版的 1/65 → 抄写丢字符；免训练 SVD LoRA 在 **Kaggle vLLM 0.19.1** 上 18 个抄写输入失败 15→1 |
| Marco Pereira 759848 | 该 SVD adapter 在他们的小模型提交上"约值 3 题"；**主办方至今未裁定"手工构造的 adapter"是否合规** |
| TTX / dheerajpiduru / Munal Singh（docs/11） | 轨迹 SFT（蒸馏、RFT）全部持平或更差，共同症状：空 patch 暴涨 |

## 3. 结论
1. E4B 的单次分数被噪声主导（±2–3 题 / 58）。任何改动的真实收益预计只有 0–3 题，必须用机理指标 + 配对评测判断，不能看单次 LB。
2. **整条轨迹的 SFT（蒸馏、RFT）全部失败**，包括我们上一版提议的 A11 → 不做。
3. 唯一有机理、有正面证据的权重侧目标是**抄写**（约 40% 编辑失败；QAT 张量缺陷）。上限不大：底座 80 题里直接卡死 4 题、另有 14 题浪费调用。
4. A5 失败不是因为"教抄写"错了，而是 loss 盖住了"选哪个工具"的 token（`<|tool_call>call:edit_file{…`）→ 模型学成"每次都 edit"。
   **修法：loss 只放在 old_string / new_string 的参数内容上**，不碰动作选择 token；离线必须测"第一步"和"失败后"。
5. 免训练 SVD adapter 有合规风险（未裁定）；用**训练出来的**同类 adapter（只挂 per_layer_model_projection）可以避开这个风险。

## 4. 方案：A12「只教抄写、不教动作」
| 阶段 | 内容 | 门槛（不过就停） | 费用 |
|---|---|---|---|
| 0 本地 | sft_data 支持"只在参数内容上算 loss"（loss_span：old_string / new_string 的值）；离线评测已加 first_step | 单元测试：被计 loss 的 token 解码后只包含参数值 | ¥0 |
| 1 GPU | 在 vLLM 0.19.1（venv_eval）上离线评测 底座 / A1 / A5：replay、heldout_forced、first_step | A5 的 first_step edit 率必须很高（验证门槛能抓到 A5 的病）；看 A1 在 0.19.1 上是否真的改善抄写 | 约 ¥2 |
| 2 训练 | A12a：attention r8 + span loss；A12b：per_layer_model_projection LoRA + span loss（若 0.19.1 支持）。各用约 2000 条、1 epoch | first_step edit 率 ≈ 底座；replay 逐字照抄 ≥ 底座 +3 点；heldout_forced 命中提升 | 约 ¥8 |
| 3 agent | 通过门槛的版本跑同 80 题（底座 20/80 已有） | 编辑成功率明显高于 55%；空 patch 不增加；解决数 ≥ 底座 | 约 ¥4 / 个 |
| 4 提交 | a17 = a15 + 胜出的 adapter；最终两个提交 = 31B 最佳 + E4B 最佳 | — | 1 次提交 |
总计约 ¥20–25，约 5 小时。预期：如果有效，LB 上 +0–2 题（噪声内）；风险可控（每一步都有门槛）。

## 5. 不做的事
- 整条轨迹 SFT / RFT / 蒸馏（社区全负）；多 agent 架构（Deepak、JODL 都没赢）；调长思考（zero-think 最好）；
  `include_thoughts: false` 或压 `max_output_tokens`（会暴涨工具 JSON / 编辑错误）。

## 6. 执行结果（11/27）
### 第 1 步：vLLM 0.19.1 离线评测（门槛校验）
| T=0 | 底座 | A1 copy-fix | A5 |
|---|---|---|---|
| 第一步就 edit | 0% | 0% | **95.5%** |
| replay 逐字照抄 | 54.4% | 54.4% | 60.9% |
| heldout_forced 命中 | 28.0% | 33.8% | 84.1% |
→ first_step 门槛能抓到 A5；A1 在 0.19.1 上生效但很小（forced +6 点，replay 0）。

### 第 2 步：A12 训练 + 离线
| T=0 | 底座 | A12a（attention，span loss） | A12b（per_layer_model_projection） |
|---|---|---|---|
| 第一步就 edit | 0% | 0% | 0% |
| 读完文件后直接 edit | 10.8% | 12.7% | 11.5% |
| replay 逐字照抄 / 命中 | 54.4 / 66.3 | **59.1** / 65.0 | 57.5 / 64.4 |
| heldout_forced 命中 / 可解析 / 空改动 | 28.0 / 26.8 / 11.5 | **80.3 / 75.8** / 15.9 | 68.2 / 65.6 / **28.7** |
→ A12a 过门槛（span loss 确实不改动作选择）；A12b 每项都不如 A12a 且空改动高 → 不测。

### 第 3 步：agent 评测（同 80 题，底座同批重跑）
| | 底座（本次） | 底座（上次） | A12a |
|---|---|---|---|
| 解决 | 18 | 20 | **20** |
| 无 patch | 8 | 4 | 4 |
| 第一步 | run_command 69 / read 11 | run_command 47 / read 4（51 条轨迹） | run_command 71 / read 9 |
| edit 成功率 | **53%**（116/219） | 55% | **47%**（113/241） |
| 首次 edit 中位调用 | 4 | 4–5 | 4 |
- 配对：底座 vs A12a 6 : 8（p=0.79）；两次底座之间 8 : 6（p=0.79）→ **差别和底座自身的波动一样大，A12a 中性**。
- **机理门槛没过：edit 成功率没有提高（53% → 47%）**。离线 forced 28→80 的提升没有迁移到 agent：
  agent 里的失败是"把想改成的内容写进 old_string"（sub("", …) 写成 sub(";", …)）、``→` 丢字符、凭空加 r"""、
  参数里冒出 <|"|> 被截断，以及失败后重发同一调用（底座 12 / A12a 15 次运行）。长上下文、多段读取、带着失败历史，
  和离线"刚读完一次就改"的单轮场景差别很大。
- 结论：A12a 无害（不像 A5），但也没有带来可测的收益；按门槛停在第 3 步，不提交。
结果：outputs/autodl_agent/e4b_a15_a12a_80/，adapter outputs/autodl/a12{a,b}_*。

## 7. A13 第 0 步（11/27，本地）
### 重建 agent 输入：逐 token 校验
- 轨迹每步记录了 prompt_tokens，用它校验重建的上下文。发现 A5/A12 的训练数据和 harness 真实输入有 3 处不一致：
  1. 工具描述：harness 用 ADK 把整段 docstring 变成工具说明，比我们训练数据里的一句话长约 365 token
     （真实 JSON 用 ADK 自己的转换代码生成：finetune/data/harness/a15_tools.json）；
  2. ADK 自动加身份句 `You are an agent. Your internal name is "swe_agent".`（\n\n 接在 system 后）；
  3. 每步调用工具前，模型会写一段文字，它作为 **reasoning（思考通道）** 留在历史里；合成数据里是空的。
- 三处都按 harness 处理后：83% 的状态和记录逐 token 一致（只差 1 个 token，疑似 vLLM 多加 BOS）；
  其余是事件压缩后的状态（重建比记录长约 1 万 token）→ 丢掉。
- 这三处很可能是"离线提升迁移不到 agent"的原因之一。

### 数据与评测
- finetune/data/build_a13.py：失败的 edit → chosen = 之后同一块的成功编辑（相似度 ≥0.6），或自动修正
  （old_string = 读过文本里相似度 ≥0.9 的真实块；new_string 用字符级三方合并：抄写纠正 + 模型意图，冲突就丢）。
  试跑（评测题轨迹，只看产出）：每次运行约 31 对（修正 73、之后成功 21），丢掉：压缩 98、找不到可靠答案 116。
- finetune/eval/agent_state_eval.py + data/a13/eval_states.jsonl：479 个真实 agent 编辑状态（成功 268 / 失败 211，
  其中 60 个是重发失败），从 `call:edit_file{` 接着生成参数。评分自检（用原始参数）：成功状态 found 76%，失败 13%。

## 8. A13 执行结果（11/27–28，AutoDL 4090）

**数据**：360 道非评测题 × (base, A12a) 收集 720 条轨迹（80 min）→ 252 个纠错对（later_ok 62 / repaired 190；fidelity 不合格丢 227，无 chosen 433），227 训练 / 25 验证；A13a 再混 1000 条 A12 合成样本。

**agent-state 评测（T=0，从 `call:edit_file{` 续写）**

| 模型 | fail 状态 found（211） | ok 状态 found（268） | first_step edit |
|---|---|---|---|
| base | 16.1% | 75.0% | 0% |
| A12a | 16.6% | 79.5% | — |
| A13a（真实状态 SFT） | **22.3%** | 75.4% | 0% |
| A13b（A12a + DPO） | 17.5% | 80.2% | 0% |

A13b 的 DPO 训练集 / 验证集偏好准确率 → 1.0，但生成几乎不变（同 A6：偏好学到了，采样分布没动）。A13a 过门槛，跑 agent 评测。

**agent 评测（80 题，同机同批配对）**：base **19/80**，A13a **11/80**（只 A13a 对 3，只 base 对 11）。

| | base | A13a |
|---|---|---|
| edit 调用数 | 187 | 284 |
| edit 成功率 | 58.3% | **31.7%** |
| 缺参数错误（`mandatory input parameters are not present`） | 10 | **92** |
| 重复失败调用 | 17 | 77 |
| 没有任何成功 edit 的题 | 6 | 21 |

**原因**：A13a 在自由生成时把参数写成 `new_string="…",old_string="…"`（JSON/kwargs 风格）而不是 Gemma 的 `new_string:<|"|>…<|"|>`，vLLM gemma4 parser 把整段解析成一个乱键 → 缺参数 → 模型反复重发。loss_span 只覆盖参数值，key 和定界符 token 不在 loss 里，模型在这些位置的分布被间接带偏；agent-state 评测用的 `parse_tool_call` 比 vLLM parser 宽松，所以 format_ok 99% 没暴露这个问题。

**结论**：
- 抄写准确率的离线 / 状态级提升（+6 pt）被格式退化完全抵消，agent 分数 −8。E4B 提交维持 **a15（base，无 adapter）**。
- 任何后续 adapter 的评测必须用 **vLLM 的 gemma4 tool parser** 判格式（而不是自写 parser），并把 key/定界符 token 纳入 loss（或只把定界符外的 key 设成 no-loss 但加格式惩罚）。
- 产物：`outputs/autodl/a13a_realstate_sft`（sha256 de18b5fe…438a0b8a）、`a13b_realstate_dpo`（f144bb6a…12453166）、`outputs/autodl/eval/as_p6*.json`、`outputs/autodl_agent/{e4b_a15_a13a_80,a13_collect360}`、`data/a13/`。

**A13b agent 评测（11/28 补跑，RTX PRO 6000，80 题同机配对）**：base **19/80**，A13b **20/80**（只 A13b 对 6，只 base 对 5 → 噪声）。
格式没坏（缺参数 4 vs base 9），但 edit 成功率 60.9% → **40.9%**，重复失败调用 25 → 65，没有成功 edit 的题 6 → 11：和 A12a 一样"分数持平、edit 更差"。
→ 所有 A12/A13 变体都没有可信的 agent 提升，E4B 提交维持 a15。产物：`outputs/autodl_agent/e4b_a15_a13b_80`。

**A13b × agent 组合（11/28，同机 80 题配对；第一次 320 runs 因 vLLM API 进程 8 min 时无故退出作废，重跑 3 组 + 服务监控，内存无压力）**

| 组合 | 解决 | vs base | edit 成功率 | 重复失败 | 无成功 edit 的题 |
|---|---|---|---|---|---|
| base + a15 | **22/80** | — | 54% | 16 | 7 |
| A13b + a16（行号替换兜底） | 21/80 | +5/−6 | 57% | 31 | 11 |
| A13b + a18（精简 prompt：old_string 1–3 行、改前重读、失败不重发） | 14/80 | +2/−10 | 58% | 32 | 7 |

- a18 把 A13b 的 edit 成功率从 41% 拉回 58%，但解决数反而掉到 14：短 old_string 让改动更碎、更容易漏改，"抄对"不等于"修对"。
- a16 的 skill 被调用 36 次只成功 6 次，和 a15 + A13b（20/80）一样在噪声内。
- 结论不变：E4B 没有可信优于 base a15 的组合。产物：`outputs/autodl_agent/e4b_a18_a16_80`。

## 9. a20（a15 + 官方采样 T 1.0 / top_k 64）配对评测（11/29，Kaggle 4×L4，`outputs/eval/fresh80_e4b_a15_a20/`）
80 道 FreshSWE issue 题（shuffle-seed 1126），每组跑 2 次，共 320 次运行，0 报错。

| arm | 第 1 次 | 第 2 次 | 合计 | 平均调用数 | 平均时长 | 无补丁 |
|---|---|---|---|---|---|---|
| a15（T 0.2） | 9 | 10 | 19 | 9.0 | 137 s | 5 / 6 |
| a20（T 1.0） | 6 | 13 | 19 | 8.7 | 131 s | 11 / 9 |

- 配对比较：第 1 次净 −3，第 2 次净 +3，两次方向相反，合计完全打平。
- a20 自己两次之间就差 7 题（6 对 13）。T 1.0 让 E4B 的方差明显变大，无补丁的题也更多。
- **结论：a20 不采用。** E4B 最终用 a15 或 a17（公榜都是 0.05）。
