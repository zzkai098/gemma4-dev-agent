# 公开信息复查（2026-11-21）

notebook 下载在 outputs/public_nb_1121/。

## 新事实
- **小模型榜**（Ryan Holbrook 官方 notebook 输出，outputs/public_nb_1121/smlb/leaderboard.csv）：第 1 名 0.12（2 队），0.10 有 31 队，0.08 有 163 队；我们 0.03，排 1126/1338。
- **E4B 蒸馏又一个负例**（dheerajpiduru）：31B 的 v7 harness 在 E4B 上公榜 0.05–0.08，31B 0.20。
  - 31B→E4B LoRA 后验证损失 0.49→0.35，但 29 道 held-out 题 × 3 次只解出 3/87，plain 是 6/87；没交 patch 的从 4 次涨到 56 次。
  - E4B 的失败方式：用了 7–20 次调用就早早交上错误修复，很少用满预算。
- **LoRA 探针**（讨论 759514）：零权重 LoRA 交 5 次都是 0.15；另一个队两次双 adapter 都是 0.15。带 LoRA 可能让评分端变确定，但没有提高均值。另一个帖子说开 LoRA 每次调用慢 15–20%。
- **复杂 agent 本地有效、公榜不行**（讨论 760924 的回复）：有人加了子 agent / agent_tool / 复杂 skill，本地解得不错，公榜只有 0.06–0.08；只有纯 system.md 时本地和公榜相关。
- 同一份文件 0.15 / 0.20（Sahil Das）、0.12 / 0.17（manas joshi），都是噪声。
- **72 道可评分题**（purnimapathak15/score-gemma4-agent-on-72-scorable-tasks）：129 道公开题里，有 54 道 gold patch 在本地就跑不过，3 道空 patch 也能通过，剩下 72 道能区分好坏。
  - **31B 在 Kaggle 4×L4 上跑完 72 道约 1.5–2 h**，一次会话能跑 4–5 个配置。
  - 作者实测公榜分 ≈ 0.45 × 本地解出率。
- vLLM 0.19.1 的 gemma4 parser 碰到含 `[...]` 的普通引号列表参数会死循环（讨论 760830）。我们的工具参数里没有列表，影响小。
- 40 calls + 命令超时 60 s 的公开配置（lucifer19 V5）交出了 0.17，没有超时；我们的 a08（40 calls + 240 s）超时了。
- HF "harness adapters"：Qwen 27B 在 harness 里做 GRPO（2×B200），SWE-bench Pro 提高 14–24 分，调用次数少 56–72%。机制是真的，但算力我们拿不到，比赛里也没人复现。

## 结论
- 31B 微调：有负证据（LoRA 不比 prompt 强，还更慢），算力也不可行 → 不做。
- 剩下的预算用在 Kaggle 72 题配对评测上：每次只改一个、有机制依据的变量；靠重复提交提高公榜展示分。

## 11/21 已执行
- a07 原样重交 #2（ref 58699922）。
- Kaggle 配对评测 `zhankaizhang/g4da-eval-31b-4arms`（v1）：
  - FreshSWE issue 题，gold 能过，shuffle 1121，取 70 道；4 个变体按题交错，并发 5。
  - 变体：a07 / a10 / a11_repro_gate（复现脚本闸门）/ a12_rank_locate（首次调用做排序定位）。
  - 预计 280 次运行，约 6 h。
  - 下载：`kaggle kernels output zhankaizhang/g4da-eval-31b-4arms -p outputs/eval/fresh31b_4arms`
  - 分析：`python3 eval/analyze_failures.py outputs/eval/fresh31b_4arms a07_time_fix a10_lean_verify a11_repro_gate a12_rank_locate`
  - `compare_runs.py` 做配对比较。
- `analyze_failures.py` 已修：
  - 能识别 shell / python heredoc 的编辑；
  - 以最终 patch 的文件为准；
  - 加载 FreshSWE gold（data/freshswe/tasks.jsonl）。
- 判断标准：相对 a07 净多解 ≥5 道 / 70 才算候选；第二次会话复测赢家。

## 11/22：4 变体评测结果
- 70 题解出数：a07 21 / a10 18（+2 −5）/ a11 21（+2 −2）/ a12 18（+1 −4）。4 个变体合计至少解出一次 25 道，4 个都解出 15 道。
- 失败归因（a07）：改对文件但修错 26，部分文件 7，没改代码 13，改错文件 3 → 瓶颈不在定位，在修法是否符合隐藏测试的要求。
- a11 轨迹：
  - 赢的题：改完后反复跑 repro，按行为修正；
  - 输的题：改之前写 repro 变成调试脚本的兔子洞，每写一次要想 100–120 s，最后没改代码。
- → a13_post_edit_repro：a07 的节奏 + 改完才写 repro + 脚本只许重写一次 + 第 20 次调用 / 约 6 分钟就跳过。
- Kaggle `zhankaizhang/g4da-eval-31b-a07-a13`：a07 vs a13，全部 167 道 FreshSWE issue 题，并发 5，334 次运行。

## 11/22 晚：a07 vs a13（167 道 FreshSWE issue 题）
- 解出：a07 45（26.9%）/ a13 41（24.6%）；a13 +6 −10，净 −4，符号检验 p=0.45 → 噪声内，a13 不采用。
- 没交 patch：a07 41 / a13 51；平均用时 426 s / 423 s。
- a13 输的 10 题里 6 道根本没编辑（探索阶段耗尽），和"改完才写 repro"无关 → 主要是运行间方差。
- a07 自身复测（与 4arms 重叠的 70 题）：21 vs 22，翻转 7 题（10%）。
- 失败归因（a07，167 题）：改对文件但修错 58，部分文件 19，没编辑 41（超时 22 / 用完调用 13 / 其他 6），改错文件 4。
- 结论：a07 / a10 / a11 / a12 / a13 五个 prompt 变体都在 a07 ± 噪声内，prompt 层面已饱和。最终 31B 用 a07。

## 11/22 晚：a07 失败的深挖（167 题）
- 按 gold patch 规模分：解出的题 gold 中位 9 行、1 个 f2p 测试；改对文件修错 24.5 行、3.5 个 f2p；部分文件 54 行、3 个文件、7 个 f2p；超时没改 24.5 行。→ 失败主要由题目难度决定，不是流程。
- 部分文件 19 题：8 道 pydantic_settings 的新功能（漏改 `__init__` / main / 多个 provider），基本是大 feature。
- 改对文件修错、且 gold ≤10 行的 15 题：多数是隐藏测试锁定了维护者的具体选择（改名为 `_format_full_version`、退出信息要含 `--resolve-all-configs`、抛 `ClientException`、用最长的 help 名），只看 issue 很难猜中。
- 时间分布：模型长思考（消息 >3000 字符）的调用占 6%，却占 28% 的时间（均值 76 s）；pytest 执行只占约 3%。read_file 都带分页，没有整文件读爆上下文。
- 有 2 题在仓库根目录留了 scratch 文件（repro_file.py、foo/bar.py），进了 patch。

## 11/22 晚：a14_context_pack + Gemma 4 官方资料
- a14 = a07 + context-pack skill（第 1 次调用）。本地 111 题：top1 54% / top6 80%，1.6 s/次。已源码核对 ADK 执行方式（临时目录 runpy，--key value 参数，临时文件会删）。
- 提交：等 a07 重交 #2 出分后自动提交（后台任务）。
- Gemma 4 model card：官方推荐采样 temperature 1.0 / top_p 0.95 / top_k 64（我们沿用公开的 0.2）；31B 上下文 256K，E4B 128K；Tau2 31B 76.9% vs E4B 42.2%，LiveCodeBench 80.0% vs 52.0%；无 SWE-bench 数字。
- Prompt formatting：思考由 system 里的 `<|think|>` 开启；工具调用轮次之间要保留 thought；字符串参数用 `<|"|>` 包裹；system prompt 里写 "LOW" 思考指令可减少约 20% 思考 token（官方称 proof of concept）。31B 关思考时仍可能输出 thought 通道。
- a07 轨迹：7.0% 的调用是完全重复的调用，42/167 题有 ≥3 次重复 → 低温度可能加剧重复（待验证，候选单变量实验：temperature 1.0 / top_k 64）。
- 更正：上面 7% 重复调用的结论不成立。重复的主要是 git status/diff（92 次）和重跑测试（52 次），属于正常检查；重复多的题解决率反而更高（38% vs 23%），不能当作调温度的依据。

## 11/23：E4B 轨迹挖掘（为 DPO 准备数据）
数据：1163 条 E4B 轨迹（colab_issue 3 seed + fresh_e4b + colab_rest + colab_b80），解决 183 条（16%）。这些轨迹是开思考跑的，a15 是 thinking 0，分布有偏差。
- **失败方式**：980 条失败里 965 条（98%）是"改了但改法不对"，没编辑的只有 15 条。E4B 第一次编辑很早（中位第 5–6 次调用），问题不在探索阶段。
- **成败自然配对没用**：同一题既有成功又有失败的只有 22 题（72 对）；按分叉点配对，54 对全部分叉在第 1 步（ls vs grep），没有信息量。
- **edit_file 报错率高**：失败轨迹里 43% 的 edit_file 报错，修好的轨迹里 11%。854 次是 "old_string not found"，原因分类：
  - 部分行是模型自己编的 400；
  - 大部分是编的或从没读过那段代码 241；
  - 原文确实出现过，但文件已经被改过或在另一个文件 100；
  - 每行都存在但不连续（跳行、合并行）63；
  - 字面量 \n 转义 26；
  - 缩进或空格不对 24。
  → E4B 常凭记忆写 old_string，不照抄读到的内容。大多能补救：只有 46 条失败轨迹一次编辑都没成功。
- **反事实 gold 配对**（`finetune/dpo/mine_gold_pairs.py`）：失败轨迹在第一次 edit_file 处分叉，前缀逐字相同，chosen 是按 gold patch 写的 edit_file，rejected 是模型自己的编辑。要求第一次编辑改的就是 gold 的唯一源文件、gold 改动小，并且模型在前缀里看过要改的那几行。
  - strict（≤20 行、≤3 个 hunk、看过）：80 对 / 55 题 / 18 个仓库 → data/dpo/gold_pairs_strict.jsonl
  - relaxed（≤40 行、≤5 个 hunk、看过）：122 对 / 81 题 → data/dpo/gold_pairs_relaxed.jsonl
  - 再加上没看过的：383 对 / 252 题，但这部分偏离模型自己的分布（会学成编没读过的代码），不建议用。
  - old_string 唯一性只在本地有仓库的 8 个仓库上校验过。
  - 风险：只有 50–80 道题，学的是维护者的具体改法，泛化到隐藏题的证据为零。
- **old_string 纠错配对**（`finetune/dpo/mine_oldstring_pairs.py` → data/dpo/oldstring_pairs.jsonl）：在 edit_file 报 not found 或缺参数的那一步分叉，rejected 是出错的那次编辑；chosen 取模型自己后面的正确动作，和模型同分布，也已经被工具验证过。
  - 共 424 对 / 214 题，来自 675 次出错的编辑。
  - fix 型 175 对：chosen 是之后第一次成功改同一文件的 edit_file，它的 old_string 在出错之前的工具输出里已经出现过（模型照抄就能成功）。
    - 其中 73 对的 new_string 和 rejected 相似度 ≥0.6，标记 clean=True，属于"同样的改法，只是 old_string 写对了"。
    - 其余 102 对的改法也不同，信号混在一起。
  - read 型 249 对：chosen 是之后第一次 read_file 同一文件，即先看再改。
  - prompt 中位长度约 4.3 万字符（约 1.2 万 token），训练时要截断（保留 system、题面和最近几轮）。
- **DPO 训练数据准备**（`finetune/dpo/prepare_dpo.py` → data/dpo/prepared/）：输入 gold_pairs_strict + oldstring_pairs（只用 clean=True 的）。
  - 处理：system 换成部署用的 a15 prompt；删掉所有思考内容（a15 是 thinking 0）；截断时始终保留 system 和题面，chosen 依赖的原文那条工具输出原样保留，其他单条工具输出裁到 3000 字符，最早的轮次换成压缩回放，必要时丢掉；按题划分 train/eval，eval 占 10% 的题。
  - 丢弃：old_string 原文在截断后的 prompt 里找不到的 9 对（否则 chosen 等于在编没看过的代码）。
  - 结果：train 357 对（gold 60 / fix 66 / read 231），eval 35 对；prompt 中位约 2 万字符 ≈ 6.8k token，最长约 2.8 万字符。
  - 训练：`finetune/dpo/train_dpo.py` + `finetune/dpo/configs/e4b_dpo.yaml`。直接在基础模型上新建 LoRA（r8，只挂 attention），β 0.1，lr 5e-6，2 个 epoch，max_length 10240，超长的丢弃不截断。先用 `--dry-run` 在 Colab 上确认模板渲染。还没在 GPU 上跑过。
  - 数据里 read 型占 65%，模型可能学成"多读少改"。冒烟测试时要盯第一次编辑的时机，必要时把 read 型降采样。
- **Colab DPO notebook**：`finetune/colab/g4da_dpo_colab.ipynb`，由 `make_colab_dpo_notebook.py` 生成；代码和配对数据打包上传到 Kaggle 私有数据集 zhankaizhang/g4da-dpo。
  - 根据显卡自动选参数：A100 用 prompt 2.4 万字符 / 序列 10240；L4 用 1.5 万字符 / 序列 6144。L4 上有 57 对压缩后仍超长（关键输出很大），会被 token 长度过滤掉。
  - train_dpo.py 照搬了 SFT 在 L4 上踩坑后的显存设置：sdpa 注意力、非重入式检查点、不开 bf16 自动混合精度，另外加了 use_logits_to_keep（只对回答部分算 logits）。DPOConfig 里当前 TRL 版本不支持的字段会自动忽略并打印出来。
- **DPO 冒烟测试结果**（11/23，Colab L4，TRL 1.18.2 / transformers 5.13.1 / peft 0.21.2）：
  - 流程整条跑通：20 步，每步约 142 秒，共 55 分钟，显存 21.5/22.5 GB，没有 OOM，adapter 也保存成功。
  - 修过两个数据问题：prompt 以模型的纯文字消息结尾时，切分点会落在 `<|tool_call>` 中间；把这段文字挪进回答也不行，因为模板会把它渲染在工具调用之后。最后的做法是直接丢掉这段文字（29 对）。
  - 学习信号基本为零：loss 一直在 0.68–0.70（ln2 = 0.693），rewards/margins 只有 ±0.02，rewards/accuracies 在 0.25–0.75 之间跳；eval accuracies 0.63 → 0.57，eval margins 0.012 → −0.002。原因是 lr 5e-6、r8、只训了 0.46 个 epoch，模型几乎没动，这个结果说明不了 DPO 有效还是无效。
  - eval 的 logps/chosen 是 −82，logps/rejected 是 −53：gold 写法对模型来说比它自己的错误写法更"陌生"，属于离策略数据，需要更大的 lr 或更多步才推得动。
  - TRL 1.18 不支持 use_logits_to_keep 和 max_prompt_length（已自动忽略）。每一步的指标只写在 stdout 的 dict 里，进度条过滤后才看得到。
  - 正式训练的估算：346 对，每步 8 对 → 每个 epoch 43 步 ≈ 1.7 h（L4）。如果要做，建议 lr 提到 5e-5（LoRA DPO 常用的范围），训 1–2 个 epoch，同时监控 logps/chosen 不能一路往下掉。
