# 31B 第一性原理分析（11/28）

## 1. 关键事实

### 模型层（Gemma 4）
- **官方推荐采样**：temperature 1.0 / top_p 0.95 / top_k 64，适用于所有用途。我们（以及几乎所有公开方案）用的是 T 0.2。
  - 来源：[HF model card](https://huggingface.co/google/gemma-4-31b-it)。
- **思考的开关**：思考由 system 开头的 `<|think|>` 开启。harness 的规则是 thinking_budget >0 时设 `enable_thinking: true`，并通过 vLLM 的 `ThinkingTokenBudgetLogitsProcessor` 硬截断。
  - 来源：HARNESS_README。
- **多轮之间的思考**：官方要求一次工具调用链内的思考必须保留，并建议长任务 agent 把以前的思考总结成文本。
  - 来源：[prompt formatting](https://gemma.ai/get-started/prompt-formatting/)。
  - 模板源码（`chat_template.jinja`）：最后一条 user 消息之后的 `reasoning` / `reasoning_content` 都会渲染进 `<|channel>thought`。agent 循环里只有一条 user 消息，所以全部思考都留在上下文里。
  - ADK `lite_llm.py` 会把 thought part 作为 `reasoning_content` 回传。
- **工具结果的渲染**：渲染成 `response:<name>{value:<|"|>…<|"|>}`。swegemma 的工具返回的是 JSON 字符串，ADK 原样放进 tool 消息。
  - 所以模型看到的代码是**单行 JSON 转义形式**（`\n` 表示换行，`\"` 表示引号）。我们按这个格式重建的 prompt，和 token 数差在 1 以内。
  - 官方示例里，原生工具结果是结构化的键值，不是 JSON 文本。

### 任务层（harness）
- **压缩**：评分端固定配置 `EventsCompactionConfig(interval 15, overlap 2, token_threshold 14336, retention 5)`。超过阈值后，用同一个 Gemma 把旧事件总结成摘要，只保留最近 5 个事件原文。
- **上限**：read_file 最多 150 行 / 1 万字符；命令输出最多 5000 字符。
- **edit_file 的匹配**：依次尝试 exact → flexible → regex → unescaped，最后一级会尝试去掉 1–2 层 JSON 转义。说明出题方已经知道模型会照抄转义。
- **评分**：工作区 diff（受保护的测试和配置文件会被剥掉），在新容器里跑 FAIL_TO_PASS 和 PASS_TO_PASS。
- **hints**：公开题的 `hints_text` 全是空的；隐藏题如果有，harness 会自动注入。

## 2. 在已有轨迹上验证（a07，167 道 FreshSWE 题）

| 假设 | 量化结果 | 上界（58 题） |
|---|---|---|
| 上下文很快被压缩，模型改代码时看到的是摘要而不是原文 | 160/167 题触发压缩；首轮 prompt 中位 4874 token（a14 的 system 约 2.3k，加 9 个工具声明），每步 prompt 最多停在约 14.8k。第一次编辑前压缩 0 / 1 / 2 次的解决率：25/73、18/59、1/10（与难度混杂） | ≈ +1 |
| 照抄 JSON 转义写坏了工具参数 | 342 次 edit_file 里 61 次（18%，21 题）报"缺少参数"：模型用 `\"` 收尾、写出 `\",old_string:`，vLLM 解析器把它拆成乱键。另有 87 次成功的编辑含字面转义，靠 unescape 兜底。受影响的题解决率 38%，反而高于其他题的 25%，因为模型会重试 | +0.5–1（主要是省调用和时间） |
| 模型知道规格但没用上 | 修错的题里，issue 中出现的 gold 标识符有 86% 出现在思考里，只有 52% 出现在改动里；做对的题分别是 95% 和 63% | 难量化，≈ +1 |
| 思考预算截断有伤害 | 74 题至少有一步撞到约 2048 token 的上限，这些题解决率 22%（整体 27%）；≥1000 token 的步骤只占 5.6%，却用了 28% 的时间 | <1 |
| 低温度 T 0.2 偏离训练分布 | 没有 31B 对照数据。Deepak 的 T 1.0 公开配置在 40 题上与其他配置打平 | 未知，官方推荐 |

## 3. 候选（各只改一个变量，都已通过 validate_bundle，时长上限与 a14 相同）
- **a19a_temp1**：官方采样 T 1.0 / top_k 64。成本为零，证据是官方资料，效果未知。
- **a19b_no_graph**：去掉 3 个从不使用的 graph 工具声明，缩短上下文、推迟压缩。证据是源码加我们的数据，上界约 +1。
- **a19c_argfmt**：加一段说明"工具结果是 JSON 转义的，自己写参数时写原始代码"。证据是源码加我们的数据，上界约 +1。

## 4. 结论
- 底层分析找到了两个真实存在、而且之前没注意到的机制：上下文在 14.3k 处被反复压缩；工具结果以 JSON 转义形式呈现，导致参数被写坏。
- 但按现有轨迹估算，每个方向的上界都只有约 1 题（58 题上），低于"≥3 题"的门槛。只有 a19a（采样）的上界无法从现有数据估计。
- 要验证 a19a：在 70 题上和 a14 配对，每个 arm 跑 2 次，共 4 次 31B 运行。
