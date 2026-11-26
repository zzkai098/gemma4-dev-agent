# Prompt 片段库

可以拼进 bundle `prompts/system.md` 的片段。每个片段都应该能单独做消融（一个 bundle 只加一个片段）。

| 文件 | 内容 | 状态 |
|---|---|---|
| `skills_section.md` | 定位 skill + edit 后备的使用规则 | 已用于 a01 |
| `no_identifier_issue.md` | issue 里没有代码标识符时的定位策略 | 待测 |

基线 prompt 本身在 `agent/bundles/a00_budgetfit_024/prompts/system.md`（不要改，复制后再改）。

写 prompt 的原则（来自 01 §2.3）：短、具体、给调用次数的硬性节点；不要加长解释性文字——
prompt 越长，每次调用的输入 token 越多，12 小时预算越紧（有人 10k 字符的 prompt 导致超时）。
