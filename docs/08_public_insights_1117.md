# 高分公开方案与讨论（2026-11-17 汇总）

## 结论先说
- 公开配置的真实均值约 10/58（0.17）。dariushafshar 的普查：同一份文件多次提交单次 SD 1.56 题（95% ±3.2 题）；
  Budget-Fit V5 10 次均值 10.0；Budget-Aware v2 首次 13 题，之后 7 次 7/7/8/9/10/10/10（均值 8.7）。
- 0.24 那批队伍提交中位数 15.5 次、0.17 为 7 次：高分部分来自"多次提交挑最好"，但普查认为只能解释一小部分。
- 我们 a04/a07 = 0.17 = 10 题，正好是公开配置均值。0.20 = 12 题；均值 10 时单次抽到 ≥12 的概率约 15–20%。

## 有机制、值得放进 a07 的
| 来源 | 做法 | 机制 |
|---|---|---|
| bliverrigpdoge "LB 0.22 3 tweaks" | system prompt 末尾放 `{problem_description}` `{hints?}` | scorer 开了事件压缩（HARNESS_README 7.2：token_threshold 14,336、interval 15、保留 5 个事件），讨论 754783：摘要只拼 text、丢工具调用 → 后半程题面/已做的事丢失。钉在 system prompt 里不会被压缩 |
| 同上 / Repair Lab exp025 | 调用上限 28 → 40，8 分钟不变 | 少数题在 28 次调用处被截断（a04 dev：3/21 失败）；时间上限不变，12 h 风险不增加 |
| 同上 | submit 后只回 Done；调用耗尽立即 submit | 省时间，避免收尾时超时 |

## 证据弱或已证伪的
- 定位 skill（0-22 Mega Ensemble）：没有重复成绩；我们 a05（skill）0.13；讨论 758547 skill bundle 曾 0.00。
- thinking_budget 512 vs 4096（759329）：0.15/0.13 vs 0.13，噪声内。
- 5.5 vs 4 分钟（759154）：+1.6 分，95% CI −1.6~+4.7。
- E4B：测试回路 prompt 0.05→~0.065；强制晚提交 0.01（758969）。
- LoRA（758968）：行为变了、分数没变；训练目标没带 thinking 会让 adapter 关掉思考通道。
  chat template 按字母序渲染工具参数（new_string 在 old_string 前）是 edit_file 丢参数的根因。
- 零权重 LoRA 连交 5 次都是 0.15（759514），另有人同 notebook 0.13–0.20。

## 动作
- a08_pin_issue = a07 + 上面三项（kernel zhankaizhang/g4da-submit-a08-pin-issue v1，sha256 df3f2b34…）。
- 最终两个提交按多次抽样的均值选，不按单次最高。
