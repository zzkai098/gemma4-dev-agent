# a04 dev 失败归因（2026-11-15）

数据：outputs/eval/dev31b_1114（31B，41 题，并发 6），脚本 eval/analyze_failures.py，明细 failures_<variant>.csv。

| 类别 | a04 | a00 |
|---|---|---|
| resolved | 20 | 22 |
| 没改代码：8 分钟超时 | 7 | 5 |
| 没改代码：28 次调用用完 | 3 | 5 |
| 没改代码：自己结束 | 3 | 2 |
| 改错文件 | 2 | 3 |
| 漏改部分文件 | 2 | 1 |
| 文件对、改法错 | 4 | 3 |
| 首次编辑调用（中位数） | 13 | 14 |
| 工具调用格式错误 | 26 | 5 |

发现：
1. 一半以上失败是"没改代码"（a04 13/21），而且主要卡时间，不是卡调用数：超时的题只用了 16–23 次调用。
2. 时间耗在调用之间的生成/排队，不是命令执行：99 处 >60s 的间隔，最长 330s 出现在一个 `git grep` 之前。trace 的 total_cached_tokens=0（无前缀缓存）。注意本地并发 6，可能比 scorer 更慢。
3. 失败题的首次编辑都在第 19–28 次调用，"第 12 次前必须编辑"的规则没被遵守。
4. a04 的格式错误集中在 3 题（rich_4075 / fastapi_9753 / fastapi_14301）：edit_file 的 old_string 被解析器拆坏（"mandatory input parameters: old_string"），模型照样连发 7–8 次，"同一调用最多 2 次"的规则被无视。

下一版（a07）候选改动：
- thinking_budget 4096 → 2048（时间是瓶颈；历史实验思考预算只影响 0–3 题）。
- 出现一次 "mandatory input parameters" 就立即改用 run_command 的 Python heredoc 替换（给出完整模板），不再重试 edit_file。
- 编辑截止提前到第 10 次调用 / 约 4 分钟；精简 a04 中无证据的规则。
