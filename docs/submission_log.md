# 提交记录

每次提交一行。public 分换算成题数：分数 × 58（1 题 ≈ 0.017）。

| 日期 (UTC) | bundle | 模型 | adapter | zip SHA-256（前 12 位） | 本地 dev（seed1 / seed2） | 预估时长 | public | 题数 | 备注 |
|---|---|---|---|---|---|---|---|---|---|
| 2026-11-11 14:18 | a00_budgetfit_024 | 31B | 无 | b6aa7ad2ec98 | 未跑 | 最坏 17.2 h（依赖提前结束） | **0.13**（≈7–8/58） | | ref 58240651；基线复刻，确认流程；notebook zhankaizhang/g4da-submit-a00-budgetfit-024 v1 |
| 2026-11-12 17:24 | a02_e4b_lora_smoke | E4B | main_lora r8（冒烟，近似恒等） | 9050cf6b5d60 | 未跑 | 同 a00 | **0.03**（≈2/58） | | 评分端带 LoRA 正常完成（不 OOM）； 目的：确认评分端带 LoRA 不 OOM/不报错 + E4B 基线；adapter 数据集 zhankaizhang/g4da-lora-e4b-smoke；ref 58280258 |
| 2026-11-13 21:22 | a04_cc_lessons | 31B | 无 | 4c28370158b2 | dev 20/41 | 同 a00 | 0.17 (≈10/58) | | ref 58321459；a03 的 4 处 prompt 修正 + 6 条 Claude Code 借鉴规则（只改 prompt） |
| 2026-11-14 16:12 | a05_cc_skills | 31B | 无 | dec0ca9b1034 | 未跑 | 同 a00 | 0.13 (≈8/58) | | ref 58348790；a04 prompt + a01 的 localize/safe-edit skill |
| 2026-11-15 12:10 | a06_e4b_cc | E4B | 无 | | dev 未跑（E4B+a00 prompt 11/41） | 同 a00 | 0.03（≈2/58） | | ref 58383652；a04 prompt + E4B 底座，小模型基线 |
| 2026-11-16 01:58 | a07_time_fix | 31B | 无 | 7189c294 | dev 未跑 | 同 a00 | **0.17**（≈10/58） | 与 a04 持平（噪声内），时间修正无可测收益 | a04 + thinking 2048、第 10 次调用前必须编辑、删进度行、解析错误一次即改用 Python 替换；ref 58410346；脚本 outputs/scheduler/submit_a07_after_a06.sh |
| 2026-11-17 05:54 | a08_pin_issue | 31B | 无 | df3f2b34 | dev 未跑 | 同 a00 | **超时报错（无分）** | | 原因：max_tool_calls 28→40 去掉了"撞调用上限提前结束"，平均每题时长逼近 8 min 上限，120 题超 12 h。a07 + 题面 {problem_description} 钉在 system prompt 末尾、40 calls、submit 后只回 Done；ref 58458223；见 docs/08_public_insights_1117.md |
| 2026-11-18 06:29 | a09_pin_issue_28 | 31B | 无 | a29b87f6 | dev 未跑 | 同 a07（28 calls / 8 min） | **0.13**（≈8/58） | | 低于 a07 的 0.17（差 2 题，噪声内但方向不好）→ 回到 a07 为基线。a08 改回 28 calls；相对 a07 只多：题面钉在 system prompt 末尾 + 调用耗尽立即 submit / submit 后只回 Done；ref 58498149 |
| 2026-11-20 22:07 | a10_lean_verify | 31B | 无 | a893c3c5 | dev 未跑 | 同 a07（28 calls / 8 min，命令超时 120 s） | **0.15**（≈9/58） | 低于 a07 的 0.17（差 1 题，噪声内）；a07/a09/a10 三次 31B 均值 0.15 | a07 − 3 个图工具；命令超时 240→120 s；验证规则：旧测试通过≠修好，加 issue 期望行为的 python -c 断言，行为变更题旧测试失败不回退；ref 58637456 |
| 2026-11-22 03:33 | a07_time_fix（重交 #2） | 31B | 无 | 7189c294 | — | 同 a07 | **0.13**（≈8/58） | 同一文件 0.17 → 0.13，差 2 题，纯方差 | 原样重交，测方差 + 争公榜展示分；ref 58699922 |
| 2026-11-23 16:00 | a14_context_pack | 31B | 无 | | 本地定位 top1 54% / top6 80%（111 题） | 同 a07 | **0.17**（≈10/58） | 与 a07 首交持平；a07 两次均值 0.15，a14 单次 0.17，差 1 题，噪声内 | a07 + context-pack skill（第 1 次调用：定义/函数体/调用方/导出/现有测试）；ref 58786071 |
| 2026-11-25 00:51 | a15_e4b_lean | E4B | 无 | | — | 同 a07 | **0.05**（≈3/58） | E4B 最好（之前 a02/a06 均 0.03），多 1 题，噪声内 | E4B 精简版（6 工具、thinking 0、短 prompt）；ref 58858337 |
| 2026-11-26 02:39 | a16_e4b_lines | E4B | 无 | | — | 同 a07 | 待出分 | | a15 + edit-lines skill（行号替换兜底、old_string 必须逐字抄）；ref 58922283 |
| 2026-11-28 01:36 | a17_e4b_a13b | E4B | A13b（attn r8，数据集 g4da-lora-e4b-a13b，sha f144bb6a…） | | 本地 80 题配对 base 19 / A13b 20 | 同 a07 | 0.05 | 3 | a15 + A13b LoRA（loss-span SFT → 真实 agent 状态 DPO）；ref 59013064 |
| 2026-11-28 22:27 | a19a_temp1 | 31B | 无 | f30ddc69620e | fresh70 配对：a14 16/19，a19a 19/21（净 +3 / +2） | 同 a14 | **Notebook Timeout（超 12 h，无分）** | 本地时长与 a14 无差别，但撞 8 min 上限的题 a19a 平均 45/70 vs a14 40/70；评分端串行，余量被吃光 | a14 + 官方采样 T1.0 / top_p 0.95 / top_k 64；ref 59071987 |
提交方式：`.venv/bin/python agent/tools/kaggle_submit.py agent/bundles/<bundle> -m "说明"`（推送 notebook → 运行 → 提交输出）。
查看状态：`.venv/bin/kaggle competitions submissions -c gemma-4-developer-agent`

## dev 配对评测 2026-11-14（31B，41 题，单 seed）
| bundle | 解决 | vs a00 (+/-) | 平均调用 | 平均秒 | 空 patch |
|---|---|---|---|---|---|
| a00_budgetfit_024 | 22 | — | 22.4 | 430 | 12 |
| a01_localize_skill | 23 | +4/-3 | 21.3 | 419 | 11 |
| a03_prompt_fixes | 22 | +4/-4 | 20.1 | 401 | 13 |
| a04_cc_lessons | 20 | +2/-4 | 21.1 | 408 | 13 |
结论：全部在噪声内（±4 题翻转），无版本显著优于 a00。FreshSWE 31B：41/167 解决，过滤后 20 条入 SFT（合计 r2 = 37 条轨迹 / 63 窗口）。

## dev 配对评测 2026-11-14（E4B，41 题）
| 配置 | 解决 | 平均调用 | 平均秒 | 空 patch |
|---|---|---|---|---|
| a00 E4B base | 11 | 10.9 | 167 | 1 |
| a00 E4B + sft-r1 LoRA | 9 | 21.5 | 277 | 25 |
配对：base 独有 7，LoRA 独有 5。LoRA 让 E4B 模仿 31B 的长探索，调用翻倍但 25/41 没改代码 → r1 SFT 有害。

## E4B SFT r3（2026-11-14）
数据：E4B 自蒸馏 14 条（FreshSWE 16/167 解决）+ 31B 早编辑（首次编辑 ≤8 调用）17 条 = 31 条 / 45 窗口。
训练：3 epoch，loss 0.488→0.404→0.371，vLLM Δlogprob 0.10。adapter：zhankaizhang/g4da-lora-e4b-sft-r3。dev 评测待 11/21 配额刷新。
| 2026-11-30 05:30 | a22_context_pack_repair | 31B | 无 | f7132f8faff5 | fresh70 单次 21/70（同题 a14 16/19，a19a 19/21/22）；时长同 a14 | 同 a14（T0.2） | 待出分 | | 队友的 a14 context-pack 修复版（a21 调用格式、不重试、repo 参数、prompt 规格/验证改写）；ref 59140993 |
