# 公开方案与讨论复查（2026-11-19）

接 docs/08_public_insights_1117.md。新拉的 notebook 在 outputs/public_nb_1118/。

## 新事实
- **0.29 是 metric bug**（讨论 760126，Ryan Holbrook）：官方修了 metric 并重算相关提交。现在榜首是 14 队并列 0.24，其后 0.22。
  平局按提交时间先后。官方明确：即使确定性推理也解决不了提交方差，私榜上"等价"提交照样会有不同分。
- 社区共识（xz、manas joshi 等）：**没人打破方差**。同一份代码重复提交 0.12 / 0.17 很常见；top 10% 线约 0.20。
- dmitriigluzdov "Public Agent Ideas and Evidence"：187 个公开 notebook 普查；同文件多次提交差最多 6 题
  （budget-aware 7/7/9/11/13，budget-fit 8–11、均值 10）。31 题本地配对屏：budget-fit 9、budget-aware 9、加工具 8/8，差异都在噪声内。
  120 题串行时长估算 budget-fit 11.6 h、budget-aware 12.0 h、加工具 12.5–13.0 h → **时间是硬约束**。
- Repair Lab（denpugovkin）：exp021 = Patchsmith V7 配方（6 个工具含 get_status、命令超时 60 s、28 calls）报 0.22；
  之后 exp023 / exp024 各 0.12，状态策略版 0.17；Evgen 忠实复现 Patchsmith V5 得 0.12。→ 0.22 是一次抽样。
- Japan OpenData Lab 撤赛总结（760014，E4B，1,800+ 次评测，114 题内部集，每题 300–355 s）：
  - E4B **zero-think（thinking_budget 0）16/114 > think 4096 10/114**；自研最优 15/114（think 768/1024）。
  - include_thoughts=false（但开思考）会让工具参数 JSON 错误 3 → 132；max_output_tokens 4096 → 2560 让编辑错误翻倍。
  - 31B 蒸馏的 LoRA SFT / DPO 都输给 base（SFT 4/20 → 3/20，DPO 1/20）：小数据学到老师的长探索风格。
  - temperature 0 也不确定：同配置 10 次 11–15（SD 1.52）；pass@5 26/114 vs 单次 13 → 瓶颈在单次选择。
  - 约 60% 的题定位到正确文件，只有 ~13% 解决；65.7% 的题旧测试在未修改代码上就通过（"测试通过"是假阳性）。
  - prompt 里的预算指令 61% 被忽略，预算要在工具层硬限制。

## 对我们的含义
1. **31B 主榜**：0.17 = 10 题 = 公开配置均值；0.22 = 13 题，单次抽中的概率约 10–15%。没有公开证据显示任何改动能把均值抬 3 题。
   最终排名看私榜，公榜单次 0.22 本身不带来私榜收益。我们能做的：
   - 等 a09（题面钉在 system prompt，有机制：压缩会丢题面）出分；
   - 只在 28 calls / 8 min 预算内改动，任何拉长时长的改动先估算；
   - 最终两个提交按多次均值选，而不是单次最高。
2. **E4B 小模型奖**：最值得试的是 **thinking_budget 0**（有 1,800 次试验支撑）。我们 a06（E4B + a04，thinking 4096）公榜 0.03。
   需要 Colab 配对验证：同 80 题 base（26/80，thinking 4096）vs thinking 0 / 1024。注意他们每题 300–355 s，我们 8 min，
   而我们自己的 a07（thinking 2048 + prompt 改动）在 E4B 上是 15 vs 20（更差），所以必须实测。
3. **LoRA**：外部结果和我们的 r3/r4 一致（SFT 学到长探索 / 不改代码）。r5 修了切窗，结果出来前不加码。
