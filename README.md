# Gemma 4 Developer Agent（Kaggle）

用官方固定的 Gemma 4 量化模型 + prompt / skill / LoRA，组装一个自动修 Python 仓库 issue 的 coding agent。
比赛：https://www.kaggle.com/competitions/gemma-4-developer-agent ・ **报名截止 11/25，最终提交 12/2**

| | |
|---|---|
| 评分 | 约 120 个隐藏任务，隐藏测试全过才算解决；public LB 58 题（1 题 ≈ 0.017） |
| 硬限制 | 全部任务 12 小时内跑完（4×L4）；每天 1 次提交，同时只能 1 个在排队 |
| 当前 LB | 第 1 名 0.29；公开 notebook 0.24（本仓库 `a00` 就是它的复刻） |
| 我们的路线 | Agent 侧：小而准的改动 + 严格本地评测；微调侧：LoRA SFT（Gemma 自蒸馏）→ DPO →（GRPO） |
| 两条线 | 31B 冲主榜；E4B 冲 $10k 小模型奖（先在 E4B 上跑通微调流程） |
| 算力 | Colab Pro（训练、本地评测）+ Kaggle 4×L4（时长校准、提交） |

## 先读这些

1. [`docs/00_competition.md`](docs/00_competition.md) — 比赛规则、提交格式、工具、时间线
2. [`docs/01_prior_work.md`](docs/01_prior_work.md) — **前人的成功 / 失败经验**（论坛 + 公开 notebook 调研）
3. [`docs/02_agent_plan.md`](docs/02_agent_plan.md) — Agent 侧计划
4. [`docs/03_finetune_plan.md`](docs/03_finetune_plan.md) — 微调计划（LoRA+SFT → DPO → GRPO）和时间表
5. [`docs/04_eval_protocol.md`](docs/04_eval_protocol.md) — 本地评测和提交纪律
6. [`docs/submission_log.md`](docs/submission_log.md) — 每次提交的记录

## 目录结构

```
gemma4-dev-agent/
├── docs/                    # 文档（上面 6 个）
├── agent/                   # ===== Agent 侧 =====
│   ├── bundles/             #   每个子目录 = 一个可以直接打包提交的 agent
│   │   ├── a00_budgetfit_024/   基线：公开 0.24 方案原样复刻（不要改）
│   │   └── a01_localize_skill/  a00 + 定位 skill + edit 后备 skill（未验证）
│   ├── skills/              #   skill 源码：localize（grep+BM25 定位）、safe-edit（edit_file 后备）
│   ├── prompts/             #   prompt 片段库，用于单独消融
│   └── tools/               #   validate_bundle.py / build_zip.py / make_submit_notebook.py
├── finetune/                # ===== 微调侧 =====
│   ├── data/                #   采集轨迹 → 过滤（rejection sampling）→ 转 chat 格式；外部数据来源说明
│   ├── sft/                 #   train_sft.py + configs（e4b_lora / 31b_qlora）+ colab_sft.ipynb
│   ├── dpo/                 #   build_pairs.py（分叉点偏好对）+ train_dpo.py + colab_dpo.ipynb
│   ├── kaggle/              #   Kaggle 4×L4 断网训练：SFT notebook 生成器、同源检查、离线依赖打包
│   ├── grpo/                #   设计文档 + 奖励函数（后续方向）
│   └── export/              #   check_adapter.py + Kaggle 冒烟测试清单
├── eval/                    # ===== 本地评测（两侧共用）=====
│   ├── setup_sandbox.md     #   scorer-like 环境搭建（不搭的话参考补丁都只有 52/129 能过）
│   ├── run_local_eval.py    #   跑一个 bundle → per-task CSV（+ 可选保存轨迹）
│   ├── make_splits.py       #   dev / train / holdout 划分
│   ├── compare_runs.py      #   配对比较 + McNemar + 分层
│   └── time_budget.py       #   12 小时时长预估
├── notebooks/
│   ├── kaggle/              #   submit_<bundle>.ipynb（自动生成）、l4_eval.ipynb（时长校准 + adapter 冒烟测试）
│   └── colab/               #   colab_eval.ipynb（本地评测 + 轨迹采集）
├── data/                    # （git 忽略）比赛数据、外部数据、轨迹、SFT 数据
└── outputs/                 # （git 忽略）评测结果、adapter、zip
```

## 快速上手

```bash
pip install -r requirements.txt               # Mac 上只需要轻量依赖

# 0) 你本人：在比赛页面 Join Competition + 接受规则，然后下载数据
kaggle competitions download -c gemma-4-developer-agent -p data/competition && (cd data/competition && unzip -q *.zip)
python eval/make_splits.py                    # → eval/splits/{dev,train,holdout}.txt

# 1) 校验 + 打包 + 生成 Kaggle 提交 notebook
make validate B=a00_budgetfit_024
make zip B=a00_budgetfit_024                  # → outputs/zips/a00_budgetfit_024.zip，打印 SHA-256
make notebook B=a00_budgetfit_024             # → notebooks/kaggle/submit_a00_budgetfit_024.ipynb

# 2) 时长预估
make budget
```

GPU 上的步骤（Colab / Kaggle）见 `notebooks/colab/colab_eval.ipynb`、`finetune/sft/colab_sft.ipynb`、`notebooks/kaggle/l4_eval.ipynb`。

## 现在的状态（2026-11-10）

| 组件 | 状态 |
|---|---|
| 已加入比赛、接受规则 | ✅（还没有任何提交） |
| 比赛小文件（HARNESS_README、tasks.jsonl、sample_submission、docker、sandbox） | ✅ 已下载到 `data/competition/`；HARNESS_README 已读，要点在 docs/00 |
| 仓库快照 | 部分：requests 13 + httpx 1 + rich 8 + fastapi 4（用于定位评测）；完整 21.5 GB 在 Colab/Kaggle 上用 |
| 调研文档 docs/00–04 | ✅ 已按 HARNESS_README 修正 |
| a00 基线 bundle、校验、打包、提交 notebook | ✅ 本地验证通过（zip SHA-256 `b6aa7ad2…`） |
| localize skill | ✅ 26 个真实任务离线评测：top-3 命中 23/26（grep 基线 11/26），见 docs/02 |
| safe-edit skill | ✅ 本地单测；⚠️ 未在官方沙箱里跑过 |
| a01 bundle | ✅ 通过本地校验；⚠️ 未用官方编译器编译、未在 GPU 上跑 |
| 评测脚本 | ✅ 模拟数据验证；run_local_eval 已改为读官方 ATIF 轨迹，需 GPU |
| 微调数据管道（ATIF → 过滤 → chat 格式 → DPO 偏好对） | ✅ 用构造的 ATIF 样例跑通；字段名要对照第一条真实轨迹确认 |
| adapter 检查 / 改名 | ✅ 在官方 sample adapter 上测过 |
| SFT 训练（hf 后端：Trainer + peft，自算 assistant 掩码） | ✅ 掩码逻辑自测通过；⚠️ 还没在 GPU 上跑 |
| Kaggle E4B SFT notebook（同源检查 → 训练 → adapter 检查 → vLLM 验证） | ✅ 已生成 `finetune/kaggle/g4da-sft-e4b.ipynb`；⚠️ 未推送运行 |
| DPO 训练脚本 | ⚠️ 只做了语法检查 |
| GRPO | 📝 只有设计和奖励函数 |

## 下一步（按顺序）

1. **你**：用 `notebooks/kaggle/submit_a00_budgetfit_024.ipynb` 交第一次（基线，确认流程），结果记进 `docs/submission_log.md`。
2. Colab：按 `eval/setup_sandbox.md` 搭 scorer-like 环境，验收参考补丁 ≥125/129。
3. 并行：a00 vs a01 本地对比（agent 侧）；F0 adapter 冒烟测试（微调侧，先 E4B）。

## 出处

`agent/bundles/a00_budgetfit_024/` 的文件原样来自公开 notebook（verracodeguacas → flexonafft → honghanhhh，Apache 2.0），见该目录下 `SOURCE.txt`。调研引用见 `docs/01_prior_work.md`。
