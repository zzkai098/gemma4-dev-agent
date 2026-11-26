# 搭建 scorer-like 本地评测环境

普通 notebook 里连参考补丁都只有 52/129 能通过（fastapi 10/67），在这种环境里比较 agent 毫无意义。
方法来自 Zbigniew Kirchner（[讨论 751487](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751487)，Apache 2.0），按官方 `docker/Dockerfile.sandbox` 重建。

## 需要的输入

| 输入 | 来源 |
|---|---|
| 比赛数据（tasks.jsonl、snapshots/、graphs/、embeddings/、wheels/、docker/、HARNESS_README.md） | 接受规则后 `kaggle competitions download -c gemma-4-developer-agent -p data/competition` |
| 官方 wheelhouse（swegemma、adk_submission、打补丁的 vLLM 0.19.1） | Kaggle 数据集 `metric/gemma-4-developer-agent-wheelhouse`（用最新版本，LoRA 修复在 v23+） |
| 模型权重 | Kaggle Models `google/gemma-4/other/<model>/2` |
| 缺失的测试依赖 wheels | Kaggle 数据集 `zbigniewkirchner/gemma-4-agent-local-eval-wheels` |
| 独立 Python 构建 | Kaggle 数据集 `zbigniewkirchner/gemma-4-agent-local-eval-pythons` |
| 参考 notebook | Zbigniew Kirchner 的 "Gemma 4 Agent: Do Gold Patches Pass Locally?" |

## 步骤

1. `data/competition/HARNESS_README.md` 已读，要点见 `docs/00_competition.md`。和环境相关的：Docker 后端是 Python 3.13、离线、4 GiB / 2 vCPU；
   subprocess 后端（Colab 只能用这个）是 Python 3.12，会把 `/workspace`、`/tmp` 等路径重写到临时目录。
   官方 CLI `swegemma eval ... --skip-agent-patch` 可以直接验证"空补丁全部失败"。
2. 安装 wheelhouse：照抄官方 Getting Started notebook 第 1 个 cell（处理 `+cu128` 文件名、删除 cutlass `.pth`）。
3. 按 `docker/Dockerfile.sandbox` 建一个干净 venv：pytest + 比赛 `wheels/` + 补充的测试依赖
   （`inline_snapshot`、`dirty_equals`、`annotated_doc`、`typing_inspection`、`pytest-httpbin`），
   以及按任务日期固定的旧版本（老 fastapi 任务需要旧 starlette；7 个 rich 任务需要当时的 Pygments）。Kirchner 的 CSV 标出了这些任务。
4. **验收**：用 swegemma 官方 grader 分别跑"参考补丁"和"空补丁"：
   - 参考补丁 ≥125/129 通过（Kirchner 达到 127，剩 2 题内部矛盾）
   - 空补丁 0/129 通过
5. 记录环境版本（swegemma / adk_submission / vLLM / wheelhouse 版本号）到 `outputs/eval/ENV.txt`，wheelhouse 更新后重新验收。

## Colab 上的注意点

- Colab 是单卡（A100 40/80GB）：`tensor_parallel_size=1`。31B w4a16 权重约 17–20 GB，A100 40GB 能放下并留出 KV cache；E4B 轻松。
- Kaggle 模型权重在 Colab 上需要先下载（`kagglehub` 或 Kaggle API），约 20 GB，放到 Google Drive 缓存。
- Colab 比 Kaggle 4×L4 快，时长要乘换算系数（`eval/time_budget.py --speed-factor`）。
- 沙箱用 `subprocess` 后端（Colab 里没有 Docker）。

## 在 Kaggle 上做时长校准

`notebooks/kaggle/l4_eval.ipynb`：4×L4、无网络、挂上比赛数据 + wheelhouse + 模型，跑同一批 ~12 个 dev 任务，
和 Colab 上同一批任务的平均时长相除得到换算系数。注意 Kaggle 4×L4 每周配额有限，且消耗速度是 2 倍。
