# Adapter 冒烟测试（花提交名额之前必须做）

历史上出过的问题：adapter 被静默清零（输出和 base 完全一样）、KV cache 缩到 7.6k 导致长请求挂起、大 adapter 让解码慢 38%。
所以每个新的 adapter 形状（换 rank、换 target_modules、换底座）都要在 **Kaggle 4×L4** 上测一次。

## 步骤（`notebooks/kaggle/l4_eval.ipynb`）

1. 本地检查：`python finetune/export/check_adapter.py outputs/adapters/<name>`
   - lora_B 不能全 0；rank ≤ 32；总大小远小于 3 GiB
2. 上传 adapter 为 Kaggle 私有数据集，notebook 挂上：比赛数据、最新 wheelhouse、模型、你的 adapter 数据集。
3. 把 adapter 放进一个 bundle 目录 `adapters/main_lora/`，`agent.yaml` 加 `adapter: main_lora`，
   用 `discover_adapters(<bundle 根目录>)` + `VllmServer` 启动（参数照 scorer：`gpu_memory_utilization=0.90`（KV cache 最紧的情况再用 0.80 测一次）、`max_model_len=32768`、TP=4）。
4. 检查：
   - [ ] 启动日志里的 `GPU KV cache size`：记下数值，和不带 adapter 比（期望 ≥ 0.75×）
   - [ ] `/v1/models` 里能看到 `main_lora`
   - [ ] 同一个 prompt、temperature 0、thinking 关：base 和 `main_lora` 的 top logprobs **不同**
   - [ ] 一个约 20k token 的 prompt 能正常返回（不挂起）
   - [ ] 解码速度（tok/s）：和 base 比，下降不超过 ~15%
   - [ ] 跑 2–3 个真实任务，看 tool call 是否正常解析
5. 全部通过后，才把这个 adapter 放进提交。第一次提交 adapter 时，建议用"当前最佳 bundle + 这个 adapter"，其他不变。
