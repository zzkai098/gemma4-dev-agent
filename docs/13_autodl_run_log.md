# 13. AutoDL 运行记录（E4B 微调横向对比）

机器：AutoDL 西北B区 RTX PRO 6000 Blackwell 96GB ×1，¥8.36/h；镜像 PyTorch 2.8.0 / Python 3.12 / CUDA 12.8。
SSH：`(removed)`（密钥登录；重新开机后端口可能变）。
目录：代码 `/root/autodl-tmp/gemma4-dev-agent`（GitHub 只读部署密钥 autodl-readonly），模型 `/root/autodl-tmp/models/{e4b,e4b_w4a16}`，
运行输出 `/root/autodl-tmp/runs/`，日志 `/root/autodl-tmp/logs/`，vLLM 独立环境 `/root/autodl-tmp/venv_vllm`。
授权：用户允许在全部完成或卡住 >1 小时时关机（关机前把 adapter 和评测结果下载回本地）；今晚不上传、不提交 Kaggle。
部署配置：a15（thinking 0、6 工具、a15 system prompt）——训练数据和评测都按 a15。

## 计划
| 步骤 | 内容 | 状态 |
|---|---|---|
| a | 环境 + 底座 | 进行中 |
| b | 底座离线评测（replay 320 条复现公开基线 69% / 56%；留出集） | |
| c | A5 单步编辑 SFT | |
| d | A6（A5→DPO+SFT 锚定）、A8（ORPO） | |
| e | A7（A5→单步 GRPO） | |
| — | A1（copy-fix SVD LoRA）只做离线评测 | |

## 记录
- 11/26 13:00 SSH 连通；torch 2.8+cu128 识别 sm_120；训练依赖 transformers 5.13.1 / peft 0.21.2 / trl 1.19.0 / accelerate 1.15.0。
- Kaggle 换令牌接口 429（Too Many Requests）→ 底座改从 ModelScope 下载同名官方模型
  `google/gemma-4-e4b-it-qat-q4_0-unquantized`（model.safetensors 15,882,477,468 字节）和 `google/gemma-4-e4b-it-qat-w4a16-ct`。
  待办：Kaggle 恢复后核对两边文件哈希。速度约 7 MB/s。
- 13:30 两个模型下载完（e4b 15.9 GB、e4b_w4a16 11 GB）。用真实 tokenizer 验证 parse_tool_call：渲染出的回答
  `<|tool_call>call:edit_file{filepath:<|"|>…<|"|>,new_string:…,old_string:…}<tool_call|><|tool_response>` 解析一致 ✅。
- SFT 冒烟（63 条测试样本，3 步）：loss 只算最后那次 edit_file（73/5185 token）✅；adapter 格式检查 OK。
  速度：开梯度检查点 69 s / 48 条，关掉 54 s / 48 条（快 21%，96 GB 不 OOM）→ 正式训练关掉梯度检查点。约 1.1 s / 条。
- 本地批量生成第一次卡死：4 个进程并发请求 HF datasets-server 被 429 限流，且失败后无等待重试，每个进程停在约 860 条，
  结果只在内存里 → 全丢。修复：整份 SWE-rebench（test，21,336 条）一次性下载成本地 jsonl、按 --shard 切分（分片不重复）、
  边生成边写盘、GitHub 目录树按仓库缓存（省 API 配额）、限流时等待。重启后约 4 条 / 秒。
- 时间预算：按 1.1 s / 条，A5 改成约 6000 条 a/b + 约 290 条 c、1 个 epoch（约 2 小时），给 A6 / A8 / A7 留时间。
- vLLM 在独立 venv 里安装中（下载新版 torch，aliyun 镜像较慢）。
