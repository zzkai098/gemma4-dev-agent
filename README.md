# E4B LoRA adapters（AutoDL 11/26–27）
底座：gemma-4-e4b-it-qat-q4_0-unquantized 上训练，推理用 gemma-4-e4b-it-qat-w4a16-ct（vLLM 0.34.0 离线评测）。
r8 / alpha16，target q/k/v/o_proj（language_model），PEFT safetensors 格式。部署配置 a15（thinking 0）。
- adapters/a5_edit_sft：单步编辑 SFT（4834 条，1 epoch，lr 1e-4）
- adapters/a9_dpo_onpolicy：A5 → DPO + SFT 锚定（A5 在线采样的真实错误 2714 对，lr 5e-6，β 0.1，sft 权重 1.0）
- eval/：离线评测结果（replay 320 条 / 留出集 157 条）
详见 main 分支 docs/13_autodl_run_log.md。
