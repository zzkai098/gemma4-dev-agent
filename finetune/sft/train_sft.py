#!/usr/bin/env python3
"""LoRA / QLoRA SFT。Kaggle 4×L4（断网）和 Colab A100 都能跑。

    python finetune/sft/train_sft.py --config finetune/sft/configs/e4b_lora.yaml
    python finetune/sft/train_sft.py --config ... --max-steps 20 --data path.jsonl --output-dir outputs/adapters/smoke
    python finetune/sft/train_sft.py --config ... --print-sample          # 只渲染一条样本看格式

两个后端：
- hf（默认）：transformers Trainer + peft；标签掩码由 sft_data.build_example 按聊天模板前缀计算，
  只对 assistant 轮（含 thinking 和 tool call）算 loss。不需要 TRL，适合断网的 Kaggle。
- trl：TRL SFTTrainer + assistant_only_loss（需要模板支持 generation 标记，Gemma 4 未验证）。

输入：to_chat_format.py 生成的 jsonl（messages + tools）。
输出：PEFT adapter 目录；训练结束自动跑 finetune/export/check_adapter.py（张量名必须是
      base_model.model.model.language_model.layers.N...，见 docs/00）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_rows(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def lora_targets(model_cls_name: str, targets):
    if isinstance(targets, list) and "ImageTextToText" in model_cls_name:
        # 多模态模型里视觉 / 音频编码器也有 q_proj 等同名层；只训语言模型部分（官方 adapter 也只有 language_model.layers）
        return r".*language_model.*\.(" + "|".join(targets) + r")$"
    return targets


def make_trainer(transformers):
    """只在计入 loss 的位置算 logits，再分块算交叉熵（每块 checkpoint 重算）。
    Gemma 4 词表 262k：16k token 的完整 fp32 logits 约 17 GB，单张 L4 放不下；轨迹里约 30% 的 token 计入 loss。
    要求 per_device_batch_size = 1。模型不支持 logits_to_keep 传张量时退回完整 logits。"""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def ce_sum(logits, y):
        return F.cross_entropy(logits.float(), y, reduction="sum")

    class LabelPositionsTrainer(transformers.Trainer):
        warned = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            assert labels.shape[0] == 1, "LabelPositionsTrainer 要求 batch size 1"
            tgt = labels[0, 1:]                         # 位置 i 预测 token i+1
            idx = (tgt != -100).nonzero().squeeze(-1).cpu()   # CPU 索引：device_map 多卡时 hidden 在最后一张卡
            y = tgt.cpu()[idx]
            try:
                # 传 list 而不是张量：accelerate 的 hook 会把张量参数挪到第一张卡，而 lm_head 在最后一张卡（Kaggle v6 实测）
                out = model(**inputs, logits_to_keep=idx.tolist())
                logits = out.logits[0]
                if logits.shape[0] != idx.shape[0]:
                    raise TypeError(f"logits_to_keep 未生效: {tuple(logits.shape)}")
            except TypeError as e:
                if not LabelPositionsTrainer.warned:
                    print("WARN: 退回完整 logits:", e)
                    LabelPositionsTrainer.warned = True
                out = model(**inputs)
                logits = out.logits[0, :-1][idx.to(out.logits.device)]
            total = logits.new_zeros((), dtype=torch.float32)
            # 每块 512 行：fp32 logits 512×262k×4B ≈ 0.5 GB（2048 行要 2 GB，单卡 L4 上 OOM，Colab 实测）
            for c in range(0, idx.shape[0], 512):
                total = total + checkpoint(ce_sum, logits[c:c + 512], y[c:c + 512].to(logits.device), use_reentrant=False)
            loss = total / max(1, idx.shape[0])
            return (loss, out) if return_outputs else loss

    return LabelPositionsTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None, help="覆盖 config 里的 data.train")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--base-model", default=None, help="覆盖 config 里的 base_model（比如 Kaggle 上实际挂载的路径）")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--backend", choices=["hf", "trl"], default="hf")
    ap.add_argument("--print-sample", action="store_true")
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--save-steps", type=int, default=0, help=">0 时每 N 步存 checkpoint（全部保留，便于挑最好的）")
    ap.add_argument("--resume", action="store_true", help="从 output-dir 里最新的 checkpoint 继续")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    base = a.base_model or cfg["base_model"]
    out_dir = a.output_dir or cfg["output_dir"]
    train_path = a.data or cfg["data"]["train"]

    import torch
    import transformers
    import peft.import_utils
    import peft.tuners.lora.torchao as _pt
    # Kaggle 官方镜像自带 torchao 0.10，peft ≥0.18 遇到旧 torchao 直接抛 ImportError；我们不用 torchao → 视为不存在
    peft.import_utils.is_torchao_available = _pt.is_torchao_available = lambda: False
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from sft_data import TEMPLATE_KWARGS, PadCollator, build_example
    # 部署配置 thinking_budget 0（a15/a16）→ 渲染时关掉思考；默认保持旧行为（开思考）
    if "enable_thinking" in cfg:
        TEMPLATE_KWARGS["enable_thinking"] = bool(cfg["enable_thinking"])
    print("template kwargs:", TEMPLATE_KWARGS)
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    if a.lr is not None:
        cfg["train"]["lr"] = a.lr

    tok = AutoTokenizer.from_pretrained(base)
    rows = load_rows(train_path)
    print(f"{len(rows)} 条样本 ← {train_path}")

    if a.print_sample:
        r = rows[0]
        print(tok.apply_chat_template(r["messages"], tools=r.get("tools"), tokenize=False, **TEMPLATE_KWARGS)[:8000])
        ex = build_example(tok, r["messages"], r.get("tools"), cfg["max_seq_length"])
        if ex:
            kept = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
            print(f"\n--- 计入 loss 的部分（{len(kept)}/{len(ex['input_ids'])} tokens）---")
            print(tok.decode(kept)[:3000])
        return

    quant = None
    if cfg.get("load_in_4bit"):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model_cls = getattr(transformers, cfg.get("model_class", "AutoModelForImageTextToText"))
    max_memory = None
    if torch.cuda.device_count() > 1:  # GPU 0 放着 E4B 的逐层嵌入表（PLE），反向时激活也最多 → 少放权重（v7 在 GPU 0 OOM）
        max_memory = {i: f"{cfg.get('gpu_max_gib', 18)}GiB" for i in range(torch.cuda.device_count())}
        max_memory[0] = f"{cfg.get('gpu0_max_gib', 9)}GiB"
    model = model_cls.from_pretrained(base, dtype=torch.bfloat16, quantization_config=quant,
                                      attn_implementation="sdpa", device_map="auto", max_memory=max_memory)
    if hasattr(model, "hf_device_map"):
        from collections import Counter
        print("device_map:", dict(Counter(str(v) for v in model.hf_device_map.values())))
    lc, t = cfg["lora"], cfg["train"]
    peft_cfg = LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                          target_modules=lora_targets(model_cls.__name__, lc["target_modules"]),
                          bias="none", task_type="CAUSAL_LM")

    if a.backend == "trl":
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
        args = SFTConfig(output_dir=out_dir, num_train_epochs=t["epochs"], max_steps=a.max_steps,
                         learning_rate=t["lr"], warmup_ratio=t["warmup_ratio"], lr_scheduler_type="cosine",
                         per_device_train_batch_size=t["per_device_batch_size"],
                         gradient_accumulation_steps=t["grad_accum"], gradient_checkpointing=t["gradient_checkpointing"],
                         bf16=True, max_length=cfg["max_seq_length"], assistant_only_loss=True,
                         logging_steps=5, save_strategy="no", report_to="none")
        trainer = SFTTrainer(model=model, args=args, train_dataset=Dataset.from_list(rows),
                             processing_class=tok, peft_config=peft_cfg)
    else:
        examples, skipped = [], 0
        for r in rows:
            try:
                ex = build_example(tok, r["messages"], r.get("tools"), cfg["max_seq_length"])
            except ValueError as e:
                print("skip:", e)
                ex = None
            if ex:
                examples.append(ex)
            else:
                skipped += 1
        n_tok = sum(len(e["input_ids"]) for e in examples)
        n_lab = sum(sum(l != -100 for l in e["labels"]) for e in examples)
        print(f"可训练样本 {len(examples)}（跳过 {skipped}），共 {n_tok} tokens，其中计入 loss {n_lab}")
        if not examples:
            raise SystemExit("没有可训练的样本")
        if t.get("gradient_checkpointing"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
        args = transformers.TrainingArguments(
            output_dir=out_dir, num_train_epochs=t["epochs"], max_steps=a.max_steps,
            learning_rate=t["lr"], warmup_ratio=t["warmup_ratio"], lr_scheduler_type="cosine",
            per_device_train_batch_size=t["per_device_batch_size"], gradient_accumulation_steps=t["grad_accum"],
            # 模型已按 bf16 加载、loss 在 compute_loss 里分块按 fp32 算 → 不开 Trainer 的 bf16 自动混合精度：
            # 开着时 accelerate 会把整块 logits 再拷一份 fp32（convert_to_fp32），单卡 L4 22GB 上 OOM 2.7GB（Colab 实测）。
            # 4bit 加载时 compute dtype 已是 bf16，同样不需要 autocast。可在 config 里用 train.amp_bf16: true 恢复旧行为。
            bf16=bool(t.get("amp_bf16", False)),
            logging_steps=1 if a.max_steps > 0 or len(examples) < 100 else 5, report_to="none",
            save_strategy="steps" if a.save_steps > 0 else "no", save_steps=a.save_steps or 500, save_total_limit=None,
            remove_unused_columns=False)
        trainer = make_trainer(transformers)(model=model, args=args, train_dataset=examples,
                                             data_collator=PadCollator(tok.pad_token_id or 0))

    ckpts = sorted(Path(out_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])) if a.resume else []
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    trainer.model.save_pretrained(out_dir)
    import json as _json
    Path(out_dir, "train_log.json").write_text(_json.dumps(trainer.state.log_history, indent=1))
    print("saved adapter →", out_dir)
    subprocess.run([sys.executable, str(HERE.parent / "export/check_adapter.py"), out_dir])


if __name__ == "__main__":
    main()
