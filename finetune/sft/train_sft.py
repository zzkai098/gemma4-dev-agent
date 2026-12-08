#!/usr/bin/env python3
"""LoRA / QLoRA SFT. Runs on Kaggle 4×L4 (offline) and on Colab A100.

    python finetune/sft/train_sft.py --config finetune/sft/configs/e4b_lora.yaml
    python finetune/sft/train_sft.py --config ... --max-steps 20 --data path.jsonl --output-dir outputs/adapters/smoke
    python finetune/sft/train_sft.py --config ... --print-sample          # render one sample to inspect the format

Two backends:
- hf (default): transformers Trainer + peft. Label masks are computed by sft_data.build_example from chat-template prefixes,
  so loss is taken only on assistant turns (thinking and tool calls included). No TRL needed, which suits offline Kaggle.
- trl: TRL SFTTrainer + assistant_only_loss (needs generation markers in the template; not verified for Gemma 4).

Input: jsonl produced by to_chat_format.py (messages + tools).
Output: a PEFT adapter directory; finetune/export/check_adapter.py runs automatically at the end (tensor names must be
      base_model.model.model.language_model.layers.N..., see docs/00).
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
        # In the multimodal model the vision / audio encoders also have q_proj etc.; train only the language model (the official adapter has only language_model.layers)
        return r".*language_model.*\.(" + "|".join(targets) + r")$"
    return targets


def make_trainer(transformers):
    """Compute logits only at positions that count toward the loss, then cross-entropy in chunks (each chunk recomputed under checkpointing).
    Gemma 4 has a 262k vocabulary: full fp32 logits for 16k tokens are ~17 GB, too big for one L4; about 30% of trajectory tokens count toward the loss.
    Requires per_device_batch_size = 1. Falls back to full logits when the model cannot take a tensor for logits_to_keep."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    def ce_sum(logits, y):
        return F.cross_entropy(logits.float(), y, reduction="sum")

    class LabelPositionsTrainer(transformers.Trainer):
        warned = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            assert labels.shape[0] == 1, "LabelPositionsTrainer requires batch size 1"
            tgt = labels[0, 1:]                         # position i predicts token i+1
            idx = (tgt != -100).nonzero().squeeze(-1).cpu()   # CPU index: with a multi-GPU device_map the hidden states live on the last GPU
            y = tgt.cpu()[idx]
            try:
                # pass a list, not a tensor: accelerate hooks move tensor args to the first GPU while lm_head is on the last one (seen on Kaggle v6)
                out = model(**inputs, logits_to_keep=idx.tolist())
                logits = out.logits[0]
                if logits.shape[0] != idx.shape[0]:
                    raise TypeError(f"logits_to_keep had no effect: {tuple(logits.shape)}")
            except TypeError as e:
                if not LabelPositionsTrainer.warned:
                    print("WARN: falling back to full logits:", e)
                    LabelPositionsTrainer.warned = True
                out = model(**inputs)
                logits = out.logits[0, :-1][idx.to(out.logits.device)]
            total = logits.new_zeros((), dtype=torch.float32)
            # 512 rows per chunk: fp32 logits 512×262k×4B ≈ 0.5 GB (2048 rows need 2 GB and OOM on a single L4, seen on Colab)
            for c in range(0, idx.shape[0], 512):
                total = total + checkpoint(ce_sum, logits[c:c + 512], y[c:c + 512].to(logits.device), use_reentrant=False)
            loss = total / max(1, idx.shape[0])
            return (loss, out) if return_outputs else loss

    return LabelPositionsTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None, help="override data.train in the config")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--base-model", default=None, help="override base_model in the config (e.g. the actual mount path on Kaggle)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--backend", choices=["hf", "trl"], default="hf")
    ap.add_argument("--print-sample", action="store_true")
    ap.add_argument("--epochs", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--save-steps", type=int, default=0, help="if >0, save a checkpoint every N steps (all kept, to pick the best)")
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in output-dir")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    base = a.base_model or cfg["base_model"]
    out_dir = a.output_dir or cfg["output_dir"]
    train_path = a.data or cfg["data"]["train"]

    import torch
    import transformers
    import peft.import_utils
    import peft.tuners.lora.torchao as _pt
    # The official Kaggle image ships torchao 0.10 and peft >=0.18 raises ImportError on old torchao; we do not use torchao, so treat it as absent
    peft.import_utils.is_torchao_available = _pt.is_torchao_available = lambda: False
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig

    from sft_data import TEMPLATE_KWARGS, PadCollator, build_example
    # Deployment uses thinking_budget 0 (a15/a16) -> render with thinking off; default keeps the old behavior (thinking on)
    if "enable_thinking" in cfg:
        TEMPLATE_KWARGS["enable_thinking"] = bool(cfg["enable_thinking"])
    print("template kwargs:", TEMPLATE_KWARGS)
    if a.epochs is not None:
        cfg["train"]["epochs"] = a.epochs
    if a.lr is not None:
        cfg["train"]["lr"] = a.lr

    tok = AutoTokenizer.from_pretrained(base)
    rows = load_rows(train_path)
    print(f"{len(rows)} samples <- {train_path}")

    if a.print_sample:
        r = rows[0]
        print(tok.apply_chat_template(r["messages"], tools=r.get("tools"), tokenize=False, **TEMPLATE_KWARGS)[:8000])
        ex = build_example(tok, r["messages"], r.get("tools"), cfg["max_seq_length"])
        if ex:
            kept = [t for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100]
            print(f"\n--- tokens counted in the loss ({len(kept)}/{len(ex['input_ids'])} tokens) ---")
            print(tok.decode(kept)[:3000])
        return

    quant = None
    if cfg.get("load_in_4bit"):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model_cls = getattr(transformers, cfg.get("model_class", "AutoModelForImageTextToText"))
    max_memory = None
    if torch.cuda.device_count() > 1:  # GPU 0 holds the E4B per-layer embedding table (PLE) and the most activations in backward -> put fewer weights there (v7 OOMed on GPU 0)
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
        print(f"trainable samples {len(examples)} (skipped {skipped}), {n_tok} tokens in total, {n_lab} counted in the loss")
        if not examples:
            raise SystemExit("no trainable samples")
        if t.get("gradient_checkpointing"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        model = get_peft_model(model, peft_cfg)
        model.print_trainable_parameters()
        args = transformers.TrainingArguments(
            output_dir=out_dir, num_train_epochs=t["epochs"], max_steps=a.max_steps,
            learning_rate=t["lr"], warmup_ratio=t["warmup_ratio"], lr_scheduler_type="cosine",
            per_device_train_batch_size=t["per_device_batch_size"], gradient_accumulation_steps=t["grad_accum"],
            # The model is loaded in bf16 and the loss is computed in fp32 chunks in compute_loss -> do not enable Trainer bf16 autocast:
            # with it, accelerate makes another fp32 copy of the full logits (convert_to_fp32) and OOMs by 2.7 GB on a 22 GB L4 (seen on Colab).
            # With 4-bit loading the compute dtype is already bf16, so no autocast is needed either. Set train.amp_bf16: true in the config to restore the old behavior.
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
