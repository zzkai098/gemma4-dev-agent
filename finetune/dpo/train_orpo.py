#!/usr/bin/env python3
"""A8：ORPO（一个 loss 里同时做 chosen 的 SFT + 把 rejected 的几率比压下去，不需要参考模型）。

数据和 train_dpo.py 完全一样（prepare_dpo.py / edit_convert.py 的 pairs_train.jsonl，可多个文件拼起来），
复用 train_dpo.load_rows 的渲染和按长度过滤。

    python finetune/dpo/train_orpo.py --config finetune/dpo/configs/e4b_dpo.yaml --base-model /root/autodl-tmp/models/e4b \
        --train data/sft_edit/pairs_train.jsonl --out /root/autodl-tmp/runs/a8_orpo --epochs 1 --lr 2e-5 --beta 0.1
TRL 1.x 把 ORPO 挪到了 trl.experimental.orpo；两个位置都试。beta 在 ORPO 里是几率比项的权重（论文常用 0.1）。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_dpo import load_rows  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-length", type=int, default=10240)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=-1)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base_model)
    rows = []
    for p in a.train:
        r, st = load_rows(p, tok, bool(cfg.get("enable_thinking", False)), a.max_length)
        print(p, st)
        rows += r

    import torch
    import peft.import_utils
    import peft.tuners.lora.torchao as _pt
    peft.import_utils.is_torchao_available = _pt.is_torchao_available = lambda: False
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    try:
        from trl import ORPOConfig, ORPOTrainer
    except ImportError:
        from trl.experimental.orpo import ORPOConfig, ORPOTrainer

    base = transformers.AutoModelForImageTextToText.from_pretrained(a.base_model, dtype=torch.bfloat16,
                                                                     attn_implementation="sdpa", device_map="auto")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lc = cfg["lora"]
    model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"], task_type="CAUSAL_LM",
                                            target_modules=rf".*language_model.*\.({'|'.join(lc['target_modules'])})$"))
    model.print_trainable_parameters()
    want = dict(output_dir=a.out, beta=a.beta, learning_rate=a.lr, num_train_epochs=a.epochs, max_steps=a.max_steps,
                per_device_train_batch_size=1, gradient_accumulation_steps=cfg["dpo"]["grad_accum"],
                warmup_ratio=0.1, lr_scheduler_type="cosine", max_length=a.max_length,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=False,
                logging_steps=2, save_strategy="steps", save_steps=a.save_steps, save_total_limit=None,
                report_to="none", remove_unused_columns=False)
    fields = {f.name for f in dataclasses.fields(ORPOConfig)}
    print("ORPOConfig 不支持（已忽略）:", sorted(k for k in want if k not in fields))
    trainer = ORPOTrainer(model=model, args=ORPOConfig(**{k: v for k, v in want.items() if k in fields}),
                          train_dataset=Dataset.from_list(rows), processing_class=tok)
    trainer.train()
    model.save_pretrained(a.out)
    Path(a.out, "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print("saved →", a.out)


if __name__ == "__main__":
    main()
