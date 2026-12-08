#!/usr/bin/env python3
"""E4B LoRA DPO (TRL DPOTrainer). Input = output of prepare_dpo.py (conversational or pre-rendered string format).

    python finetune/dpo/train_dpo.py --config finetune/dpo/configs/e4b_dpo.yaml \
        --train data/dpo/prepared/train.jsonl --eval data/dpo/prepared/eval.jsonl --out outputs/adapters/e4b_dpo_v1

- Without --sft-adapter a new LoRA is created on the base model (all our SFT adapters were worse than base, so base is the reference).
  With PEFT, ref_model=None and TRL uses "the model with the adapter disabled" as the reference, saving one model copy of memory.
- Conversational inputs are rendered to strings here with the tokenizer (enable_thinking matches deployment: a15/a16 use thinking 0 -> False),
  then filtered by token length instead of relying on TRL truncation (cutting the start of the prompt would drop system / issue).
- Metrics to watch: rewards/accuracies, rewards/margins, and logps/chosen must not keep falling (that means it is learning the wrong thing).
- --dry-run: render and count lengths only, without loading the model (run once on Colab to confirm the template).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_dpo import render  # noqa: E402


def load_rows(path: str, tok, enable_thinking: bool, max_len: int) -> tuple[list[dict], dict]:
    rows, st = [], {"total": 0, "too_long": 0, "render_error": 0}
    lens = []
    for ln in open(path):
        r = json.loads(ln)
        st["total"] += 1
        if isinstance(r["prompt"], list):
            try:
                r = render(tok, r, enable_thinking=enable_thinking)
            except Exception:
                st["render_error"] += 1
                continue
        n_p = len(tok(r["prompt"], add_special_tokens=False)["input_ids"])
        n = n_p + max(len(tok(r[s], add_special_tokens=False)["input_ids"]) for s in ("chosen", "rejected"))
        if n > max_len:
            st["too_long"] += 1
            continue
        lens.append(n)
        rows.append({"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]})
    lens.sort()
    st.update(kept=len(rows), tokens_median=lens[len(lens) // 2] if lens else 0, tokens_max=lens[-1] if lens else 0)
    return rows, st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sft-adapter", default=None)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--base-model", default=None, help="override base_model in the config (the download path on Colab)")
    ap.add_argument("--max-length", type=int, default=None, help="override dpo.max_length (6144 on a 24 GB L4)")
    ap.add_argument("--lr", type=float, default=None, help="override dpo.lr")
    ap.add_argument("--epochs", type=float, default=None, help="override dpo.epochs")
    ap.add_argument("--beta", type=float, default=None, help="override dpo.beta")
    ap.add_argument("--save-steps", type=int, default=0, help="if >0, save a checkpoint to --out every N steps (put it on Drive to survive disconnects)")
    ap.add_argument("--eval-steps", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in --out")
    ap.add_argument("--keep-all", action="store_true", help="keep all checkpoints (pick the best by eval after multi-epoch training)")
    ap.add_argument("--sft-weight", type=float, default=0.0,
                    help="if >0, add an SFT term on chosen to the DPO loss (SFT anchor as in RPO / Agentic-DPO) so chosen probabilities are not pushed down too")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    dc = cfg["dpo"]
    if a.base_model:
        cfg["base_model"] = a.base_model
    if a.max_length:
        dc["max_length"] = a.max_length
    for k in ("lr", "epochs", "beta"):
        if getattr(a, k) is not None:
            dc[k] = getattr(a, k)
    if a.eval_steps:
        dc["eval_steps"] = a.eval_steps
    print("dpo config:", {k: dc[k] for k in ("beta", "lr", "epochs", "grad_accum", "max_length")})

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    enable_thinking = bool(cfg.get("enable_thinking", False))
    train_rows, st = load_rows(a.train, tok, enable_thinking, dc["max_length"])
    print("train:", st)
    eval_rows = None
    if a.eval:
        eval_rows, st_e = load_rows(a.eval, tok, enable_thinking, dc["max_length"])
        print("eval:", st_e)
    if a.dry_run:
        r = train_rows[0]
        print("---- prompt tail ----\n", r["prompt"][-1500:])
        print("---- chosen ----\n", r["chosen"][:800])
        print("---- rejected ----\n", r["rejected"][:800])
        return

    import torch
    import peft.import_utils
    import peft.tuners.lora.torchao as _pt
    peft.import_utils.is_torchao_available = _pt.is_torchao_available = lambda: False  # see train_sft.py
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from trl import DPOConfig, DPOTrainer

    from transformers import BitsAndBytesConfig
    quant = None
    if cfg.get("load_in_4bit"):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    base = getattr(transformers, cfg.get("model_class", "AutoModelForImageTextToText")).from_pretrained(
        cfg["base_model"], dtype=torch.bfloat16, quantization_config=quant, attn_implementation="sdpa", device_map="auto")
    base.config.use_cache = False
    # Same as train_sft.py: non-reentrant checkpointing + inputs require grad (PEFT freezes the embeddings, otherwise no grad inside checkpoints)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if a.sft_adapter:
        model = PeftModel.from_pretrained(base, a.sft_adapter, is_trainable=True)
    else:
        lc = cfg["lora"]
        # attach only to the language model's linear layers (the multimodal class also has vision / audio towers with same-named modules)
        targets = rf".*language_model.*\.({'|'.join(lc['target_modules'])})$"
        model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                                target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    import dataclasses
    want = dict(
        output_dir=a.out, beta=dc["beta"], learning_rate=dc["lr"], num_train_epochs=dc["epochs"], max_steps=a.max_steps,
        per_device_train_batch_size=1, per_device_eval_batch_size=1, gradient_accumulation_steps=dc["grad_accum"],
        warmup_ratio=dc.get("warmup_ratio", 0.1), lr_scheduler_type="cosine",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        # The model is loaded in bf16; bf16 autocast would make an extra fp32 copy of the logits, which made SFT OOM on L4 (see train_sft.py)
        bf16=bool(dc.get("amp_bf16", False)),
        max_length=dc["max_length"], max_prompt_length=None, truncation_mode="keep_start",
        # compute logits only for the chosen / rejected parts: with a 262k vocabulary, logits for a 6k-token sequence are 3 GB
        use_logits_to_keep=True,
        logging_steps=1 if a.max_steps > 0 else 2,
        eval_strategy="steps" if eval_rows else "no", eval_steps=dc.get("eval_steps", 10),
        save_strategy="steps" if a.save_steps > 0 else "no", save_steps=a.save_steps or 500, save_total_limit=None if a.keep_all else 2,
        report_to="none", remove_unused_columns=False,
        precompute_ref_log_probs=dc.get("precompute_ref", False),
    )
    fields = {f.name for f in dataclasses.fields(DPOConfig)}
    if a.sft_weight > 0:   # differs by TRL version: older versions use rpo_alpha; newer ones use a loss_type list + loss_weights
        if "rpo_alpha" in fields:
            want["rpo_alpha"] = a.sft_weight
        elif "loss_weights" in fields:
            want["loss_type"] = ["sigmoid", "sft"]
            want["loss_weights"] = [1.0, a.sft_weight]
        else:
            raise SystemExit("this TRL version does not support a combined DPO + SFT loss")
        print("DPO + SFT anchor:", {k: want[k] for k in ("rpo_alpha", "loss_type", "loss_weights") if k in want})
    dropped = sorted(k for k in want if k not in fields)
    if dropped:
        print("not supported by DPOConfig in this TRL version, ignored:", dropped)
    args = DPOConfig(**{k: v for k, v in want.items() if k in fields})
    trainer = DPOTrainer(model=model, ref_model=None, args=args, train_dataset=Dataset.from_list(train_rows),
                         eval_dataset=Dataset.from_list(eval_rows) if eval_rows else None, processing_class=tok)
    ckpts = sorted(Path(a.out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1])) if a.resume else []
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    model.save_pretrained(a.out)
    Path(a.out, "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print("saved adapter →", a.out)


if __name__ == "__main__":
    main()
