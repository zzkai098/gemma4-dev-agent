#!/usr/bin/env python3
"""E4B LoRA DPO（TRL DPOTrainer），输入 = prepare_dpo.py 的输出（对话格式或已渲染的字符串格式）。

    python finetune/dpo/train_dpo.py --config finetune/dpo/configs/e4b_dpo.yaml \
        --train data/dpo/prepared/train.jsonl --eval data/dpo/prepared/eval.jsonl --out outputs/adapters/e4b_dpo_v1

- 没有 --sft-adapter 时直接在基础模型上新建 LoRA（我们的 SFT 都比基础模型差，参考模型就用基础模型）。
  PEFT 下 ref_model=None，TRL 用"关掉 adapter 的模型"当参考，省一份显存。
- 对话格式的输入在这里用 tokenizer 渲染成字符串（enable_thinking 跟部署一致：a15/a16 是 thinking 0 → False），
  然后按 token 长度过滤，不靠 TRL 的截断（截掉 prompt 开头会丢 system / 题面）。
- 盯的指标：rewards/accuracies、rewards/margins，以及 logps/chosen 不能一路往下掉（那是在学坏）。
- --dry-run：只渲染、统计长度，不加载模型（Colab 上先跑一次确认模板）。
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
    ap.add_argument("--base-model", default=None, help="覆盖 config 里的 base_model（Colab 上下载到的路径）")
    ap.add_argument("--max-length", type=int, default=None, help="覆盖 dpo.max_length（L4 24GB 用 6144）")
    ap.add_argument("--lr", type=float, default=None, help="覆盖 dpo.lr")
    ap.add_argument("--epochs", type=float, default=None, help="覆盖 dpo.epochs")
    ap.add_argument("--beta", type=float, default=None, help="覆盖 dpo.beta")
    ap.add_argument("--save-steps", type=int, default=0, help=">0 时每 N 步存 checkpoint 到 --out（放 Drive 上可防断线）")
    ap.add_argument("--eval-steps", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="从 --out 里最新的 checkpoint 继续")
    ap.add_argument("--keep-all", action="store_true", help="保留全部 checkpoint（多 epoch 训练后按 eval 挑最好的）")
    ap.add_argument("--sft-weight", type=float, default=0.0,
                    help=">0 时在 DPO loss 上加 chosen 的 SFT 项（RPO / Agentic-DPO 的 SFT 锚定），防止 chosen 概率被一起压低")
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
    peft.import_utils.is_torchao_available = _pt.is_torchao_available = lambda: False  # 见 train_sft.py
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
    # 与 train_sft.py 相同：非重入式检查点 + 输入需要梯度（PEFT 冻结了嵌入层，否则检查点内没有梯度）
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if a.sft_adapter:
        model = PeftModel.from_pretrained(base, a.sft_adapter, is_trainable=True)
    else:
        lc = cfg["lora"]
        # 只挂语言模型的线性层（多模态类里还有视觉 / 音频塔，同名模块不能挂）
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
        # 模型已按 bf16 加载；开 bf16 自动混合精度会多拷一份 fp32 logits，L4 上 SFT 因此 OOM（见 train_sft.py）
        bf16=bool(dc.get("amp_bf16", False)),
        max_length=dc["max_length"], max_prompt_length=None, truncation_mode="keep_start",
        # 只对 chosen / rejected 部分算 logits：词表 262k，整段 6k token 的 logits 就有 3 GB
        use_logits_to_keep=True,
        logging_steps=1 if a.max_steps > 0 else 2,
        eval_strategy="steps" if eval_rows else "no", eval_steps=dc.get("eval_steps", 10),
        save_strategy="steps" if a.save_steps > 0 else "no", save_steps=a.save_steps or 500, save_total_limit=None if a.keep_all else 2,
        report_to="none", remove_unused_columns=False,
        precompute_ref_log_probs=dc.get("precompute_ref", False),
    )
    fields = {f.name for f in dataclasses.fields(DPOConfig)}
    if a.sft_weight > 0:   # 不同 TRL 版本的写法：老版本 rpo_alpha；新版本 loss_type 列表 + loss_weights
        if "rpo_alpha" in fields:
            want["rpo_alpha"] = a.sft_weight
        elif "loss_weights" in fields:
            want["loss_type"] = ["sigmoid", "sft"]
            want["loss_weights"] = [1.0, a.sft_weight]
        else:
            raise SystemExit("这个 TRL 版本不支持 DPO + SFT 组合 loss")
        print("DPO + SFT 锚定:", {k: want[k] for k in ("rpo_alpha", "loss_type", "loss_weights") if k in want})
    dropped = sorted(k for k in want if k not in fields)
    if dropped:
        print("DPOConfig 不支持（这个 TRL 版本），已忽略:", dropped)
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
