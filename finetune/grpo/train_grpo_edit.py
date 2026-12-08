#!/usr/bin/env python3
"""A7: single-step GRPO (RL only on the "edit the code" step; fully automatic reward, no agent rollout, no tests).

Each task = the context of an "a"-type sample (file already read); the model generates one edit_file and num_generations samples are compared;
reward = finetune/eval/edit_reward.score (old_string matches uniquely +1, edited file parses +0.5, similarity to gold +0.5×sim,
exact match +0.5, no change -0.5, malformed -1).

    python finetune/grpo/train_grpo_edit.py --base-model /root/autodl-tmp/models/e4b \
        --init-adapter /root/autodl-tmp/runs/a5_edit_sft --data data/sft_edit/grpo_train.jsonl \
        --out /root/autodl-tmp/runs/a7_grpo --max-steps 300
- Default beta=0 (no KL, common in DAPO/Dr.GRPO): when continuing from the A5 adapter, TRL's "adapter disabled" reference is the base model, not A5,
  so a KL term would pull the model back toward the base.
- --use-vllm generates with TRL's vLLM colocate mode (much faster); drop it if Gemma 4 / the GPU is incompatible and fall back to HF generate.
- Tasks whose prompt exceeds --max-prompt-tokens are dropped (8 samples × long context makes HF generation very slow).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "finetune/eval"))
from edit_reward import score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--init-adapter", default=None, help="continue training from this LoRA (A5); otherwise create a new r8 LoRA on the base")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--max-completion", type=int, default=768)
    ap.add_argument("--max-prompt-tokens", type=int, default=6144)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only render prompts and score the gold answers, without loading the model")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base_model)
    rows, too_long = [], 0
    for ln in open(a.data):
        r = json.loads(ln)
        p = tok.apply_chat_template(r["prompt"], tools=r["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if len(tok(p, add_special_tokens=False)["input_ids"]) > a.max_prompt_tokens:
            too_long += 1
            continue
        rows.append({"prompt": p, "src": r["src"], "path": r["path"], "gold_old": r["gold_old"], "gold_new": r["gold_new"]})
    print(f"GRPO tasks {len(rows)} (dropped {too_long} with prompts that are too long)")

    def edit_reward(prompts, completions, src, path, gold_old, gold_new, **kw):
        out = []
        for c, s, p, go, gn in zip(completions, src, path, gold_old, gold_new):
            text = c if isinstance(c, str) else (c[0]["content"] if c else "")
            out.append(float(score(text, s, p, go, gn)["reward"]))
        return out

    if a.dry_run:
        r = rows[0]
        print(r["prompt"][-1200:])
        gold = "<|tool_call>call:edit_file{" + ",".join(f'{k}:<|"|>{v}<|"|>' for k, v in
                                                       [("filepath", r["path"]), ("new_string", r["gold_new"]), ("old_string", r["gold_old"])]) + "}<tool_call|>"
        print("reward of the gold answers:", edit_reward([r["prompt"]], [gold], [r["src"]], [r["path"]], [r["gold_old"]], [r["gold_new"]]))
        return

    import torch
    import peft.import_utils
    import peft.tuners.lora.torchao as _pt
    peft.import_utils.is_torchao_available = _pt.is_torchao_available = lambda: False
    import transformers
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from trl import GRPOConfig, GRPOTrainer

    base = transformers.AutoModelForImageTextToText.from_pretrained(a.base_model, dtype=torch.bfloat16,
                                                                     attn_implementation="sdpa", device_map="auto")
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if a.init_adapter:
        model = PeftModel.from_pretrained(base, a.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)$"))
    model.print_trainable_parameters()
    want = dict(output_dir=a.out, learning_rate=a.lr, max_steps=a.max_steps, beta=a.beta,
                num_generations=a.num_generations, per_device_train_batch_size=a.num_generations,
                # one forward pass of 32 × 6k tokens OOMed at step 2 -> compute the 8 samples of one task at a time, accumulated prompts_per_step times (same effective batch)
                generation_batch_size=a.num_generations * a.prompts_per_step, gradient_accumulation_steps=a.prompts_per_step,
                max_completion_length=a.max_completion, temperature=a.temperature, top_p=1.0,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=False,
                logging_steps=1, save_strategy="steps", save_steps=a.save_steps, save_total_limit=None,
                report_to="none", remove_unused_columns=False, log_completions=True,
                use_vllm=a.use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=0.35,
                loss_type="dr_grpo", mask_truncated_completions=True)
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    print("not supported by GRPOConfig (ignored):", sorted(k for k in want if k not in fields))
    args = GRPOConfig(**{k: v for k, v in want.items() if k in fields})
    trainer = GRPOTrainer(model=model, args=args, reward_funcs=[edit_reward], train_dataset=Dataset.from_list(rows),
                          processing_class=tok)
    trainer.train()
    model.save_pretrained(a.out)
    Path(a.out, "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print("saved →", a.out)


if __name__ == "__main__":
    main()
