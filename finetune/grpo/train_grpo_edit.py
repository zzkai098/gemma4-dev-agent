#!/usr/bin/env python3
"""A7：单步 GRPO（只在"改代码这一步"上做强化学习，奖励全自动，不跑 agent、不跑测试）。

每道题 = a 类样本的上下文（已读过文件），模型生成一次 edit_file，num_generations 个采样互相比较；
奖励 = finetune/eval/edit_reward.score（old_string 唯一命中 +1、改后可解析 +0.5、和正确答案相似度 +0.5×sim、
完全一致 +0.5、没改东西 −0.5、格式坏 −1）。

    python finetune/grpo/train_grpo_edit.py --base-model /root/autodl-tmp/models/e4b \
        --init-adapter /root/autodl-tmp/runs/a5_edit_sft --data data/sft_edit/grpo_train.jsonl \
        --out /root/autodl-tmp/runs/a7_grpo --max-steps 300
- 默认 beta=0（不加 KL，DAPO/Dr.GRPO 的常见做法）：从 A5 adapter 继续训时，TRL 的"关掉 adapter"参考模型是底座而不是 A5，
  加 KL 反而会把模型往底座拉。
- --use-vllm 用 TRL 的 vLLM colocate 生成（快很多）；Gemma 4 / 新显卡兼容不了就去掉，退回 HF generate。
- prompt 超过 --max-prompt-tokens 的题丢掉（8 个采样 × 长上下文，HF 生成很慢）。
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
    ap.add_argument("--init-adapter", default=None, help="从这个 LoRA 继续训（A5）；不给就在底座上新建 r8 LoRA")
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
    ap.add_argument("--dry-run", action="store_true", help="只渲染 prompt、给正确答案打分，不加载模型")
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
    print(f"GRPO 题目 {len(rows)}（prompt 太长丢掉 {too_long}）")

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
        print("正确答案的 reward:", edit_reward([r["prompt"]], [gold], [r["src"]], [r["path"]], [r["gold_old"]], [r["gold_new"]]))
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
                # 一次前向 32 条 × 6k token 在第 2 步 OOM → 每次算一道题的 8 个采样，累积 prompts_per_step 次（有效 batch 不变）
                generation_batch_size=a.num_generations * a.prompts_per_step, gradient_accumulation_steps=a.prompts_per_step,
                max_completion_length=a.max_completion, temperature=a.temperature, top_p=1.0,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, bf16=False,
                logging_steps=1, save_strategy="steps", save_steps=a.save_steps, save_total_limit=None,
                report_to="none", remove_unused_columns=False, log_completions=True,
                use_vllm=a.use_vllm, vllm_mode="colocate", vllm_gpu_memory_utilization=0.35,
                loss_type="dr_grpo", mask_truncated_completions=True)
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    print("GRPOConfig 不支持（已忽略）:", sorted(k for k in want if k not in fields))
    args = GRPOConfig(**{k: v for k, v in want.items() if k in fields})
    trainer = GRPOTrainer(model=model, args=args, reward_funcs=[edit_reward], train_dataset=Dataset.from_list(rows),
                          processing_class=tok)
    trainer.train()
    model.save_pretrained(a.out)
    Path(a.out, "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print("saved →", a.out)


if __name__ == "__main__":
    main()
