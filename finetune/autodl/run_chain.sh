#!/bin/bash
# AutoDL 夜间接力：等 A5 训完 → 评测 → A6（A5→DPO+SFT 锚定）→ 评测 → A8（ORPO）→ 评测 → A7（A5→单步 GRPO）→ 评测。
# 每一步失败只记日志、继续下一步；到 DEADLINE（epoch 秒）之后不再开始新的训练。
#   setsid nohup bash finetune/autodl/run_chain.sh <deadline_epoch> > /root/autodl-tmp/logs/chain.log 2>&1 &
set -u
cd /root/autodl-tmp/gemma4-dev-agent
export PATH=/root/miniconda3/bin:$PATH
DEADLINE=${1:?deadline epoch}
R=/root/autodl-tmp/runs; L=/root/autodl-tmp/logs; E=/root/autodl-tmp/eval
VPY=/root/autodl-tmp/venv_vllm/bin/python
BASE=/root/autodl-tmp/models/e4b; SERVE=/root/autodl-tmp/models/e4b_w4a16
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
evaluate() {   # evaluate <out_name> name=path ...
  local out=$1; shift
  log "eval $out: $*"
  $VPY finetune/eval/offline_edit_eval.py --model $SERVE --adapters "$@" --replay-dir data/external/replay \
      --heldout data/sft_edit/eval_heldout.jsonl --out $E/$out.json > $L/eval_$out.log 2>&1 \
    && grep -E "^\[(replay|heldout)" $L/eval_$out.log || log "eval $out FAILED (see $L/eval_$out.log)"
}

log "waiting for A5 (pid of train_sft)"
while pgrep -f "train_sft.py" >/dev/null; do sleep 30; done
if [ -f $R/a5_edit_sft/adapter_model.safetensors ]; then log "A5 done"; else log "A5 FAILED"; tail -30 $L/train_a5.log; fi

[ -f $R/a5_edit_sft/adapter_model.safetensors ] && evaluate e_a5 a5=$R/a5_edit_sft

cat data/sft_edit/pairs_sub1200.jsonl data/dpo/prepared_v2/train.jsonl > data/sft_edit/pairs_mix.jsonl
if [ -f $R/a5_edit_sft/adapter_model.safetensors ] && [ $(left) -gt 7200 ]; then
  log "A6: DPO + SFT anchor from A5 ($(wc -l < data/sft_edit/pairs_mix.jsonl) pairs)"
  python finetune/dpo/train_dpo.py --config finetune/dpo/configs/e4b_dpo.yaml --base-model $BASE \
      --sft-adapter $R/a5_edit_sft --train data/sft_edit/pairs_mix.jsonl --eval data/dpo/prepared_v2/eval.jsonl \
      --out $R/a6_dpo --lr 5e-6 --epochs 1 --beta 0.1 --sft-weight 1.0 --eval-steps 40 --save-steps 40 --keep-all \
      --max-length 10240 > $L/train_a6.log 2>&1 && log "A6 done" || { log "A6 FAILED"; tail -30 $L/train_a6.log; }
  [ -f $R/a6_dpo/adapter_model.safetensors ] && evaluate e_a6 a6=$R/a6_dpo
fi

if [ $(left) -gt 6000 ]; then
  log "A8: ORPO from base"
  python finetune/dpo/train_orpo.py --config finetune/dpo/configs/e4b_dpo.yaml --base-model $BASE \
      --train data/sft_edit/pairs_mix.jsonl --out $R/a8_orpo --epochs 1 --lr 2e-5 --beta 0.1 --save-steps 50 \
      > $L/train_a8.log 2>&1 && log "A8 done" || { log "A8 FAILED"; tail -30 $L/train_a8.log; }
  [ -f $R/a8_orpo/adapter_model.safetensors ] && evaluate e_a8 a8=$R/a8_orpo
fi

if [ -f $R/a5_edit_sft/adapter_model.safetensors ] && [ $(left) -gt 5400 ]; then
  steps=$(( ( $(left) - 2400 ) / 70 )); [ $steps -gt 150 ] && steps=150
  log "A7: single-step GRPO from A5, max $steps steps"
  python finetune/grpo/train_grpo_edit.py --base-model $BASE --init-adapter $R/a5_edit_sft \
      --data data/sft_edit/grpo_train.jsonl --out $R/a7_grpo --max-steps $steps --save-steps 25 \
      > $L/train_a7.log 2>&1 && log "A7 done" || { log "A7 FAILED"; tail -30 $L/train_a7.log; }
  [ -f $R/a7_grpo/adapter_model.safetensors ] && evaluate e_a7 a7=$R/a7_grpo
fi
log "CHAIN DONE"
