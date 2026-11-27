#!/bin/bash
# A12「只教抄写、不教动作」流水线（docs/14）。每个阶段结束都停下来由人看门槛，再跑下一阶段。
#   bash finetune/autodl/a12_pipeline.sh phase1   # 离线评测（打分端同款 vLLM 0.19.1）：底座 / A1 / A5 → 验证门槛能抓到 A5
#   bash finetune/autodl/a12_pipeline.sh phase2   # 训练 A12a（attention）+ A12b（per_layer_model_projection），再离线评测
set -u
cd /root/autodl-tmp/gemma4-dev-agent
export PATH=/root/miniconda3/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=/root/autodl-tmp/runs; L=/root/autodl-tmp/logs; E=/root/autodl-tmp/eval
VPY=/root/autodl-tmp/venv_eval/bin/python          # vLLM 0.19.1（打分端同款）
SERVE=/root/autodl-tmp/models/e4b_w4a16
A1=$(dirname $(ls /root/autodl-tmp/adapters/*/adapter_config.json /root/autodl-tmp/adapters/adapter_config.json 2>/dev/null | head -1))
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
ev() {  # ev <out> name=path ...
  local out=$1; shift
  log "eval $out: $*"
  $VPY finetune/eval/offline_edit_eval.py --model $SERVE --adapters "$@" --replay-dir data/external/replay \
      --heldout data/sft_edit/eval_heldout.jsonl --out $E/$out.json > $L/eval_$out.log 2>&1 \
    && grep -E "^\[(replay|heldout|heldout_forced|first_step) T=0.0\]" $L/eval_$out.log || log "eval $out FAILED (see $L/eval_$out.log)"
}
case "${1:-}" in
phase1)
  log "A1 adapter: $A1"
  ev p1_v019 a1=$A1 a5=$R/a5_edit_sft
  log "PHASE1 DONE" ;;
phase2)
  python finetune/sft/relabel_loss_a12.py data/sft_edit/sft_train.jsonl data/sft_edit/sft_train_a12.jsonl
  python -c "import random;L=open('data/sft_edit/sft_train_a12.jsonl').readlines();random.Random(0).shuffle(L);open('data/sft_edit/sft_train_a12_sub.jsonl','w').writelines(L[:2000])"
  for v in a12a a12b; do
    log "train $v"
    python finetune/sft/train_sft.py --config finetune/sft/configs/e4b_${v}_sft.yaml --epochs 1 > $L/train_$v.log 2>&1 \
      && log "$v done: $(grep -oE "'train_loss': '[0-9.]+'" $L/train_$v.log | tail -1)" || { log "$v FAILED"; tail -5 $L/train_$v.log; }
  done
  args=""; for d in $R/a12a_copyspan_attn $R/a12b_copyspan_ple; do [ -f $d/adapter_model.safetensors ] && args="$args $(basename $d)=$d"; done
  [ -n "$args" ] && ev p2_a12 $args
  log "PHASE2 DONE" ;;
*) echo "usage: $0 phase1|phase2"; exit 1 ;;
esac
