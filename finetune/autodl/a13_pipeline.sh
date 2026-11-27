#!/bin/bash
# A13：用真实 agent 场景里的抄写错误训练（docs/14 第 7 节）。一次跑完 P1–P6，最后的 agent 评测由人看门槛后再跑。
#   setsid nohup bash finetune/autodl/a13_pipeline.sh > /root/autodl-tmp/logs/a13.log 2>&1 &
set -u
cd /root/autodl-tmp/gemma4-dev-agent
export PATH=/root/miniconda3/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=/root/autodl-tmp/runs; L=/root/autodl-tmp/logs; E=/root/autodl-tmp/eval; V=/root/autodl-tmp/venv_eval
SERVE=/root/autodl-tmp/models/e4b_w4a16; BASE=/root/autodl-tmp/models/e4b; A12A=$R/a12a_copyspan_attn
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
mkdir -p data/a13

if [ ! -f $E/as_p1.json ]; then
  log "P1 agent-state eval: base vs A12a (check the eval reflects the agent result: both should be close)"
  $V/bin/python finetune/eval/agent_state_eval.py --model $SERVE --states data/a13/eval_states.jsonl \
      --adapters a12a=$A12A --out $E/as_p1.json > $L/as_p1.log 2>&1; grep -E "^\[(fail|ok) T=0.0\]" $L/as_p1.log
fi

if ! grep -q "ALL DONE" /kaggle/eval_out_a13c/run.log 2>/dev/null; then
  log "P2 collect: base + A12a on 360 non-eval FreshSWE tasks"
  mkdir -p /kaggle/eval_out_a13c; rm -rf /kaggle/working/collect /kaggle/working/collect.csv
  (export PATH=$V/bin:$PATH G4DA_DRIVE_OUT=/kaggle/eval_out_a13c; cd /kaggle/working && $V/bin/python -u /root/autodl-tmp/collect_a13.py) \
      >> /kaggle/eval_out_a13c/run.log 2>&1
  grep -E "total|ALL DONE" /kaggle/eval_out_a13c/run.log | tail -2
fi

log "P3 build pairs"
python finetune/data/build_a13.py --mode train --tokenizer $SERVE --exclude-tasks /kaggle/eval_out/collect.csv \
    --traces /kaggle/eval_out_a13c/collect/a15_e4b_lean /kaggle/eval_out_a13c/collect/a15_e4b_lean+a12a --out data/a13/pairs.jsonl
python - <<'EOF'
import json, random
rows = open("data/a13/pairs.jsonl").readlines(); random.Random(0).shuffle(rows)
k = max(20, len(rows) // 10)
open("data/a13/pairs_eval.jsonl", "w").writelines(rows[:k]); open("data/a13/pairs_train.jsonl", "w").writelines(rows[k:])
print("pairs train", len(rows) - k, "eval", k)
EOF
python finetune/sft/a13_pairs_to_sft.py data/a13/pairs_train.jsonl data/a13/sft_a13.jsonl --mix data/sft_edit/sft_train_a12_sub.jsonl --mix-n 1000

log "P4 train A13a (SFT, span loss, real states + 1000 synthetic, from base)"
sed -e 's#data/sft_edit/sft_train_a12_sub.jsonl#data/a13/sft_a13.jsonl#' -e 's#a12a_copyspan_attn#a13a_realstate_sft#' \
    -e 's#^max_seq_length: .*#max_seq_length: 16384#' finetune/sft/configs/e4b_a12a_sft.yaml > /root/autodl-tmp/cfg_a13a.yaml
python finetune/sft/train_sft.py --config /root/autodl-tmp/cfg_a13a.yaml --epochs 2 > $L/train_a13a.log 2>&1 \
  && log "A13a done $(grep -oE "'train_loss': '[0-9.]+'" $L/train_a13a.log | tail -1)" || { log "A13a FAILED"; tail -5 $L/train_a13a.log; }

log "P5 train A13b (DPO + SFT anchor on real pairs, from A12a)"
python finetune/dpo/train_dpo.py --config finetune/dpo/configs/e4b_dpo.yaml --base-model $BASE --sft-adapter $A12A \
    --train data/a13/pairs_train.jsonl --eval data/a13/pairs_eval.jsonl --out $R/a13b_realstate_dpo --lr 5e-6 --epochs 2 \
    --beta 0.1 --sft-weight 1.0 --eval-steps 20 --save-steps 20 --keep-all --max-length 16384 > $L/train_a13b.log 2>&1 \
  && log "A13b done" || { log "A13b FAILED"; tail -5 $L/train_a13b.log; }

log "P6 eval: agent-state (base / A12a / A13a / A13b) + first_step"
args="a12a=$A12A"; for d in $R/a13a_realstate_sft $R/a13b_realstate_dpo; do [ -f $d/adapter_model.safetensors ] && args="$args $(basename $d)=$d"; done
$V/bin/python finetune/eval/agent_state_eval.py --model $SERVE --states data/a13/eval_states.jsonl --adapters $args \
    --out $E/as_p6.json > $L/as_p6.log 2>&1; grep -E "^\[(fail|ok) T=0.0\]" $L/as_p6.log
args2=""; for d in $R/a13a_realstate_sft $R/a13b_realstate_dpo; do [ -f $d/adapter_model.safetensors ] && args2="$args2 $(basename $d)=$d"; done
[ -n "$args2" ] && $V/bin/python finetune/eval/offline_edit_eval.py --model $SERVE --adapters $args2 --replay-dir data/external/replay \
    --heldout data/sft_edit/eval_heldout.jsonl --out $E/p6_offline.json > $L/p6_offline.log 2>&1 \
  && grep -E "^\[(replay|heldout_forced|first_step) T=0.0\]" $L/p6_offline.log
log "A13 PIPELINE DONE"
