#!/bin/bash
# AutoDL 单卡（RTX PRO 6000 96GB）上跑 E4B LoRA DPO。在仓库根目录运行，建议放在 tmux 里：
#   tmux new -s dpo 'bash finetune/autodl/run_dpo.sh 2>&1 | tee /root/autodl-tmp/dpo/run.log'
# 需要：/root/autodl-tmp/models/e4b 下有底座（含 config.json）；依赖已装好（见 setup.sh）。
# 可用环境变量覆盖：RUN_NAME EPOCHS LR MAX_LEN MAX_PROMPT_CHARS SAVE_STEPS EVAL_STEPS
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN_NAME=${RUN_NAME:-e4b_dpo_v1}
EPOCHS=${EPOCHS:-3}
LR=${LR:-5e-5}
MAX_LEN=${MAX_LEN:-10240}
MAX_PROMPT_CHARS=${MAX_PROMPT_CHARS:-24000}
SAVE_STEPS=${SAVE_STEPS:-11}
EVAL_STEPS=${EVAL_STEPS:-22}
OUT=/root/autodl-tmp/dpo
M=$(dirname "$(find /root/autodl-tmp/models/e4b -name config.json | head -1)")
mkdir -p "$OUT"
echo "base: $M  run: $RUN_NAME  epochs $EPOCHS lr $LR max_len $MAX_LEN"
nvidia-smi --query-gpu=name,memory.total --format=csv

python finetune/dpo/prepare_dpo.py \
  --pairs data/dpo/gold_pairs_strict.jsonl data/dpo/oldstring_pairs.jsonl \
  --system-file agent/bundles/a15_e4b_lean/prompts/system.md --no-thinking \
  --max-prompt-chars "$MAX_PROMPT_CHARS" --out-dir "$OUT/prepared"

BASE=(python finetune/dpo/train_dpo.py --config finetune/dpo/configs/e4b_dpo.yaml
      --base-model "$M" --max-length "$MAX_LEN"
      --train "$OUT/prepared/train.jsonl" --eval "$OUT/prepared/eval.jsonl")
"${BASE[@]}" --out "$OUT/dry" --dry-run

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RESUME=()
ls -d "$OUT/adapters/$RUN_NAME"/checkpoint-* >/dev/null 2>&1 && RESUME=(--resume)
"${BASE[@]}" --out "$OUT/adapters/$RUN_NAME" --lr "$LR" --epochs "$EPOCHS" \
  --eval-steps "$EVAL_STEPS" --save-steps "$SAVE_STEPS" --keep-all "${RESUME[@]}"

python - "$OUT/adapters/$RUN_NAME/train_log.json" <<'EOF'
import json, sys
for e in json.load(open(sys.argv[1])):
    if 'eval_loss' in e:
        print(f"step {e.get('step')}: eval_loss {e['eval_loss']:.4f}  acc {e.get('eval_rewards/accuracies', 0):.3f}  "
              f"margin {e.get('eval_rewards/margins', 0):.3f}  logp_chosen {e.get('eval_logps/chosen', 0):.1f}")
EOF
python finetune/export/check_adapter.py "$OUT/adapters/$RUN_NAME" || true
echo DONE
