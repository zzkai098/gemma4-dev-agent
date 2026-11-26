#!/bin/bash
# AutoDL 环境准备：装依赖（不动镜像自带的 torch）+ 下载 E4B 训练底座到数据盘。
#   KAGGLE_API_TOKEN=... bash finetune/autodl/setup.sh
# 令牌只通过环境变量传入，不写盘。
set -euo pipefail
cd "$(dirname "$0")/../.."
[ -f /etc/network_turbo ] && source /etc/network_turbo || true   # AutoDL 学术加速（GitHub / HF 等）
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
pip install -q transformers==5.13.1 peft==0.21.2 accelerate==1.15.0 trl datasets pyyaml 'kaggle>=2.0'
python -c "import transformers, peft, trl; print('transformers', transformers.__version__, 'peft', peft.__version__, 'trl', trl.__version__)"

M=/root/autodl-tmp/models/e4b
if ! find "$M" -name config.json 2>/dev/null | grep -q .; then
  : "${KAGGLE_API_TOKEN:?需要 KAGGLE_API_TOKEN 环境变量来下载底座}"
  mkdir -p "$M"
  t0=$(date +%s)
  kaggle models instances versions download google/gemma-4/transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2 -p "$M" --untar
  echo "model download $(( $(date +%s) - t0 ))s"
fi
find "$M" -name config.json
du -sh "$M"
