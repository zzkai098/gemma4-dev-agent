#!/usr/bin/env bash
# 下载 Kaggle 断网训练需要、但官方 wheelhouse 里没有的包（纯 Python wheel，不带依赖），
# 并上传成私有数据集 <user>/g4da-train-wheels。官方 wheelhouse 已有 transformers 5.13.1 / bitsandbytes / safetensors。
#   bash finetune/kaggle/build_train_wheels.sh            # 只下载
#   bash finetune/kaggle/build_train_wheels.sh --upload   # 下载并上传（新建或更新版本）
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=outputs/train_wheels
rm -rf "$OUT" && mkdir -p "$OUT"
uv pip install -q --python .venv/bin/python pip
.venv/bin/python -m pip download -q --no-deps --only-binary=:all: -d "$OUT" peft accelerate
ls -1 "$OUT"
USER=$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/credentials.json')))['username'])")
cat > "$OUT/dataset-metadata.json" <<META
{"title": "g4da-train-wheels", "id": "$USER/g4da-train-wheels", "licenses": [{"name": "other"}]}
META
if [[ "${1:-}" == "--upload" ]]; then
  if .venv/bin/kaggle datasets status "$USER/g4da-train-wheels" >/dev/null 2>&1; then
    .venv/bin/kaggle datasets version -p "$OUT" -m "update wheels"
  else
    .venv/bin/kaggle datasets create -p "$OUT"   # 默认私有
  fi
fi
