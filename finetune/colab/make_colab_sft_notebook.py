#!/usr/bin/env python3
"""生成 Colab 版 SFT notebook（单卡 A100 / H100 / L4，有网络）。训练代码和 Kaggle 版完全相同（同一批文件，经 Kaggle 私有数据集分发，notebook 本身很小）。

    .venv/bin/python finetune/colab/make_colab_sft_notebook.py            # → finetune/colab/g4da_sft_colab.ipynb

分工：Colab 只做训练（省 Kaggle 配额）；评测和 vLLM 验证仍在 Kaggle 4×L4 上做（和评分端同硬件）。
用前一次性设置：Colab 左侧 🔑 Secrets 里新建 KAGGLE_API_TOKEN（值 = kaggle.com/settings/api 生成的 token），
并打开 "Notebook access"。token 只由 Colab 读取，不写进 notebook。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE_DATASET = "zhankaizhang/g4da-train-code"
EMBED = ["finetune/sft/train_sft.py", "finetune/sft/sft_data.py", "finetune/sft/configs/e4b_lora.yaml",
         "finetune/sft/configs/31b_qlora.yaml", "finetune/export/check_adapter.py", "finetune/data/to_chat_format.py"]
MODEL_HANDLES = {  # Kaggle Models：训练底座 = QAT 的 bf16 权重（和比赛推理用的 w4a16-ct 同源，Kaggle v2 已验证 cos≈0.998）
    "e4b": ("google/gemma-4/transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2", "finetune/sft/configs/e4b_lora.yaml"),
    "31b": ("google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized/2", "finetune/sft/configs/31b_qlora.yaml"),
}


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def build(max_steps: int = -1, upload: str | None = None, data_ds: str = 'zhankaizhang/g4da-sft-31b-r1',
          run_name: str = 'e4b_sft_colab_r1', epochs: int = 3, use_drive: bool = False) -> dict:
    cells = [
        cell("""# Gemma 4 · LoRA SFT on Colab（单卡）

由 `finetune/colab/make_colab_sft_notebook.py` 生成。训练代码与 Kaggle 版（`g4da-sft-e4b` v8 已跑通）完全相同。

**用前设置（一次）**：左侧 🔑 **Secrets** → 新建 `KAGGLE_API_TOKEN`（kaggle.com/settings/api 生成），打开 *Notebook access*。

**显卡**：E4B 选 **A100**（L4 24GB 会自动把序列降到 8k，长样本会被截尾）；31B 只建议 **H100**（4bit QLoRA，实验性）。

| 步骤 | 内容 |
|---|---|
| 1 | 设置（模型、数据集、训练参数） |
| 2 | 检查 GPU、挂载 Drive、安装依赖（版本与 Kaggle 一致） |
| 3 | 下载训练底座和 SFT 数据（kaggle CLI） |
| 4 | 渲染一条样本，确认 loss 掩码 |
| 5 | 训练 |
| 6 | 检查 adapter，上传成 Kaggle 私有数据集（持久存储 + 给 Kaggle 上的评测用）；可选存 Drive |
""", "markdown"),
        cell(f"""# ===== 1. 设置 =====
MODEL = 'e4b'                                  # 'e4b' 或 '31b'
DATA_DATASET = {data_ds!r}  # Kaggle 上的 SFT 数据集（含 train.jsonl）
RUN_NAME = {run_name!r}                  # adapter 存到 Drive: g4da/adapters/<RUN_NAME>
OVERRIDES = dict(max_seq_length=14336, epochs={epochs}, grad_accum=2, lr=1e-4, r=16, alpha=32)
MAX_STEPS = {max_steps}                                 # 冒烟测试可设 10；-1 = 按 epochs 完整训练
UPLOAD_DATASET = {upload!r}   # 训练完上传成 Kaggle 私有数据集（adapter 的持久存储，Kaggle 评测直接用）；None = 不上传
USE_DRIVE = {use_drive}                              # True 时额外存一份到 Google Drive（会弹出 Drive 授权窗口，需要本人点同意）
DRIVE_DIR = '/content/drive/MyDrive/g4da'"""),
        cell("""# ===== 2. GPU / Drive / 依赖 =====
import os, subprocess, sys, json, time
from pathlib import Path
out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
print('GPU:', out or 'none')
assert out, '没有 GPU：Runtime → Change runtime type → A100 / H100'
GPU_GB = float(out.split(',')[1]) / 1024
from google.colab import userdata
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    Path(DRIVE_DIR, 'adapters').mkdir(parents=True, exist_ok=True)
os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')   # 来自 Colab Secrets
# 版本与 Kaggle 训练环境一致（transformers 5.13.1 / peft 0.21.2 / accelerate 1.15.0）
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.13.1', 'peft==0.21.2', 'accelerate==1.15.0',
                'bitsandbytes', 'pyyaml', 'kaggle>=2.0'], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)'],
                     capture_output=True, text=True)
print('torch / transformers / peft:', out.stdout.strip(), out.stderr[-1500:])"""),
        cell(f"""# ===== 下载训练代码（Kaggle 私有数据集 {CODE_DATASET}，与仓库同一份；make_colab_sft_notebook.py --upload-code 更新）=====
WORK = Path('/content/g4da'); WORK.mkdir(exist_ok=True)
r = subprocess.run(['kaggle', 'datasets', 'download', '-d', '{CODE_DATASET}', '-p', '/content/code_dl', '--unzip', '--force'],
                   capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
import tarfile
with tarfile.open(next(Path('/content/code_dl').glob('**/g4da_code.tgz'))) as t:
    t.extractall(WORK)
print(sorted(str(p.relative_to(WORK)) for p in WORK.rglob('*') if p.is_file()))"""),
        cell(f"""# ===== 3. 下载训练底座和数据（本地盘，比 Drive 快；每次新会话要重新下）=====
MODEL_HANDLES = {json.dumps(MODEL_HANDLES)}
handle, cfg_rel = MODEL_HANDLES[MODEL]
KAGGLE = 'kaggle'
M_TRAIN = Path('/content/models') / MODEL
if not any(M_TRAIN.glob('**/config.json')):
    M_TRAIN.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run([KAGGLE, 'models', 'instances', 'versions', 'download', handle, '-p', str(M_TRAIN), '--untar'],
                       capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:]); print(f'model download {{time.time()-t0:.0f}}s')
M_TRAIN = next(M_TRAIN.glob('**/config.json')).parent
print('train base:', M_TRAIN, sorted(p.name for p in M_TRAIN.iterdir())[:12])
DATA_DIR = Path('/content/data'); DATA_DIR.mkdir(exist_ok=True)
r = subprocess.run([KAGGLE, 'datasets', 'download', '-d', DATA_DATASET, '-p', str(DATA_DIR), '--unzip', '--force'],
                   capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-800:])
DATA = next(DATA_DIR.glob('**/train.jsonl'))
print(DATA, sum(1 for _ in open(DATA)), 'rows')"""),
        cell("""# ===== 4. 配置 + 渲染一条样本 =====
import yaml
cfg = yaml.safe_load((WORK / cfg_rel).read_text())
o = OVERRIDES
cfg['max_seq_length'] = o['max_seq_length']
cfg['lora'].update(r=o['r'], alpha=o['alpha'])
cfg['train'].update(epochs=o['epochs'], grad_accum=o['grad_accum'], lr=o['lr'])
if MODEL == 'e4b' and GPU_GB < 30:
    # Gemma 4 有 head_dim=512 的注意力层，PyTorch 只能用 O(n²) 的实现：24GB 卡上 14k 序列会 OOM（Kaggle v7 实测）
    # L4（22.5 GB）：8192 在 r4 第 4 步 OOM（loss 位置 logits 1.9 GB），6144 + expandable_segments 能跑完（2026-11-17）
    print(f'WARNING: {GPU_GB:.0f} GB 显卡，序列降到 6144；超过的样本会被跳过。')
    cfg['max_seq_length'] = 6144
if MODEL == '31b':
    assert GPU_GB >= 70, '31B QLoRA 建议 H100 80GB'
    cfg['max_seq_length'] = min(cfg['max_seq_length'], 8192)
cfg['data']['train'] = str(DATA); cfg['data'].pop('eval', None)
CFG_RUN = WORK / 'run_config.yaml'; CFG_RUN.write_text(yaml.safe_dump(cfg))
print('config:', cfg['max_seq_length'], cfg['lora'], cfg['train'])
r = subprocess.run([sys.executable, str(WORK / 'finetune/sft/train_sft.py'), '--config', str(CFG_RUN), '--base-model', str(M_TRAIN),
                    '--print-sample'], capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-3000:])"""),
        cell("""# ===== 5. 训练（子进程，结束后显存释放）=====
ADAPTER = Path('/content/adapters') / RUN_NAME
cmd = [sys.executable, str(WORK / 'finetune/sft/train_sft.py'), '--config', str(CFG_RUN), '--base-model', str(M_TRAIN),
       '--output-dir', str(ADAPTER)]
if MAX_STEPS > 0:
    cmd += ['--max-steps', str(MAX_STEPS)]
t0 = time.time()
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
LOG = open(Path(DRIVE_DIR if USE_DRIVE else '/content', f'train_{RUN_NAME}.log'), 'w')
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    LOG.write(line); LOG.flush()
    if 'it/s]' not in line and 's/it]' not in line:
        print(line, end='')
LOG.close()
p.wait(); print(f'exit={p.returncode}  {(time.time()-t0)/60:.1f} min')
assert p.returncode == 0"""),
        cell("""# ===== 6. 检查 adapter → 存 Drive → 可选上传 Kaggle =====
import shutil
r = subprocess.run([sys.executable, str(WORK / 'finetune/export/check_adapter.py'), str(ADAPTER)], capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:])
assert 'BLOCKING' not in r.stdout, 'adapter 不合规，先别上传'
if USE_DRIVE:
    dest = Path(DRIVE_DIR, 'adapters', RUN_NAME)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(ADAPTER, dest, ignore=shutil.ignore_patterns('README.md', 'checkpoint-*'))
    print('saved to Drive:', dest, sorted(p.name for p in dest.iterdir()))
if UPLOAD_DATASET:
    up = Path('/content/upload') / RUN_NAME
    shutil.rmtree(up, ignore_errors=True); up.mkdir(parents=True)
    for f in ('adapter_config.json', 'adapter_model.safetensors'):
        shutil.copy(ADAPTER / f, up / f)
    (up / 'dataset-metadata.json').write_text(json.dumps({'title': UPLOAD_DATASET.split('/')[-1], 'id': UPLOAD_DATASET,
                                                          'licenses': [{'name': 'other'}]}))
    exists = subprocess.run([KAGGLE, 'datasets', 'status', UPLOAD_DATASET], capture_output=True, text=True).returncode == 0
    args = ['datasets', 'version', '-p', str(up), '-m', RUN_NAME] if exists else ['datasets', 'create', '-p', str(up)]
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    print(r.stdout[-800:], r.stderr[-800:])"""),
        cell("""## 下一步
- 评测在 Kaggle 上做（和评分端同硬件）：本地
  `make_collect_notebook.py --model gemma-4-e4b-it-qat-w4a16-ct --split eval/splits/dev.txt --bundles agent/bundles/a00_budgetfit_024,agent/bundles/a00_budgetfit_024:lora --adapter-dataset <UPLOAD_DATASET>`。
- 计算单元：A100 约 12 单元/小时、L4 约 5、H100 更高（以 Colab 显示为准）。训练完记得 Runtime → Disconnect and delete runtime，避免空转扣单元。""", "markdown"),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def upload_code() -> None:
    """把 EMBED 里的训练代码打包成 g4da_code.tgz，上传 / 更新 Kaggle 私有数据集 CODE_DATASET。"""
    import subprocess
    import tarfile
    d = ROOT / "outputs/datasets/g4da-train-code"
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(d / "g4da_code.tgz", "w:gz") as t:
        for f in EMBED:
            t.add(ROOT / f, arcname=f)
    (d / "dataset-metadata.json").write_text(json.dumps({"title": CODE_DATASET.split("/")[-1], "id": CODE_DATASET,
                                                         "licenses": [{"name": "other"}]}))
    k = str(ROOT / ".venv/bin/kaggle")
    exists = subprocess.run([k, "datasets", "status", CODE_DATASET], capture_output=True, text=True).returncode == 0
    args = ["datasets", "version", "-p", str(d), "-m", "update code"] if exists else ["datasets", "create", "-p", str(d)]
    r = subprocess.run([k, *args], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-500:])


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload-code", action="store_true", help="同时把训练代码上传 / 更新到 Kaggle 数据集")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--upload-dataset", default=None, help="训练完把 adapter 上传到这个 Kaggle 数据集")
    ap.add_argument("--data-dataset", default="zhankaizhang/g4da-sft-31b-r1")
    ap.add_argument("--run-name", default="e4b_sft_colab_r1")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--use-drive", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "finetune/colab/g4da_sft_colab.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(build(a.max_steps, a.upload_dataset, a.data_dataset, a.run_name, a.epochs, a.use_drive), ensure_ascii=False, indent=1))
    print("wrote", out)
    if a.upload_code:
        upload_code()


if __name__ == "__main__":
    main()
