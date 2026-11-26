#!/usr/bin/env python3
"""生成 Colab DPO 冒烟 / 训练 notebook，并把代码 + 配对数据打包上传成 Kaggle 私有数据集。

    python finetune/colab/make_colab_dpo_notebook.py              # 只生成 notebook
    python finetune/colab/make_colab_dpo_notebook.py --upload     # 同时打包上传 zhankaizhang/g4da-dpo（私有）

notebook：finetune/colab/g4da_dpo_colab.ipynb。在 Colab 里 File → Upload notebook 打开。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = "zhankaizhang/g4da-dpo"
FILES = [
    "finetune/dpo/prepare_dpo.py", "finetune/dpo/train_dpo.py", "finetune/dpo/configs/e4b_dpo.yaml",
    "finetune/data/to_chat_format.py", "finetune/export/check_adapter.py",
    "agent/bundles/a15_e4b_lean/prompts/system.md",
    "data/dpo/gold_pairs_strict.jsonl", "data/dpo/oldstring_pairs.jsonl",
]
MODEL_HANDLE = "google/gemma-4/transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2"


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def notebook() -> dict:
    cells = [
        cell(f"""# Gemma 4 E4B · LoRA DPO（Colab 单卡）

由 `finetune/colab/make_colab_dpo_notebook.py` 生成。数据：gold 改法配对 + old_string 纠错配对（约 360 对）。

**用前设置（一次）**：左侧 🔑 **Secrets** → `KAGGLE_API_TOKEN`，打开 *Notebook access*。

**显卡**：A100 最好（序列 10240）；L4 24GB 会自动把 prompt 截到 1.5 万字符、序列 6144。

| 步骤 | 内容 |
|---|---|
| 1 | 设置 |
| 2 | GPU / 依赖 |
| 3 | 下载代码 + 数据（Kaggle 私有数据集 `{DATASET}`）和训练底座 |
| 4 | 截断 + 格式转换，然后 dry-run：渲染模板、统计 token 长度（不加载模型） |
| 5 | 训练（3 个 epoch，lr 5e-5，L4 约 6 小时；checkpoint 每 11 步存 Drive、全部保留） |
| 6 | 看指标 + 检查 adapter |

**冒烟测试看什么**：不 OOM；`rewards/accuracies` 从约 0.5 往上走；`rewards/margins` 变大；`logps/chosen` 不能一路往下掉。

整个过程要保持某个 cell 在运行：空闲约 30 分钟 Colab 会回收运行时。""", "markdown"),
        cell("""# ===== 1. 设置 =====
RUN_NAME = 'e4b_dpo_v1'
MAX_STEPS = -1          # -1 = 按 EPOCHS 完整训练；冒烟可设 20
LR = 5e-5               # 冒烟用 5e-6 时 margins 只有 ±0.02，模型几乎没动
EPOCHS = 3              # 346 对 / 每步 8 对 ≈ 44 步一个 epoch；checkpoint-44 / 88 / 132 = 各 epoch 末
SAVE_STEPS = 11         # 每 1/4 epoch 存一次到 Drive，全部保留（断线后 RESUME=True 重跑 1→5 可续训）
EVAL_STEPS = 22         # 每半个 epoch 在 35 对 eval 上算一次
RESUME = False
USE_DRIVE = True        # 存一份 adapter 和日志到 Drive（需要本人点授权）
DRIVE_DIR = '/content/drive/MyDrive/g4da'
OLDSTRING_ALL = False   # True = oldstring 里改法也不同的配对（clean=False）也用"""),
        cell("""# ===== 2. GPU / 依赖 =====
import os, subprocess, sys, json, time
from pathlib import Path
out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
print('GPU:', out or 'none')
assert out, '没有 GPU：Runtime → Change runtime type → A100 / L4'
GPU_GB = float(out.split(',')[1]) / 1024
from google.colab import userdata
os.environ['KAGGLE_API_TOKEN'] = userdata.get('KAGGLE_API_TOKEN')
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    Path(DRIVE_DIR, 'adapters').mkdir(parents=True, exist_ok=True)
# transformers / peft / accelerate 与 SFT 训练环境一致；TRL 不固定版本，下面会打印实际版本（第一次跑通后写回这里）
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.13.1', 'peft==0.21.2', 'accelerate==1.15.0',
                'trl', 'datasets', 'bitsandbytes', 'pyyaml', 'kaggle>=2.0'], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch, transformers, peft, trl; print(torch.__version__, transformers.__version__, peft.__version__, trl.__version__)'],
                     capture_output=True, text=True)
print('torch / transformers / peft / trl:', out.stdout.strip(), out.stderr[-1500:])"""),
        cell(f"""# ===== 3. 下载代码 + 数据 + 训练底座 =====
import tarfile
WORK = Path('/content/g4da'); WORK.mkdir(exist_ok=True)
r = subprocess.run(['kaggle', 'datasets', 'download', '-d', '{DATASET}', '-p', '/content/dpo_dl', '--unzip', '--force'],
                   capture_output=True, text=True)
print(r.stdout[-500:], r.stderr[-500:])
with tarfile.open(next(Path('/content/dpo_dl').glob('**/g4da_dpo.tgz'))) as t:
    t.extractall(WORK)
print(sorted(str(p.relative_to(WORK)) for p in WORK.rglob('*') if p.is_file()))
M = Path('/content/models/e4b')
if not any(M.glob('**/config.json')):
    M.mkdir(parents=True, exist_ok=True); t0 = time.time()
    r = subprocess.run(['kaggle', 'models', 'instances', 'versions', 'download', '{MODEL_HANDLE}', '-p', str(M), '--untar'],
                       capture_output=True, text=True)
    print(r.stdout[-1000:], r.stderr[-1000:]); print(f'model download {{time.time()-t0:.0f}}s')
M = next(M.glob('**/config.json')).parent
print('base:', M)"""),
        cell("""# ===== 4. 截断 + 格式转换 → dry-run =====
BIG = GPU_GB >= 30
MAX_PROMPT_CHARS = 24000 if BIG else 15000     # 约 3 字符 / token
MAX_LEN = 10240 if BIG else 6144
print(f'GPU {GPU_GB:.0f} GB → prompt ≤ {MAX_PROMPT_CHARS} 字符, 序列 ≤ {MAX_LEN} token')
cmd = [sys.executable, str(WORK / 'finetune/dpo/prepare_dpo.py'),
       '--pairs', str(WORK / 'data/dpo/gold_pairs_strict.jsonl'), str(WORK / 'data/dpo/oldstring_pairs.jsonl'),
       '--system-file', str(WORK / 'agent/bundles/a15_e4b_lean/prompts/system.md'), '--no-thinking',
       '--max-prompt-chars', str(MAX_PROMPT_CHARS), '--out-dir', '/content/dpo_prepared']
if OLDSTRING_ALL:
    cmd.append('--all-oldstring')
r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout[-2500:], r.stderr[-2000:])
BASE_CMD = [sys.executable, str(WORK / 'finetune/dpo/train_dpo.py'), '--config', str(WORK / 'finetune/dpo/configs/e4b_dpo.yaml'),
            '--base-model', str(M), '--max-length', str(MAX_LEN),
            '--train', '/content/dpo_prepared/train.jsonl', '--eval', '/content/dpo_prepared/eval.jsonl']
r = subprocess.run(BASE_CMD + ['--out', '/content/adapters/dry', '--dry-run'], capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-3000:])
# 检查：train kept 应接近 357（L4 会少一些）；render_error 应为 0；
# prompt 结尾是工具输出 + 模型开口标记；chosen / rejected 是一次工具调用（Gemma 4 原生格式），不带思考"""),
        cell("""# ===== 5. 训练（子进程；这个 cell 一直运行到结束，防止 Colab 空闲回收）=====
ADAPTER = Path(DRIVE_DIR if USE_DRIVE else '/content', 'adapters', RUN_NAME)   # 直接写 Drive：合上电脑断线也不丢
cmd = BASE_CMD + ['--out', str(ADAPTER), '--lr', str(LR), '--epochs', str(EPOCHS), '--eval-steps', str(EVAL_STEPS),
                  '--save-steps', str(SAVE_STEPS), '--keep-all'] + (['--max-steps', str(MAX_STEPS)] if MAX_STEPS > 0 else []) + (['--resume'] if RESUME else [])
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
LOG = open(Path(DRIVE_DIR if USE_DRIVE else '/content', f'train_{RUN_NAME}.log'), 'w')
t0 = time.time()
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    LOG.write(line); LOG.flush()
    if "{'loss" in line or "{'eval_loss" in line or "{'train_runtime" in line:
        d = line[line.index('{'):].strip()   # 指标 dict 和进度条在同一行，只打印 dict 里关键的几项
        try:
            import ast; m = ast.literal_eval(d)
            print({k: m[k] for k in m if any(t in k for t in ('loss', 'accuracies', 'margins', 'logps', 'learning_rate', 'epoch', 'runtime'))})
        except Exception:
            print(d[:400])
    elif 'it/s]' not in line and 's/it]' not in line:
        print(line, end='')
LOG.close(); p.wait()
print(f'exit={p.returncode}  {(time.time()-t0)/60:.1f} min')
!nvidia-smi --query-gpu=memory.used,memory.total --format=csv"""),
        cell("""# ===== 6. 指标 + 检查 adapter + 存 Drive =====
import shutil
log = json.loads((ADAPTER / 'train_log.json').read_text())
keys = ['loss', 'rewards/accuracies', 'rewards/margins', 'logps/chosen', 'logps/rejected']
for e in log:
    if 'loss' in e or 'eval_loss' in e:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()
               if k in keys + ['step', 'eval_loss', 'eval_rewards/accuracies', 'eval_rewards/margins']})
r = subprocess.run([sys.executable, str(WORK / 'finetune/export/check_adapter.py'), str(ADAPTER)], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-1500:])
print('adapter:', ADAPTER, sorted(p.name for p in ADAPTER.iterdir()))
# 各次 eval 一览：选 eval_rewards/accuracies 高、eval_logps/chosen 没明显下降的那个 checkpoint
for e in log:
    if 'eval_loss' in e:
        print(f"step {e.get('step')}: eval_loss {e['eval_loss']:.4f}  acc {e.get('eval_rewards/accuracies', 0):.3f}  "
              f"margin {e.get('eval_rewards/margins', 0):.3f}  logp_chosen {e.get('eval_logps/chosen', 0):.1f}")
# 跑完记得 Runtime → Disconnect and delete runtime，避免空转扣计算单元"""),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                         "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 0}


def upload() -> None:
    d = ROOT / "outputs/datasets/g4da-dpo"
    d.mkdir(parents=True, exist_ok=True)
    with tarfile.open(d / "g4da_dpo.tgz", "w:gz") as t:
        for f in FILES:
            t.add(ROOT / f, arcname=f)
    (d / "dataset-metadata.json").write_text(json.dumps({"title": DATASET.split("/")[-1], "id": DATASET,
                                                         "licenses": [{"name": "other"}]}))
    k = str(ROOT / ".venv/bin/kaggle")
    exists = subprocess.run([k, "datasets", "status", DATASET], capture_output=True, text=True).returncode == 0
    args = ["datasets", "version", "-p", str(d), "-m", "update"] if exists else ["datasets", "create", "-p", str(d)]
    r = subprocess.run([k, *args], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip()[-600:])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    out = ROOT / "finetune/colab/g4da_dpo_colab.ipynb"
    out.write_text(json.dumps(notebook(), ensure_ascii=False, indent=1))
    print("notebook →", out)
    if a.upload:
        upload()


if __name__ == "__main__":
    main()
