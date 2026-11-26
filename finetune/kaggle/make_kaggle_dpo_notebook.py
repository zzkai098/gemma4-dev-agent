#!/usr/bin/env python3
"""生成 Kaggle 4×L4 上的 E4B LoRA DPO notebook（Colab 版 finetune/colab/make_colab_dpo_notebook.py 的 Kaggle 移植）。

    .venv/bin/python finetune/kaggle/make_kaggle_dpo_notebook.py           # 只生成
    .venv/bin/python finetune/kaggle/make_kaggle_dpo_notebook.py --push    # 推成私有 notebook（CPU，没 GPU 时第 2 格直接停，不耗配额）

用法：推上去后在网页上把 notebook + 数据集 zhankaizhang/g4da-dpo 共享给队友（编辑权限），
队友在编辑器里把加速器改成 GPU L4×4 → Save Version → Save & Run All，消耗的是运行者自己的 GPU 配额。

与 Colab 版的区别：
- 代码 + 数据从挂载的数据集读（g4da_dpo.tgz），底座从 model_sources 读，不需要 Secret / Drive。
- 开网 pip 安装与 Colab 相同的版本（transformers 5.13.1 / peft 0.21.2 / accelerate 1.15.0 / 最新 trl）。
- 4 张 L4 共 96 GB：train_dpo.py 的 device_map="auto" 把模型分到 4 张卡上（单进程），所以序列长度可以开到 8192。
  逐卡串行，速度≈单卡；估计 132 步 × 约 170 s ≈ 6–7 小时，在 Kaggle 12 小时上限内。
- checkpoint 每 11 步存到 /kaggle/working（全部保留），跑完自动成为 notebook 输出。
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLUG = "g4da-dpo-e4b"
DATASET = "zhankaizhang/g4da-dpo"
MODEL = "google/gemma-4/transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2"


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def build() -> dict:
    cells = [
        cell("""# Gemma 4 E4B · LoRA DPO（Kaggle 4×L4）

由 `finetune/kaggle/make_kaggle_dpo_notebook.py` 生成。

**运行方法**：右侧 *Session options* → **Accelerator = GPU L4 x4**，*Internet = On* → 右上 **Save Version → Save & Run All (Commit)**。
跑完（约 6–7 小时）adapter 和全部 checkpoint 在输出目录 `adapters/e4b_dpo_v1/`。

| 步骤 | 内容 |
|---|---|
| 1 | 设置 |
| 2 | GPU 检查 + 安装依赖 |
| 3 | 解包代码 + 数据，找到底座 |
| 4 | 截断 + 格式转换 → dry-run（渲染模板、统计 token 长度） |
| 5 | 训练（3 epoch，lr 5e-5，每 11 步存 checkpoint，全部保留） |
| 6 | 指标汇总 + 检查 adapter |""", "markdown"),
        cell("""# ===== 1. 设置 =====
RUN_NAME = 'e4b_dpo_v1'
LR = 5e-5               # 冒烟用 5e-6 时 margins 只有 ±0.02，模型几乎没动
EPOCHS = 3              # 约 44 步一个 epoch；checkpoint-44 / 88 / 132 = 各 epoch 末
SAVE_STEPS = 11         # 每 1/4 epoch 存一次，全部保留
EVAL_STEPS = 22         # 每半个 epoch 在 eval 集上算一次
MAX_PROMPT_CHARS = 20000   # 约 3 字符 / token
MAX_LEN = 8192             # 4×L4 分片：8192 稳妥；10240 会把总时长推到 9 小时以上"""),
        cell("""# ===== 2. GPU 检查 + 依赖 =====
import glob, os, subprocess, sys, json, time, tarfile
from pathlib import Path
out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()
print('GPU:\\n' + (out or 'none'))
if not out:
    raise SystemExit('没有 GPU：右侧 Session options → Accelerator 选 GPU L4 x4 后再运行')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.13.1', 'peft==0.21.2', 'accelerate==1.15.0',
                'trl', 'datasets', 'bitsandbytes', 'pyyaml'], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch, transformers, peft, trl; print(torch.__version__, transformers.__version__, peft.__version__, trl.__version__, torch.cuda.device_count())'],
                     capture_output=True, text=True)
print('torch / transformers / peft / trl / gpus:', out.stdout.strip(), out.stderr[-1500:])"""),
        cell("""# ===== 3. 解包代码 + 数据，找到底座 =====
WORK = Path('/kaggle/working/g4da'); WORK.mkdir(parents=True, exist_ok=True)
tgz = sorted(glob.glob('/kaggle/input/**/g4da_dpo.tgz', recursive=True))
assert tgz, '没找到 g4da_dpo.tgz：确认右侧 Input 里挂了数据集 zhankaizhang/g4da-dpo'
with tarfile.open(tgz[0]) as t:
    t.extractall(WORK)
print(sorted(str(p.relative_to(WORK)) for p in WORK.rglob('*') if p.is_file()))
cfgs = sorted(glob.glob('/kaggle/input/**/gemma-4-e4b-it-qat-q4_0-unquantized*/**/config.json', recursive=True)) or \\
       sorted(glob.glob('/kaggle/input/**/config.json', recursive=True))
assert cfgs, '没找到底座：确认 Input 里挂了模型 gemma-4-e4b-it-qat-q4_0-unquantized（需要先在模型页同意 Gemma 许可）'
M = Path(cfgs[0]).parent
print('base:', M)"""),
        cell("""# ===== 4. 截断 + 格式转换 → dry-run =====
cmd = [sys.executable, str(WORK / 'finetune/dpo/prepare_dpo.py'),
       '--pairs', str(WORK / 'data/dpo/gold_pairs_strict.jsonl'), str(WORK / 'data/dpo/oldstring_pairs.jsonl'),
       '--system-file', str(WORK / 'agent/bundles/a15_e4b_lean/prompts/system.md'), '--no-thinking',
       '--max-prompt-chars', str(MAX_PROMPT_CHARS), '--out-dir', '/kaggle/working/dpo_prepared']
r = subprocess.run(cmd, capture_output=True, text=True); print(r.stdout[-2500:], r.stderr[-2000:])
BASE_CMD = [sys.executable, str(WORK / 'finetune/dpo/train_dpo.py'), '--config', str(WORK / 'finetune/dpo/configs/e4b_dpo.yaml'),
            '--base-model', str(M), '--max-length', str(MAX_LEN),
            '--train', '/kaggle/working/dpo_prepared/train.jsonl', '--eval', '/kaggle/working/dpo_prepared/eval.jsonl']
r = subprocess.run(BASE_CMD + ['--out', '/kaggle/working/adapters/dry', '--dry-run'], capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-3000:])
assert r.returncode == 0"""),
        cell("""# ===== 5. 训练（子进程）=====
ADAPTER = Path('/kaggle/working/adapters', RUN_NAME)
cmd = BASE_CMD + ['--out', str(ADAPTER), '--lr', str(LR), '--epochs', str(EPOCHS), '--eval-steps', str(EVAL_STEPS),
                  '--save-steps', str(SAVE_STEPS), '--keep-all']
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
LOG = open(f'/kaggle/working/train_{RUN_NAME}.log', 'w')
t0 = time.time()
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    LOG.write(line); LOG.flush()
    if "{'loss" in line or "{'eval_loss" in line or "{'train_runtime" in line:
        d = line[line.index('{'):].strip()
        try:
            import ast; m = ast.literal_eval(d)
            print(f'[{(time.time()-t0)/60:.0f} min]', {k: m[k] for k in m if any(t in k for t in ('loss', 'accuracies', 'margins', 'logps', 'learning_rate', 'epoch', 'runtime'))})
        except Exception:
            print(d[:400])
    elif 'it/s]' not in line and 's/it]' not in line:
        print(line, end='')
LOG.close(); p.wait()
print(f'exit={p.returncode}  {(time.time()-t0)/60:.1f} min')
subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv'])
assert p.returncode == 0"""),
        cell("""# ===== 6. 指标汇总 + 检查 adapter =====
log = json.loads((ADAPTER / 'train_log.json').read_text())
for e in log:
    if 'eval_loss' in e:
        print(f"step {e.get('step')}: eval_loss {e['eval_loss']:.4f}  acc {e.get('eval_rewards/accuracies', 0):.3f}  "
              f"margin {e.get('eval_rewards/margins', 0):.3f}  logp_chosen {e.get('eval_logps/chosen', 0):.1f}")
r = subprocess.run([sys.executable, str(WORK / 'finetune/export/check_adapter.py'), str(ADAPTER)], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-1500:])
print('adapter:', ADAPTER, sorted(p.name for p in ADAPTER.iterdir()))
import shutil; shutil.rmtree(WORK, ignore_errors=True)   # 输出里只留 adapters / 日志 / 处理后的数据"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--push", action="store_true", help="推成私有 notebook（不带 GPU，不耗配额）")
    a = ap.parse_args()
    work = ROOT / "outputs/kernels" / SLUG
    work.mkdir(parents=True, exist_ok=True)
    nb = json.dumps(build(), ensure_ascii=False, indent=1)
    (work / f"{SLUG}.ipynb").write_text(nb)
    (ROOT / "finetune/kaggle" / f"{SLUG}.ipynb").write_text(nb)
    meta = {"id": f"zhankaizhang/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": True,
            "dataset_sources": [DATASET], "model_sources": [MODEL], "competition_sources": [], "kernel_sources": []}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("wrote", work)
    if a.push:
        r = subprocess.run([str(ROOT / "agent/tools/kg.sh"), "kernels", "push", "-p", str(work)], capture_output=True, text=True)
        print(r.stdout, r.stderr)


if __name__ == "__main__":
    main()
