#!/usr/bin/env python3
"""生成 Kaggle 4×L4（断网）上的 E4B SFT notebook，并可直接推送运行。

    .venv/bin/python finetune/kaggle/make_kaggle_sft_notebook.py                 # 只生成
    .venv/bin/python finetune/kaggle/make_kaggle_sft_notebook.py --push          # 生成并推送运行（消耗 GPU 配额）
    .venv/bin/python finetune/kaggle/make_kaggle_sft_notebook.py --data-dataset <user>/<sft-data> --mode full

notebook 做 6 步：
  A. 同源检查：比赛的 w4a16-ct 权重 vs 训练底座 qat-q4_0-unquantized（+ 普通 -it 作对照）
  B. 准备数据：挂了 SFT 数据集就用它；否则（smoke 模式）用内置样例造几十条
  C. 渲染一条样本，打印"计入 loss 的部分"，人工确认 thinking / tool call 格式
  D. 训练 LoRA（子进程，跑完释放显存）
  E. check_adapter：张量名是否官方格式、lora_B 非零
  F. 用 vLLM 在 w4a16-ct 底座上挂 adapter：base 和 adapter 的 logprobs 必须不同；长 prompt 不挂起
需要的代码文件直接嵌进 notebook（Kaggle 上没有本仓库）。
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EMBED = ["finetune/sft/train_sft.py", "finetune/sft/sft_data.py", "finetune/sft/configs/e4b_lora.yaml",
         "finetune/export/check_adapter.py", "finetune/kaggle/check_same_origin.py", "finetune/data/to_chat_format.py"]
SLUG = "g4da-sft-e4b"
MODELS = {
    "train": "google/gemma-4/transformers/gemma-4-e4b-it-qat-q4_0-unquantized/2",
    "serve": "google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2",
    "control": "google/gemma-4/transformers/gemma-4-e4b-it/1",
}


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def build(mode: str, data_dataset: str | None, user: str, full_max_seq: int = 14336, full_epochs: int = 3,
          full_grad_accum: int = 2) -> dict:
    files = {f: (ROOT / f).read_text(encoding="utf-8") for f in EMBED}
    wheels_ds = f"{user}/g4da-train-wheels"
    cells = [
        cell(f"""# Gemma 4 E4B · LoRA SFT on Kaggle 4×L4（断网）

由 `finetune/kaggle/make_kaggle_sft_notebook.py` 生成。模式：**{mode}**。

| 步骤 | 内容 |
|---|---|
| A | 同源检查：比赛推理底座 w4a16-ct vs 训练底座 qat-q4_0-unquantized（普通 -it 作对照） |
| B | 准备 SFT 数据 |
| C | 渲染一条样本，确认只对 assistant 部分算 loss |
| D | 训练 LoRA |
| E | 检查 adapter（张量名格式、非零） |
| F | 在 w4a16-ct 上用 vLLM 挂 adapter，确认输出确实改变、长 prompt 不挂起 |

挂载：比赛数据、`metric/gemma-4-developer-agent-wheelhouse`、`{wheels_ds}`（peft/accelerate），
模型 {', '.join('`' + m.split('/')[3] + '`' for m in MODELS.values())}""", "markdown"),
        cell(f"""import glob, json, os, subprocess, sys, time
from pathlib import Path

MODE = {mode!r}            # 'smoke'：内置样例 + 20 步；'full'：用挂载的 SFT 数据完整训练
FULL_MAX_SEQ, FULL_EPOCHS, FULL_GRAD_ACCUM = {full_max_seq}, {full_epochs}, {full_grad_accum}
WORK = Path('/kaggle/working/g4da'); WORK.mkdir(parents=True, exist_ok=True)
FILES = json.loads({json.dumps(json.dumps(files, ensure_ascii=False))})
for name, text in FILES.items():
    p = WORK / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text, encoding='utf-8')

def find(*patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(patterns)

M_TRAIN = find('/kaggle/input/models/google/gemma-4/transformers/gemma-4-e4b-it-qat-q4_0-unquantized/*', '/kaggle/input/**/gemma-4-e4b-it-qat-q4_0-unquantized*/**/config.json').resolve()
M_SERVE = find('/kaggle/input/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/*', '/kaggle/input/**/gemma-4-e4b-it-qat-w4a16-ct*/**/config.json').resolve()
try:
    M_CTRL = find('/kaggle/input/models/google/gemma-4/transformers/gemma-4-e4b-it/*')
except FileNotFoundError:
    M_CTRL = None
M_TRAIN, M_SERVE = [p.parent if p.name == 'config.json' else p for p in (M_TRAIN, M_SERVE)]
WHEELHOUSE = find('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse', '/kaggle/input/*gemma-4-developer-agent-wheelhouse*')
TRAIN_WHEELS = find('/kaggle/input/datasets/*/g4da-train-wheels', '/kaggle/input/*g4da-train-wheels*')
print('train base :', M_TRAIN); print('serve base :', M_SERVE); print('control    :', M_CTRL)
print('wheelhouse :', WHEELHOUSE); print('train wheels:', TRAIN_WHEELS)
subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'])"""),
        cell("""# 安装：官方 wheelhouse（transformers 5.13.1 / vLLM 0.19.1 / compressed_tensors …）+ peft / accelerate
for pth in glob.glob('/usr/local/lib/python*/dist-packages/*cutlass*.pth'):
    os.unlink(pth)
tmp = Path('/tmp/wheelhouse'); tmp.mkdir(exist_ok=True)
for w in list(WHEELHOUSE.glob('*.whl')) + list(TRAIN_WHEELS.glob('*.whl')):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp / name).exists():
        os.symlink(w, tmp / name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *map(str, tmp.glob('*.whl'))], check=True)
out = subprocess.run([sys.executable, '-c', 'import torch, transformers, peft, accelerate; print(torch.__version__, transformers.__version__, peft.__version__, accelerate.__version__, torch.cuda.device_count())'], capture_output=True, text=True)
print('torch / transformers / peft / accelerate / gpus:', out.stdout.strip(), out.stderr[-2000:])"""),
        cell("## A. 同源检查", "markdown"),
        cell("""args = [sys.executable, str(WORK / 'finetune/kaggle/check_same_origin.py'), '--w4a16', str(M_SERVE), '--train', str(M_TRAIN), '--layers', '0', '20', '40']
if M_CTRL:
    args += ['--control', str(M_CTRL)]
r = subprocess.run(args, capture_output=True, text=True); print(r.stdout[-6000:], r.stderr[-3000:])"""),
        cell("## B. 准备 SFT 数据", "markdown"),
        cell(f"""DATA = WORK / 'data/train.jsonl'; DATA.parent.mkdir(parents=True, exist_ok=True)
DATA_DS = {('/kaggle/input/datasets/' + data_dataset) if data_dataset else None!r}
if MODE == 'full':
    src = find(f'{{DATA_DS}}/*.jsonl', '/kaggle/input/**/train.jsonl')
    DATA.write_text(src.read_text()); print('using', src)
else:
    sys.path.insert(0, str(WORK / 'finetune/data'))
    import copy
    from to_chat_format import SAMPLE, TOOL_SCHEMAS, to_messages, truncate
    rows = []
    for i in range(32):   # 造几十条略有差别的样本，只为验证流程，不追求效果
        s = copy.deepcopy(SAMPLE); s['user'] = s['user'] + f' (variant {{i}})'
        rows.append({{'messages': truncate(to_messages(s), 60000), 'tools': TOOL_SCHEMAS}})
    DATA.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\\n' for r in rows))
print(DATA, sum(1 for _ in open(DATA)), 'rows')"""),
        cell("## C. 渲染一条样本（人工确认格式和 loss 掩码）", "markdown"),
        cell("""CFG = WORK / 'finetune/sft/configs/e4b_lora.yaml'
import yaml
cfg = yaml.safe_load(CFG.read_text())
if MODE == 'smoke':   # 冒烟：小 rank、短序列、少步数
    cfg['lora']['r'], cfg['lora']['alpha'], cfg['max_seq_length'] = 8, 16, 4096
    cfg['train'].update(grad_accum=1, epochs=1)
else:                 # full：数据已按 ≤50k 字符切窗（最长 13.6k token，本地真实 tokenizer 测）；>14k 在 head_dim=512 层 O(n²) 注意力会 OOM（v7）
    cfg['max_seq_length'] = FULL_MAX_SEQ
    cfg['train'].update(epochs=FULL_EPOCHS, grad_accum=FULL_GRAD_ACCUM)
print('config:', cfg['max_seq_length'], cfg['lora'], cfg['train'])
cfg['data']['train'] = str(DATA); cfg['data'].pop('eval', None)
CFG_RUN = WORK / 'run_config.yaml'; CFG_RUN.write_text(yaml.safe_dump(cfg))
r = subprocess.run([sys.executable, str(WORK / 'finetune/sft/train_sft.py'), '--config', str(CFG_RUN), '--base-model', str(M_TRAIN), '--print-sample'], capture_output=True, text=True)
print(r.stdout[-9000:], r.stderr[-4000:])"""),
        cell("## D. 训练 LoRA（子进程，结束后显存释放）", "markdown"),
        cell("""ADAPTER = Path('/kaggle/working/adapters/main_lora')
t0 = time.time()
cmd = [sys.executable, str(WORK / 'finetune/sft/train_sft.py'), '--config', str(CFG_RUN), '--base-model', str(M_TRAIN), '--output-dir', str(ADAPTER)]
if MODE == 'smoke':
    cmd += ['--max-steps', '20']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end='')
p.wait(); print(f'exit={p.returncode}  {(time.time()-t0)/60:.1f} min')
assert p.returncode == 0"""),
        cell("## E. 检查 adapter", "markdown"),
        cell("""r = subprocess.run([sys.executable, str(WORK / 'finetune/export/check_adapter.py'), str(ADAPTER)], capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:])
if 'BLOCKING' in r.stdout and '张量名' in r.stdout:
    print('尝试自动修正前缀 ...')
    r = subprocess.run([sys.executable, str(WORK / 'finetune/export/check_adapter.py'), str(ADAPTER), '--fix-prefix'], capture_output=True, text=True); print(r.stdout)
    for b in ADAPTER.glob('*.bak'):
        b.unlink()"""),
        cell("## F. 在比赛推理底座（w4a16-ct）上用 vLLM 挂 adapter", "markdown"),
        cell("""import requests
BUNDLE = Path('/kaggle/working/bundle'); (BUNDLE / 'adapters').mkdir(parents=True, exist_ok=True)
subprocess.run(['cp', '-r', str(ADAPTER), str(BUNDLE / 'adapters/')], check=True)
(BUNDLE / 'agent.yaml').write_text('name: swe_agent\\nmodel: gemma-4-e4b-it-qat-w4a16-ct\\nadapter: main_lora\\ninstruction: test\\ntools:\\n  - run_command\\n')
from adk_submission import VllmConfig, VllmServer, discover_adapters
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS
adapters = discover_adapters(str(BUNDLE), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
amap = getattr(adapters, 'adapters', None) or {}
ranks = [r for i in amap.values() if (r := getattr(i, 'rank', None))]
print('discovered adapters:', {k: getattr(v, 'rank', None) for k, v in amap.items()})
import torch
# v3 实测：E4B + LoRA + util 0.90 在 CUDA graph 捕获时 OOM（KV 按 15.4 GiB 分配，没算 LoRA 双份 graph 的 4.5 GiB）。
# 让 vLLM 分配 KV 时扣掉 graph 显存（论坛：scorer 带 LoRA 时 KV 少约 24%，推测是同一机制）
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
server = VllmServer(VllmConfig(model=str(M_SERVE), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
                               max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
                               enable_lora=bool(amap), max_loras=max(1, len(amap)), max_lora_rank=max(ranks) if ranks else 16,
                               scheduler_reserve_full_isl=False, tensor_parallel_size=torch.cuda.device_count(), startup_timeout=900),
                    adapter_manifest=adapters)
server.start()
BASE = 'http://127.0.0.1:8000/v1'
print(requests.get(f'{BASE}/models').json())"""),
        cell("""def probe(model, prompt, max_tokens=24):
    r = requests.post(f'{BASE}/chat/completions', timeout=900, json={
        'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'max_tokens': max_tokens,
        'logprobs': True, 'top_logprobs': 1, 'chat_template_kwargs': {'enable_thinking': False}}).json()
    ch = r['choices'][0]
    return ch['message']['content'], [t['logprob'] for t in ch['logprobs']['content']]

served = [m['id'] for m in requests.get(f'{BASE}/models').json()['data']]
base_id = next(m for m in served if 'main_lora' not in m)
q = 'List the first ten prime numbers.'
tb, lb = probe(base_id, q); ta, la = probe('main_lora', q)
diff = max(abs(x - y) for x, y in zip(lb, la))
print('base   :', tb); print('adapter:', ta); print(f'max |Δlogprob| = {diff:.4g}  →', 'adapter 生效 ✅' if diff > 1e-3 else 'adapter 没有改变输出 ❌')
t0 = time.time(); long_prompt = 'word ' * 18000 + '\\nSummarize in one word.'
txt, _ = probe('main_lora', long_prompt, 8); print(f'~18k token prompt 用时 {time.time()-t0:.0f}s →', repr(txt))
server.stop()"""),
        cell("""## 结果怎么看
- **A**：`cos(train)` > 0.99 且明显高于 `cos(control)` → 训练底座选对了。
- **C**：打印的"计入 loss 的部分"应该只有 assistant 的思考 + 工具调用 + 回复，不包含 issue 文本和工具输出。
- **E**：OK（张量名为 `base_model.model.model.language_model.layers.N...`，lora_B 非零）。
- **F**：`adapter 生效 ✅`，长 prompt 能返回。全部通过，才进入用真实轨迹训练的阶段。
adapter 保存在输出目录 `adapters/main_lora/`。""", "markdown"),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


DOCKER_IMAGE = ("gcr.io/kaggle-private-byod/python@sha256:"
                "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461")  # ryanholbrook/getting-started 的镜像


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--data-dataset", default=None, help="SFT 数据所在的 Kaggle 数据集 owner/slug（full 模式需要）")
    ap.add_argument("--max-seq", type=int, default=14336)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--push", action="store_true", help="推送并运行（4×L4，消耗约 1 小时 ×2 的 GPU 配额）")
    ap.add_argument("--accelerator", default="NvidiaL4")  # 官方 Getting Started 的 machine_shape（4×L4）
    a = ap.parse_args()
    user = json.loads((Path.home() / ".kaggle/credentials.json").read_text())["username"]
    work = ROOT / "outputs/kernels" / SLUG
    work.mkdir(parents=True, exist_ok=True)
    nb = build(a.mode, a.data_dataset, user, a.max_seq, a.epochs, a.grad_accum)
    (work / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    (ROOT / "finetune/kaggle" / f"{SLUG}.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": False,
            "machine_shape": a.accelerator, "competition_sources": ["gemma-4-developer-agent"],
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", f"{user}/g4da-train-wheels"]
                               + ([a.data_dataset] if a.data_dataset else []),
            "model_sources": list(MODELS.values()), "kernel_sources": [],
            # 官方 wheelhouse 全是 cp312 wheel；Kaggle 默认镜像已是 Python 3.13 → 固定到官方 notebook 的镜像
            "docker_image": DOCKER_IMAGE, "docker_image_pinning_type": "original"}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("wrote", work / f"{SLUG}.ipynb", "and finetune/kaggle/" + f"{SLUG}.ipynb")
    if a.push:
        r = subprocess.run([str(ROOT / ".venv/bin/kaggle"), "kernels", "push", "-p", str(work), "--accelerator", a.accelerator],
                           capture_output=True, text=True)
        print(r.stdout, r.stderr)


if __name__ == "__main__":
    main()
