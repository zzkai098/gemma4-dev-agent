#!/usr/bin/env python3
"""生成 Colab（单张 L4 / A100）版轨迹采集 notebook：复用 Kaggle 采集 notebook 的全部代码，只换"环境准备"部分。

    .venv/bin/python finetune/colab/make_colab_collect_notebook.py --run smoke20 --source fresh --fresh-split issue \
        --fresh-gold-csv data/freshswe/fresh_gold_check_issue.csv --seeds 1 --n-tasks 20
    → finetune/colab/g4da_colab_collect_<run>.ipynb（上传到 Google Drive，用 Colab 打开）

Colab 上的流程（notebook 里每个 cell 一步）：
  1. 挂载 Google Drive（结果写到 MyDrive/g4da/<run>/，断线不丢）；从 Colab Secrets 读 Kaggle 凭据
     （KAGGLE_API_TOKEN，或 KAGGLE_USERNAME + KAGGLE_KEY；由用户自己在左侧钥匙图标里填写）
  2. 用 Kaggle API 下载 比赛数据 / 官方 wheelhouse / Kirchner wheels + pythons / FreshSWE-Py / 模型，
     摆成和 Kaggle 一样的 input/working 结构（放在 /content/kg/，Colab 的 /kaggle/input 是只读的），采集代码一行不改
  3. uv 建 Python 3.12 venv：官方 vllm 0.19.1 wheel + 从 PyPI 解析它要的 torch（Kaggle 镜像里自带，Colab 没有）
  4. 把采集代码写成 /content/collect.py，nohup 后台运行（浏览器断开、cell 中断都不影响），日志写到 Drive
  5. 监控 cell：看进度；重新运行第 4 步会自动跳过 Drive 里已完成的 (seed, task)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "finetune/kaggle"))
import make_collect_notebook as mc  # noqa: E402

DATASETS = ["metric/gemma-4-developer-agent-wheelhouse", "zbigniewkirchner/gemma-4-agent-local-eval-wheels",
            "zbigniewkirchner/gemma-4-agent-local-eval-pythons"]

RESUME_OLD = """jobs = [(s, t) for t in picked for s in VARIANTS if not VARIANTS[s].get('lora') or t in LORA_TASKS]   # 按题交错：同一题的各变体时间上挨着，配对更公平
rows, t_all = [], time.time()"""
RESUME_NEW = """# ---- Colab：从 Drive 续跑 + 定期同步 ----
DRIVE_OUT = Path(os.environ['G4DA_DRIVE_OUT']); DRIVE_OUT.mkdir(parents=True, exist_ok=True)
_last_sync = [0.0]


def sync(force=False):
    if force or time.time() - _last_sync[0] > 120:
        subprocess.run(['rsync', '-a', '/kaggle/working/collect', '/kaggle/working/collect.csv', str(DRIVE_OUT) + '/'],
                       capture_output=True)
        _last_sync[0] = time.time()


done_rows = []
if (DRIVE_OUT / 'collect.csv').exists():
    _prev = pd.read_csv(DRIVE_OUT / 'collect.csv')
    done_rows = _prev[_prev['error'].fillna('') == ''].to_dict('records')   # 出错的重跑
    subprocess.run(['rsync', '-a', str(DRIVE_OUT / 'collect') + '/', '/kaggle/working/collect/'], capture_output=True)
_done = {(r['seed'], r['task']) for r in done_rows}
jobs = [(s, t) for t in picked for s in VARIANTS if (s, t) not in _done and (not VARIANTS[s].get('lora') or t in LORA_TASKS)]   # 按题交错
print(f'resume: {len(_done)} done, {len(jobs)} to run', flush=True)
rows, t_all = list(done_rows), time.time()"""
SAVE_OLD = "        pd.DataFrame(rows).to_csv('/kaggle/working/collect.csv', index=False)\n"
SAVE_NEW = SAVE_OLD + "        sync()\n"


def collect_script(a) -> str:
    nb = mc.build(a)
    parts = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    src = "\n\n".join(parts)
    extra_old = "glob.glob('/kaggle/input/**/inline_snapshot-*.whl', recursive=True)"
    extra_new = "glob.glob('/kaggle/input/gemma-4-agent-local-eval-wheels/**/inline_snapshot-*.whl', recursive=True)"
    for old, new in ((RESUME_OLD, RESUME_NEW), (SAVE_OLD, SAVE_NEW), (extra_old, extra_new)):
        assert src.count(old) == 1, old[:60]
        src = src.replace(old, new)
    # 最后的清理 cell 之后再同步一次
    src += "\n\npd.DataFrame(rows).to_csv('/kaggle/working/collect.csv', index=False)\nsync(force=True)\nprint('ALL DONE', flush=True)\n"
    return src


def build(a, script: str) -> dict:
    cell = mc.cell
    model_ref = mc.MODEL_SOURCES[a.model]                      # google/gemma-4/Other/<name>/<ver>
    datasets = DATASETS + (["moshegolderson/freshswe-py"] if a.source == "fresh" else []) \
        + ([a.adapter_dataset] if a.adapter_dataset else [])
    cells = [
        cell(f"""# g4da Colab 轨迹采集：{a.model}，run = `{a.run}`

运行时选 **GPU（L4 或 A100）+ 高内存**。依次运行每个 cell：
1. 挂载 Drive + 读 Kaggle 凭据（左侧 🔑 Secrets 里填 `KAGGLE_API_TOKEN`，或 `KAGGLE_USERNAME` + `KAGGLE_KEY`，并打开 notebook access）
2. 下载数据和模型（约 10 GB，10–20 分钟）
3. 装 vLLM 环境（约 5–10 分钟）
4. 后台启动采集（断线后重新运行 1→4 会从 Drive 续跑）
5. 看进度

结果：`MyDrive/g4da/{a.run}/`（collect.csv + collect/*/traces）。生成脚本：`finetune/colab/make_colab_collect_notebook.py`。""", "markdown"),
        cell(f"""# 1) Drive + Kaggle 凭据
import os, json, subprocess
from pathlib import Path
from google.colab import drive, userdata
drive.mount('/content/drive')
RUN = {a.run!r}
DRIVE_OUT = Path('/content/drive/MyDrive/g4da') / RUN
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
def _secret(k):
    try:
        return userdata.get(k)
    except Exception:
        return None
if _secret('KAGGLE_API_TOKEN'):
    os.environ['KAGGLE_API_TOKEN'] = _secret('KAGGLE_API_TOKEN')
else:
    os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = _secret('KAGGLE_USERNAME'), _secret('KAGGLE_KEY')
    assert os.environ['KAGGLE_KEY'], 'Secrets 里没有 Kaggle 凭据'
subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g | head -2; df -h /content | tail -1; python3 -V',
               shell=True)
print('drive out:', DRIVE_OUT)"""),
        cell(f"""# 2) 下载：摆成 Kaggle 的 /kaggle/input 结构
import subprocess, time
subprocess.run('pip -q install -U kaggle', shell=True, check=True)
INP = Path('/kaggle/input'); INP.mkdir(parents=True, exist_ok=True); Path('/kaggle/working').mkdir(exist_ok=True)
def sh(cmd):
    t = time.time(); r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(f'[{{time.time()-t:.0f}}s] rc={{r.returncode}}', cmd[:110], (r.stdout + r.stderr)[-400:] if r.returncode else '')
    return r.returncode
comp = INP / 'competitions/gemma-4-developer-agent'
if not (comp / 'tasks.jsonl').exists():
    comp.mkdir(parents=True, exist_ok=True)
    if {a.source!r} == 'fresh':   # FreshSWE 采集只用到这几个小文件；完整比赛数据是 22 GB 压缩包（下载 + 解压约 25 分钟）
        for f in ['tasks.jsonl', 'HARNESS_README.md', 'docker/imp.py', 'docker/telnetlib.py']:
            sh(f'kaggle competitions download -c gemma-4-developer-agent -f {{f}} -p {{comp}} -q')   # -f 会保留相对路径
        sh(f'cd {{comp}} && for z in $(find . -name "*.zip"); do unzip -q -o "$z" -d "$(dirname $z)" && rm -f "$z"; done; find . -type f | head')
    else:
        sh(f'kaggle competitions download -c gemma-4-developer-agent -p {{comp}} -q && cd {{comp}} && unzip -q -o *.zip && rm -f *.zip')
for ds in {json.dumps(datasets)}:
    d = INP / ds.split('/')[-1]
    if not d.exists() or not any(d.iterdir()):
        d.mkdir(parents=True, exist_ok=True)
        sh(f'kaggle datasets download -d {{ds}} -p {{d}} -q --unzip')
m = INP / 'gemma-4' / {a.model!r} / {model_ref.split('/')[-1]!r}
if not any(m.rglob('config.json')) if m.exists() else True:
    m.mkdir(parents=True, exist_ok=True)
    sh(f'kaggle models instances versions download {model_ref} -p {{m}} -q --untar')
sh('du -sh /kaggle/input/* /kaggle/input/gemma-4/*')
for pat in ['**/tasks.jsonl', '**/adk_submission-*.whl', '**/cpython-3.13-linux.tgz.bin', '**/config.json']:
    print(pat, [str(p) for p in INP.glob(pat)][:4])"""),
        cell("""# 3) Python 3.12 venv + 官方 vLLM（torch 从 PyPI 按 vllm 的依赖解析）
import glob
VENV = '/content/venv'
WH = str(Path(glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)[0]).parent)
vllm_whl = glob.glob(f'{WH}/vllm-*.whl')[0]
if not Path(f'{VENV}/bin/python').exists():
    sh('pip -q install uv && uv python install 3.12 && uv venv --python 3.12 ' + VENV)
    # 官方 wheels 之间版本互相冲突（Kaggle 上是 --no-deps 叠在镜像自带包上的），所以分两步：
    # A. 让 vllm + adk 从 PyPI 解析出一套一致的依赖（torch 2.10 等，相当于 Kaggle 镜像）；本地 uv compile 已验证可解
    # B. 和 Kaggle notebook 一样，把全部官方 wheels 用 --no-deps 覆盖上去（版本以官方为准）
    pick = lambda pre: [w for w in glob.glob(f'{WH}/{pre}*.whl')]
    base = f'uv pip install --python {VENV}/bin/python --find-links {WH} "{vllm_whl}" ' + ' '.join(
        f'"{w}"' for w in pick('google_adk-')) + ' litellm pandas pyyaml pip'
    harness = ' '.join(f'"{w}"' for p in ('swegemma-', 'adk_submission-', 'adk_eval_core-') for w in pick(p))
    if sh(base + ' ' + harness) != 0:
        assert sh(base) == 0, '依赖解析失败，看上面的输出'
    wheels = ' '.join(f'"{w}"' for w in glob.glob(f'{WH}/*.whl') if 'cutlass' not in w.lower())
    assert sh(f'uv pip install --python {VENV}/bin/python --no-deps --reinstall {wheels}') == 0
sh(f'{VENV}/bin/python -c "import torch, vllm, litellm, google.adk, swegemma; print(torch.__version__, torch.cuda.is_available(), vllm.__version__)"')"""),
        cell(f"""# 4) 后台启动采集（重复运行会先检查是否已在跑；完成的 (seed, task) 自动跳过）
SCRIPT = json.loads({json.dumps(json.dumps(script, ensure_ascii=False))})
Path('/content/collect.py').write_text(SCRIPT)
LOG = DRIVE_OUT / 'collect.log'
running = subprocess.run("ps -eo pid,args | grep -v grep | grep 'bin/python -u /content/collect.py' | awk '{{print $1}}'", shell=True, capture_output=True, text=True).stdout.strip()
if running:
    print('已经在跑：pid', running)
else:
    env = dict(os.environ, G4DA_DRIVE_OUT=str(DRIVE_OUT), PATH=f'{{VENV}}/bin:' + os.environ['PATH'])
    subprocess.Popen(f'cd /kaggle/working && nohup {{VENV}}/bin/python -u /content/collect.py >> "{{LOG}}" 2>&1 &',
                     shell=True, env=env)
    print('started; log ->', LOG)"""),
        cell("""# 5) 盯进度：这个 cell 会一直运行到采集结束（每分钟刷新一次）。
# 重要：Colab 不把后台进程算作"活动"，没有 cell 在跑时闲置约 30 分钟就会回收运行时（2026-11-16 实测）——所以别停这个 cell。
import time, pandas as pd
from IPython.display import clear_output
def _alive():
    return subprocess.run("ps -eo args | grep -v grep | grep -c 'bin/python -u /content/collect.py'", shell=True,
                          capture_output=True, text=True).stdout.strip() not in ('', '0')
while True:
    clear_output(wait=True)
    print(time.strftime('%H:%M:%S'), 'alive' if _alive() else 'STOPPED')
    print(subprocess.run(f'grep -E "^[0-9]+/|resume|ready|Error|ALL DONE" "{LOG}" | tail -n 6 | cut -c1-150', shell=True,
                         capture_output=True, text=True).stdout)
    csv = Path('/kaggle/working/collect.csv')
    if csv.exists():
        df = pd.read_csv(csv)
        print(df.groupby('seed').agg(runs=('resolved', 'size'), solved=('resolved', 'sum'), mean_s=('seconds', 'mean'),
                                     errors=('error', lambda e: e.notna().sum())).round(1))
    if not _alive():
        break
    time.sleep(60)"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                         "accelerator": "GPU", "colab": {"machine_shape": "hm", "gpuType": "L4"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="运行名：Drive 上的输出目录 MyDrive/g4da/<run>")
    ap.add_argument("--bundle", default="agent/bundles/a00_budgetfit_024")
    ap.add_argument("--model", default="gemma-4-e4b-it-qat-w4a16-ct", choices=list(mc.MODEL_SOURCES))
    ap.add_argument("--split", default="eval/splits/train.txt")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--bundles", default=None)
    ap.add_argument("--adapter-dataset", default=None)
    ap.add_argument("--high-temp", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--n-tasks", type=int, default=0)
    ap.add_argument("--source", choices=["public", "fresh"], default="fresh")
    ap.add_argument("--fresh-split", choices=["issue", "lite", "full"], default="issue")
    ap.add_argument("--fresh-gold-csv", default=None)
    ap.add_argument("--exclude-split", choices=["issue", "lite"], default=None)
    ap.add_argument("--shuffle-seed", type=int, default=None)
    ap.add_argument("--exclude-tasks-csv", default=None)
    ap.add_argument("--lora-first", type=int, default=0)
    a = ap.parse_args()
    script = collect_script(a)
    compile(script, "collect.py", "exec")
    out = ROOT / "finetune/colab" / f"g4da_colab_collect_{a.run}.ipynb"
    # Colab 自带的 /kaggle/input 是只读挂载（Kaggle 集成）→ 全部改到 /content/kg/（2026-11-16 实测）
    text = json.dumps(build(a, script), ensure_ascii=False, indent=1).replace("/kaggle/", "/content/kg/")
    out.write_text(text)
    print(f"wrote {out}  ({out.stat().st_size // 1024} KB, script {len(script) // 1024} KB)")


if __name__ == "__main__":
    main()
