#!/usr/bin/env python3
"""生成 CPU notebook：在 FreshSWE-Py 任务上检查我们的 scorer-like 沙箱是否可靠（不用 GPU、不耗配额）。

对每道题跑两次 harness 验证：参考补丁（应该通过）和空补丁（应该失败）。只有"参考补丁过、空补丁不过"的题
才能用来采集轨迹 / 评测。沙箱代码直接取自 make_collect_notebook.py，保证和采集时的环境一模一样。

    .venv/bin/python finetune/kaggle/make_fresh_gold_notebook.py --split issue --push
    .venv/bin/kaggle kernels output <user>/g4da-fresh-gold -p outputs/fresh_gold     # 取回 fresh_gold_check.csv
    .venv/bin/python finetune/kaggle/make_collect_notebook.py --source fresh --fresh-gold-csv outputs/fresh_gold/fresh_gold_check.csv ...

做法同 Zbigniew Kirchner 的 "Do Gold Patches Pass Locally?"（Apache 2.0）：子类化 Evaluator，让"agent 阶段"直接返回补丁。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_collect_notebook as mc  # noqa: E402

SLUG = "g4da-fresh-gold"


def sandbox_cell_source() -> str:
    """从采集 notebook 里取出沙箱 cell（含 FreshSWE 分支）。"""
    args = argparse.Namespace(bundle="agent/bundles/a00_budgetfit_024", model="gemma-4-31b-it-qat-w4a16-ct",
                              split="eval/splits/train.txt", seeds=1, high_temp=0.7, concurrency=1, n_tasks=0,
                              source="fresh", fresh_split="issue", fresh_gold_csv=None, bundles=None, slug=None, adapter_dataset=None)
    nb = mc.build(args)
    src = next("".join(c["source"]) for c in nb["cells"] if "def setup_sandbox(" in "".join(c["source"]))
    return src


def build(tasks: list[str], workers: int) -> dict:
    cells = [
        mc.cell(f"""# FreshSWE-Py：参考补丁 / 空补丁检查（CPU）

{len(tasks)} 道题。参考补丁应该通过、空补丁应该失败；两者都满足的题才拿去采集轨迹。
沙箱与 `g4da-collect-*-fresh` 完全相同（代码取自 `finetune/kaggle/make_collect_notebook.py`）。""", "markdown"),
        mc.cell(f"import json\nTASKS = {json.dumps(tasks)}\nWORKERS = {workers}\n"),
        mc.cell("""import glob, os, re, shutil, subprocess, sys, tarfile, time, tomllib, zipfile, importlib
from pathlib import Path
os.environ.setdefault('OTEL_SDK_DISABLED', 'true')
_tj = [Path(p).parent for p in glob.glob('/kaggle/input/**/tasks.jsonl', recursive=True)]
COMP = next(d for d in _tj if (d / 'HARNESS_README.md').exists() or 'competitions' in d.parts)
FRESH = next((d for d in _tj if (d / 'splits.json').exists() and (d / 'locks').is_dir()), None)
WHEELHOUSE = Path(glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)[0]).parent
EXTRA = Path(glob.glob('/kaggle/input/**/inline_snapshot-*.whl', recursive=True)[0]).parent
PYDS = Path(glob.glob('/kaggle/input/**/cpython-3.13-linux.tgz.bin', recursive=True)[0]).parent
print(COMP, FRESH, WHEELHOUSE, EXTRA, PYDS, sep='\\n'); print('cpus:', os.cpu_count())
# 只装 harness 需要的小 wheel（CPU 上不需要 vLLM）
tmp = Path('/tmp/wheelhouse'); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp / name).exists():
        os.symlink(w, tmp / name)
small = [str(w) for w in tmp.glob('*.whl') if w.stat().st_size < 50 * 1024**2 and 'cutlass' not in w.name.lower()]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', *small])
importlib.invalidate_caches()
import pandas as pd
from packaging.requirements import Requirement
from packaging.version import Version
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from swegemma.sandbox.subprocess import SubprocessManager
from adk_eval_core.tracing import SessionTrace
import swegemma.harness.verification as verification
import swegemma.harness.agent_runner as agent_runner
import logging; logging.getLogger().setLevel(logging.ERROR)"""),
        mc.cell(sandbox_cell_source()),
        mc.cell("""import asyncio, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
all_tasks = {t.instance_id: t for t in load_tasks(FRESH / 'tasks.jsonl')}


class PatchEvaluator(Evaluator):
    use_gold = True

    async def _run_agent_sandbox(self, task, snapshot_path, task_index, total_tasks, **kwargs):
        return (task.patch if self.use_gold else ''), None, SessionTrace()


def check(task_id, gold):
    cfg = EvalConfig(tasks_path=FRESH / 'tasks.jsonl', snapshots_dir=FRESH / 'snapshots',
                     results_dir=Path(f'/kaggle/working/results_{"gold" if gold else "empty"}'), submission_dir=Path('/kaggle/working'),
                     models=None, sandbox='subprocess', wheels_dir=COMP / 'wheels', graph_dir=str(FRESH / 'graphs'),
                     embeddings_dir=str(FRESH / 'embeddings'), timeout_seconds=300, verification_timeout_seconds=300,
                     display_mode='quiet')
    ev = PatchEvaluator(cfg); ev.use_gold = gold
    ev.sandbox = ev.docker = SubprocessManager(timeout_seconds=300, system_site_packages=False)
    TASK_OF[id(ev.sandbox)] = task_id
    _LOCAL.task = task_id
    try:
        r = asyncio.run(ev.evaluate_task(task=all_tasks[task_id]))
        return bool(r.resolved), (r.error or '')[:200]
    except Exception as e:
        return False, repr(e)[:200]


def job(task_id):
    t0 = time.time()
    g, ge = check(task_id, True)
    e, ee = check(task_id, False)
    env = FENV / FRESH_TASKS[task_id]
    shutil.rmtree(env, ignore_errors=True)   # 每题一个环境，检查完就删，省磁盘
    tail = ''
    if not g:   # 参考补丁没过：把 pytest 输出的结尾记下来，方便排查
        log = Path(f'/kaggle/working/results_gold/test_outputs/{task_id}.log')
        if log.exists():
            tail = ' | '.join(l.strip() for l in log.read_text(errors='replace').splitlines()[-12:] if l.strip())[-600:]
    return dict(instance_id=task_id, repo=all_tasks[task_id].repo, gold=g, empty=e, seconds=round(time.time() - t0),
                gold_error=ge, empty_error=ee, gold_test_tail=tail)


rows, t_all = [], time.time()
with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    for i, f in enumerate(as_completed([pool.submit(job, t) for t in TASKS]), 1):
        rows.append(f.result())
        pd.DataFrame(rows).to_csv('/kaggle/working/fresh_gold_check.csv', index=False)
        r = rows[-1]
        print(f"{i}/{len(TASKS)} {r['instance_id']}: gold={r['gold']} empty={r['empty']} {r['seconds']}s {r['gold_error'][:80]}"
              f" | {(time.time()-t_all)/60:.1f} min", flush=True)"""),
        mc.cell("""df = pd.DataFrame(rows)
df['usable'] = df['gold'] & ~df['empty']   # 不能写 df.empty：那是 DataFrame 自带属性（v3 汇总 cell 因此报错）
print(df.groupby('repo')[['gold', 'empty', 'usable']].sum().assign(tasks=df.groupby('repo').size()).to_string())
print(f"\\n可用 {int(df['usable'].sum())}/{len(df)}；参考补丁不过 {int((~df['gold']).sum())}；空补丁也过 {int(df['empty'].sum())}")
print(df.loc[~df['gold'], ['instance_id', 'gold_error']].head(30).to_string(index=False))
for d in ['/kaggle/working/py*', '/kaggle/working/image_*', '/kaggle/working/shims', '/kaggle/working/results_*']:
    for p in glob.glob(d):
        shutil.rmtree(p, ignore_errors=True)"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["issue", "lite", "full"], default="issue")
    ap.add_argument("--n", type=int, default=0, help="只检查前 n 题（0 = 全部）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-csv", default=None, help="已检查过的结果 csv：跳过其中的题")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    tasks = json.loads((ROOT / "data/freshswe/splits.json").read_text())[a.split]
    if a.skip_csv:
        import csv
        done = {r["instance_id"] for r in csv.DictReader(open(a.skip_csv))}
        tasks = [t for t in tasks if t not in done]
    if a.n:
        tasks = tasks[: a.n]
    user = json.loads((Path.home() / ".kaggle/credentials.json").read_text())["username"]
    work = ROOT / "outputs/kernels" / SLUG
    work.mkdir(parents=True, exist_ok=True)
    nb = build(tasks, a.workers)
    for p in (work / f"{SLUG}.ipynb", ROOT / "finetune/kaggle" / f"{SLUG}.ipynb"):
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta = {"id": f"{user}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": False,
            "docker_image": mc.DOCKER_IMAGE, "docker_image_pinning_type": "original",
            "competition_sources": ["gemma-4-developer-agent"],
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", "zbigniewkirchner/gemma-4-agent-local-eval-wheels",
                                "zbigniewkirchner/gemma-4-agent-local-eval-pythons", "moshegolderson/freshswe-py"],
            "model_sources": [], "kernel_sources": []}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {work / (SLUG + '.ipynb')}  ({len(tasks)} tasks, {a.workers} workers)")
    if a.push:
        r = subprocess.run([str(ROOT / ".venv/bin/kaggle"), "kernels", "push", "-p", str(work)], capture_output=True, text=True)
        print((r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
