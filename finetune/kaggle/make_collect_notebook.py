#!/usr/bin/env python3
"""生成 Kaggle 4×L4 轨迹采集 notebook（自蒸馏 SFT 数据）：评分端同款 vLLM + scorer-like 沙箱，在 train 划分上多 seed 跑 bundle，保存 ATIF 轨迹。

    .venv/bin/python finetune/kaggle/make_collect_notebook.py                       # 只生成
    .venv/bin/python finetune/kaggle/make_collect_notebook.py --pilot --push        # 小规模试跑（8 题 × 1 seed）测吞吐
    .venv/bin/python finetune/kaggle/make_collect_notebook.py --seeds 4 --push      # 正式采集

沙箱部分改编自 Zbigniew Kirchner 的 "Gemma 4 Agent: Run Your Agent Locally"（Apache 2.0）：
每个任务一个干净 venv（Python 3.13 + pytest 8.4.2 + 比赛 wheels + 按任务日期校准的版本），参考补丁 127/129 通过。
改动：
  - 多任务并发（线程池，每个任务独立 Evaluator / SubprocessManager）；任务 id 通过 manager 对象映射，不用全局变量
  - 多 seed：seed 1 用 bundle 原温度，其他 seed 用更高温度增加多样性
  - 只跑 eval/splits/train.txt ∩ 参考补丁能通过的任务（dev / holdout 留给评测）
输出（/kaggle/working）：collect/<seed>/traces/trace_<id>.json、collect/<seed>/patches/、collect.csv
下载：kaggle kernels output <user>/g4da-collect-e4b -p outputs/trajectories/kaggle_e4b
然后：python finetune/data/filter_and_score.py --raw outputs/trajectories/kaggle_e4b/collect/*/traces ...
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCKER_IMAGE = ("gcr.io/kaggle-private-byod/python@sha256:"
                "37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461")
MODEL_SOURCES = {
    "gemma-4-e4b-it-qat-w4a16-ct": "google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2",
    "gemma-4-31b-it-qat-w4a16-ct": "google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2",
}


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def bundle_files(bundle: Path, model: str, lora: bool | str = False) -> dict[str, str]:
    files = {}
    for p in sorted(bundle.rglob("*")):
        if p.is_file() and p.suffix in (".yaml", ".yml", ".md", ".py") and "__pycache__" not in p.parts:
            files[str(p.relative_to(bundle))] = p.read_text(encoding="utf-8")
    import re
    files["agent.yaml"] = re.sub(r"(?m)^model:.*$", f"model: {model}", files["agent.yaml"])
    files["agent.yaml"] = re.sub(r"(?m)^adapter:.*\n", "", files["agent.yaml"])  # 默认纯底座
    if lora:  # 挂 adapters/<name>（文件在运行时从 --adapter-dataset 拷进来；lora=True → main_lora）
        name = lora if isinstance(lora, str) else "main_lora"
        files["agent.yaml"] = re.sub(r"(?m)^(model:.*)$", rf"\1\nadapter: {name}", files["agent.yaml"], count=1)
    return files


def build(a) -> dict:
    gold_ok = []
    if a.source == "fresh":
        tasks = json.loads((ROOT / "data/freshswe/splits.json").read_text())[a.fresh_split]
        if a.fresh_gold_csv:  # CPU gold 检查的结果：只保留参考补丁能过、空补丁不过的任务
            import csv
            rows = list(csv.DictReader(open(a.fresh_gold_csv)))
            gold_ok = [r["instance_id"] for r in rows if r.get("gold") == "True" and r.get("empty") != "True"]
            tasks = [t for t in tasks if t in set(gold_ok)]
        if getattr(a, "exclude_split", None):  # 去掉已采过的划分（如 full 减 issue）
            ex = set(json.loads((ROOT / "data/freshswe/splits.json").read_text())[a.exclude_split])
            tasks = [t for t in tasks if t not in ex]
        split_name = f"freshswe:{a.fresh_split}" + (f"-{a.exclude_split}" if getattr(a, "exclude_split", None) else "")
        if getattr(a, "exclude_tasks_csv", None):  # 去掉之前评测 / 采集已经跑过的题（按 collect.csv 的 task 列）
            import csv
            done = {r["task"] for f in a.exclude_tasks_csv.split(",") for r in csv.DictReader(open(f))}
            tasks = [t for t in tasks if t not in done]
            split_name += f"-done{len(done)}"
        if getattr(a, "shuffle_seed", None) is not None:  # 打乱后配合 --n-tasks 取随机子集（各仓库都能抽到）
            import random
            random.Random(a.shuffle_seed).shuffle(tasks)
        if a.n_tasks:  # 只嵌入要跑的题（多留 10 道备用），notebook 小一半
            tasks = tasks[: a.n_tasks + 10]
            gold_ok = [t for t in gold_ok if t in set(tasks)]
    else:
        tasks = [l.strip() for l in (ROOT / a.split).read_text().splitlines() if l.strip()]
        split_name = a.split
    # 变体：多 seed 模式 = 同一 bundle、seed≥2 用高温；多 bundle 模式（--bundles）= 每个 bundle 一个变体、各用自己的温度
    if a.bundles:
        variants = {}
        for spec in a.bundles.split(","):
            # 路径 / 路径:lora（数据集根目录就是 adapter，挂成 main_lora）/ 路径:lora=<名字>（数据集里的 <名字>/ 子目录）
            path, _, flag = spec.partition(":")
            lora = flag[5:] if flag.startswith("lora=") else (flag == "lora")
            vname = Path(path).name + (f"+{lora}" if isinstance(lora, str) else ("+lora" if lora else ""))
            variants[vname] = {"files": bundle_files(ROOT / path, a.model, lora), "temp": None, "lora": lora}
        if any(v["lora"] for v in variants.values()) and not a.adapter_dataset:
            raise SystemExit("有 :lora 变体时必须给 --adapter-dataset")
    else:
        files = bundle_files(ROOT / a.bundle, a.model)
        variants = {f"seed{k}": {"files": files, "temp": None if k == 1 else a.high_temp, "lora": False}
                    for k in range(1, a.seeds + 1)}
    settings = f"""# ===== 设置 =====
MODEL_NAME = {a.model!r}
TASK_SOURCE = {a.source!r}       # 'public'（比赛 129 题）或 'fresh'（FreshSWE-Py）
TASKS = {json.dumps(tasks)}      # {split_name}
FRESH_GOLD_OK = {json.dumps(gold_ok)}
N_TASKS = {a.n_tasks if a.n_tasks else 'len(TASKS)'}
ADAPTER_DS = {a.adapter_dataset.split("/")[-1] if a.adapter_dataset else None!r}   # 挂载的 adapter 数据集（adapter_config.json + adapter_model.safetensors）
VARIANTS = json.loads({json.dumps(json.dumps(variants, ensure_ascii=False))})   # 名字 -> {{files, temp}}
LORA_FIRST = {getattr(a, 'lora_first', 0) or 'None'}   # :lora 变体只跑前 N 道题（None = 全部）
CONCURRENCY = {a.concurrency}             # 同时跑几个任务（vLLM 会合并批处理）
"""
    cells = [
        cell(f"""# 轨迹采集：{a.model}，{split_name}，{a.seeds} seed

评分端同款 vLLM（TP4 / util 0.90 / 32k）+ scorer-like 沙箱（改编自 Zbigniew Kirchner，Apache 2.0）。
生成脚本：`finetune/kaggle/make_collect_notebook.py`。""", "markdown"),
        cell("import json\n" + settings),
        cell("""import glob, os, random, re, shutil, subprocess, sys, tarfile, time, tomllib, zipfile
from pathlib import Path

for k, v in {'TRANSFORMERS_NO_TF': '1', 'TRANSFORMERS_NO_FLAX': '1', 'TRANSFORMERS_OFFLINE': '1', 'VLLM_NO_USAGE_STATS': '1',
             'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
             'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1', 'NCCL_DEBUG': 'WARN', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
             'LITELLM_TELEMETRY': 'False', 'LITELLM_LOG': 'WARNING', 'OPENAI_API_KEY': 'EMPTY', 'LOCAL_API_KEY': 'EMPTY',
             'OTEL_SDK_DISABLED': 'true'}.items():  # 不设 expandable_segments：v1 实测与 vLLM custom all-reduce 冲突（CUDA invalid argument）
    os.environ.setdefault(k, v)

_tj = [Path(p).parent for p in glob.glob('/kaggle/input/**/tasks.jsonl', recursive=True)]
COMP = next(d for d in _tj if (d / 'HARNESS_README.md').exists() or 'competitions' in d.parts)
FRESH = next((d for d in _tj if (d / 'splits.json').exists() and (d / 'locks').is_dir()), None)   # FreshSWE-Py（可选）
print('FreshSWE:', FRESH)
WHEELHOUSE = Path(glob.glob('/kaggle/input/**/adk_submission-*.whl', recursive=True)[0]).parent
EXTRA = Path(glob.glob('/kaggle/input/**/inline_snapshot-*.whl', recursive=True)[0]).parent
PYDS = Path(glob.glob('/kaggle/input/**/cpython-3.13-linux.tgz.bin', recursive=True)[0]).parent
print(COMP, WHEELHOUSE, EXTRA, PYDS, sep='\\n')
for pth in glob.glob('/usr/local/lib/python*/*-packages/*cutlass*.pth'):
    os.unlink(pth)
tmp = Path('/tmp/wheelhouse'); tmp.mkdir(exist_ok=True)
for w in WHEELHOUSE.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp / name).exists():
        os.symlink(w, tmp / name)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *map(str, tmp.glob('*.whl'))], check=True)
print('harness installed')"""),
        cell("""import logging
import litellm, torch
import pandas as pd
from adk_submission import VllmConfig, VllmServer, discover_adapters, validate_directory
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.apps._configs import EventsCompactionConfig
from packaging.requirements import Requirement
from packaging.version import Version
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from swegemma.sandbox.subprocess import SubprocessManager
import swegemma.harness.verification as verification
import swegemma.harness.agent_runner as agent_runner

litellm.drop_params = True
logging.getLogger().setLevel(logging.ERROR)
MODEL_PATH = Path(glob.glob(f'/kaggle/input/**/{MODEL_NAME}/**/config.json', recursive=True)[0]).parent
t0 = time.time()
# LoRA：和评分端一样用 discover_adapters 登记 adapter；enable_lora / max_lora_rank 按 adapter 自动设置
ADAPTER_SRC, LORA_MANIFEST = None, None
if any(v.get('lora') for v in VARIANTS.values()):
    _cfgs = sorted(Path(p).parent for p in glob.glob(f'/kaggle/input/**/{ADAPTER_DS}/**/adapter_config.json', recursive=True))
    ADAPTER_SRC = _cfgs[0]
    stage = Path('/kaggle/working/lora_stage'); shutil.rmtree(stage, ignore_errors=True)
    for _n in sorted({v['lora'] for v in VARIANTS.values() if v.get('lora')}, key=str):
        _name = _n if isinstance(_n, str) else 'main_lora'
        _src = next(c for c in _cfgs if c.name == _n) if isinstance(_n, str) else ADAPTER_SRC   # 命名 adapter：数据集里的同名子目录
        shutil.copytree(_src, stage / 'adapters' / _name, ignore=shutil.ignore_patterns('*.md', 'dataset-metadata.json'))
    LORA_MANIFEST = discover_adapters(str(stage), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    print('LoRA adapters:', {k: getattr(v, 'rank', None) for k, v in LORA_MANIFEST.adapters.items()})
_ranks = [getattr(v, 'rank', None) or 16 for v in (LORA_MANIFEST.adapters.values() if LORA_MANIFEST else [])]
server = VllmServer(VllmConfig(
    model=str(MODEL_PATH), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
    max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
    enable_lora=bool(_ranks), max_loras=max(1, len(_ranks)), max_lora_rank=max(_ranks) if _ranks else 128,
    scheduler_reserve_full_isl=False, tensor_parallel_size=torch.cuda.device_count(), startup_timeout=60 * 20),
    adapter_manifest=LORA_MANIFEST)
server.start()
models = server.create_model_registry(aliases=[MODEL_NAME], model_prefix='openai/', api_key='EMPTY')
print(f'model ready in {time.time()-t0:.0f}s; registry:', list(getattr(models, 'keys', lambda: [])()))"""),
        cell("""# ---- scorer-like 沙箱（Kirchner, Apache 2.0；任务 id 改为按 SubprocessManager 对象查表，支持并发）----
def wheel_fits(wheel, tag):
    py, abi, plat = wheel.name[:-4].split('-')[-3:]
    if plat != 'any' and 'linux' not in plat:
        return False
    if abi == 'abi3':
        return int(py.split('.')[0][2:]) <= int(tag[2:])
    return any(t.startswith('py3') for t in py.split('.')) or tag in py.split('.')


def norm(name):
    return re.sub(r'[-_.]+', '_', name).lower()


WHEELS = {}
for w in [*(COMP / 'wheels').glob('*.whl'), *EXTRA.glob('*.whl'), *PYDS.glob('*.whl')]:
    name, ver = w.name.split('-')[:2]
    WHEELS.setdefault(norm(name), []).append((Version(ver), w))
OWN = {'fastapi/fastapi': 'fastapi', 'Textualize/rich': 'rich', 'psf/requests': 'requests', 'encode/httpx': 'httpx'}
ONLY_FOR = {'pytest_httpbin': {'psf/requests'}, 'httpbin': {'psf/requests'}, 'flasgger': {'psf/requests'},
            'brotlicffi': {'psf/requests', 'encode/httpx'}, 'brotli': {'encode/httpx'}, 'zstandard': {'encode/httpx'}}
HOST_TAG = f'cp{sys.version_info.major}{sys.version_info.minor}'
PYTHONS = {HOST_TAG: Path(sys.executable)}
import threading
_LOCK = threading.RLock()
_LOCAL = threading.local()   # 兜底：job 线程里记下当前任务


def python_exe(tag):
    with _LOCK:
        if tag not in PYTHONS:
            ver = f'{tag[2]}.{tag[3:]}'
            dest = Path(f'/kaggle/working/py{tag}')
            if not (dest / 'python' / 'bin' / f'python{ver}').exists():
                with tarfile.open(PYDS / f'cpython-{ver}-linux.tgz.bin', 'r:gz') as t:
                    t.extractall(dest)
            PYTHONS[tag] = dest / 'python' / 'bin' / f'python{ver}'
        return PYTHONS[tag]


IMAGE_FOLDERS = {}


def image_folder(repo, tag):
    with _LOCK:
        if (repo, tag) in IMAGE_FOLDERS:
            return IMAGE_FOLDERS[(repo, tag)]
    chosen = {}
    for name, options in WHEELS.items():
        options = [(v, w) for v, w in options if wheel_fits(w, tag)]
        if not options or name == OWN[repo] or (name in ONLY_FOR and repo not in ONLY_FOR[name]):
            continue
        from_competition = [(v, w) for v, w in options if w.parent == COMP / 'wheels']
        if name in ('pytest', 'pytest_timeout'):
            chosen[name] = next(w for v, w in options if str(v) in ('8.4.2', '2.1.0'))
        elif from_competition:
            chosen[name] = max(from_competition)[1]
        elif name != 'pygments':
            chosen[name] = max(options)[1]
    folder = Path(f'/kaggle/working/image_{OWN[repo]}_{tag}')
    with _LOCK:
        if (repo, tag) in IMAGE_FOLDERS:
            return IMAGE_FOLDERS[(repo, tag)]
        shutil.rmtree(folder, ignore_errors=True)
        subprocess.run([str(python_exe(tag)), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps',
                        '--ignore-requires-python', '--target', str(folder), *map(str, chosen.values())])
        for shim in ('imp.py', 'telnetlib.py'):
            shutil.copy(COMP / 'docker' / shim, folder / shim)
        IMAGE_FOLDERS[(repo, tag)] = (folder, chosen)
    return IMAGE_FOLDERS[(repo, tag)]


CALIBRATION = {
    'rich_3064': {'pygments': '2.15.1'}, 'rich_3130': {'pygments': '2.15.1'}, 'rich_3296': {'pygments': '2.16.1'},
    'rich_3469': {'pygments': '2.18.0'}, 'rich_3782': {'pygments': '2.19.2'}, 'rich_4070': {'pygments': '2.19.2'},
    'rich_4079': {'pygments': '2.20.0'},
    'requests_6589': {'werkzeug': '2.3.8', 'flask': '2.3.3'}, 'requests_6592': {'werkzeug': '2.3.8', 'flask': '2.3.3'},
    'requests_6629': {'werkzeug': '2.3.8', 'flask': '2.3.3'},
}
TASK_PYTHON = {'requests_6757': 'cp312', 'rich_3472': 'cp312'}
ASYNC_TESTS = {'fastapi_15745', 'fastapi_15763', 'fastapi_15785'}
NO_CERT_TIME = {'requests_6757'}
SHIMS = Path('/kaggle/working/shims')
(SHIMS / 'swe_async_shim-0.1.dist-info').mkdir(parents=True, exist_ok=True)
(SHIMS / 'swe_async_shim-0.1.dist-info' / 'METADATA').write_text('Metadata-Version: 2.1\\nName: swe-async-shim\\nVersion: 0.1\\n')
(SHIMS / 'swe_async_shim-0.1.dist-info' / 'entry_points.txt').write_text('[pytest11]\\nswe_async_shim = swe_async_shim\\n')
(SHIMS / 'swe_async_shim.py').write_text('''import asyncio, inspect
import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        asyncio.run(pyfuncitem.obj(**{a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}))
        return True
''')
(SHIMS / 'swe_no_cert_time.py').write_text('''import ssl
_new = ssl.SSLContext.__new__


def _new_no_time(cls, *args, **kwargs):
    ctx = _new(cls, *args, **kwargs)
    ctx.verify_flags |= 0x200000
    return ctx


ssl.SSLContext.__new__ = staticmethod(_new_no_time)
''')


def poetry_to_pep440(spec):
    spec = spec if isinstance(spec, str) else spec.get('version', '')
    m = re.fullmatch(r'\\^(\\d+)(\\.\\d+)?(\\.\\d+)?', spec.strip())
    return f'>={spec.strip()[1:]},<{int(m.group(1)) + 1}' if m else ('' if spec.strip() == '*' else spec)


def snapshot_versions(workspace, repo, tag, chosen):
    try:
        data = tomllib.loads(Path(workspace, 'pyproject.toml').read_text())
    except Exception:
        data = {}
    queue = list(data.get('project', {}).get('dependencies', []))
    queue += [n + poetry_to_pep440(s) for n, s in data.get('tool', {}).get('poetry', {}).get('dependencies', {}).items() if n != 'python']
    picks, seen = {}, set()
    while queue:
        try:
            req = Requirement(queue.pop(0))
        except Exception:
            continue
        key = norm(req.name)
        if key in seen or key == OWN.get(repo) or (req.marker and not req.marker.evaluate({'extra': ''})):
            continue
        seen.add(key)
        options = [(v, w) for v, w in WHEELS.get(key, []) if wheel_fits(w, tag) and req.specifier.contains(v, prereleases=True)
                   and not (key in ONLY_FOR and repo not in ONLY_FOR[key])]
        if options:
            best = max(options)[1]
            if best != chosen.get(key):
                picks[key] = best
            with zipfile.ZipFile(best) as z:
                meta = next(n for n in z.namelist() if n.endswith('.dist-info/METADATA'))
                queue += [l.split(':', 1)[1].strip() for l in z.read(meta).decode().splitlines() if l.startswith('Requires-Dist:')]
    return picks


TASK_OF = {}   # id(SubprocessManager) -> instance_id

# ---- FreshSWE-Py 任务（moshegolderson/freshswe-py）：每个 base 提交一份依赖锁 + 离线 wheelhouse（Python 3.13）----
# 不做 editable 安装：依赖装到共享目录 FENV/<sha>（每个 sha 只装一次，懒加载），沙箱 venv 里只写 .pth
FRESH_TASKS, FENV, _FENV_LOCKS = {}, Path('/tmp/fenv'), {}   # /kaggle/working 只有 20 GB
if FRESH is not None:
    for _l in open(FRESH / 'tasks.jsonl'):
        _r = json.loads(_l)
        FRESH_TASKS[_r['instance_id']] = _r['base_commit']


def fresh_env(sha):
    # 依赖锁装到 FENV/<sha>；pytest / pytest-timeout 缺了就补（和比赛镜像一致：pytest-timeout 2.1.0）
    with _LOCK:
        lk = _FENV_LOCKS.setdefault(sha, threading.Lock())
    with lk:
        dest = FENV / sha
        if (dest / '.done').exists():
            return dest
        dest.mkdir(parents=True, exist_ok=True)
        py = str(python_exe('cp313'))
        base = [py, '-m', 'pip', 'install', '-q', '--no-index', '--no-compile', '--disable-pip-version-check',
                f'--find-links={FRESH / "wheelhouse"}', '--target', str(dest)]
        lock = FRESH / 'locks' / f'{sha}.txt'
        if lock.exists():
            r = subprocess.run(base + ['--no-deps', '-r', str(lock)], capture_output=True, text=True)
            if r.returncode != 0:   # 逐行装，一个缺失的包不拖垮整份锁
                for req in lock.read_text().split():
                    subprocess.run(base + ['--no-deps', req], capture_output=True, text=True)
        have = {norm(p.name.split('-')[0]) for p in dest.glob('*.dist-info')}
        extra = [next(w for v, w in WHEELS[n] if str(v) == ver) for n, ver in (('pytest', '8.4.2'), ('pytest_timeout', '2.1.0'))
                 if n not in have and n in WHEELS]
        if extra:
            subprocess.run(base + ['--no-deps', *map(str, extra)], capture_output=True, text=True)
        (dest / '.done').write_text('ok')
        return dest


def setup_fresh(docker, sandbox_id, task):
    site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
    if HOST_TAG != 'cp313':   # 锁是按 Python 3.13 解析的
        venv = site.parents[2]
        subprocess.run([str(python_exe('cp313')), '-m', 'venv', '--clear', '--without-pip', str(venv)], check=True)
        site = next(venv.glob('lib/python3*/site-packages'))
    workspace = docker.exec(sandbox_id, 'pwd').stdout.strip()
    env = fresh_env(FRESH_TASKS[task])
    (site / '00_src.pth').write_text(f'{workspace}/src\\n{workspace}\\n')
    (site / '01_fenv.pth').write_text(f'{env}\\n')
    # editable 安装（和 FreshSWE 的 setup.py 一致）：hatch-vcs / setuptools-scm 等会在构建时生成版本文件
    # （例如 black 的 src/_black_version.py，gold v1 里 black 5/5 因此失败）。venv 没有 pip → 用宿主 pip 的 --python
    venv_py = site.parents[2] / 'bin' / 'python'
    benv = {**os.environ, 'SETUPTOOLS_SCM_PRETEND_VERSION': '99.0.0', 'PIP_FIND_LINKS': str(FRESH / 'wheelhouse'),
            'PIP_NO_INDEX': '1'}
    pip = [str(python_exe('cp313')), '-m', 'pip', '--python', str(venv_py), 'install', '-q', '--no-deps', '--no-index',
           '--disable-pip-version-check', f'--find-links={FRESH / "wheelhouse"}']
    for extra in ([], ['--no-build-isolation']):
        r = subprocess.run(pip + extra + ['-e', workspace], capture_output=True, text=True, env=benv)
        if r.returncode == 0:
            break
    else:
        print(f'[{task}] editable install failed:', (r.stdout + r.stderr)[-600:], flush=True)
    (site / 'zz_workspace_paths.pth').write_text('\\n'.join(str(p) for p in Path(workspace).iterdir()
                                                           if p.is_dir() and not p.name.startswith('.')) + '\\n')


def setup_sandbox(docker, sandbox_id, repo='', **kwargs):
    task = TASK_OF.get(id(docker)) or getattr(_LOCAL, 'task', None)
    assert task, 'setup_sandbox: 无法确定任务 id'
    if task in FRESH_TASKS:
        return setup_fresh(docker, sandbox_id, task)
    tag = TASK_PYTHON.get(task, 'cp313')
    site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
    if tag != HOST_TAG:
        venv = site.parents[2]
        subprocess.run([str(python_exe(tag)), '-m', 'venv', '--clear', '--without-pip', str(venv)], check=True)
        site = next(venv.glob('lib/python3*/site-packages'))
    workspace = docker.exec(sandbox_id, 'pwd').stdout.strip()
    folder, chosen = image_folder(repo, tag)
    (site / '00_src.pth').write_text(f'{workspace}/src\\n')
    (site / '01_image.pth').write_text(f'{folder}\\n')
    (site / 'zz_workspace_paths.pth').write_text('\\n'.join(str(p) for p in Path(workspace).iterdir()
                                                           if p.is_dir() and not p.name.startswith('.')) + '\\n')
    if task in ASYNC_TESTS:
        (site / '02_async.pth').write_text(f'{SHIMS}\\n')
    if task in NO_CERT_TIME:
        (site / '03_no_cert_time.pth').write_text(f'import sys; sys.path.insert(0, {str(SHIMS)!r}); import swe_no_cert_time\\n')
    picks = snapshot_versions(workspace, repo, tag, chosen)
    for name, ver in CALIBRATION.get(task, {}).items():
        picks[name] = next(w for v, w in WHEELS[name] if str(v) == ver and wheel_fits(w, tag))
    if picks:
        subprocess.run([str(python_exe(tag)), '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--upgrade',
                        '--ignore-requires-python', '--target', str(site), *map(str, picks.values())])


verification.install_test_dependencies = setup_sandbox
agent_runner.install_test_dependencies = setup_sandbox
print('sandbox ready')"""),
        cell("""# ---- 任务：train 划分 ∩ 参考补丁在此沙箱能通过 ----
import yaml
all_tasks = {t.instance_id: t for t in load_tasks(COMP / 'tasks.jsonl')}
if TASK_SOURCE == 'fresh':
    assert FRESH is not None, '没有挂载 FreshSWE-Py'
    all_tasks.update({t.instance_id: t for t in load_tasks(FRESH / 'tasks.jsonl')})
    gradable = set(FRESH_GOLD_OK) if FRESH_GOLD_OK else set(FRESH_TASKS)   # FRESH_GOLD_OK 来自 CPU gold 检查
else:
    gold = pd.read_csv(EXTRA / 'gold_patch_check.csv')
    gradable = set(gold[gold.gold_passes_scorer_like].instance_id)
picked = [t for t in TASKS if t in gradable][:N_TASKS]
LORA_TASKS = set(picked[:LORA_FIRST])
print(f'{len(picked)}/{len(TASKS)} 个任务可评分:', picked[:20], '...' if len(picked) > 20 else '')
limits, gen = build_submission_limits()


def write_bundle(name):
    folder = Path(f'/kaggle/working/agents/{name}')
    shutil.rmtree(folder, ignore_errors=True)
    for rel, text in VARIANTS[name]['files'].items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_text(text)
    if VARIANTS[name].get('lora'):
        _n = VARIANTS[name]['lora']; _name = _n if isinstance(_n, str) else 'main_lora'
        shutil.copytree(stage / 'adapters' / _name, folder / 'adapters' / _name)
    if VARIANTS[name]['temp'] is not None:
        p = folder / 'configs/sampling.yaml'
        p.write_text(re.sub(r'(?m)^temperature:.*$', f"temperature: {VARIANTS[name]['temp']}", p.read_text()))
    validate_directory(folder, limits=limits)
    return folder


BUNDLES = {s: write_bundle(s) for s in VARIANTS}
for s, f in BUNDLES.items():
    print('seed', s, (f / 'configs/sampling.yaml').read_text().split(chr(10))[0], yaml.safe_load((f / 'eval_config.yaml').read_text()))"""),
        cell("""# ---- 并发采集 ----
import asyncio
from concurrent.futures import ThreadPoolExecutor, as_completed


def make_evaluator(seed, folder, task_id=None):
    budget = yaml.safe_load((folder / 'eval_config.yaml').read_text())['evaluation']
    src = FRESH if task_id in FRESH_TASKS else COMP   # 任务来源决定 tasks / snapshots / graphs / embeddings 路径
    config = EvalConfig(
        tasks_path=src / 'tasks.jsonl', snapshots_dir=src / 'snapshots', results_dir=Path(f'/kaggle/working/collect/{seed}'),
        submission_dir=folder, models=models, sandbox='subprocess',
        timeout_seconds=int(budget.get('timeout_seconds', 300)), verification_timeout_seconds=300,
        max_time_minutes=float(budget.get('max_time_minutes', 60)), max_tool_calls=int(budget.get('max_tool_calls', 100)),
        max_turns=budget.get('max_turns'), limits=limits, generation_constraints=gen,
        adapter_manifest=discover_adapters(str(folder), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(src / 'graphs'), embeddings_dir=str(src / 'embeddings'), wheels_dir=COMP / 'wheels', display_mode='quiet')
    ev = Evaluator(config)
    ev.sandbox = ev.docker = SubprocessManager(timeout_seconds=int(budget.get('timeout_seconds', 300)), system_site_packages=False)
    return ev


def job(seed, task_id):
    ev = make_evaluator(seed, BUNDLES[seed], task_id)
    TASK_OF[id(ev.sandbox)] = task_id
    _LOCAL.task = task_id
    start = time.time()
    try:
        r = asyncio.run(ev.evaluate_task(task=all_tasks[task_id]))
        return dict(seed=seed, task=task_id, resolved=bool(r.resolved), tool_calls=r.tool_calls,
                    seconds=round(time.time() - start), patch_chars=len(r.agent_patch or ''), error='')
    except Exception as e:
        return dict(seed=seed, task=task_id, resolved=False, tool_calls=-1, seconds=round(time.time() - start),
                    patch_chars=0, error=repr(e)[:300])


# 先把每个仓库的镜像目录建好（避免并发时重复建）
for repo in sorted({all_tasks[t].repo for t in picked if t not in FRESH_TASKS}):
    for tag in {TASK_PYTHON.get(t, 'cp313') for t in picked if all_tasks[t].repo == repo}:
        image_folder(repo, tag)
jobs = [(s, t) for t in picked for s in VARIANTS if not VARIANTS[s].get('lora') or t in LORA_TASKS]   # 按题交错：同一题的各变体时间上挨着，配对更公平
rows, t_all = [], time.time()
with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
    futs = [pool.submit(job, s, t) for s, t in jobs]
    for i, f in enumerate(as_completed(futs), 1):
        rows.append(f.result())
        pd.DataFrame(rows).to_csv('/kaggle/working/collect.csv', index=False)
        r = rows[-1]
        print(f"{i}/{len(jobs)} {r['seed']} {r['task']}: resolved={r['resolved']} calls={r['tool_calls']} "
              f"{r['seconds']}s {r['error']}  | elapsed {(time.time()-t_all)/60:.1f} min", flush=True)
print(f'total {(time.time()-t_all)/60:.1f} min for {len(jobs)} runs at concurrency {CONCURRENCY}')"""),
        cell("""df = pd.DataFrame(rows)
print(df.groupby('seed').agg(solved=('resolved', 'sum'), runs=('resolved', 'size'), mean_s=('seconds', 'mean'),
                             mean_calls=('tool_calls', 'mean'), errors=('error', lambda e: (e != '').sum())).round(1).to_string())
solved_tasks = sorted(df[df.resolved].task.unique())
print(f'\\n至少一次解决的任务 {len(solved_tasks)}/{df.task.nunique()}:', solved_tasks)
n_traces = len(glob.glob('/kaggle/working/collect/*/traces/*.json'))
print('traces saved:', n_traces)
# 清理大目录，只保留轨迹 / 补丁 / 结果
for d in ['/kaggle/working/image_*', '/kaggle/working/py*', '/kaggle/working/shims']:
    for p in glob.glob(d):
        shutil.rmtree(p, ignore_errors=True)
server.stop()"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="agent/bundles/a00_budgetfit_024")
    ap.add_argument("--model", default="gemma-4-e4b-it-qat-w4a16-ct", choices=list(MODEL_SOURCES))
    ap.add_argument("--split", default="eval/splits/train.txt")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--bundles", default=None, help="逗号分隔的 bundle 目录：同一批题上配对评测（每个 bundle 一个变体）")
    ap.add_argument("--adapter-dataset", default=None, help="adapter 所在的 Kaggle 数据集 owner/slug（配合 --bundles 里的 路径:lora）")
    ap.add_argument("--slug", default=None, help="kernel slug（默认按模型 / 数据源自动命名）")
    ap.add_argument("--high-temp", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--n-tasks", type=int, default=0, help="0 = 全部")
    ap.add_argument("--pilot", action="store_true", help="8 题 × 1 seed，测吞吐")
    ap.add_argument("--source", choices=["public", "fresh"], default="public")
    ap.add_argument("--fresh-split", choices=["issue", "lite", "full"], default="issue",
                    help="FreshSWE-Py 划分：issue = 题面是真实 issue 的 167 题（最像隐藏任务）")
    ap.add_argument("--fresh-gold-csv", default=None, help="make_fresh_gold_notebook.py 的输出 fresh_gold_check.csv")
    ap.add_argument("--exclude-split", choices=["issue", "lite"], default=None, help="从 --fresh-split 里去掉这个划分的题")
    ap.add_argument("--shuffle-seed", type=int, default=None, help="打乱题目顺序（配合 --n-tasks 抽随机子集）")
    ap.add_argument("--exclude-tasks-csv", default=None, help="逗号分隔的 collect.csv，去掉其中已跑过的题")
    ap.add_argument("--lora-first", type=int, default=0, help=":lora 变体只跑前 N 道题")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        a.seeds, a.n_tasks = 1, 8
    slug = a.slug or ("g4da-collect-" + ("e4b" if "e4b" in a.model else "31b") + ("-fresh" if a.source == "fresh" else ""))
    user = json.loads((Path.home() / ".kaggle/credentials.json").read_text())["username"]
    work = ROOT / "outputs/kernels" / slug
    work.mkdir(parents=True, exist_ok=True)
    nb = build(a)
    for p in (work / f"{slug}.ipynb", ROOT / "finetune/kaggle" / f"{slug}.ipynb"):
        p.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": False,
            "machine_shape": "NvidiaL4", "docker_image": DOCKER_IMAGE, "docker_image_pinning_type": "original",
            "competition_sources": ["gemma-4-developer-agent"],
            "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse",
                                "zbigniewkirchner/gemma-4-agent-local-eval-wheels",
                                "zbigniewkirchner/gemma-4-agent-local-eval-pythons"]
                               + (["moshegolderson/freshswe-py"] if a.source == "fresh" else [])
                               + ([a.adapter_dataset] if a.adapter_dataset else []),
            "model_sources": [MODEL_SOURCES[a.model]], "kernel_sources": []}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {work / (slug + '.ipynb')}  seeds={a.seeds} n_tasks={a.n_tasks or 'all'} concurrency={a.concurrency}")
    if a.push:
        r = subprocess.run([str(ROOT / ".venv/bin/kaggle"), "kernels", "push", "-p", str(work), "--accelerator", "NvidiaL4"],
                           capture_output=True, text=True)
        print((r.stdout + r.stderr).strip())


if __name__ == "__main__":
    main()
