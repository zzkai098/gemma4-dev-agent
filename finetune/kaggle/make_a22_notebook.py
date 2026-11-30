#!/usr/bin/env python3
"""Generate an A22 evaluation notebook and Kaggle launch metadata, without editing other sources.

python finetune/kaggle/make_a22_notebook.py
The local generator needs only Python's standard library; Kaggle runs in the pinned image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import runpy
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
BUNDLE = "agent/bundles/a22_context_pack_repair"

# Embedded in the notebook, so no extra dataset or local helper upload is needed.
PREFLIGHT = '''import glob, re, subprocess, sys
from pathlib import Path

def check_python(version):
    if tuple(version[:2]) != (3, 12):
        raise RuntimeError(
            f"Notebook Python {version[0]}.{version[1]} is incompatible with the cp312 wheelhouse. "
            "Use the generated kernel-metadata.json to launch the pinned Python 3.12 image. "
            "A standalone .ipynb upload does not apply that image. Do not skip or rename cp312 wheels.")

def locate_inputs(model_name, input_root=Path('/kaggle/input')):
    root = Path(input_root)
    missing = []
    task_dirs = [p.parent for p in root.rglob('tasks.jsonl')]
    comp = next((d for d in task_dirs if (d / 'HARNESS_README.md').exists()
                 or 'competitions' in d.parts), None)
    fresh = next((d for d in task_dirs if (d / 'splits.json').exists()
                  and (d / 'locks').is_dir()), None)
    if comp is None:
        missing.append('competition: gemma-4-developer-agent')
    if fresh is None:
        missing.append('dataset: moshegolderson/freshswe-py')
    for pattern, dataset in [
        ('adk_submission-*.whl', 'metric/gemma-4-developer-agent-wheelhouse'),
        ('inline_snapshot-*.whl', 'zbigniewkirchner/gemma-4-agent-local-eval-wheels'),
        ('cpython-3.13-linux.tgz.bin', 'zbigniewkirchner/gemma-4-agent-local-eval-pythons')]:
        if not any(root.rglob(pattern)):
            missing.append('dataset: ' + dataset)
    if not any(model_name in p.parts for p in root.rglob('config.json')):
        missing.append('model: google/gemma-4/Other/' + model_name + '/2')
    if missing:
        raise RuntimeError('Missing inputs; attach these resources:\\n- ' + '\\n- '.join(missing))
    return comp, fresh

def check_gpu():
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                capture_output=True, text=True, check=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('GPU unavailable; launch with --accelerator NvidiaL4.') from exc
    names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(names) != 4 or any(not re.search(r'\\bL4\\b', name) for name in names):
        raise RuntimeError(f'Expected 4 L4 GPUs, found {names}. '
                           'Launch with --accelerator NvidiaL4. The account needs competition GPU access.')
    return names

print('Notebook Python:', sys.version, 'executable:', sys.executable)
check_python(sys.version_info)
print('Competition / FreshSWE:', locate_inputs(MODEL_NAME))
print('GPUs:', check_gpu())
print('Preflight passed. Dependencies will now be installed from mounted inputs.')
'''


def build_notebook(n_tasks=70, concurrency=6):
    # Read and reuse the established sandbox/runner, without calling its CLI or writing its files.
    original = runpy.run_path(str(ROOT / "finetune/kaggle/make_collect_notebook.py"))
    build = original["build"]
    original_files = original["bundle_files"]

    def portable_files(*args, **kwargs):
        return {path.replace("\\", "/"): text for path, text in original_files(*args, **kwargs).items()}

    build.__globals__["bundle_files"] = portable_files
    args = SimpleNamespace(source="fresh", fresh_split="issue",
        fresh_gold_csv=str(ROOT / "data/freshswe/fresh_gold_check_issue.csv"),
        shuffle_seed=1126, n_tasks=n_tasks, bundles=BUNDLE, bundle=BUNDLE,
        model=MODEL, seeds=1, high_temp=0.2, concurrency=concurrency, adapter_dataset=None)
    notebook = build(args)
    # Protect startup before the original installer has any side effects.
    installer = next(cell for cell in notebook["cells"] if cell["cell_type"] == "code"
                     and "print('harness installed')" in "".join(cell["source"]))
    setup = "".join(installer["source"])
    old_tmp = "tmp = Path('/tmp/wheelhouse'); tmp.mkdir(exist_ok=True)"
    old_install = "'install', '-q', '--no-deps', '--force-reinstall'"
    if old_tmp not in setup or old_install not in setup:
        raise RuntimeError("Base installer changed; inspect it before generating A22.")
    setup = setup.replace(old_tmp, "import tempfile\ntmp = Path(tempfile.mkdtemp(prefix='a22-wheelhouse-'))")
    setup = setup.replace(old_install, "'install', '-q', '--no-index', '--no-deps', '--force-reinstall'")
    installer["source"] = setup.splitlines(keepends=True)
    notebook["cells"].insert(notebook["cells"].index(installer), original["cell"](PREFLIGHT))
    notebook["cells"][0]["source"] = (
        "# A22 evaluation: 31B, FreshSWE issue, one run per task\n\n"
        "Launch the complete folder with kernel-metadata.json; importing this notebook alone does not select "
        "the Python image or GPU. Main notebook: Python 3.12. Task sandboxes: separate Python 3.13.\n"
    ).splitlines(keepends=True)
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"a22_cell_{index}", "exec")
    return notebook, original["DOCKER_IMAGE"], original["MODEL_SOURCES"][MODEL]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", default="Yan_L11")
    parser.add_argument("--n-tasks", type=int, default=70)
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.username):
        parser.error("Invalid Kaggle username")
    if not 1 <= args.n_tasks <= 70 or args.concurrency < 1:
        parser.error("Use 1-70 tasks and positive concurrency")
    notebook, image, model_source = build_notebook(args.n_tasks, args.concurrency)
    slug = "g4da-eval-a22-ready"
    output = ROOT / "outputs/kernels" / slug
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "id": f"{args.username}/{slug}", "title": slug, "code_file": f"{slug}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": False, "machine_shape": "NvidiaL4",
        "docker_image": image, "docker_image_pinning_type": "original",
        "competition_sources": ["gemma-4-developer-agent"],
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse",
                            "zbigniewkirchner/gemma-4-agent-local-eval-wheels",
                            "zbigniewkirchner/gemma-4-agent-local-eval-pythons",
                            "moshegolderson/freshswe-py"],
        "model_sources": [model_source], "kernel_sources": [],
    }
    (output / metadata["code_file"]).write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    instructions = f'''A22 evaluation for {args.username}: {args.n_tasks} tasks, one run each.

Run these commands in the project's PowerShell terminal:
  python finetune/kaggle/make_a22_notebook.py
  python -m pip install --upgrade kaggle
  kaggle auth login
  kaggle kernels push -p outputs/kernels/{slug} --accelerator NvidiaL4

Login as {args.username}. The push command uploads and starts a background GPU run.
It uses the pinned evaluation image, offline mode, and all model/dataset inputs.
Importing only the ipynb into a new notebook does not apply those settings.
Main notebook must use Python 3.12 for cp312 wheels. Task sandboxes use a separate
Python 3.13. Preflight reports missing inputs, wrong Python and wrong GPU before pip.
GPU access and accepting competition/model terms are still required. The metadata
cannot bypass access restrictions or guarantee that Kaggle will allocate this image.

Check status:
  kaggle kernels status {args.username}/{slug}
Download results after completion:
  kaggle kernels output {args.username}/{slug} -p outputs/eval/a22_kaggle

Locally validated generation and startup diagnostics do not establish a successful
Kaggle/model run. Download collect.csv and collect/ for analysis after completion.
Only the new generator and generated files are written; existing sources are not edited.
'''
    (output / "RUN.txt").write_text(instructions, encoding="utf-8")
    print(f"Generated: {output}")
    print(f"Tasks: {args.n_tasks}, A22 only, one run per task, concurrency: {args.concurrency}")
    print(f"Launch: kaggle kernels push -p outputs/kernels/{slug} --accelerator NvidiaL4")


if __name__ == "__main__":
    main()
