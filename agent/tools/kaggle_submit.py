#!/usr/bin/env python3
"""一条命令完成提交：生成 notebook → 推送到 Kaggle 运行（CPU、无网络）→ 等待完成 → 提交它输出的 submission.zip。

    .venv/bin/python agent/tools/kaggle_submit.py agent/bundles/a00_budgetfit_024 -m "a00 baseline"
    .venv/bin/python agent/tools/kaggle_submit.py agent/bundles/a01_localize_skill -m "..." --push-only

需要 kaggle CLI ≥ 2（用 .venv：uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python kaggle six）。
每天只有 1 次提交、同时只能 1 个在排队 → 脚本提交前会检查是否有 pending 的提交。
提交后记得把 SHA-256 和结果写进 docs/submission_log.md。
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COMP = "gemma-4-developer-agent"
KAGGLE = str(ROOT / ".venv/bin/kaggle")


def sh(*args: str, check: bool = True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def username() -> str:
    cred = Path.home() / ".kaggle/credentials.json"
    if cred.is_file():
        return json.loads(cred.read_text())["username"]
    return json.loads((Path.home() / ".kaggle/kaggle.json").read_text())["username"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("-m", "--message", required=True)
    ap.add_argument("--push-only", action="store_true", help="只推送运行，不提交")
    ap.add_argument("--adapter-dataset", default=None, help="adapter 所在的 Kaggle 数据集 owner/slug（会挂载到 notebook）")
    ap.add_argument("--adapter-local", type=Path, default=None,
                    help="同一个 adapter 的本地目录，用于提交前在本地连同 adapter 一起校验 bundle")
    a = ap.parse_args()

    bundle = a.bundle.resolve()
    check_dir = bundle
    if a.adapter_local:  # adapter 运行时才从数据集拷入；本地先拼一份完整 bundle 校验
        check_dir = ROOT / "outputs/tmp_validate" / bundle.name
        shutil.rmtree(check_dir, ignore_errors=True)
        shutil.copytree(bundle, check_dir)
        dst = check_dir / "adapters/main_lora"
        dst.mkdir(parents=True)
        for f in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copy(a.adapter_local / f, dst / f)
    subprocess.run([sys.executable, str(ROOT / "agent/tools/validate_bundle.py"), str(check_dir)], check=True)
    slug = "g4da-submit-" + re.sub(r"[^a-z0-9-]", "-", bundle.name.lower().replace("_", "-"))
    user = username()
    work = ROOT / "outputs/kernels" / slug
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    gen = [sys.executable, str(ROOT / "agent/tools/make_submit_notebook.py"), str(bundle), "--out", str(work / f"{slug}.ipynb")]
    if a.adapter_dataset:
        gen += ["--adapter-input", f"/kaggle/input/{a.adapter_dataset.split('/')[-1]}"]
    subprocess.run(gen, check=True)
    meta = {"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "competition_sources": [COMP],
            "dataset_sources": [a.adapter_dataset] if a.adapter_dataset else [], "kernel_sources": []}
    (work / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    push_out = sh("kernels", "push", "-p", str(work))
    print(push_out)
    mv = re.search(r"(?i)version\s+(\d+)", push_out)
    version = mv.group(1) if mv else None

    print("等待 notebook 运行完成 ...")
    for _ in range(120):
        time.sleep(15)
        st = sh("kernels", "status", f"{user}/{slug}", check=False)
        print(" ", st.splitlines()[-1] if st else st)
        if re.search(r"(?i)complete", st):
            break
        if re.search(r"(?i)error|cancel", st):
            raise SystemExit("notebook 运行失败，去 Kaggle 网页看日志")
    else:
        raise SystemExit("等待超时")
    out_dir = work / "output"
    sh("kernels", "output", f"{user}/{slug}", "-p", str(out_dir))
    print("输出文件:", sorted(p.name for p in out_dir.iterdir()))
    log = next(out_dir.glob("*.log"), None)
    if log:
        m = re.findall(r"sha256: ([0-9a-f]{64})", log.read_text())
        print("notebook 里的 sha256:", m[-1] if m else "?")
    if a.push_only:
        return

    pending = sh("competitions", "submissions", "-c", COMP, check=False)
    if re.search(r"(?i)pending|running", pending):
        raise SystemExit("已有提交在排队/运行中（同时只能 1 个），稍后再提交：\n" + pending)
    # 代码比赛：提交这个 notebook 刚跑完的版本的输出 submission.zip
    args = ["competitions", "submit", COMP, "-k", f"{user}/{slug}", "-f", "submission.zip", "-m", a.message]
    if version:
        args += ["-v", version]
    print(sh(*args))
    print(sh("competitions", "submissions", "-c", COMP, check=False))


if __name__ == "__main__":
    main()
