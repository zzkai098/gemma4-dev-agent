#!/usr/bin/env python3
"""把一个 bundle 的文本文件嵌进一个 Kaggle 提交 notebook（CPU、无网络即可运行）。

    python agent/tools/make_submit_notebook.py agent/bundles/a00_budgetfit_024
    → notebooks/kaggle/submit_a00_budgetfit_024.ipynb

在 Kaggle 上：新建 notebook → File > Import Notebook → 选这个文件 → 挂上比赛数据（Add Input）→
Settings 里关掉网络、Accelerator 选 None → Save Version → 在比赛页 Submit 这个 notebook 的输出。

adapter（.safetensors）太大不嵌入：先把 adapters/<name>/ 上传成 Kaggle 私有数据集，
再用 --adapter-input /kaggle/input/<dataset-slug> 让 notebook 运行时拷进去。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEXT_EXT = {".yaml", ".yml", ".md", ".txt", ".py", ".json"}


def cell(src: str, kind: str = "code") -> dict:
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--adapter-input", default=None, help="Kaggle 上 adapter 数据集的挂载路径，里面是 <name>/adapter_*.json|safetensors")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    b = a.bundle.resolve()
    files = {p.relative_to(b).as_posix(): p.read_text(encoding="utf-8")
             for p in sorted(b.rglob("*")) if p.is_file() and p.suffix in TEXT_EXT and "__pycache__" not in p.parts}
    out = a.out or ROOT / "notebooks" / "kaggle" / f"submit_{b.name}.ipynb"

    build = f'''import hashlib, json, re, shutil, zipfile
from pathlib import Path

FILES = json.loads({json.dumps(json.dumps(files, ensure_ascii=False))})
ADAPTER_INPUT = {a.adapter_input!r}

BUNDLE = Path("/kaggle/working/bundle") if Path("/kaggle/working").is_dir() else Path("bundle")
shutil.rmtree(BUNDLE, ignore_errors=True)
for name, text in FILES.items():
    p = BUNDLE / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
if ADAPTER_INPUT:
    src = Path(ADAPTER_INPUT)
    if not src.is_dir():  # Kaggle 新挂载路径是 /kaggle/input/datasets/<owner>/<slug>
        hits = sorted(Path("/kaggle/input").glob("**/" + src.name))
        assert hits, f"找不到 adapter 数据集 {{src}}"
        src = hits[0]
    if (src / "adapter_config.json").is_file():  # 数据集里直接是一个 adapter → adapters/main_lora
        shutil.copytree(src, BUNDLE / "adapters" / "main_lora", ignore=shutil.ignore_patterns("dataset-metadata.json", "*.md"))
    for d in src.iterdir():
        if d.is_dir() and (d / "adapter_config.json").is_file():
            shutil.copytree(d, BUNDLE / "adapters" / d.name, ignore=shutil.ignore_patterns("*.md"))
print(sorted(str(p.relative_to(BUNDLE)) for p in BUNDLE.rglob("*") if p.is_file()))
'''
    check = '''ALLOWED = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
roots = [n for n in ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml") if (BUNDLE / n).is_file()]
assert len(roots) == 1, roots
files = [p for p in BUNDLE.rglob("*") if p.is_file()]
assert all(p.suffix in ALLOWED for p in files), [p for p in files if p.suffix not in ALLOWED]
assert sum(p.stat().st_size for p in files) < 3 * 1024**3
models = set()
for y in (p for p in files if p.suffix in (".yaml", ".yml")):
    models |= set(re.findall(r"^\\s*model:\\s*['\\"]?([^'\\"\\s#]+)", y.read_text(), re.M))
assert len(models) == 1, models
for d in (BUNDLE / "adapters").glob("*") if (BUNDLE / "adapters").is_dir() else []:
    assert (d / "adapter_config.json").is_file() and (d / "adapter_model.safetensors").is_file(), d
print("OK", roots[0], models)

# 若挂了官方 wheelhouse，可以用官方校验（可选）
try:
    from adk_submission import validate_directory
    from swegemma.config import build_submission_limits
    validate_directory(BUNDLE, limits=build_submission_limits()[0])
    print("official validate_directory: OK")
except ImportError:
    print("（未安装官方 wheelhouse，跳过官方校验）")
'''
    pack = '''out = Path("/kaggle/working/submission.zip") if Path("/kaggle/working").is_dir() else Path("submission.zip")
with zipfile.ZipFile(out, "w") as zf:
    for p in sorted(p for p in BUNDLE.rglob("*") if p.is_file()):
        info = zipfile.ZipInfo(p.relative_to(BUNDLE).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        zf.writestr(info, p.read_bytes())
shutil.rmtree(BUNDLE)  # 只留下 submission.zip 作为输出
print(out, out.stat().st_size, "bytes")
print("sha256:", hashlib.sha256(out.read_bytes()).hexdigest())
'''
    nb = {"cells": [cell(f"# Submit `{b.name}`\n\n由 `agent/tools/make_submit_notebook.py` 生成。CPU、无网络即可运行，只输出 `submission.zip`。", "markdown"),
                    cell(build), cell(check), cell(pack)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    print("wrote", out, f"({len(files)} embedded files)")


if __name__ == "__main__":
    main()
