#!/usr/bin/env python3
"""把 bundle 目录确定性地打包成 submission.zip（agent.yaml 在压缩包根目录）。

    python agent/tools/build_zip.py agent/bundles/a00_budgetfit_024 --out outputs/zips/a00.zip

- 只打文件，不打目录项；固定时间戳和权限 → 相同内容永远得到相同 SHA-256，方便在 submission_log 里追踪。
- SOURCE.txt 是 .txt，属于允许的扩展名，会一起打包，用来保留出处。
- 打包前先跑 validate_bundle，失败就不写 zip。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_bundle import validate  # noqa: E402

SKIP = {".DS_Store"}


def build(bundle: Path, out: Path) -> str:
    if not validate(bundle):
        raise SystemExit("校验失败，未生成 zip")
    out.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in bundle.rglob("*") if p.is_file() and p.name not in SKIP and "__pycache__" not in p.parts)
    with zipfile.ZipFile(out, "w") as zf:
        for p in files:
            info = zipfile.ZipInfo(p.relative_to(bundle).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            zf.writestr(info, p.read_bytes())
    with zipfile.ZipFile(out) as zf:
        assert zf.testzip() is None
        names = zf.namelist()
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")
    print("members:", names)
    print("sha256:", digest)
    return digest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/zips/submission.zip"))
    a = ap.parse_args()
    build(a.bundle, a.out)


if __name__ == "__main__":
    main()
