#!/usr/bin/env python3
"""上 Kaggle 之前检查一个 PEFT adapter；必要时修正张量名前缀。纯标准库即可运行（numpy 可选）。

    python finetune/export/check_adapter.py outputs/adapters/e4b_sft_v1 [--max-rank 32]
    python finetune/export/check_adapter.py outputs/adapters/e4b_sft_v1 --fix-prefix   # 原地改名（先备份）

检查：
  1. 有 adapter_config.json + adapter_model.safetensors（比赛只认 .safetensors）
  2. rank / alpha / target_modules；rank 超过 --max-rank 给警告（越大推理越慢），> 128 直接不行
  3. **张量名前缀**：官方 sample adapter 的名字是
         base_model.model.model.language_model.layers.<N>.self_attn.q_proj.lora_A.weight
     即多模态 Gemma4ForConditionalGeneration 的模块路径。用 AutoModelForCausalLM 训练出来的名字
     常常是 base_model.model.model.layers.<N>...（少了 language_model），vLLM 会对不上而忽略 adapter。
     --fix-prefix 把这类名字改成官方格式。
  4. lora_B 不能全 0（有 numpy 时检查；全 0 等于没训）
  5. 总大小 < 3 GiB
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

EXPECTED = re.compile(r"^base_model\.model\.model\.language_model\.layers\.\d+\.")
FIXABLE = [
    (re.compile(r"^base_model\.model\.model\.layers\."), "base_model.model.model.language_model.layers."),
    (re.compile(r"^base_model\.model\.language_model\.model\.layers\."), "base_model.model.model.language_model.layers."),
    (re.compile(r"^base_model\.model\.language_model\.layers\."), "base_model.model.model.language_model.layers."),
]


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def rewrite_keys(path: Path, mapping: dict[str, str]) -> None:
    header, offset = read_header(path)
    new = {mapping.get(k, k): v for k, v in header.items()}
    blob = json.dumps(new, separators=(",", ":")).encode()
    blob += b" " * ((8 - len(blob) % 8) % 8)  # safetensors 要求 8 字节对齐
    tmp = path.with_suffix(".tmp")
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        src.seek(offset)
        dst.write(struct.pack("<Q", len(blob)))
        dst.write(blob)
        shutil.copyfileobj(src, dst)
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter", type=Path)
    ap.add_argument("--max-rank", type=int, default=32)
    ap.add_argument("--fix-prefix", action="store_true")
    a = ap.parse_args()
    cfg_p, w_p = a.adapter / "adapter_config.json", a.adapter / "adapter_model.safetensors"
    if not (cfg_p.is_file() and w_p.is_file()):
        print("BLOCKING: 需要 adapter_config.json 和 adapter_model.safetensors（.bin 不被接受）")
        return 1
    blocking = []
    cfg = json.loads(cfg_p.read_text())
    r, alpha, tm = cfg.get("r"), cfg.get("lora_alpha"), cfg.get("target_modules")
    print(f"rank={r} alpha={alpha} scale={alpha / r if r else '?'} target_modules={tm} "
          f"layers_to_transform={cfg.get('layers_to_transform')} base={cfg.get('base_model_name_or_path')}")
    if r and r > 128:
        blocking.append(f"rank {r} > 128（scorer 的 max_lora_rank 上限）")
    elif r and r > a.max_rank:
        print(f"WARN: rank {r} > {a.max_rank}，推理变慢的风险增加（12 小时预算）")
    size = w_p.stat().st_size
    print(f"weights {size / 1e6:.1f} MB")
    if size > 3 * 1024**3:
        blocking.append("超过 3 GiB")

    header, _ = read_header(w_p)
    keys = [k for k in header if k != "__metadata__"]
    bad = [k for k in keys if not EXPECTED.match(k)]
    print(f"{len(keys)} 个张量；示例: {keys[:2]}")
    if bad:
        mapping = {}
        for k in bad:
            for pat, rep in FIXABLE:
                if pat.match(k):
                    mapping[k] = pat.sub(rep, k)
                    break
        if a.fix_prefix and len(mapping) == len(bad):
            shutil.copy2(w_p, w_p.with_suffix(".safetensors.bak"))
            rewrite_keys(w_p, mapping)
            print(f"FIXED: 改名 {len(mapping)} 个张量（备份 .safetensors.bak，打包前删除备份）")
        else:
            blocking.append(f"{len(bad)} 个张量名不是官方格式（例: {bad[0]}）；"
                            + ("可用 --fix-prefix 修正" if len(mapping) == len(bad) else "无法自动修正，检查训练时的模型类"))
    if not any("lora_B" in k for k in keys):
        blocking.append("没有 lora_B 张量")

    try:
        import numpy as np
        from safetensors.numpy import load_file
        t = load_file(str(w_p))
        zero = [k for k, v in t.items() if "lora_B" in k and not np.any(v.astype(np.float32))]
        nb = sum("lora_B" in k for k in t)
        print(f"lora_B 全零: {len(zero)}/{nb}")
        if nb and len(zero) == nb:
            blocking.append("所有 lora_B 都是 0，adapter 不会改变模型输出")
    except ImportError:
        print("（未安装 safetensors/numpy，跳过全零检查）")

    if blocking:
        print("BLOCKING:")
        for b in blocking:
            print("  -", b)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
