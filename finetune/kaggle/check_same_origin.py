#!/usr/bin/env python3
"""验证"训练底座"和"比赛推理底座"是否同源，以及 adapter 能否对上（在 Kaggle CPU/GPU 上跑，读几层就够）。

    python check_same_origin.py --w4a16 <gemma-4-e4b-it-qat-w4a16-ct 目录> --train <gemma-4-e4b-it-qat-q4_0-unquantized 目录> \
        [--control <gemma-4-e4b-it 目录>] [--layers 0 10 20]

检查：
  1. 语言模型部分的线性层：名字和形状在两边是否一一对应（adapter 只有对得上才会生效）
  2. 把 w4a16（compressed-tensors pack-quantized，INT4 打包进 int32 + 分组 scale）反量化，
     和训练底座同一层的权重算余弦相似度。同源的话应该非常接近 1（只差量化误差，通常 > 0.99）；
     加 --control（普通 -it 权重，非 QAT）作对照，它的相似度应该明显更低。
反量化细节随 compressed-tensors 版本可能不同：这里同时试"有符号偏移 8"和"无偏移"两种解包方式，取相似度高的那个并打印出来。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def index(d: Path) -> dict[str, Path]:
    """张量名 → 所在 safetensors 文件。"""
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        wm = json.loads(idx.read_text())["weight_map"]
        return {k: d / v for k, v in wm.items()}
    from safetensors import safe_open
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as s:
            out.update({k: f for k in s.keys()})
    return out


def get(idx: dict[str, Path], key: str):
    from safetensors import safe_open
    with safe_open(str(idx[key]), framework="pt") as s:
        return s.get_tensor(key)


def norm_name(k: str) -> str:
    """统一不同保存格式的前缀，只保留 language_model.layers.N.xxx 这段。"""
    m = re.search(r"(layers\.\d+\..+?)(\.weight(_packed|_scale|_shape|_zero_point)?)$", k)
    return m.group(1) if m and "language_model" in k else ""


def dequant(packed, scale, shape, offset: int, group: int | None):
    import torch
    p = packed.to(torch.int64) & 0xFFFFFFFF
    nib = torch.stack([(p >> (4 * i)) & 0xF for i in range(8)], dim=-1).reshape(p.shape[0], -1)
    out_f, in_f = int(shape[0]), int(shape[1])
    q = (nib[:, :in_f] - offset).to(torch.float32)
    s = scale.to(torch.float32)
    g = group or (in_f // s.shape[1])
    s = s.repeat_interleave(g, dim=1)[:, :in_f]
    return (q * s).reshape(out_f, in_f)


def cos(a, b) -> float:
    import torch
    a, b = a.flatten().float(), b.flatten().float()
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w4a16", required=True, type=Path)
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--control", type=Path, default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 10, 20])
    a = ap.parse_args()

    qcfg = json.loads((a.w4a16 / "config.json").read_text()).get("quantization_config", {})
    group = None
    for g in (qcfg.get("config_groups") or {}).values():
        group = (g.get("weights") or {}).get("group_size") or group
    print("w4a16 quantization_config:", json.dumps({k: qcfg.get(k) for k in ("format", "quant_method")}), "group_size:", group)

    qi, ti = index(a.w4a16), index(a.train)
    q_names = {norm_name(k) for k in qi if k.endswith("weight_packed")} - {""}
    t_names = {norm_name(k) for k in ti if k.endswith(".weight")} - {""}
    only_q, only_t = sorted(q_names - t_names), sorted(t_names - q_names)
    print(f"\n[1] 量化线性层 {len(q_names)} 个；训练底座里能对上 {len(q_names & t_names)} 个")
    if only_q:
        print("    只在 w4a16 里:", only_q[:5])
    print("    训练底座里的 language_model 名字示例:", sorted(k for k in ti if "layers.0.self_attn.q_proj" in k)[:2])

    def full_key(idx, nm, suffix):
        return next((k for k in idx if norm_name(k) == nm and k.endswith(suffix)), None)

    ci = index(a.control) if a.control else None
    print("\n[2] 余弦相似度（w4a16 反量化 vs 训练底座 / 对照）")
    shape_bad = 0
    for L in a.layers:
        for proj in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):
            nm = f"layers.{L}.{proj}"
            kp, ks, kh = (full_key(qi, nm, s) for s in (".weight_packed", ".weight_scale", ".weight_shape"))
            kt = full_key(ti, nm, ".weight")
            if not (kp and ks and kt):
                print(f"    {nm}: 缺少张量，跳过")
                continue
            w_t = get(ti, kt)
            shape = get(qi, kh).tolist() if kh else list(w_t.shape)
            if list(w_t.shape) != [int(x) for x in shape]:
                shape_bad += 1
                print(f"    {nm}: 形状不一致 w4a16={shape} train={list(w_t.shape)}")
                continue
            packed, scale = get(qi, kp), get(qi, ks)
            best = max(((cos(dequant(packed, scale, shape, off, group), w_t), off) for off in (8, 0)))
            line = f"    {nm:28s} shape={list(w_t.shape)}  cos(train)={best[0]:.4f} (offset {best[1]})"
            if ci:
                kc = full_key(ci, nm, ".weight")
                if kc:
                    line += f"  cos(control)={cos(dequant(packed, scale, shape, best[1], group), get(ci, kc)):.4f}"
            print(line)
    print("\n判读：cos(train) > 0.99 且明显高于 cos(control) → 同源，用 QAT 权重训练是对的；"
          "两者差不多 → 量化来自别的权重，需要重新考虑训练底座。形状不一致 → adapter 挂不上。")
    if shape_bad:
        raise SystemExit(f"{shape_bad} 个层形状不一致")


if __name__ == "__main__":
    main()
