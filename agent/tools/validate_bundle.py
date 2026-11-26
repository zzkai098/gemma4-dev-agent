#!/usr/bin/env python3
"""离线校验一个 submission bundle 目录，规则与官方 harness 的硬性检查一致。

不依赖 swegemma / adk_submission，可以在 Mac 上直接跑：
    python agent/tools/validate_bundle.py agent/bundles/a00_budgetfit_024

检查项（来源：比赛 Overview + HARNESS_README + 公开 notebook 的校验代码）：
  1. 根目录恰好一个 agent.yaml / agent.yml / root_agent.yaml / root_agent.yml
  2. 所有 YAML 里的 `model:` 只能有一个值，且必须是 4 个官方模型之一
  3. 文件扩展名只能是 .yaml .yml .md .txt .py .json .safetensors
  4. 解压后总大小 < 3 GiB；不允许符号链接；不允许路径逃逸
  5. `!include` / `config_path:` 引用的文件必须存在
  6. tools 只能是 harness 自带工具（或 agent_tool 子 agent）
  7. adapters/<name>/ 必须有 adapter_config.json + adapter_model.safetensors，被引用的 adapter 必须存在
  8. skills/<name>/SKILL.md 必须有 YAML frontmatter 的 name 字段
  9. eval_config.yaml 的预算字段（可选）——打印出来并做 12 小时粗算
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ALLOWED_EXT = {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
ROOT_NAMES = ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")
ALLOWED_MODELS = {
    "gemma-4-31b-it-qat-w4a16-ct",
    "gemma-4-12b-it-qat-w4a16-ct",
    "gemma-4-e4b-it-qat-w4a16-ct",
    "gemma-4-e2b-it-qat-w4a16-ct",
}
HARNESS_TOOLS = {
    "run_command", "submit_patch", "get_status", "read_file", "edit_file", "write_file",
    "get_code_neighbors", "search_similar_code", "get_code_subgraph",
    # skill 相关工具由 harness 在声明 skills 时提供
    "run_skill_script", "load_skill_resource", "load_skill",
}
MAX_BYTES = 3 * 1024**3
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _yaml_text_items(text: str, key: str) -> list[str]:
    return re.findall(rf"^\s*-?\s*{key}:\s*['\"]?([^'\"\s#]+)", text, re.M)


def _tool_list(text: str) -> list[str]:
    """抓取 `tools:` 下的简单字符串列表项（不处理 agent_tool 字典项）。"""
    out, in_tools, indent = [], False, None
    for line in text.splitlines():
        if re.match(r"^\s*tools:\s*$", line):
            in_tools, indent = True, len(line) - len(line.lstrip())
            continue
        if in_tools:
            if not line.strip():
                continue
            cur = len(line) - len(line.lstrip())
            if cur <= indent and not line.lstrip().startswith("-"):
                in_tools = False
                continue
            m = re.match(r"^\s*-\s*([A-Za-z_][A-Za-z0-9_]*)\s*$", line)
            if m:
                out.append(m.group(1))
    return out


def validate(root: Path, n_tasks: int = 120) -> bool:
    problems: list[str] = []
    warnings: list[str] = []
    if not root.is_dir():
        print(f"BLOCKING: {root} 不是目录")
        return False

    roots = [n for n in ROOT_NAMES if (root / n).is_file()]
    if len(roots) != 1:
        problems.append(f"根目录需要恰好一个根配置，找到 {roots}")

    files, total = [], 0
    for p in root.rglob("*"):
        if "__pycache__" in p.parts or p.name == ".DS_Store":  # build_zip 也会跳过这些
            continue
        if p.is_symlink():
            problems.append(f"不允许符号链接: {p.relative_to(root)}")
            continue
        if p.is_file():
            files.append(p)
            total += p.stat().st_size
            if p.suffix.lower() not in ALLOWED_EXT:
                problems.append(f"不允许的扩展名: {p.relative_to(root)}")
    if total > MAX_BYTES:
        problems.append(f"解压后总大小 {total} 字节 > 3 GiB")

    models: set[str] = set()
    referenced_adapters: set[str] = set()
    for y in (p for p in files if p.suffix in (".yaml", ".yml")):
        text = y.read_text(encoding="utf-8", errors="ignore")
        models |= set(_yaml_text_items(text, "model"))
        referenced_adapters |= set(_yaml_text_items(text, "adapter"))
        for ref in re.findall(r"!include\s+(\S+)", text) + re.findall(r"config_path:\s*['\"]?([^'\"\s]+)", text):
            target = (y.parent / ref).resolve()
            if not target.exists():
                problems.append(f"{y.relative_to(root)} 引用的文件不存在: {ref}")
            elif root.resolve() not in target.parents and target != root.resolve():
                problems.append(f"{y.relative_to(root)} 引用逃逸出 bundle: {ref}")
        for t in _tool_list(text):
            if t not in HARNESS_TOOLS:
                warnings.append(f"{y.relative_to(root)} 声明了非 harness 工具 '{t}'（除非是 agent_tool 子 agent，否则会编译失败）")

    if len(models) != 1:
        problems.append(f"必须恰好声明一个底座模型，找到 {sorted(models)}")
    elif not models <= ALLOWED_MODELS:
        problems.append(f"不支持的模型 {sorted(models)}；允许 {sorted(ALLOWED_MODELS)}")

    adapters_dir = root / "adapters"
    found_adapters = {}
    if adapters_dir.is_dir():
        for d in sorted(p for p in adapters_dir.iterdir() if p.is_dir()):
            if not SAFE_NAME.fullmatch(d.name):
                problems.append(f"adapter 名字不合法: {d.name}")
            cfg, w = d / "adapter_config.json", d / "adapter_model.safetensors"
            if not (cfg.is_file() and w.is_file()):
                problems.append(f"adapters/{d.name} 缺少 adapter_config.json 或 adapter_model.safetensors")
                continue
            try:
                c = json.loads(cfg.read_text())
                found_adapters[d.name] = (c.get("r"), c.get("lora_alpha"), c.get("target_modules"))
            except json.JSONDecodeError as e:
                problems.append(f"adapters/{d.name}/adapter_config.json 解析失败: {e}")
    missing = referenced_adapters - set(found_adapters)
    if missing:
        problems.append(f"YAML 引用了不存在的 adapter: {sorted(missing)}")

    # instruction 会经过 ADK session state 模板替换：{problem_description} / {hints} 之外的 {xxx} 会出错
    known_vars = {"problem_description", "hints", "problem_description?", "hints?"}
    for y in (p for p in files if p.suffix in (".yaml", ".yml")):
        text = y.read_text(encoding="utf-8", errors="ignore")
        for ref in re.findall(r"(?:global_)?instruction:\s*!include\s+(\S+)", text):
            f = (y.parent / ref)
            if f.is_file():
                bad = {m for m in re.findall(r"\{([A-Za-z_][\w.:]*\??)\}", f.read_text(encoding="utf-8", errors="ignore"))
                       if m not in known_vars}
                if bad:
                    problems.append(f"{f.relative_to(root)} 含模板占位符 {sorted(bad)}：ADK 会把 {{xxx}} 当 session 变量替换，"
                                    "请删掉花括号")

    # agent YAML 里 `skills:` 列出的路径必须存在，且 SKILL.md 的 name 等于目录名
    for y in (p for p in files if p.suffix in (".yaml", ".yml")):
        text = y.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"^skills:\s*\n((?:\s*-\s*\S+\s*\n?)+)", text, re.M)
        for entry in (re.findall(r"-\s*(\S+)", m.group(1)) if m else []):
            sk = (y.parent / entry / "SKILL.md")
            if not sk.is_file():
                problems.append(f"{y.relative_to(root)} 的 skills 条目 {entry} 找不到 SKILL.md")
                continue
            nm = re.search(r"^name:\s*(\S+)", sk.read_text(encoding="utf-8", errors="ignore"), re.M)
            if not nm or nm.group(1) != Path(entry).name:
                problems.append(f"{entry}/SKILL.md 的 name 必须等于目录名 '{Path(entry).name}'")

    skills_dir = root / "skills"
    if skills_dir.is_dir():
        for d in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
            sk = d / "SKILL.md"
            if not sk.is_file():
                problems.append(f"skills/{d.name} 缺少 SKILL.md")
                continue
            head = sk.read_text(encoding="utf-8", errors="ignore")
            if not re.match(r"^---\s*\n(?:.*\n)*?name:\s*\S+(?:.*\n)*?---", head):
                problems.append(f"skills/{d.name}/SKILL.md 缺少带 name: 的 YAML frontmatter")

    # 预算粗算
    ev = root / "eval_config.yaml"
    if ev.is_file():
        t = ev.read_text()
        cap = re.search(r"max_time_minutes:\s*([\d.]+)", t)
        calls = re.search(r"max_tool_calls:\s*(\d+)", t)
        if cap:
            c = float(cap.group(1))
            worst = (n_tasks * (c + 0.5) + 15) / 60
            msg = f"预算: {c} min/题, {calls.group(1) if calls else '?'} calls/题 → {n_tasks} 题全部跑满约 {worst:.1f} h"
            if worst > 12:
                warnings.append(msg + "（> 12 h，只有大部分题提前结束才能跑完）")
            else:
                print(msg)
    else:
        warnings.append("没有 eval_config.yaml：使用 harness 默认 60 min / 题，几乎必然超 12 h")

    for w in warnings:
        print("WARN:", w)
    if problems:
        print("BLOCKING:")
        for p in problems:
            print("  -", p)
        return False
    print(f"OK: 根配置 {roots[0]}, 模型 {next(iter(models))}, {len(files)} 个文件, {total/1e6:.2f} MB, "
          f"adapters={found_adapters or '无'}")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", type=Path)
    ap.add_argument("--n-tasks", type=int, default=120)
    a = ap.parse_args()
    sys.exit(0 if validate(a.bundle, a.n_tasks) else 1)


if __name__ == "__main__":
    main()
