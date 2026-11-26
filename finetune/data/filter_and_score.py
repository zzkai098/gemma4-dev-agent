#!/usr/bin/env python3
"""从原始轨迹里挑出 SFT 数据（rejection sampling / RFT），同时为 DPO 保留失败轨迹。

    python finetune/data/filter_and_score.py --raw outputs/trajectories/*/ --system agent/bundles/a00_budgetfit_024/prompts/system.md \
        --out data/trajectories/normalized.jsonl --sft-out data/trajectories/sft_keep.jsonl

SFT 保留规则（全部满足）:
  resolved == True
  没有工具调用格式错误（format_errors == 0）；可恢复的软错误（old_string 没找到、超时…）≤ 2
  没有改测试文件、没有跑全量测试、调用了 submit_patch
  第一次编辑出现在第 16 次调用之前（教"早编辑"；--max-first-edit）
  连续重复调用 ≤ 1
同一任务有多条合格轨迹时，最多保留 --per-task 条，优先调用数少、耗时短的（教"快"）。
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trajectory_schema import normalize_any, stats  # noqa: E402


def keep_for_sft(s: dict, resolved: bool, max_first_edit: int, max_edit_think: int = 0) -> tuple[bool, str]:
    if not resolved:
        return False, "unresolved"
    if s.get("format_errors", s["tool_errors"]):
        return False, "format_errors"
    if s.get("soft_errors", 0) > 2:
        return False, "soft_errors"
    if s["touched_tests"] or s["full_suite"]:
        return False, "bad_behavior"
    if not s["submitted"]:
        return False, "no_submit"
    if s["first_edit_call"] is None or s["first_edit_call"] > max_first_edit:
        return False, "late_edit"
    if s["repeated_calls"] > 1:
        return False, "repeats"
    if max_edit_think and s.get("edit_think_max", 0) > max_edit_think:  # r4：编辑前长考的轨迹会教出失控生成
        return False, "long_edit_think"
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="+", required=True, help="目录或 json 文件（run_local_eval --save-trajectories 的输出）")
    ap.add_argument("--system", default=None, help="生成轨迹时使用的 system prompt 文件")
    ap.add_argument("--source", default="gemma31b_selfplay")
    ap.add_argument("--out", required=True, help="全部规范化轨迹（含失败的，DPO 要用）")
    ap.add_argument("--sft-out", required=True)
    ap.add_argument("--per-task", type=int, default=2)
    ap.add_argument("--max-first-edit", type=int, default=16)
    ap.add_argument("--max-edit-think", type=int, default=0, help="编辑步思考字符上限（0 = 不限；r4 用 2000）")
    ap.add_argument("--results-csv", nargs="*", default=[],
                    help="Kaggle 采集 notebook 的 collect.csv（seed,task,resolved,seconds…）：ATIF trace 里没有 resolved，靠它补")
    a = ap.parse_args()

    system = Path(a.system).read_text() if a.system else ""
    import csv
    results = {}
    for c in a.results_csv:
        for row in csv.DictReader(open(c)):
            results[(int(str(row["seed"]).removeprefix("seed") or 0), row["task"])] = row
    paths = []
    for r in a.raw:
        p = Path(r)
        paths += sorted(p.glob("*.json")) if p.is_dir() else [Path(x) for x in glob.glob(r)]
    # 采集 notebook 的目录结构是 collect/seed<k>/traces/trace_<id>.json：seed 在上两级
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    reasons, by_task, n = defaultdict(int), defaultdict(list), 0
    with open(a.out, "w") as fo:
        for p in paths:
            raw = json.loads(p.read_text())
            seed_dir = next((d for d in (p.parent, p.parent.parent) if d.name.startswith("seed")), None)
            seed = int(seed_dir.name[4:]) if seed_dir else 0
            if p.name.startswith("trace_"):  # ATIF：文件名里是 instance_id，结果在 collect.csv
                tid = p.stem[len("trace_"):]
                row = results.get((seed, tid), {})
                raw = {"atif": raw, "instance_id": tid, "repo": tid.rsplit("_", 1)[0],
                       "resolved": str(row.get("resolved")) == "True",
                       "duration_seconds": float(row["seconds"]) if row.get("seconds") else None}
            t = normalize_any(raw, system=system, source=a.source, seed=seed)
            s = stats(t)
            t["stats"] = s
            fo.write(json.dumps(t, ensure_ascii=False) + "\n")
            n += 1
            ok, why = keep_for_sft(s, t["resolved"], a.max_first_edit, a.max_edit_think)
            reasons[why] += 1
            if ok:
                by_task[t["instance_id"]].append(t)
    kept = 0
    with open(a.sft_out, "w") as fs:
        for tid, ts in by_task.items():
            ts.sort(key=lambda t: (t["stats"]["n_calls"], t.get("duration_seconds") or 1e9))
            for t in ts[: a.per_task]:
                fs.write(json.dumps(t, ensure_ascii=False) + "\n")
                kept += 1
    print(f"读取 {n} 条轨迹；过滤原因: {dict(reasons)}")
    print(f"SFT 保留 {kept} 条，覆盖 {len(by_task)} 个任务 → {a.sft_out}")


if __name__ == "__main__":
    main()
