"""dev 评测轨迹的失败归因（不需要 GPU）。

用法：
    python3 eval/analyze_failures.py outputs/eval/dev31b_1114 a04_cc_lessons [a00_budgetfit_024 ...]

读 <dir>/collect.csv 与 <dir>/collect/<variant>/traces/trace_<id>.json，对照 data/competition/tasks.jsonl 的 gold patch，
给每题打一个失败类别，并输出每题明细到 <dir>/failures_<variant>.csv。
类别：
  resolved            通过
  no_edit_time        从未改代码，且最后一步时间 ≥ 450s（被 8 分钟上限截断）
  no_edit_calls       从未改代码，调用数 ≥ 27（被 28 次上限截断）
  no_edit_other       从未改代码，其它原因（模型自己结束 / 认为无需修改）
  wrong_file          改了代码，但没碰 gold patch 的任何文件
  partial_files       碰了部分 gold 文件，漏了其它文件
  right_file_wrong_fix 改的文件覆盖了全部 gold 文件，但测试没过
"""
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDIT_TOOLS = ("edit_file", "write_file")


def gold_files(patch: str) -> set[str]:
    return {m for m in re.findall(r"(?m)^\+\+\+ b/(\S+)", patch or "")}


def is_test(p: str) -> bool:
    return "tests/" in p or "/test_" in p or p.startswith("test_") or p.endswith("conftest.py")


def analyse_trace(t: dict) -> dict:
    steps = t.get("steps", [])
    calls, edits, edited, rejects, fmt, nudges, think = [], [], set(), 0, 0, [], 0
    last_t = 0.0
    first_edit_call = first_edit_t = None
    for st in steps:
        ex = st.get("extra") or {}
        last_t = max(last_t, float(ex.get("elapsed_s") or 0))
        if st.get("source") == "system" and ex.get("event_type") not in (None, "system_instruction"):
            nudges.append(str(st.get("message") or "")[:80])
        if st.get("source") != "agent":
            continue
        msg = st.get("message") or ""
        think += len(msg) if isinstance(msg, str) else 0
        if not st.get("tool_calls") and "<|tool_call>" in str(msg):
            fmt += 1
        for c in st.get("tool_calls") or []:
            name = c.get("function_name")
            calls.append(name)
            obs = json.dumps(st.get("observation") or {})
            if name in EDIT_TOOLS or (name == "run_skill_script" and "replace" in json.dumps(c.get("arguments"))):
                ok = '\\"status\\": \\"ok\\"' in obs or "APPLIED" in obs and "NOT APPLIED" not in obs
                if ok:
                    fp = (c.get("arguments") or {}).get("filepath") or (c.get("arguments") or {}).get("file") or ""
                    edited.add(str(fp).lstrip("./").removeprefix("workspace/"))
                    if first_edit_call is None:
                        first_edit_call, first_edit_t = len(calls), float(ex.get("elapsed_s") or 0)
                else:
                    rejects += 1
                if "mandatory input parameters" in obs:
                    fmt += 1
            if name == "run_command":
                cmd = str((c.get("arguments") or {}).get("command") or json.dumps(c.get("arguments")))
                targets = re.findall(r"Path\(\s*['\"]([^'\"]+)['\"]\s*\)", cmd)
                targets += re.findall(r"open\(\s*['\"]([^'\"]+)['\"]\s*,\s*['\"][wa]", cmd)
                targets += [m[-1] for m in re.findall(r"sed\s+-i(?:\s+''|\s+-e)?\s+(?:'[^']*'|\"[^\"]*\")\s+((?:\S+\s*)+?)(?:$|&&|;|\|)", cmd) for m in [m.split()] if m]
                targets = [t for t in targets if not t.startswith("/tmp") and t.endswith(".py")]
                if targets:  # 通过 shell / python 改源文件
                    failed = ("Traceback" in obs or "AssertionError" in obs or "NOT APPLIED" in obs
                              or "No such file" in obs)
                    if failed:
                        rejects += 1
                    else:
                        for fp in targets:
                            edited.add(fp.lstrip("./").removeprefix("workspace/").removeprefix("/workspace/"))
                        if first_edit_call is None:
                            first_edit_call, first_edit_t = len(calls), float(ex.get("elapsed_s") or 0)
    return {"n_calls": len(calls), "last_t": round(last_t), "first_edit_call": first_edit_call,
            "first_edit_t": round(first_edit_t) if first_edit_t is not None else None,
            "edited": sorted(edited), "edit_rejects": rejects, "format_errors": fmt,
            "submitted": "submit_patch" in calls, "n_read": calls.count("read_file"),
            "n_cmd": calls.count("run_command"), "nudges": nudges, "think_chars": think}


def load_agent_patch(d: Path, v: str, task: str, trace_path: Path) -> str:
    for c in (d / "collect" / v / "patches" / f"{task}.patch", d / "collect" / v / "patches" / f"patch_{task}.diff"):
        if c.exists():
            return c.read_text(errors="ignore")
    try:  # 退而求其次：trace 里的 final patch
        t = json.loads(trace_path.read_text())
        for k in ("agent_patch", "patch", "final_patch"):
            v2 = (t.get("extra") or {}).get(k) or t.get(k)
            if isinstance(v2, str) and "diff --git" in v2:
                return v2
    except Exception:
        pass
    return ""


def classify(row: dict, a: dict, gold: set[str]) -> str:
    if row["resolved"] == "True":
        return "resolved"
    src_edited = {p for p in a["edited"] if not is_test(p)}
    if int(row.get("patch_chars") or 0) == 0 or not src_edited and not a["edited"]:
        if int(row.get("patch_chars") or 0) > 0:  # 有 patch 但没识别到 edit_file：shell 改的
            pass
        else:
            if a["last_t"] >= 450:
                return "no_edit_time"
            if a["n_calls"] >= 27:
                return "no_edit_calls"
            return "no_edit_other"
    g = {p for p in gold if not is_test(p)}
    hit = g & src_edited
    if not hit:
        return "wrong_file"
    if hit != g:
        return "partial_files"
    return "right_file_wrong_fix"


def main() -> None:
    d = Path(sys.argv[1])
    variants = sys.argv[2:]
    tasks = {}
    for f in (ROOT / "data/competition/tasks.jsonl", ROOT / "data/freshswe/tasks.jsonl"):
        if f.exists():
            for l in open(f):
                t = json.loads(l)
                tasks[t["instance_id"]] = {"patch": t.get("patch", "")}
    rows = list(csv.DictReader(open(d / "collect.csv")))
    for v in variants:
        out, cats = [], Counter()
        for r in (r for r in rows if r["seed"] == v):
            p = d / "collect" / v / "traces" / f"trace_{r['task']}.json"
            a = analyse_trace(json.loads(p.read_text())) if p.exists() else {}
            gold = gold_files(tasks.get(r["task"], {}).get("patch", ""))
            if a:
                ap = load_agent_patch(d, v, r["task"], p)
                if ap:  # 最终 patch 里的文件才是真正改了的
                    a["edited"] = sorted(gold_files(ap))
            cat = classify(r, a, gold) if a else "missing_trace"
            cats[cat] += 1
            out.append({"task": r["task"], "cat": cat, "resolved": r["resolved"], "seconds": r["seconds"],
                        "patch_chars": r["patch_chars"], **{k: a.get(k) for k in
                        ("n_calls", "last_t", "first_edit_call", "first_edit_t", "edit_rejects", "format_errors",
                         "submitted", "n_read", "n_cmd", "think_chars")},
                        "edited": ";".join(a.get("edited", [])), "gold": ";".join(sorted(gold)),
                        "nudges": " | ".join(a.get("nudges", []))[:200]})
        with open(d / f"failures_{v}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        n = len(out)
        fe = [o["first_edit_call"] for o in out if o["first_edit_call"]]
        print(f"\n== {v}  ({n} 题)")
        for c, k in cats.most_common():
            print(f"  {c:22s} {k:3d}")
        print(f"  首次编辑调用 中位数 {sorted(fe)[len(fe)//2] if fe else '-'}；有编辑的题 {len(fe)}/{n}；"
              f"edit 被拒总数 {sum(o['edit_rejects'] or 0 for o in out)}；格式错误 {sum(o['format_errors'] or 0 for o in out)}")


if __name__ == "__main__":
    main()
