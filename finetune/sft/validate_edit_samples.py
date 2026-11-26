#!/usr/bin/env python3
"""独立核验 make_edit_step_data.py 的输出（重新下载 base_commit 的原文件，不信任生成脚本自己的判断）。

    python finetune/sft/validate_edit_samples.py data/sft_edit/check150.jsonl

逐条检查（任何一项不过都列出来）：
  结构   消息顺序 system → user → (assistant 工具调用 → tool 结果)* → assistant edit_file；tool_call_id 对应；参数名合法
  模板   user 里没有图工具那一节；有题面 / 预算 / 目录树；system = a15 prompt
  读取   read_file ≤150 行、≤10000 字符；content == 原文件对应行；start/end/total_lines 正确
  grep   输出的每一行 "N:text" 和原文件第 N 行一致
  编辑   old_string 在 read_file 输出里逐字出现；在原文件里恰好出现 1 次；new_string ≠ old_string；
         改后文件能被 ast.parse；不是测试文件；文件以 .py 结尾
  数据   仓库不在排除名单（比赛 4 仓库 + FreshSWE）；instance 不重复
另外统计：长度分布、改动大小、仓库多样性、CRLF / 制表符 / 首尾空行等边角情况。
"""
from __future__ import annotations

import ast
import collections
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_edit_step_data import EXCLUDE_REPOS, TEST_RE  # noqa: E402
sys.path.insert(0, str(ROOT / 'finetune/dpo'))
from prepare_dpo import decoded  # noqa: E402

TOOL_NAMES = {"run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch"}


def raw(repo, commit, path):
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "validator"}), timeout=30) as r:
        return r.read().decode("utf-8")


def base_commit(iid: str, cache: dict) -> str | None:
    return cache.get(iid)


def main() -> None:
    path = sys.argv[1]
    rows = [json.loads(l) for l in open(path)]
    system = (ROOT / "agent/bundles/a15_e4b_lean/prompts/system.md").read_text()
    exclude = set(EXCLUDE_REPOS)
    fresh = ROOT / "data/freshswe/tasks.jsonl"
    if fresh.exists():
        exclude |= {json.loads(l).get("repo") for l in open(fresh)}
    errs = collections.defaultdict(list)
    st = collections.Counter()
    lens, old_n, new_n, chg = [], [], [], []
    repos = collections.Counter()
    seen = set()
    for k, r in enumerate(rows):
        iid = r["meta"]["instance_id"]
        tag = f"#{k} {iid}"
        m = r["messages"]
        typ = r["meta"].get("type", "a")
        st[f"类型 {typ}"] += 1
        if typ == "c":   # E4B 真实轨迹：只查结构、模板、目标动作
            if m[0]["content"] != system:
                errs["c: system 不是 a15"].append(tag)
            if "Code Intelligence Tools" in m[1]["content"]:
                errs["c: user 里有图工具那一节"].append(tag)
            if any(c["function"]["name"] in ("search_similar_code", "get_code_neighbors", "get_code_subgraph")
                   for x in m for c in (x.get("tool_calls") or [])):
                errs["c: 历史里有图工具调用"].append(tag)
            last = m[-1]
            if last["role"] != "assistant" or len(last.get("tool_calls") or []) != 1:
                errs["c: 目标不是单个工具调用"].append(tag)
            else:
                f = last["tool_calls"][0]["function"]
                if f["name"] == "edit_file":
                    # 和 prepare_dpo 判定"原文出现过"用同一个解码（被截断的工具输出不是合法 JSON，原样保留）
                    hist_all = "\n".join(decoded(x["content"]) for x in m[:-1] if x["role"] == "tool")
                    if f["arguments"].get("old_string", "") not in hist_all:
                        errs["c: old_string 不在之前的工具输出里"].append(tag)
            lens.append(sum(len(json.dumps(x, ensure_ascii=False)) for x in m))
            continue
        repos[r["meta"]["repo"]] += 1
        if iid in seen:
            errs["重复 instance"].append(tag)
        seen.add(iid)
        if r["meta"]["repo"] in exclude:
            errs["排除名单里的仓库"].append(tag)
        # 结构
        if m[0]["role"] != "system" or m[1]["role"] != "user" or m[-1]["role"] != "assistant":
            errs["消息顺序"].append(tag)
        if m[0]["content"] != system:
            errs["system 不是 a15"].append(tag)
        u = m[1]["content"]
        if "Code Intelligence Tools" in u:
            errs["user 里有图工具那一节"].append(tag)
        for need in ("Problem Statement:", "## Task Budget", "## Workspace Layout", "```\n./"):
            if need not in u:
                errs[f"user 缺 {need!r}"].append(tag)
        calls = {}
        for i, x in enumerate(m[2:], 2):
            if x["role"] == "assistant":
                if len(x.get("tool_calls", [])) != 1 or x.get("content"):
                    errs["assistant 不是单个工具调用"].append(tag)
                    continue
                c = x["tool_calls"][0]
                if c["function"]["name"] not in TOOL_NAMES or not isinstance(c["function"]["arguments"], dict):
                    errs["工具名 / 参数格式"].append(tag)
                calls[c["id"]] = c["function"]
                if i + 1 < len(m) and (m[i + 1]["role"] != "tool" or m[i + 1]["tool_call_id"] != c["id"]):
                    errs["tool_call_id 对不上"].append(tag)
            elif x["role"] == "tool":
                json.loads(x["content"])
        edit = m[-1]["tool_calls"][0]["function"]
        if edit["name"] != "edit_file" or set(edit["arguments"]) != {"filepath", "old_string", "new_string"}:
            errs["最后一步不是 edit_file"].append(tag)
            continue
        a = edit["arguments"]
        fp = a["filepath"]
        if not fp.endswith(".py") or TEST_RE.search(fp):
            errs["改的是测试 / 非 .py 文件"].append(tag)
        # 原文件
        reads = [(c, json.loads(m[i + 1]["content"])) for i, x in enumerate(m) if x["role"] == "assistant" and i + 1 < len(m)
                 for c in [x["tool_calls"][0]["function"]] if c["name"] == "read_file"]
        commit = r["meta"].get("base_commit")
        try:
            src = raw(r["meta"]["repo"], commit, fp) if commit else None
        except Exception as ex:
            errs["下载原文件失败"].append(f"{tag} {ex}")
            src = None
        if src is None:
            st["未能复核原文件"] += 1
        lines = src.split("\n") if src else None
        if typ == "b" and src is not None:
            rej = r["meta"]["rejected"]
            kind = r["meta"]["corrupt"]
            st[f"b 错法 {kind}"] += 1
            mid = [x for x in m[2:-1] if x["role"] == "assistant" and x["tool_calls"][0]["function"]["name"] == "edit_file"]
            if len(mid) != 1 or mid[0]["tool_calls"][0]["function"]["arguments"] != rej:
                errs["b: 中间那次错误编辑和 meta.rejected 不一致"].append(tag)
            err_out = json.loads(m[m.index(mid[0]) + 1]["content"]) if mid else {}
            if kind == "missing_param":
                if "old_string" in rej or "mandatory input parameters" not in err_out.get("error", ""):
                    errs["b: 缺参数样本不对"].append(tag)
            elif kind == "non_unique":
                n_occ = src.count(rej["old_string"])
                if n_occ < 2 or f"occurs {n_occ} times" not in err_out.get("error_message", ""):
                    errs["b: 不唯一样本的次数不对"].append(f"{tag} 实际 {n_occ}")
            else:
                if rej["old_string"] in src:
                    errs["b: 错误的 old_string 其实在文件里（不会报错）"].append(tag)
                if "old_string not found" not in err_out.get("error_message", ""):
                    errs["b: 报错信息不对"].append(tag)
        for c, out in reads:
            lo, hi = c["arguments"]["start_line"], c["arguments"]["end_line"]
            if hi - lo + 1 > 150 or len(out["content"]) > 10000:
                errs["read_file 超出 150 行 / 10000 字符"].append(tag)
            if lines is not None:
                if out["content"] != "\n".join(lines[lo - 1:hi]):
                    errs["read_file 内容和原文件不一致"].append(tag)
                if out["total_lines"] != len(lines) or out["start_line"] != lo or out["end_line"] != hi:
                    errs["read_file 行号字段不对"].append(tag)
        for i, x in enumerate(m):
            if x["role"] == "assistant" and x["tool_calls"][0]["function"]["name"] == "run_command" and lines is not None:
                stdout = json.loads(m[i + 1]["content"])["stdout"]
                for ln in stdout.strip("\n").split("\n"):
                    mm = re.match(r"(\d+):(.*)", ln, re.S)
                    if not mm or lines[int(mm.group(1)) - 1] != mm.group(2):
                        errs["grep 输出和原文件不一致"].append(tag)
                        break
        read_txt = "\n".join(o["content"] for _, o in reads)
        if a["old_string"] not in read_txt:
            errs["old_string 不在 read_file 输出里"].append(tag)
        if a["old_string"] == a["new_string"]:
            errs["new_string == old_string"].append(tag)
        if src is not None:
            n = src.count(a["old_string"])
            if n != 1:
                errs[f"old_string 在原文件里出现 {n} 次"].append(tag)
            try:
                ast.parse(src.replace(a["old_string"], a["new_string"], 1))
            except SyntaxError:
                errs["改后文件语法错误"].append(tag)
            if "\r" in src:
                st["CRLF 文件"] += 1
        o, nw = a["old_string"], a["new_string"]
        old_n.append(o.count("\n") + 1)
        new_n.append(nw.count("\n") + 1)
        if "\t" in o:
            st["old_string 含制表符"] += 1
        if o.startswith("\n") or o.endswith("\n") or not o.strip().split("\n")[0].strip():
            st["old_string 首 / 尾是空行"] += 1
        if o.strip() and len(o.strip()) < 15:
            st["old_string 很短（<15 字符）"] += 1
        if nw.startswith(o) or nw.endswith(o):
            st["纯插入（new 包含整个 old）"] += 1
        lens.append(sum(len(json.dumps(x, ensure_ascii=False)) for x in m))
        st["带 grep"] += r["meta"]["grep"]
    lens.sort()
    q = lambda v: (v[0], v[len(v) // 4], v[len(v) // 2], v[3 * len(v) // 4], v[-1])
    print(f"样本 {len(rows)} 条，仓库 {len(repos)} 个（单仓库最多 {max(repos.values())} 条）")
    print("长度（字符 → 约 token / 3.2）min/25/50/75/max:", q(lens), [round(x / 3.2) for x in q(lens)])
    print("old_string 行数分布:", sorted(collections.Counter(old_n).items()))
    print("new_string 行数分布:", sorted(collections.Counter(new_n).items()))
    print("其他统计:", dict(st))
    if errs:
        print("\n❌ 问题：")
        for k, v in errs.items():
            print(f"  {k}: {len(v)} 条  例：{v[:3]}")
    else:
        print("\n✅ 全部检查通过")


if __name__ == "__main__":
    main()
