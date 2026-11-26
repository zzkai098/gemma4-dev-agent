#!/usr/bin/env python3
"""单步编辑的自动打分：离线评测和单步 GRPO 共用同一套规则（不跑 agent、不跑测试）。

score(call, src, path, gold_old, gold_new) → 指标 dict，其中 reward 是 GRPO 用的标量：
  格式错误 / 不是 edit_file / 改错文件 → -1
  old_string 在文件里恰好 1 次                      +1      （核心：照抄原文）
  改后整个文件能 ast.parse                           +0.5   （只在 old_string 命中时）
  new_string 和正确答案的相似度（difflib，0–1）       +0.5 × sim
  改后文件和 gold 改后文件完全一样                    +0.5
  old_string == new_string（没改东西）                -0.5
parse_tool_call 同时接受 OpenAI 风格的 dict（vLLM 的 tool parser 输出）和 Gemma 4 原始文本
（<|tool_call>call:NAME{key:<|"|>值<|"|>,...}<tool_call|>）；原始格式要在 AutoDL 上用真实 tokenizer 自检（selftest_render）。

    python finetune/eval/edit_reward.py --selftest data/sft_edit/eval_heldout.jsonl
"""
from __future__ import annotations

import ast
import difflib
import json
import re
import sys

STR = '<|"|>'


def _parse_gemma_args(body: str) -> dict:
    """解析 call:NAME{...} 花括号里的参数：key:<|"|>字符串<|"|> 或 key:数字/true/false。"""
    out, i, n = {}, 0, len(body)
    while i < n:
        m = re.compile(r"\s*,?\s*([A-Za-z_]\w*)\s*:\s*").match(body, i)
        if not m:
            break
        key, i = m.group(1), m.end()
        if body.startswith(STR, i):
            j = body.find(STR, i + len(STR))
            if j < 0:
                raise ValueError("unterminated string")
            out[key] = body[i + len(STR):j]
            i = j + len(STR)
        else:
            m2 = re.compile(r"[^,}]*").match(body, i)
            raw = m2.group(0).strip()
            i = m2.end()
            out[key] = {"true": True, "false": False}.get(raw, int(raw) if raw.lstrip("-").isdigit() else raw)
    return out


def parse_tool_call(x) -> tuple[str, dict] | None:
    """→ (name, arguments) 或 None（格式坏了）。只取第一个工具调用。"""
    if isinstance(x, dict):   # OpenAI 风格 message / tool_call
        if "tool_calls" in x:
            x = (x["tool_calls"] or [None])[0]
            if x is None:
                return None
        f = x.get("function", x)
        args = f.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None
        return (f.get("name"), args) if isinstance(args, dict) else None
    text = str(x)
    m = re.search(r"call:([A-Za-z_]\w*)\s*\{", text)
    if m:
        body = text[m.end():]
        end = body.rfind("}")
        if "<tool_call|>" in body:
            end = body[:body.index("<tool_call|>")].rfind("}")
        if end < 0:
            return None
        try:
            return m.group(1), _parse_gemma_args(body[:end])
        except ValueError:
            return None
    m = re.search(r'\{.*\}', text, re.S)   # 兜底：纯 JSON
    if m:
        try:
            d = json.loads(m.group(0))
            if "name" in d and isinstance(d.get("arguments"), dict):
                return d["name"], d["arguments"]
        except Exception:
            pass
    return None


def score(call, src: str, path: str, gold_old: str, gold_new: str) -> dict:
    r = {"format_ok": 0, "is_edit": 0, "path_ok": 0, "old_found": 0, "old_count": 0, "parse_ok": 0,
         "sim": 0.0, "exact": 0, "noop": 0, "reward": -1.0}
    p = parse_tool_call(call)
    if p is None:
        return r
    r["format_ok"] = 1
    name, a = p
    if name != "edit_file" or not isinstance(a.get("old_string"), str) or not isinstance(a.get("new_string"), str):
        return r
    r["is_edit"] = 1
    if str(a.get("filepath", "")).lstrip("/").removeprefix("workspace/") != path:
        return r
    r["path_ok"] = 1
    old, new = a["old_string"], a["new_string"]
    reward = 0.0
    if old == new:
        r["noop"] = 1
        reward -= 0.5
    r["old_count"] = src.count(old) if old else 0
    if r["old_count"] == 1:
        r["old_found"] = 1
        reward += 1.0
        patched = src.replace(old, new, 1)
        try:
            ast.parse(patched)
            r["parse_ok"] = 1
            reward += 0.5
        except (SyntaxError, ValueError):
            pass
        r["exact"] = int(patched == src.replace(gold_old, gold_new, 1))
        # 相似度比较"改了什么"：把两边都还原成改动后的那一段（各自去掉公共的上下文）
        r["sim"] = difflib.SequenceMatcher(None, new.strip(), gold_new.strip()).ratio()
        reward += 0.5 * r["sim"] + 0.5 * r["exact"]
    r["reward"] = reward
    return r


def selftest(path: str) -> None:
    """用评测集自检打分规则：正确答案应拿满分，E4B 式错法应拿 0 分左右。"""
    sys.path.insert(0, "finetune/sft")
    import random
    from make_edit_step_data import corrupt
    rng = random.Random(0)
    good, good_txt, bad = [], [], []
    for ln in open(path):
        s = json.loads(ln)
        if "messages" in s:   # eval_heldout 格式
            msg = s["messages"][-1]
            a = msg["tool_calls"][0]["function"]["arguments"]
            src = s["_src"]
        else:                 # grpo_train 格式
            a = {"filepath": s["path"], "old_string": s["gold_old"], "new_string": s["gold_new"]}
            msg = {"tool_calls": [{"function": {"name": "edit_file", "arguments": a}}]}
            src = s["src"]
        s["_src"] = src
        good.append(score(msg, src, a["filepath"], a["old_string"], a["new_string"])["reward"])
        # 同一个正确答案用 Gemma 原始文本格式再打一次分（验证文本解析器）
        txt = "<|tool_call>call:edit_file{" + ",".join(f"{k}:{STR}{v}{STR}" for k, v in a.items()) + "}<tool_call|>"
        good_txt.append(score(txt, src, a["filepath"], a["old_string"], a["new_string"])["reward"])
        c = corrupt(a["old_string"], a["new_string"], src, a["filepath"], rng)
        if c:
            gemma_text = "<|tool_call>call:edit_file{" + ",".join(f"{k}:{STR}{v}{STR}" for k, v in c[0].items()) + "}<tool_call|>"
            bad.append(score(gemma_text, s["_src"], a["filepath"], a["old_string"], a["new_string"])["reward"])
    print(f"正确答案：{len(good)} 条，reward 均值 {sum(good)/len(good):.3f}（最大 2.5）")
    print(f"正确答案（Gemma 原始文本格式）：reward 均值 {sum(good_txt)/len(good_txt):.3f}")
    print(f"E4B 式错法（Gemma 原始文本格式）：{len(bad)} 条，reward 均值 {sum(bad)/len(bad):.3f}")


def selftest_render(tok, sample: dict) -> None:
    """AutoDL 上用真实 tokenizer 渲染一条正确答案，再用 parse_tool_call 解析回来，确认原始格式解析正确。"""
    full = tok.apply_chat_template(sample["messages"], tools=sample["tools"], tokenize=False, enable_thinking=False)
    pre = tok.apply_chat_template(sample["messages"][:-1], tools=sample["tools"], tokenize=False,
                                  add_generation_prompt=True, enable_thinking=False)
    completion = full[len(pre):] if full.startswith(pre) else full[-2000:]
    p = parse_tool_call(completion)
    want = sample["messages"][-1]["tool_calls"][0]["function"]
    ok = p is not None and p[0] == want["name"] and all(p[1].get(k) == v for k, v in want["arguments"].items())
    print("渲染出的回答：", completion[:600])
    print("解析结果一致：", ok)
    if not ok:
        raise SystemExit("parse_tool_call 和真实模板对不上，先修解析器")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
