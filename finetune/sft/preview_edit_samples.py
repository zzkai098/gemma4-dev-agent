#!/usr/bin/env python3
"""把 make_edit_step_data.py 的输出渲染成可读的 Markdown：python finetune/sft/preview_edit_samples.py IN.jsonl OUT.md"""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
out = []
for k, r in enumerate(rows):
    m = r["messages"]
    mt = r["meta"]
    out.append(f"## 样本 {k+1} [{mt.get('type', 'a')}{'/' + mt['corrupt'] if mt.get('corrupt') else ''}]: {mt['instance_id']}  ({mt.get('path', '')})\n")
    if mt.get("type") == "c":
        m = m[:2] + m[-3:]   # E4B 真实轨迹很长，只看最后几步
        out.append("（c 类：E4B 真实轨迹，中间省略，只显示最后几步）\n")
    ps = m[1]["content"].split("\n## Task Budget")[0]
    out.append("**[user 题面]**\n```\n" + ps[:700] + ("\n…" if len(ps) > 700 else "") + "\n```\n（后面接 harness 的预算 / 规则 / 目录树，省略）\n")
    for x in m[2:]:
        if x["role"] == "user":
            out.append(f"**[user]** {x['content'][:200]}\n"); continue
        if x["role"] == "assistant" and not x.get("tool_calls"):
            out.append(f"**[模型文字]** {x['content'][:200]}\n"); continue
        if x["role"] == "assistant":
            f = x["tool_calls"][0]["function"]
            if f["name"] == "edit_file":
                a = f["arguments"]
                label = "模型 → 训练目标" if x is m[-1] else "模型（错误的编辑，不计 loss）"
                out.append(f"**[{label}] edit_file `{a['filepath']}`**\n\nold_string:\n```python\n{a.get('old_string', '（缺少 old_string 参数）')}\n```\nnew_string:\n```python\n{a['new_string']}\n```\n")
            else:
                out.append(f"**[模型] {f['name']}** `{json.dumps(f['arguments'], ensure_ascii=False)}`\n")
        else:
            try:
                c = json.loads(x["content"]); body = c.get("content") or c.get("stdout") or c.get("error_message") or c.get("error") or ""
            except Exception:
                body = x["content"]
            L = body.split("\n")
            out.append(f"**[工具 {x['name']}]**（共 {len(L)} 行）\n```\n" + "\n".join(L[:10]) + ("\n…" if len(L) > 10 else "") + "\n```\n")
    out.append("---\n")
open(sys.argv[2], "w").write("\n".join(out))
