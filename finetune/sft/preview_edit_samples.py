#!/usr/bin/env python3
"""把 make_edit_step_data.py 的输出渲染成可读的 Markdown：python finetune/sft/preview_edit_samples.py IN.jsonl OUT.md"""
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
out = []
for k, r in enumerate(rows):
    m = r["messages"]
    out.append(f"## 样本 {k+1}: {r['meta']['instance_id']}  ({r['meta']['path']}, grep={r['meta']['grep']}, read {r['meta']['read']})\n")
    ps = m[1]["content"].split("\n## Task Budget")[0]
    out.append("**[user 题面]**\n```\n" + ps[:700] + ("\n…" if len(ps) > 700 else "") + "\n```\n（后面接 harness 的预算 / 规则 / 目录树，省略）\n")
    for x in m[2:]:
        if x["role"] == "assistant":
            f = x["tool_calls"][0]["function"]
            if f["name"] == "edit_file":
                a = f["arguments"]
                out.append(f"**[模型 → 训练目标] edit_file `{a['filepath']}`**\n\nold_string:\n```python\n{a['old_string']}\n```\nnew_string:\n```python\n{a['new_string']}\n```\n")
            else:
                out.append(f"**[模型] {f['name']}** `{json.dumps(f['arguments'], ensure_ascii=False)}`\n")
        else:
            c = json.loads(x["content"]); body = c.get("content") or c.get("stdout", "")
            L = body.split("\n")
            out.append(f"**[工具 {x['name']}]**（共 {len(L)} 行）\n```\n" + "\n".join(L[:10]) + ("\n…" if len(L) > 10 else "") + "\n```\n")
    out.append("---\n")
open(sys.argv[2], "w").write("\n".join(out))
