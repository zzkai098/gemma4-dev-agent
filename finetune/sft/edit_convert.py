#!/usr/bin/env python3
"""把 make_edit_step_data.py 的输出转成各训练方法要的格式，并按仓库留出一份离线评测集。

    python finetune/sft/edit_convert.py data/sft_edit/all.jsonl --out-dir data/sft_edit
输出：
  sft_train.jsonl     A5 SFT：{messages, tools}；除最后一步外的 assistant 消息都标 no_loss（只学最后那次 edit_file）
  pairs_train.jsonl   A6 DPO / A8 ORPO：{prompt, chosen, rejected, tools, meta}（和 prepare_dpo.py 同格式，train_dpo.py 直接读）
                      b 类：prompt = 写错之前的上下文，chosen = 正确编辑，rejected = 那次写错的编辑
                      a 类（有 _src 时）：用同一套 E4B 式错法现造一个 rejected
  grpo_train.jsonl    A7 单步 GRPO：{prompt(messages), tools, src, path, gold_old, gold_new}（a 类上下文，不含答案）
  eval_heldout.jsonl  离线评测：留出仓库的 a 类样本（带 _src），所有方法都没见过
留出规则：md5(repo) % 20 == 0 的仓库（约 5%）全部进评测集，训练文件里一条都不出现。c 类（E4B 真实轨迹）只进 SFT。
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_edit_step_data import corrupt, tc  # noqa: E402


def heldout(repo: str) -> bool:
    return repo != "e4b_traj" and int(hashlib.md5(repo.encode()).hexdigest(), 16) % 20 == 0


def target_args(s: dict) -> dict:
    return s["messages"][-1]["tool_calls"][0]["function"]["arguments"]


def to_sft(s: dict) -> dict:
    msgs = copy.deepcopy(s["messages"])
    for m in msgs[:-1]:
        if m["role"] == "assistant":
            m["no_loss"] = True
    return {"messages": msgs, "tools": s["tools"], "meta": {k: v for k, v in s["meta"].items() if k != "rejected"}}


def to_pair(s: dict, rng: random.Random) -> dict | None:
    t = s["meta"].get("type", "a")
    msgs = s["messages"]
    chosen = [copy.deepcopy(msgs[-1])]
    if t == "b":
        idx = next(i for i, m in enumerate(msgs[2:-1], 2)
                   if m["role"] == "assistant" and m["tool_calls"][0]["function"]["name"] == "edit_file")
        prompt = copy.deepcopy(msgs[:idx])
        rejected = [copy.deepcopy(msgs[idx])]
        chosen[0]["tool_calls"][0]["id"] = rejected[0]["tool_calls"][0]["id"]   # 同一个位置的两种动作，id 一致
        kind = s["meta"]["corrupt"]
    elif t == "a" and s.get("_src"):
        a = target_args(s)
        r = corrupt(a["old_string"], a["new_string"], s["_src"], a["filepath"], rng)
        if r is None:
            return None
        prompt = copy.deepcopy(msgs[:-1])
        cid = int(msgs[-1]["tool_calls"][0]["id"].split("_")[1])
        rejected = [tc(cid, "edit_file", r[0])]
        kind = r[2]
    else:
        return None
    return {"prompt": prompt, "chosen": chosen, "rejected": rejected, "tools": s["tools"],
            "meta": {"instance_id": s["meta"]["instance_id"], "source_file": "edit_step", "kind": f"edit_{t}", "corrupt": kind}}


def to_grpo(s: dict) -> dict | None:
    if s["meta"].get("type", "a") != "a" or not s.get("_src"):
        return None
    a = target_args(s)
    return {"prompt": copy.deepcopy(s["messages"][:-1]), "tools": s["tools"], "src": s["_src"], "path": a["filepath"],
            "gold_old": a["old_string"], "gold_new": a["new_string"], "instance_id": s["meta"]["instance_id"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", nargs="+")
    ap.add_argument("--out-dir", default="data/sft_edit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = [json.loads(l) for p in a.inp for l in open(p)]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {k: open(out / f"{k}.jsonl", "w") for k in ("sft_train", "pairs_train", "grpo_train", "eval_heldout")}
    st = collections.Counter()
    for s in rows:
        t = s["meta"].get("type", "a")
        if heldout(s["meta"]["repo"]):
            if t == "a" and s.get("_src"):
                files["eval_heldout"].write(json.dumps(s, ensure_ascii=False) + "\n")
                st["eval_heldout"] += 1
            else:
                st["heldout 丢弃（b 类或缺 _src）"] += 1
            continue
        files["sft_train"].write(json.dumps(to_sft(s), ensure_ascii=False) + "\n")
        st[f"sft {t}"] += 1
        p = to_pair(s, rng)
        if p:
            files["pairs_train"].write(json.dumps(p, ensure_ascii=False) + "\n")
            st[f"pairs {t}/{p['meta']['corrupt']}"] += 1
        g = to_grpo(s)
        if g:
            files["grpo_train"].write(json.dumps(g, ensure_ascii=False) + "\n")
            st["grpo"] += 1
    for f in files.values():
        f.close()
    for k, v in sorted(st.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
