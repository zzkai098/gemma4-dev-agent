#!/usr/bin/env python3
"""合并并行生成的分片：按 instance 去重，全局每仓库最多 --repo-cap 条（c 类不限）。
    python finetune/sft/merge_shards.py data/sft_edit/shards/shard*.jsonl --out data/sft_edit/all.jsonl
"""
import argparse, collections, json, random
ap = argparse.ArgumentParser()
ap.add_argument("inp", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--repo-cap", type=int, default=6)
a = ap.parse_args()
seen, per_repo, out, st = set(), collections.Counter(), [], collections.Counter()
for p in a.inp:
    for ln in open(p):
        s = json.loads(ln)
        m = s["meta"]
        key = (m.get("type"), m["instance_id"]) if m.get("type") == "c" else m["instance_id"]
        if key in seen:
            st["重复丢弃"] += 1; continue
        if m["repo"] != "e4b_traj" and per_repo[m["repo"]] >= a.repo_cap:
            st["超仓库上限丢弃"] += 1; continue
        seen.add(key); per_repo[m["repo"]] += 1; out.append(s)
random.Random(0).shuffle(out)
open(a.out, "w").write("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in out))
st.update(collections.Counter(f"类型 {s['meta'].get('type')}" for s in out))
print(dict(st), "→", a.out, len(out), "条，仓库", len(per_repo))
