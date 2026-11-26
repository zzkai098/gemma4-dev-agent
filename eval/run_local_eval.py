#!/usr/bin/env python3
"""本地评测入口：在 GPU 机器（Colab A100 / Kaggle 4×L4）上用官方 swegemma 跑一个 bundle。

前置条件（见 eval/setup_sandbox.md）：
  - 已安装比赛 wheelhouse（swegemma / adk_submission / 打过补丁的 vLLM 0.19.1）
  - 已有比赛数据：tasks.jsonl、snapshots/、graphs/、embeddings/、wheels/
  - 已按 scorer-like 方式补齐测试依赖（否则 gold patch 只有 52/129 能通过）
  - vLLM 服务已经由本脚本或 notebook 启动

    python eval/run_local_eval.py --bundle agent/bundles/a00_budgetfit_024 \
        --data data/competition --split eval/splits/dev.txt --out outputs/eval/a00_seed1.csv \
        --save-trajectories outputs/trajectories/a00_seed1

输出 CSV 列：instance_id, repo, resolved, test_exit_code, patch_chars, tool_calls, duration_seconds
可选保存每题完整 ADK 事件轨迹（JSON），供 finetune/data/ 生成 SFT 数据。

注意：
- 一个进程只跑一个任务（run_command 是同步工具，并发时一个慢命令会卡住所有任务，导致计时失真）。
  这里用 --task-index 让外层 shell/notebook 循环调用；或用 --all 串行跑。
- Evaluator / EvalConfig 的参数照抄官方 Getting Started notebook（ryanholbrook），
  wheelhouse 升级后如果签名变了，以官方 notebook 为准修改 build_eval_config()。
- 也可以直接用官方 CLI（HARNESS_README §9）：
      swegemma eval --tasks tasks.jsonl --snapshots-dir snapshots --submission-dir <bundle> \
          --results-dir <dir> --sandbox subprocess --task-ids <id1> <id2>
  它会在 <dir>/traces/trace_<id>.json 写 ATIF 轨迹、patches/、test_outputs/、summary.json。
  本脚本的优势：读 bundle 自己的 eval_config.yaml、输出统一 CSV、可续跑。
- scorer 的 vLLM 参数（HARNESS_README §3.1）：TP=4、gpu_memory_utilization=0.90、max_model_len=32768。
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path


def build_eval_config(args, models, adapters):
    import yaml
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits

    bundle = Path(args.bundle)
    raw = yaml.safe_load((bundle / "eval_config.yaml").read_text()) if (bundle / "eval_config.yaml").is_file() else {}
    ev = raw.get("evaluation", raw) or {}
    limits, gen = build_submission_limits()
    data = Path(args.data)
    turns = ev.get("max_turns", ev.get("max_llm_calls"))
    return EvalConfig(
        tasks_path=data / "tasks.jsonl",
        snapshots_dir=data / "snapshots",
        results_dir=Path(args.results_dir),
        submission_dir=bundle,
        models=models,
        sandbox=args.sandbox,
        timeout_seconds=int(ev.get("timeout_seconds", 300)),
        verification_timeout_seconds=int(ev.get("verification_timeout_seconds", 300)),
        max_time_minutes=float(ev.get("max_time_minutes", 60.0)),
        max_tool_calls=int(ev.get("max_tool_calls", 100)),
        max_turns=int(turns) if turns is not None else None,
        limits=limits,
        generation_constraints=gen,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
        graph_dir=str(data / "graphs"),
        embeddings_dir=str(data / "embeddings"),
        wheels_dir=data / "wheels",
        verbose=False,
    )


def start_server(args):
    """启动 vLLM（与 scorer 一致：TP=GPU 数，max_model_len 32768，只在有 adapter 时开 LoRA）。"""
    import torch
    from adk_submission import VllmConfig, VllmServer, discover_adapters
    from adk_submission.discovery import discover_declared_models
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    bundle = Path(args.bundle)
    declared = discover_declared_models(bundle)
    assert len(declared) == 1, declared
    model = next(iter(declared))
    adapters = discover_adapters(str(bundle), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    amap = getattr(adapters, "adapters", None) or {}
    ranks = [r for i in amap.values() if (r := getattr(i, "rank", None))]
    n = torch.cuda.device_count()
    extra = ()
    if model.startswith("gemma-4-12b"):
        extra = ("--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}')
    cfg = VllmConfig(
        model=str(Path(args.model_root) / model / "2"),
        port=8000, host="127.0.0.1",
        tool_call_parser="gemma4", reasoning_parser="gemma4",
        max_model_len=32768,
        dtype="bfloat16" if torch.cuda.is_bf16_supported() else "auto",
        gpu_memory_utilization=args.gpu_util,
        enable_auto_tool_choice=True,
        enable_lora=bool(amap), max_loras=max(1, len(amap)),
        max_lora_rank=max(ranks) if ranks else 16,
        scheduler_reserve_full_isl=False,
        tensor_parallel_size=4 if n >= 4 else (2 if n >= 2 else 1),
        startup_timeout=60 * 30,
        extra_args=extra,
    )
    server = VllmServer(cfg, adapter_manifest=adapters)
    server.start()
    models = server.create_model_registry(aliases=[model], model_prefix="openai/",
                                          api_key=os.environ.get("LOCAL_API_KEY", "EMPTY"))
    return server, models, adapters


def dump_trajectory(result, task, out_dir: Path, results_dir: Path) -> None:
    """保存一题的轨迹：优先拷贝 harness 写的官方 ATIF 轨迹 traces/trace_<id>.json，并附上结果元数据。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"instance_id": task.instance_id, "repo": task.repo,
               "problem_statement": getattr(task, "problem_statement", None),
               "resolved": bool(result.resolved), "agent_patch": result.agent_patch,
               "tool_calls": result.tool_calls, "duration_seconds": result.duration_seconds}
    trace = results_dir / "traces" / f"trace_{task.instance_id}.json"
    if trace.is_file():
        payload["atif"] = json.loads(trace.read_text())
    else:  # 旧版本 swegemma：退回结果对象上的字段
        for attr in ("trace", "events", "trajectory", "messages"):
            if hasattr(result, attr):
                payload["events_repr"] = repr(getattr(result, attr))[:2_000_000]
                break
    (out_dir / f"{task.instance_id}.json").write_text(json.dumps(payload, ensure_ascii=False, default=str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--data", default="data/competition")
    ap.add_argument("--model-root", default="/kaggle/input/models/google/gemma-4/other")
    ap.add_argument("--split", default=None, help="每行一个 instance_id；缺省为全部任务")
    ap.add_argument("--out", required=True)
    ap.add_argument("--results-dir", default="outputs/eval/results")
    ap.add_argument("--save-trajectories", default=None)
    ap.add_argument("--sandbox", default="subprocess", choices=["subprocess", "docker"])
    ap.add_argument("--gpu-util", type=float, default=0.90, help="scorer 用 0.90（HARNESS_README §3.1）")
    a = ap.parse_args()

    from swegemma.evaluate import Evaluator
    from swegemma.models import load_tasks

    tasks = load_tasks(Path(a.data) / "tasks.jsonl")
    if a.split:
        keep = {l.strip() for l in open(a.split) if l.strip() and not l.startswith("#")}
        tasks = [t for t in tasks if t.instance_id in keep]
    server, models, adapters = start_server(a)
    try:
        ev = Evaluator(build_eval_config(a, models, adapters))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        new = not Path(a.out).exists()
        done = set()
        if not new:
            done = {r["instance_id"] for r in csv.DictReader(open(a.out))}
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["instance_id", "repo", "resolved", "test_exit_code",
                                              "patch_chars", "tool_calls", "duration_seconds"])
            if new:
                w.writeheader()
            for i, t in enumerate(tasks, 1):
                if t.instance_id in done:
                    continue
                t0 = time.time()
                res = asyncio.run(ev.evaluate_task(task=t, task_index=i, total_tasks=len(tasks)))
                patch = (res.agent_patch or "").strip()
                w.writerow({"instance_id": t.instance_id, "repo": t.repo, "resolved": int(bool(res.resolved)),
                            "test_exit_code": res.test_exit_code, "patch_chars": len(patch),
                            "tool_calls": res.tool_calls,
                            "duration_seconds": round(res.duration_seconds or time.time() - t0, 1)})
                f.flush()
                if a.save_trajectories:
                    dump_trajectory(res, t, Path(a.save_trajectories), Path(a.results_dir))
                print(f"[{i}/{len(tasks)}] {t.instance_id} resolved={res.resolved} calls={res.tool_calls}", flush=True)
    finally:
        server.stop()


if __name__ == "__main__":
    sys.exit(main())
