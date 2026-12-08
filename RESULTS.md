# Results

Every number here comes from a committed CSV in [`results/`](results/). The `Source` column points to the research log
entry where the run is described. Raw per-task outputs are in `outputs/eval/*/collect.csv` (committed) and in the
git-ignored trajectory folders.

Conventions:
- Public and private leaderboards have about 58 tasks each, so one task ≈ 0.017.
- "Variant-only" and "base-only" count the discordant tasks in a paired run on the same task set.
- An empty score means the submission ran past the 12-hour limit (a08, a19a).
- `official` is the organizers' baseline notebook, submitted once for reference.

**Final standing:** private LB 2284 / 7,142 teams, score 0.15 (public 0.17, rank 3181 before the shake-up).

## Kaggle submissions

| Date (UTC) | Bundle | Model | Public | Private | Change |
|---|---|---|---|---|---|
| 2026-11-11 14:18 | a00 | 31B | 0.13 | 0.13 | a00 budgetfit 0.24 replica (baseline, sha b6aa7ad2) |
| 2026-11-12 17:24 | a02 | E4B | 0.03 | 0.05 | a02 e4b + smoke lora r8 (scorer LoRA check) |
| 2026-11-13 21:22 | a04 | 31B | 0.17 | 0.12 | a04: a03 prompt fixes + Claude Code lessons (prompt-only, 31B) |
| 2026-11-14 16:12 | a05 | 31B | 0.13 | 0.12 | a05: a04 prompt rules + a01 localize/safe-edit skills (31B) |
| 2026-11-15 12:10 | a06 | E4B | 0.03 | 0.01 | a06: E4B base + a04 prompt (small-model baseline, no LoRA) |
| 2026-11-16 01:58 | a07 | 31B | 0.17 | 0.15 | a07: a04 + time fix (thinking 2048, edit by call 10, parser fallback) 31B |
| 2026-11-17 05:54 | a08 | 31B | — | — | a08: a07 + issue pinned in system prompt, 40 calls, fast exit (31B) |
| 2026-11-18 06:29 | a09 | 31B | 0.13 | 0.13 | a09: a07 + issue pinned in system prompt + fast exit, 28 calls (31B) |
| 2026-11-20 22:07 | a10 | 31B | 0.15 | 0.12 | a10: a07 - graph tools, cmd timeout 120s, issue-assertion verify rule (31B) |
| 2026-11-22 03:33 | a07 | 31B | 0.13 | 0.17 | a07 resubmit #2 (unchanged, variance check) 31B |
| 2026-11-23 01:44 | official | — | 0.01 | 0.00 | official baseline |
| 2026-11-23 16:00 | a14 | 31B | 0.17 | 0.13 | a14: a07 + context-pack skill (call 1: defs/body/callers/exports/existing tests) 31B |
| 2026-11-25 00:51 | a15 | E4B | 0.05 | 0.03 | a15: E4B lean (6 tools, thinking 0, short prompt) |
| 2026-11-26 02:39 | a16 | E4B | 0.03 | 0.03 | a16: a15 + edit-lines skill (line-number replace fallback, verbatim old_string rule) E4B |
| 2026-11-27 17:36 | a17 | E4B | 0.05 | 0.03 | a17: a15 + A13b LoRA (attn r8, loss-span SFT + real-state DPO) E4B |
| 2026-11-28 22:27 | a19a | 31B | — | — | a19a: a14 + official sampling (T1.0 top_p0.95 top_k64) 31B |
| 2026-11-30 05:30 | a22 | 31B | 0.13 | 0.13 | a22: a14 + context-pack repair (a21 call format, no-retry, repo arg) T0.2 31B |

## E4B adapters: agent evaluation

| Variant | Method | Offline signal | Base | Variant | n | Variant-only | Base-only | Source |
|---|---|---|---|---|---|---|---|---|
| r1 | 31B->E4B trajectory distillation SFT (LoRA r16 attn) | loss 0.61->0.50; 25/41 empty patch | 11 | 9 | 41 | 5 | 7 | docs/submission_log.md (dev E4B 2026-11-14); docs/03_finetune_plan.md:141-147 |
| r3 | E4B self-distillation + 31B early-edit trajectories SFT | loss 0.488->0.371; empty patch 9->33 | 20 | 19 | 80 | 6 | 7 | docs/submission_log.md:41-43; docs/03_finetune_plan.md:172-176 |
| r4 | filtered self-distillation SFT (long-think filter + no_loss steps) | loss 0.758->0.508; empty patch 5->21 | 26 | 19 | 80 | 2 | 9 | docs/03_finetune_plan.md:236-240 |
| A5 | single-step edit SFT (4834 mined samples; LoRA r8 attn) | OOD replay verbatim 54.4->60.9; forced hit 28.7->83.4 | 20 | 1 | 80 | — | — | docs/13_autodl_run_log.md:72-89;160-172 |
| A9 | A5 + on-policy DPO (2714 pairs from A5's own errors) | heldout hit 84.7->89.2 (vs A5) | 20 | 1 | 80 | — | — | docs/13_autodl_run_log.md:129-142;160-165 |
| A12a | loss-span SFT (loss only on old/new_string values) | forced hit 28.0->80.3; first-step edit 0% | 18 | 20 | 80 | 8 | 6 | docs/14_e4b_analysis_and_plan.md:55-72 |
| A13a | real agent-state SFT (token-exact harness reconstruction) | fail-state copy found 16.1->22.3 | 19 | 11 | 80 | 3 | 11 | docs/14_e4b_analysis_and_plan.md:100-126 |
| A13b | A12a + real agent-state DPO | ok-state copy found 75.0->80.2 | 19 | 20 | 80 | 6 | 5 | docs/14_e4b_analysis_and_plan.md:110-132; kaggle ref 59013064 |

## E4B adapters: offline only (stopped at the offline gate)

| Variant | Method | Metric | Base | Variant | Verdict | Source |
|---|---|---|---|---|---|---|
| A1 | training-free SVD copy-fix LoRA | OOD replay verbatim (%) | 54.4 | 54.7 | no effect | docs/13_autodl_run_log.md:40-46 |
| A6 | A5 + DPO with rule-generated (off-policy) rejects | heldout_forced old_string hit (%; base=A5) | 83.4 | 75.8 | worse (McNemar p~0.04); likelihood displacement | docs/13_autodl_run_log.md:91-108 |
| A7 | A5 + single-step GRPO (verifiable edit reward) | heldout no-op edits (%; base=A5) | 7.0 | 43.3 | reward hacking | docs/13_autodl_run_log.md:115-126 |
| A8 | ORPO from base | heldout_forced reward | 0.30 | -0.21 | worse than base | docs/13_autodl_run_log.md:59-67 |
| A12b | LoRA on per_layer_model_projection + span loss | heldout_forced no-op (%) | 11.5 | 28.7 | dominated by A12a | docs/14_e4b_analysis_and_plan.md:55-62 |

## All paired comparisons

| Track | Comparison | Baseline | Variant | n | Variant-only | Base-only | Source |
|---|---|---|---|---|---|---|---|
| 31B | a01 localize skill | a00 | a01 | 41 | 4 | 3 | docs/submission_log.md (dev 31B 2026-11-14) |
| 31B | a03 prompt fixes | a00 | a03 | 41 | 4 | 4 | docs/submission_log.md (dev 31B 2026-11-14) |
| 31B | a04 coding-agent rules | a00 | a04 | 41 | 2 | 4 | docs/submission_log.md (dev 31B 2026-11-14) |
| 31B | a19a T=1.0 (run 1) | a14 | a19a | 70 | 6 | 3 | docs/16_first_principles.md:45-57 |
| 31B | a19a T=1.0 (run 2) | a14 | a19a | 70 | 5 | 3 | docs/16_first_principles.md:45-57 |
| 31B | a14 vs itself (control) | a14 r1 | a14 r2 | 70 | 4 | 1 | docs/16_first_principles.md:54 |
| 31B | + drop graph tools | a19a | a19ab | 70 | 2 | 6 | docs/16_first_principles.md:59-77 |
| 31B | + arg-format note | a19a | a19ac | 70 | 4 | 8 | docs/16_first_principles.md:59-77 |
| 31B | + both | a19a | a19abc | 70 | 2 | 7 | docs/16_first_principles.md:59-77 |
| E4B | thinking 2048 (a07 prompt) | a04 | a07 | 80 | 6 | 11 | docs/03_finetune_plan.md:212-218 |
| E4B | base vs itself (control) | base r1 | base r2 | 80 | 6 | 8 | docs/14_e4b_analysis_and_plan.md:72 |
| E4B | SFT r1 | base | r1 | 41 | 5 | 7 | docs/submission_log.md |
| E4B | SFT r3 | base | r3 | 80 | 6 | 7 | docs/03_finetune_plan.md:176 |
| E4B | SFT r4 | base | r4 | 80 | 2 | 9 | docs/03_finetune_plan.md:239 |
| E4B | A12a span-loss SFT | base | A12a | 80 | 8 | 6 | docs/14_e4b_analysis_and_plan.md:72 |
| E4B | A13a real-state SFT | base | A13a | 80 | 3 | 11 | docs/14_e4b_analysis_and_plan.md:113 |
| E4B | A13b real-state DPO | base | A13b | 80 | 6 | 5 | docs/14_e4b_analysis_and_plan.md:130 |

## 31B: three-run summary for sampling (FreshSWE, 70 tasks)

| Arm | Run 1 | Run 2 | Run 3 | Total |
|---|---|---|---|---|
| a14 (T 0.2) | 16 | 19 | — | 35 / 140 (25.0%) |
| a19a (T 1.0, top-k 64) | 19 | 21 | 22 | 62 / 210 (29.5%) |

Source: `outputs/eval/fresh70_a14_a19a/collect.csv`, `outputs/eval/fresh70_a19_4arms/collect.csv`, `docs/16_first_principles.md`.
