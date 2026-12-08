# Post-Training a Coding Agent under a Fixed Compute Budget: Gemma 4 with SFT, DPO and GRPO

**Kaggle · Google – The Gemma 4 Developer Agent Competition (Nov 2026)** · Team: Zhankai Zhang, Yan Li

The task: build a SWE-bench-style coding agent from **fixed, quantized Gemma 4 checkpoints** (31B and E4B).
The only levers are prompts, skills/tools, sampling, and a **LoRA adapter**. The agent has to fix about 116 hidden
issues from real Python repositories on 4×L4 GPUs within a **12-hour wall-clock budget**. A task counts only
if *all* of its hidden tests pass.

| | |
|---|---|
| **Final result** | **Private LB 2284 / 7,142 teams (top 32%)**, score 0.15, **+897 places** from public to private |
| Best single submission | 31B: public 0.17 / private 0.17 · E4B: public 0.05 / private 0.05 |
| Experiments | 30 agent configurations · 13 trained LoRA adapters (SFT, distillation, DPO, ORPO, GRPO) + 1 training-free adapter · 4,700+ logged agent runs |
| Compute | Kaggle 4×L4 · Colab L4 · RTX PRO 6000 96 GB / RTX 4090 (AutoDL) |
| Released adapters | [A12a span-loss SFT](https://huggingface.co/zzkai098/gemma4-e4b-a12a-span-loss-lora) · [A13b real-state DPO](https://huggingface.co/zzkai098/gemma4-e4b-a13b-realstate-dpo-lora) (Hugging Face, 18 MB each) |

## Summary

We built a complete post-training pipeline for a small (E4B) coding agent: four data sources, three loss-masking
schemes, SFT, distillation, DPO, ORPO and GRPO, with every adapter passing a staged offline → multi-turn agent
evaluation. Along the way:

- **We found the problem.** Training reliably improved the skill we targeted (exact copying of code into
  `edit_file`, **+52 to +55 points** offline), but the multi-turn agent did not improve with it.
- **We explained it.** Paired ablations traced the gap to four mechanisms: loss on action tokens, context lost to
  trajectory windowing, likelihood displacement from off-policy DPO negatives, and reward hacking in GRPO.
- **We fixed part of it.** Span-masked loss removed the action collapse (first-step edits **95.5% → 0%**);
  on-policy negatives turned a DPO regression (**−7.6 pts**) into a gain (**+4.5 pts**); on 31B a one-paragraph
  format fix cut malformed tool calls **14.3% → 3.4%**.
- **The methodology held up.** Paired tests with measured noise floors stopped us from shipping single-run
  "improvements." We submitted a robust configuration instead of the luckiest one, and the team **gained 897 places**
  when the private leaderboard was revealed.

<p align="center"><img src="assets/offline_online_gap.png" width="900"></p>

---

## Contents
1. [Problem and constraints](#1-problem-and-constraints)
2. [Post-training pipeline for Gemma-4-E4B](#2-post-training-pipeline-for-gemma-4-e4b)
3. [Agent engineering on Gemma-4-31B](#3-agent-engineering-on-gemma-4-31b)
4. [Evaluation methodology](#4-evaluation-methodology)
5. [Lessons](#5-lessons)
6. [Future work: an RL view](#6-future-work-an-rl-view)
7. [Repository layout and reproduction](#7-repository-layout-and-reproduction)

---

## 1. Problem and constraints

- **Scoring.** The harness turns `/workspace` into a `git diff`, applies it to a clean checkout and runs the hidden
  FAIL_TO_PASS and PASS_TO_PASS tests. There is no partial credit, and an empty diff scores 0. Public LB = 58 tasks,
  so **one task ≈ 0.017**.
- **Distribution shift by design.** The 129 public dev tasks come from 4 repos (fastapi, rich, requests, httpx).
  The hidden tasks come from *other* repos.
- **Throughput is the hard constraint.** 12 h / ~120 tasks, minus vLLM start-up and sandbox overhead, leaves
  **≈5.5 min per task**. A submission that runs over the limit scores nothing.
- **Fixed weights.** Only the official W4A16 QAT checkpoints are allowed. Adapters must load in the scorer's vLLM
  0.19.1 and keep the Gemma-4 tool-call format (`<|tool_call>call:edit_file{old_string:<|"|>…<|"|>}`).

These constraints shaped the training design. For example, all adapters use **LoRA rank 8–16 on attention
projections only**, because enabling LoRA slowed decoding by 10–25% (a larger adapter by ~38%), eating into the per-task time budget.

## 2. Post-training pipeline for Gemma-4-E4B

```mermaid
flowchart LR
  subgraph data [Data sources]
    T[31B teacher trajectories]
    S[E4B self-generated trajectories]
    M[Mined single-step edits<br/>SWE-rebench, 2,135 repos]
    R[Real agent states<br/>token-exact reconstruction]
  end
  T -->|rejection sampling| SFT1[Trajectory SFT<br/>r1 distillation, r3–r5]
  S -->|rejection sampling| SFT1
  M --> SFT2[Edit-step SFT<br/>A5, A12a/b]
  M -->|synthetic negatives| DPO1[Off-policy DPO A6 / ORPO A8]
  SFT2 -->|policy samples| DPO2[On-policy DPO A9]
  SFT2 -->|verifiable reward| GRPO[Single-step GRPO A7]
  R --> A13[Real-state SFT / DPO A13a/b]
  SFT1 & SFT2 & DPO1 & DPO2 & GRPO & A13 --> G{Offline gate<br/>replay · held-out · first step}
  G -->|pass| AG{Agent gate<br/>80 tasks, paired}
  AG -->|pass| K[Kaggle submission]
```

### 2.1 Data design: four sources, each with a specific purpose

| Source | Size | Purpose |
|---|---|---|
| (1) 31B teacher trajectories | 17 runs → 27 windows | distillation (r1, r3) |
| (2) E4B self-generated trajectories, rejection-sampled | 501 runs → 52 solved; mixed pool of 83 with 31B runs by r5 | on-distribution SFT (r3–r5) |
| (3) Mined single-step edits from SWE-rebench | 5,068 samples, 2,135 repos | copy skill (A5, A12), DPO pairs, GRPO prompts |
| (4) Real agent states, token-exact reconstruction | 720 trajectories → 252 correction pairs | train on the states the agent visits (A13) |

<details>
<summary><b>Design details for each source</b> (filters, sample types, error taxonomy, hold-out, reconstruction)</summary>

**(1) Teacher distillation (31B → E4B).** The 31B agent ran on the training split (50 tasks × 2 seeds) and solved 28;
17 runs passed rejection sampling and were cut into 27 training windows.

**(2) Self-distillation with rejection sampling.** E4B ran 167 FreshSWE tasks × 3 seeds (T = 0.2 / 0.7 / 0.7,
501 runs) and solved 52. A run enters the SFT set only if it passes every filter
(`finetune/data/filter_and_score.py`):

| Filter | Rationale |
|---|---|
| resolved, `submit_patch` called, no test files edited, no full-suite runs | learn only complete, rule-abiding fixes |
| 0 malformed tool calls, ≤2 recoverable errors, ≤1 consecutive repeated call | no format or loop behavior to imitate |
| first edit before call 16 (r4: ≤12) | teach early editing under a 5.5-min budget |
| edit-step thinking ≤4,000 chars (r4) | E4B's own long deliberation caused runaway generations |
| ≤k runs per task, preferring fewer calls and less time | teach speed, avoid over-weighting easy tasks |

Later rounds mixed both sources: r3 used 14 self-distilled E4B runs plus 17 31B runs whose first edit came within
8 calls; r5 grew the pool to 83 trajectories over 70 tasks.

**(3) Programmatically mined single-step edits (no LLM involved).** To teach the copying skill directly, we mined
bug-fix commits from SWE-rebench (`finetune/sft/make_edit_step_data.py`) and rendered each one in the exact harness
format: system prompt → issue → (50%) `grep -n` for the symbol → `read_file` of the target region → one `edit_file`.
Design choices:
- `old_string` is the **shortest span that is unique in the file**, copied verbatim from the `read_file` output.
- Three sample types: **a** = clean edit (3,489), **b** = error recovery (1,426), **c** = corrections from real E4B
  runs (153). Type **b** injects a wrong edit, shows the real harness error, optionally re-reads (40%), then edits
  correctly. The six error types follow E4B's observed failures, sampled with weights: line edit 45%, missing
  parameter 15%, non-unique match 15%, skipped/merged lines 10%, indentation 10%, literal `\n` 5%.
- **Repo-level hold-out**: every repo with `md5(repo) % 20 == 0` goes to evaluation only. Competition repos and our
  FreshSWE evaluation repos are excluded entirely. 800 samples were verified independently.

**(4) Real agent states with token-exact reconstruction (A13).** We rebuilt the exact prompt the harness sent at
every `edit_file` step and validated it against the logged `prompt_tokens`. This uncovered three silent mismatches
(ADK tool docstrings ~365 tokens longer, an injected identity line, pre-call text kept in the reasoning channel).
After fixing them, 83% of states match within one token. From 720 trajectories we mined 252 correction pairs:
chosen = the model's own later successful edit of the same block (overlap ≥ 0.6), or a repair whose `old_string` is
a ≥0.9-similar span of text the model had actually read, merged with its intended change by a **character-level
three-way merge** that discards conflicts.

</details>

### 2.2 Loss design: what the gradient is allowed to see

`finetune/sft/sft_data.py` implements three masking schemes, all **template-agnostic**: for each assistant turn the
trainable tokens are the difference between `render(messages[:i+1])` and `render(messages[:i], add_generation_prompt)`,
so the masks never depend on special markers in the chat template.

| Scheme | Tokens with loss | Used in | Why |
|---|---|---|---|
| assistant-only | every assistant turn (thinking + tool calls) | r1–r5 | standard trajectory SFT |
| `no_loss` steps / masked summaries | assistant turns minus think-less calls and unsupported "fixed it" summaries | r4, r5 | stop imitating loops and false completions |
| `loss_span` | only the *values* of `old_string` / `new_string` + the closing `<|"|>` | A12, A13 | teach copying without touching action choice |

<details>
<summary><b>Memory and correctness details</b></summary>

Engineering details that made training fit on one GPU: logits are computed **only at loss positions** and
cross-entropy is chunked (512 rows) under checkpointing, since Gemma 4's 262k vocabulary makes full fp32 logits
for 16k tokens about 17 GB. A unit test asserts that the loss-bearing tokens decode to exactly the argument values.

</details>

### 2.3 SFT: iterating on the design one diagnosis at a time

| Round | Design change | Data | Training | Agent result (paired, n tasks) | What we learned |
|---|---|---|---|---|---|
| r1 | 31B → E4B distillation | 17 traj. → 27 windows | r16 α32, 3 ep, lr 1e-4, loss 0.61→0.50 | 9 vs 11 (41) | E4B copies 31B's long exploration; tool calls doubled |
| r3 | + self-distillation, 31B runs filtered for early edits | 31 traj. → 45 windows | 3 ep, loss 0.488→0.371 | 19 vs 20 (80) | empty patches 9→33: runaway thinking and loops |
| r4 | + thinking filter, `no_loss` on think-less calls | 54 traj. → 390 windows | r16, 2 ep, loss 0.758→0.508 | 19 vs 26 (80) | 71% of windows had no edit; 60 ended in a false "fixed it" |
| r5 | + **replay context** (compressed earlier steps, no loss) + masked unsupported summaries | 83 traj. → 670 windows | 2 ep, loss 0.708→0.459 | eval not completed | windows with a visible prior edit: 102 → 358 |
| A5 | switch to **narrow-skill SFT** on mined edits | 4,834 samples, 19.1M tokens (0.7M with loss) | r8 α16, 1 ep, lr 1e-4 | offline: OOD copy +6.5, held-out +54.7; agent 20 → 1 (80) | loss on action tokens taught "edit at every turn" |
| A12a | **`loss_span`**: loss on argument values only | ~2,000 samples | r8, 1 ep, lr 1e-4 | first-step edits 0% (A5: 95.5%); held-out +52.3; agent 20 vs 18 (80) | fixes the collapse; copy gains still do not raise solves |
| A13a | train on **real agent states** | 252 correction pairs + 1,000 A12 samples | r8 | offline +6.2 on failed states; agent 11 vs 19 (80) | value-only loss let key/delimiter tokens drift (parser errors 10→92) |

<p align="center"><img src="assets/sft_loss.png" width="620"></p>

### 2.4 Preference optimization: how the pairs were built

Pair construction is where most of the design went. We built five pair types (`finetune/dpo/`):

| Pair type | Prompt | Chosen | Rejected |
|---|---|---|---|
| branch pairs | shared prefix of a success and a failure on the same task | the success's next step | the failure's next step |
| gold counterfactual | failed run up to its first edit | the edit written from the gold patch | the model's own wrong edit |
| `old_string` correction | context up to a failed edit | the model's later successful edit of the same file | the failed call |
| synthetic corruption (A6, A8) | mined edit context | correct edit | one of the six error types |
| **on-policy** (A9) | mined edit context | gold edit | A5's own wrong samples (4 per task, T 0.8) |

Training: TRL DPO with β = 0.1, lr 5e-6, an **SFT anchor on chosen** (RPO-style) to keep chosen likelihood from
collapsing, and the adapter-disabled model as the reference. Prompts are truncated by keeping system + issue and the
tool output that contains the text the chosen edit copies, replacing older turns with a compressed replay.

| Variant | Pairs | Held-out `old_string` hit (A5 = 84.7%) |
|---|---|---|
| A6: A5 + DPO, mostly synthetic negatives (~1,200 synthetic + 353 from real runs) | 1,552 | 77.1% (McNemar p ≈ 0.04) |
| **A9: A5 + DPO, on-policy negatives, identical hyper-parameters** | 2,714 | **89.2%** |
| A8: ORPO from base, same pairs as A6 | 1,552 | below base |

<p align="center"><img src="assets/dpo_likelihood_displacement.png" width="900"></p>

With mostly synthetic negatives, the rejected reward fell to −0.39 while the chosen reward rose only +0.04, and probability
mass moved to *other* wrong copies (skip-line errors rose from 10 to 15). Because A9 changes **only the data**, the
recovery isolates the cause: negatives must come from errors the policy actually makes.

### 2.5 RL with verifiable rewards: single-step GRPO

GRPO (TRL) on the edit step, initialized from A5: 8 samples × 4 prompts per step, 150 steps, lr 1e-5. Design choices:
- **Fully automatic reward** (`finetune/eval/edit_reward.py`), no tests or agent rollouts needed: +1 unique
  `old_string` match, +0.5 edited file parses, +0.5 × similarity to gold, +0.5 exact match, −0.5 no-op, −1 malformed.
- **β = 0 (no KL)**: with a PEFT model, TRL's reference is the adapter-disabled *base*, so a KL term would pull the
  policy back from A5 toward the base.
- **Per-task gradient accumulation**: one forward pass over 32 × 6k tokens ran out of memory, so the 8 samples of one
  task are processed together and accumulated over 4 tasks (same effective batch).

<p align="center"><img src="assets/grpo_reward_hacking.png" width="680"></p>

Training reward rose from −0.46 to about −0.05, but held-out **no-op edits went from 7% to 43%**: a no-op still
earned +1.5 for "matches and parses" against a −0.5 penalty, whereas a real edit with a copy error scored −1. The
corrected reward makes a no-op cost −1 and gives match credit only for real edits. We identified the exploit by
reading samples; it was not visible in the reward curve.

### 2.6 Why copy fixes could not move the leaderboard

Of the base model's 60 failures on 80 tasks, **42 had every edit succeed** but changed the wrong thing, and only 4
failed purely because of copying. A perfect copy fix is worth about 2–5 tasks out of 80, or 0–1 on the leaderboard.
The bottleneck for a 4B agent is **localization and choosing the fix**, which points to process rewards rather than
more copy training (see [Future work](#6-future-work-an-rl-view)). The final E4B adapter ([A13b, real-state DPO](https://huggingface.co/zzkai098/gemma4-e4b-a13b-realstate-dpo-lora))
kept the format intact and matched the base model (20 vs 19 / 80; public 0.05).

## 3. Agent engineering on Gemma-4-31B

<p align="center"><img src="assets/leaderboard_timeline.png" width="860"></p>

**Budget-aware design.** 28 tool calls and 8 min per task, thinking budget 2048, command timeout 240 s, and an
"edit by call 10" rule (a07). The call cap matters: raising it to 40 (a08) removed the early-exit margin and the
whole submission ran past 12 h.

**Context-pack skill (a14).** The first tool call always runs a script that packs ranked source files, definitions and
bodies, callers, exports, and existing tests for the 2–6 identifiers in the issue (≤7,000 characters). Localization
on 111 FreshSWE tasks: **top-1 54%, top-6 80%** in 1.6 s, replacing 3–6 exploration calls with one. Public 0.17.
Yan Li built a repaired version (a22: call format, no retry, repo argument) that solved 21/70 locally.

**First-principles analysis of 167 trajectories** ([`docs/16`](docs/16_first_principles.md)). We read the Gemma chat
template, the ADK harness and vLLM's parser to find mechanisms, then tested one change at a time (70 tasks, paired):

| Mechanism found | Evidence | Intervention | Mechanism-level effect | Solved |
|---|---|---|---|---|
| Context compacted at ~14.3k tokens, so later edits are made from summaries | 160/167 tasks compacted | drop 3 unused tool schemas | −676 prompt tokens, fewer compactions | 18 vs 22 (n.s.) |
| Tool results are JSON-escaped, and the model copies `\"` into its arguments | 18% of `edit_file` calls fail | one-paragraph format note | malformed calls **14.3% → 3.4%** | 18 vs 22 (n.s.) |
| Default T 0.2 differs from the official T 1.0 / top-k 64 | model card | a19a | — | 62/210 vs 35/140 over 3 vs 2 runs (p ≈ 0.33) |

Both mechanism fixes worked as designed; solved counts stayed flat because the model already retried past parse
errors, so they cost calls rather than correctness. The best local arm, a19a, exceeded 12 h on the scorer even though
local per-call latency was only 3–12% higher; `docs/16 §7` lists three hypotheses and the experiment that would
separate them.

**Deciding where to stop.** Before spending more GPU time we estimated an upper bound for each remaining direction
from a 167-task failure taxonomy. "Right file, wrong fix" accounts for 58 tasks, and the pass@2 oracle adds only about
2 tasks out of 58. No direction could plausibly add 3 or more tasks, so we kept the robust a07/a14 configurations.
Our final private score (0.15) matches a07, and the team moved **up 897 places** from public to private.

## 4. Evaluation methodology

The same zip, submitted twice, scored 0.17 and then 0.13, so single leaderboard runs could not guide decisions.

- **Held-out benchmark.** [FreshSWE-py](https://www.kaggle.com/datasets/moshegolderson/freshswe-py): 662 usable tasks
  across 33 repos, none from the competition's dev repos. Sandbox validated first: reference patches pass
  **167/167**, empty patches **0/167**.
- **Paired design.** Both arms run on the same 70–80 tasks with the scorer's harness and vLLM version. We compare only
  discordant tasks (solved by exactly one arm) with a sign test or McNemar's test.
- **Measured noise floor.** The same config run twice flips 5–14 tasks out of 70–80 (gray rows below). The bar for a
  new variant was set in advance: **net +5/70 that replicates**.
- **Staged gates for adapters.** Offline (OOD replay of 320 real calls, repo-held-out edits, and, after A5, the
  first-step action distribution) → 80-task agent run → submission. Format is checked with the **production vLLM
  parser**, after A13a showed that a lenient custom parser can hide format drift.

<p align="center"><img src="assets/paired_evals.png" width="900"></p>

Under this protocol no single change gave a statistically reliable gain on solved tasks, which matches what other
teams reported in the competition forum. That is why we shipped a robust configuration rather than the luckiest run.
Full tables are in [`RESULTS.md`](RESULTS.md).

## 5. Lessons

1. **Validate offline proxies on the states the policy will visit.** Our copy metric improved by up to 55 points but
   was measured right after a file read. The agent also acts at the first step, after failures and with long context.
2. **Where the loss goes is what the model learns.** Loss on action tokens taught "always edit"; value-only loss let
   format tokens drift; windowing without history taught "declare success." Each fix came from reading outputs.
3. **Preference data should be on-policy.** With identical DPO hyper-parameters, synthetic negatives hurt (−7.6 pts)
   and the policy's own errors helped (+4.5 pts).
4. **Reward design is the core RL problem.** A reasonable-looking reward was exploited within 150 steps.
5. **Measure noise before measuring effects.** Self-vs-self controls and pre-registered thresholds kept single-run
   noise out of our decisions, and the private leaderboard confirmed the choice.
6. **Debug at the token level.** Three prompt mismatches and a vLLM `skip_special_tokens` default (0.9% parse rate
   until fixed) were invisible at the string level.

## 6. Future work: an RL view

The agent loop is a POMDP: the state is the repo plus history, actions are tool calls, and the reward is sparse and
verifiable (hidden tests pass). Natural next steps:

- **Multi-turn GRPO with test-based rewards.** `finetune/grpo/reward_env.py` defines a shaped return (resolved, minus
  penalties for malformed calls, a late first edit, touching tests, and overrunning the 5.5-min budget). The rollout
  needs hot-swappable LoRA in vLLM and parallel sandboxes.
- **On-policy data collection (DAgger-style).** Behavior cloning from 31B suffers from compounding error and a
  capacity mismatch; training on states the small model actually visits, with full history, addresses both.
- **Process rewards for localization.** 42 of 60 base failures edited successfully but in the wrong place, so a
  step-level reward for reaching the gold file or function targets the real bottleneck.

## 7. Repository layout and reproduction

```
agent/
  bundles/      30 submission-ready agent configs (a00 … a22); each has NOTES.txt (change + rationale)
  skills/       context-pack, localize (grep + BM25), safe-edit, edit-lines
  tools/        validate_bundle.py · build_zip.py · kaggle_submit.py
finetune/
  data/         trajectory collection → rejection-sampling filter → chat format; harness-exact reconstruction (build_a13.py)
  sft/          train_sft.py + sft_data.py (loss masks: assistant / no_loss / loss_span) · make_edit_step_data.py · configs
  dpo/          build_pairs.py · mine_gold_pairs.py · mine_oldstring_pairs.py · make_onpolicy_pairs.py · train_dpo.py · train_orpo.py
  grpo/         train_grpo_edit.py (single-step GRPO) · reward_env.py (multi-turn design)
  eval/         offline_edit_eval.py · agent_state_eval.py · edit_reward.py
  colab/ kaggle/ autodl/   notebook generators and run scripts per compute platform
eval/           run_local_eval.py · compare_runs.py (paired + McNemar) · analyze_failures.py · time_budget.py
results/        committed CSVs behind every number and figure in this README
scripts/        extract_metrics.py (raw logs → results/) · plots/make_figures.py (results/ → assets/)
docs/           research log in Chinese, 00–16 (index with English summaries: docs/README.md)
```

Three environments, kept separate on purpose (the training stack and the scorer's vLLM 0.19.1 have conflicting
dependencies): `requirements.txt` (laptop: packaging, analysis, figures), `requirements-train.txt` (exact versions
used for training), `requirements-eval.txt` (vLLM 0.19.1, matching the scorer).

```bash
pip install -r requirements.txt
make validate B=a14_context_pack && make zip B=a14_context_pack          # build a submission zip
python eval/run_local_eval.py --bundle agent/bundles/a14_context_pack \
       --split eval/splits/dev.txt --out outputs/eval/a14.csv            # local eval (GPU; see eval/setup_sandbox.md)
python eval/compare_runs.py outputs/eval/a07.csv outputs/eval/a14.csv    # paired comparison
python scripts/plots/make_figures.py                                       # regenerate figures (needs matplotlib)
```

Training entry points: `finetune/sft/train_sft.py`, `finetune/dpo/train_dpo.py`, `finetune/grpo/train_grpo_edit.py`.
The exact AutoDL command chain is in `finetune/autodl/run_chain.sh`. Two adapters are on Hugging Face ([A12a](https://huggingface.co/zzkai098/gemma4-e4b-a12a-span-loss-lora), [A13b](https://huggingface.co/zzkai098/gemma4-e4b-a13b-realstate-dpo-lora)), with SHA-256 hashes matching `docs/14`.
Raw trajectories, the other adapters and logs are not in git; their hashes and locations are recorded in `docs/13` and
`docs/14`.

### Acknowledgements
- Yan Li built the a22 context-pack repair and its 70-task evaluation.
- `agent/bundles/a00_budgetfit_024/` reproduces a public notebook (verracodeguacas → flexonafft → honghanhhh, Apache 2.0);
  see its `SOURCE.txt`.
- FreshSWE-py (moshegolderson), local-eval wheels (zbigniewkirchner), and many Kaggle discussion posts. Findings from
  other teams are cited in `docs/08`–`docs/15` and are never mixed into our numbers.

### License
MIT (see `LICENSE`), except third-party files that keep their original license (noted in their `SOURCE.txt`).
