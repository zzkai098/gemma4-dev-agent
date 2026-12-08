# Gemma 4 Developer Agent: fine-tuning and agent engineering for SWE tasks under a fixed compute budget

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

<p align="center"><img src="assets/offline_online_gap.png" width="900"></p>

> **Main finding.** On the small model (E4B), training improved an *offline* proxy (exact-copy accuracy of
> `edit_file` arguments) by **more than 50 points**, but the gain never carried over to the multi-turn agent. One
> adapter took the agent from 20/80 to **1/80** solved tasks. We traced this **offline–online gap** to four concrete
> mechanisms: loss on action tokens, context loss from windowing, off-policy preference data, and reward hacking.
> Each one is documented below with paired evaluations.

---

## Contents
1. [Problem and constraints](#1-problem-and-constraints)
2. [Evaluation methodology](#2-evaluation-methodology)
3. [Track B: fine-tuning Gemma-4-E4B](#3-track-b-fine-tuning-gemma-4-e4b-sft--distillation--dpo--grpo)
4. [Track A: agent engineering on Gemma-4-31B](#4-track-a-agent-engineering-on-gemma-4-31b)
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
  **≈5.5 min per task**. A submission that runs over the limit scores nothing. This happened to us twice (a08: 40 tool
  calls; a19a: T=1.0 sampling).
- **Fixed weights.** Only the official W4A16 QAT checkpoints are allowed. Adapters must load in the scorer's vLLM
  0.19.1 and keep the Gemma-4 tool-call format (`<|tool_call>call:edit_file{old_string:<|"|>…<|"|>}`).

## 2. Evaluation methodology

Single leaderboard submissions are mostly noise. **The same zip, submitted twice, scored 0.17 and then 0.13.**
So every decision was made with paired local evaluation:

- **Held-out benchmark.** [FreshSWE-py](https://www.kaggle.com/datasets/moshegolderson/freshswe-py): 662 usable tasks
  across 33 repos, none of them in the competition's dev repos. We checked the scorer-like sandbox first: reference
  patches pass **167/167** and empty patches pass **0/167**.
- **Paired design.** Both arms run on the same 70–80 tasks with the same harness and vLLM version as the scorer. We
  look only at the *discordant* tasks (solved by exactly one arm) and test them with a sign test or McNemar's test.
- **Noise floor measured, not assumed.** The same config run twice flips 5–14 tasks out of 70–80 (gray rows below).
  The bar for a new variant was set in advance: **net +5/70 that also replicates**.
- **Staged gates for adapters.** An adapter has to pass an offline check (replay, held-out, and, after A5, the
  *first-step action distribution*) before it gets an 80-task agent run, and the agent run before it gets a submission.

<p align="center"><img src="assets/paired_evals.png" width="900"></p>

No variant, prompt-side or weight-side, cleared the bar. We report that honestly rather than picking the best single
run. Full tables are in [`RESULTS.md`](RESULTS.md).

## 3. Track B: fine-tuning Gemma-4-E4B (SFT · distillation · DPO · GRPO)

All adapters are LoRA on the language-model attention projections (r8 or r16; A12b targets
`per_layer_model_projection`), trained with HF `transformers` + `peft` + `trl`. `finetune/export/check_adapter.py`
checks that tensor names match the scorer format, and a vLLM smoke test confirms the adapter changes logprobs.

### 3.1 Whole-trajectory SFT: distillation and rejection sampling (r1 → r5)

| Round | Data | Training | Agent result (paired) |
|---|---|---|---|
| r1 | 31B → E4B **distillation**: 17 filtered successful 31B trajectories → 27 windows | r16, 3 ep, loss 0.61 → 0.50 | 9 vs 11 / 41; **25/41 empty patches**; tool calls doubled |
| r3 | E4B **self-distillation** (14) + 31B early-edit trajectories (17) → 45 windows | 3 ep, loss 0.488 → 0.371 | 19 vs 20 / 80; empty patches **9 → 33** |
| r4 | Rejection-sampled pool (54 traj.), long-thinking filter, `no_loss` on think-less steps → 390 windows | r16, 2 ep, loss 0.758 → 0.508 | 19 vs 26 / 80 (sign test p ≈ 0.065); empty patches 5 → 21 |
| r5 | 83 trajectories + **replay context** (compressed earlier steps) + loss mask on unsupported final summaries → 670 windows | 2 ep, loss 0.708 → 0.459 | trained; evaluation never completed (dependency conflict in the eval runtime) |

**Diagnosis.** We read the failed trajectories. 71% of r4's training windows contained no edit at all, and 60 windows
ended in a "fixed it" summary with no visible edit. Windowing taught the model *"explore a bit, then declare
success."* The distilled 31B behavior (long exploration) also does not fit a 4B model's budget. Other teams reported
the same thing in the competition forum: trajectory SFT on E4B was flat or negative.

<p align="center"><img src="assets/sft_loss.png" width="620"></p>

### 3.2 Narrow-skill SFT: single-step edit (A5)

The base model's `edit_file` succeeds only 55% of the time; it often fails to copy `old_string` verbatim.
We mined **5,068 single-step edit samples from 2,135 repositories** (SWE-rebench). Held-out samples come from separate
repos, and 800 samples were verified independently. We trained A5 on 4,834 of them (r8, 1 epoch).

| Offline (T=0) | Base | **A5** |
|---|---|---|
| Out-of-distribution replay of 320 real E4B calls, verbatim copy | 54.4% | **60.9%** |
| Held-out (forced edit), `old_string` found | 28.7% | **83.4%** |
| **Agent, 80 tasks** | **20** | **1** |

The loss covered the action tokens (`<|tool_call>call:edit_file{`). The model learned to *emit `edit_file` at every
turn*, including the first, before reading any file: 51/51 first actions were edits, and 47/51 runs then looped on the
same failed call. The offline benchmark only scored the step right after a file read, so it could not catch this.
Fix: a **first-step action** gate was added to every later offline evaluation.

### 3.3 Preference optimization: off-policy vs on-policy DPO, ORPO

| Variant (all start from A5 unless noted) | Preference data | Held-out `old_string` hit (A5 = 84.7%) |
|---|---|---|
| A6 = A5 + DPO (β 0.1, lr 5e-6, + SFT anchor) | 1,552 pairs, rejects **generated by rules** (skip-line, line-edit corruptions) | **77.1%** (per-item McNemar p ≈ 0.04) |
| A9 = A5 + DPO (identical hyper-parameters) | 2,714 pairs, rejects **sampled from A5 itself** (T 0.8, real copy errors) | **89.2%** (p = 0.21, n.s.) |
| A8 = ORPO from base | same pairs as A6 | worse than base (held-out reward 0.30 → −0.21) |

<p align="center"><img src="assets/dpo_likelihood_displacement.png" width="900"></p>

**Likelihood displacement.** In A6 the implicit reward of the rejects fell to −0.39 while the chosen ones rose only
+0.04. Probability mass flowed to *other* wrong copies: skip-line errors, the very type used as rejects, rose from 10
to 15. Changing **only the data** to on-policy rejects removed the regression. Because the hyper-parameters are
identical, the difference can be attributed to the data.

### 3.4 RL from verifiable rewards: single-step GRPO and reward hacking (A7)

We ran GRPO (TRL, 8 samples × 4 prompts per step, β = 0, 150 steps, initialized from A5) on the edit step. The reward
was fully automatic: +1 if `old_string` matches uniquely, +0.5 if the edited file parses, +0.5 × similarity to the
gold edit, +0.5 for an exact match, −0.5 for a no-op, −1 for a malformed call.

<p align="center"><img src="assets/grpo_reward_hacking.png" width="680"></p>

Training reward rose from −0.46 to about −0.05 while completions got shorter. On held-out data, **no-op edits
(`new_string == old_string`) went from 7% to 43%**. A no-op still collected +1.5 for "matches and parses" against a
−0.5 penalty, whereas a real edit with a copy error scored −1. **The policy found the cheapest positive-reward
action.** The corrected reward makes no-ops cost −1 and gives match credit only for real edits; we did not get to
train with it.

### 3.5 Closing the train–inference gap: span loss and real agent states (A12, A13)

- **A12a: loss only on argument values.** Loss is placed on the `old_string`/`new_string` contents and not on action
  tokens. The first-step edit rate stays at 0% (A5: 95.5%) and forced copy accuracy goes 28 → 80%. Agent result:
  **20 vs 18 / 80**, neutral; in-agent edit success did not improve (53% → 47%).
- **Token-exact reconstruction of the harness input.** We found three silent mismatches between our training prompts
  and what the ADK harness actually sends: tool docstrings are about 365 tokens longer, an injected identity line, and
  pre-call text kept in the reasoning channel. After fixing them, 83% of states match the logged prompt within one
  token.
- **A13a/b: SFT and DPO on 252 correction pairs mined from 720 real agent trajectories.** A13a gained offline (+6 pt on
  failed states) but dropped to **11/80**. Because loss covered only the values, the model drifted on the *key and
  delimiter* tokens and started writing kwargs-style arguments that the vLLM Gemma-4 parser rejects ("missing
  parameter" errors went 10 → 92). Our own lenient parser had reported 99% format-OK. A13b (DPO) kept the format
  intact and reached 20 vs 19 / 80. It was submitted as **a17: public 0.05 / private 0.03**, the same as the base model.

**Ceiling analysis** (why weight-side copy fixes could not move the LB). Of the base model's 60 failures on 80
tasks, **42 had every edit succeed** but fixed the wrong thing. Only 4 failed purely because of copying. Even a
perfect copy fix is worth about 2–5 tasks out of 80, or 0–1 on the leaderboard.

## 4. Track A: agent engineering on Gemma-4-31B

<p align="center"><img src="assets/leaderboard_timeline.png" width="860"></p>

**Budget-aware agent design.** 28 tool calls and 8 min per task, thinking budget 2048, command timeout 240 s, and an
"edit by call 10" rule (a07). Raising the call limit to 40 (a08) removed the early-exit margin, and the whole
submission ran past 12 h.

**Context-pack skill (a14).** The first tool call always runs a script that packs ranked source files, definitions and
bodies, callers, exports, and existing tests for the 2–6 identifiers in the issue (≤7,000 characters). Localization
on 111 FreshSWE tasks: **top-1 54%, top-6 80%** in 1.6 s. It turns 3–6 exploration calls into one. Public 0.17.
A repaired version by Yan Li (a22: call format, no retry, repo argument) solved 21/70 locally and scored 0.13 / 0.13.

**First-principles analysis of 167 trajectories** ([`docs/16`](docs/16_first_principles.md)):

| Mechanism found | Evidence | Intervention | Effect (70 tasks, vs a19a) |
|---|---|---|---|
| Context is compacted at about 14.3k tokens, so edits are made from summaries | 160/167 tasks compacted | drop 3 unused tool schemas (−676 tokens) | compactions 1.33 → 1.17 per task; solved 22 → 18 (n.s.) |
| Tool results are JSON-escaped, so the model copies `\"` into arguments | 18% of `edit_file` calls fail with "missing parameter" | one-paragraph format note | errors **14.3% → 3.4%**; solved 22 → 18 (n.s.) |
| Official sampling (T 1.0, top-k 64) instead of T 0.2 | — | a19a vs a14 | 62/210 vs 35/140 over 3 vs 2 runs; 11 vs 6 discordant (p ≈ 0.33) |

Fixing a real failure mode did **not** produce more solved tasks. The model was already retrying past the parse errors,
so the calls we saved did not turn into correct fixes. a19a was the best arm locally but **timed out on the scorer**.
Local per-call latency was only 3–12% higher, which would not exceed 12 h. We list three hypotheses (batch-1 sampling
path, longer generations on unseen repos, scorer variance) and the experiment that would separate them.

**Upper bound before spending GPU.** In the 167-task failure taxonomy, "right file, wrong fix" accounts for 58 tasks
and no known mechanism addresses it. The pass@2 oracle adds about 2 tasks out of 58. No direction had an upper bound of
3 or more tasks, so we stopped iterating on 31B instead of resubmitting for leaderboard luck. Our final private score
(0.15) matches a07, which moved the team **up 897 places** from public to private.

## 5. Lessons

1. **Measure the noise floor before measuring effects.** With 58 tasks, ±3 tasks is noise. Self-vs-self controls and
   pre-registered thresholds kept us from shipping single-run "improvements."
2. **An offline proxy is a hypothesis, not a result.** Every offline gain we produced (+5 to +55 points) failed to
   transfer. A proxy needs to test the *state distribution the policy will visit*: the first step, after failures, with
   long context, scored by the production parser.
3. **Where the loss goes is what the model learns.** Loss on action tokens taught "always edit." Loss only on values
   let format tokens drift. Windowing without history taught "declare success."
4. **On-policy data matters for preference learning.** With identical DPO hyper-parameters, rule-made rejects hurt
   (−7.6 pt) and self-generated rejects did not (+4.5 pt, n.s.).
5. **Reward design is the RL problem.** A reward that looked reasonable was exploited within 150 steps. The exploit
   showed up in the outputs, not in the reward curve.
6. **Debug at the token level.** Three prompt mismatches and a vLLM `skip_special_tokens` default (0.9% parse rate
   until fixed) were invisible at the string level.

## 6. Future work: an RL view

The agent loop is a POMDP. The state is the repo plus history, actions are tool calls, and the reward is sparse and
verifiable (hidden tests pass). Our experiments point to the following:

- **Multi-turn GRPO with test-based rewards.** `finetune/grpo/reward_env.py` defines a shaped return (resolved +
  penalties for malformed calls, late first edit, touching tests, and overrunning the 5.5-min budget), but the rollout
  is not implemented. It needs hot-swappable LoRA in vLLM and parallel sandboxes.
- **On-policy data collection (DAgger-style).** Behavior cloning from 31B suffered from compounding error and a
  capacity mismatch. Training on states the small model actually visits, with full history, is the natural next step.
- **Process rewards for localization.** 42 of 60 base failures edited successfully but in the wrong place. Step-level
  rewards for "touched the gold file or function" would target the real bottleneck instead of copying.

## 7. Repository layout and reproduction

```
agent/
  bundles/      30 submission-ready agent configs (a00 … a22); each has NOTES.txt (change + rationale)
  skills/       context-pack, localize (grep + BM25), safe-edit, edit-lines
  tools/        validate_bundle.py · build_zip.py · kaggle_submit.py
finetune/
  data/         trajectory collection → filtering (rejection sampling) → chat format; harness-exact reconstruction
  sft/          train_sft.py + sft_data.py (loss masks: assistant / loss_span / no_loss) + configs
  dpo/          build_pairs.py · make_onpolicy_pairs.py · train_dpo.py · train_orpo.py
  grpo/         train_grpo_edit.py (single-step GRPO) · reward_env.py (multi-turn design)
  eval/         offline_edit_eval.py · agent_state_eval.py · edit_reward.py
  colab/ kaggle/ autodl/   notebook generators and run scripts per compute platform
eval/           run_local_eval.py · compare_runs.py (paired + McNemar) · analyze_failures.py · time_budget.py
results/        committed CSVs behind every number and figure in this README
scripts/        extract_metrics.py (raw logs → results/) · plots/make_figures.py (results/ → assets/)
docs/           research log in Chinese, 00–16 (index with English summaries: docs/README.md)
```

```bash
pip install -r requirements.txt
make validate B=a14_context_pack && make zip B=a14_context_pack          # build a submission zip
python eval/run_local_eval.py --bundle agent/bundles/a14_context_pack \
       --split eval/splits/dev.txt --out outputs/eval/a14.csv            # local eval (GPU; see eval/setup_sandbox.md)
python eval/compare_runs.py outputs/eval/a07.csv outputs/eval/a14.csv    # paired comparison
python scripts/plots/make_figures.py                                       # regenerate figures (needs matplotlib)
```

Training entry points: `finetune/sft/train_sft.py`, `finetune/dpo/train_dpo.py`, `finetune/grpo/train_grpo_edit.py`.
The exact AutoDL command chain is in `finetune/autodl/run_chain.sh`. Raw trajectories, adapters (18–36 MB each) and
logs are not in git; their SHA-256 hashes and locations are recorded in `docs/13` and `docs/14`.

### Acknowledgements
- Yan Li built the a22 context-pack repair and its 70-task evaluation.
- `agent/bundles/a00_budgetfit_024/` reproduces a public notebook (verracodeguacas → flexonafft → honghanhhh, Apache 2.0);
  see its `SOURCE.txt`.
- FreshSWE-py (moshegolderson), local-eval wheels (zbigniewkirchner), and many Kaggle discussion posts. Findings from
  other teams are cited in `docs/08`–`docs/15` and are never mixed into our numbers.

### License
MIT (see `LICENSE`), except third-party files that keep their original license (noted in their `SOURCE.txt`).
