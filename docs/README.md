# Research log index

The research log was written in Chinese during the competition (Nov 10–30, 2026). Each entry records what was tried,
the exact numbers, and the decision taken. The English summary of everything is in the top-level
[`README.md`](../README.md) and [`RESULTS.md`](../RESULTS.md).

| Doc | English summary |
|---|---|
| [00_competition](00_competition.md) | Rules, harness, scoring, time budget derivation (12 h / 120 tasks ≈ 5.5 min per task) |
| [01_prior_work](01_prior_work.md) | Survey of public notebooks and forum findings before we started |
| [02_agent_plan](02_agent_plan.md) | Agent-side plan; localize skill benchmark (top-3 hit 23/26 vs grep 11/26) |
| [03_finetune_plan](03_finetune_plan.md) | Fine-tuning pipeline and **SFT rounds r1–r5**: data, training, paired evals, failure attribution |
| [04_eval_protocol](04_eval_protocol.md) | Evaluation protocol: paired comparison, McNemar, noise thresholds, time-budget check |
| [05_discussion_notes_1112](05_discussion_notes_1112.md) | Forum notes, Nov 12 |
| [07_failure_analysis_a04](07_failure_analysis_a04.md) | Failure attribution for a04 on the dev split |
| [08](08_public_insights_1117.md) · [09](09_public_insights_1119.md) · [10](10_public_insights_1121.md) | Reviews of public solutions and forum posts (Nov 17 / 19 / 21); third-party results, cited as such |
| [11_small_model_finetune_research](11_small_model_finetune_research.md) | Literature and forum review: small-model SWE fine-tuning (SWE-Gym, SWE-smith, …) |
| [12_teammate_31b_guide](12_teammate_31b_guide.md) | Teammate guide for running 31B paired evaluations on Kaggle |
| [13_autodl_run_log](13_autodl_run_log.md) | **A1–A9**: single-step edit SFT, off/on-policy DPO, ORPO, **GRPO reward hacking**, agent eval of A5/A9 |
| [14_e4b_analysis_and_plan](14_e4b_analysis_and_plan.md) | **A12–A13**: span-loss SFT, token-exact harness reconstruction, real-state SFT/DPO, a20 sampling |
| [15_31b_push_020](15_31b_push_020.md) | 31B opportunity analysis: failure taxonomy and upper bounds per direction |
| [16_first_principles](16_first_principles.md) | 31B first-principles analysis: context compaction, JSON escaping, sampling; a19a timeout investigation |
| [submission_log](submission_log.md) | Every Kaggle submission with zip SHA-256, local results and LB score |

`06` was removed from the public version.
