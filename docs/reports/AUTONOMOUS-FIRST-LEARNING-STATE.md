# Autonomous First Learning Program State

**Current milestone:** Objective A v4 independent-review remediation. Review at clean head `904d02cc41d235f789f0868beba65764665d9c50` returned **HOLD** with reproducible scientific-shortcut, recovery-budget, workflow-evidence, scorer-stability, source-admission, and validation-oracle findings. Narrow fixes are in the working tree; exact-source tests and a fresh review remain pending.

**Active branch:** `feat/task-006-i-objective-a-v4-pilot`

**Last committed source revision:** `904d02cc41d235f789f0868beba65764665d9c50`

**Uncommitted remediation:** dataset v3 selection/audit; scorer arithmetic, resource admission, strata and boundary checks; final workflow scoring and moment inspection; protocol/state corrections.

**Base:** TASK 007 candidate `213cb13280a788b15e79e0655cc3e7fbdc5ab9a4`
**Draft PR:** [#34 — Objective A v4 first-learning pilot](https://github.com/samuelindra123/xynoos-cyber-model/pull/34)

## Review findings to close

- First-decimal-digit parity scored 9/12 on v2 validation and can beat the frozen class-completion NLL threshold; v3 independently enforces a maximum of 8/12 for this shortcut while preserving the task and held-out templates.
- Checkpoint cadence 4 permits a replay/budget envelope above the proposed run cap. Candidate cadence is now 1; recomputed one-recovery journal demand is 5,847,062,956 beneath 5.9B, with 52,937,044 margin. Runtime replay is not guaranteed: a retained 90-second attempt reservation leaves at most 30 seconds under the 120-second cumulative limit.
- Hosted execution did not score validation before cleanup or retain its result. The workflow now requires task-index SHA binding and runs native `score-validation` before cleanup, uploading metrics/inspection JSON only.
- NLL used cancellation-prone arithmetic. It now subtracts the expected logit before adding log-partition and has large-offset fixtures pending execution.
- Scorer memory/work caps were checked after source work; it now preflights them and accounts for bounded per-row CLI tokenization. It also checks the exact template × length × class product and the payload-to-completion token boundary.
- The scorer integration control previously checked only finite values. It now compares all 12 completion NLLs and greedy token IDs with the padded full-sequence native reference.

## Verified milestones

- **TASK 006-H2:** independent initial-checkpoint and process-recovery acceptance passed at `58cfa47498adffdfb2b0991982d043e3c56e2338`; report `TASK-006-H2-INDEPENDENT-CHECKPOINT-ACCEPTANCE.md`; exact-head CI [46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477). Prepublication interruption fails closed and requires owner-directed abandonment.
- **TASK 006-H3:** journal runtime-overrun defect was reproduced and narrowly fixed; separate review and exact-head CI passed at `b6c435e88cc416ca3fb0d2af725efdd0f1782724`, run [46279202542](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46279202542). PR #32 remains a draft dependency.
- **TASK 007-A–D candidate:** native checkpoint loading, forward-only Transformer execution, greedy and seeded sampling, bounded generation CLI, and synthetic step-zero software controls are implemented. Separate source review passed at its earlier candidate revision; exact-head Foundation CI passed at `ca77170b6ae02bcea48d26dace558ac07b9a881e`, run [46288732348](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46288732348). No trained artifact exists.
- **Objective A v4 v3 dataset:** 40/12/12 split; 12 validation rows contain one example per held-out template × decimal-length × class stratum. Independent audit bounds a length-only classifier at 6/12 and first-decimal-digit-parity-only accuracy at 8/12. Dataset ID `2c833b0cd69b40cfce27aa6843da3d378ac37bb1c8a90bacde761c3fc1a8c22c`; manifest SHA `f9fdae32396173da88070696643d464a20e45a95337d9f4e1aa280c99c2ef103`; task-index SHA `cd903273ddb7263e15f351b81ec2585efdf8a0bd4de19b5269a02bfb8b4d690f`.

No optimizer update, test-payload read, training dispatch, PR merge, main modification, Colab allocation, paid compute, private transfer, or model release occurred.

## Current gates and next action

- Local format, Python dataset/audit checks, and repository privacy checks pass on the remediation working tree. A targeted scorer test compiled but its runtime correctly rejected the dirty checkout; source-attestation tests require a clean commit.
- Commit the scoped remediation, then run exact-source NLL, stream-baseline, scorer-parity, clippy, and Foundation checks. Fix concrete failures before updating PR #34 and requesting independent review of the new exact head.
- Recompute the v3 unchanged-weight baseline and freeze its corresponding threshold before making an immutable experiment configuration. Do not reuse v2 baseline values.
- Reconcile baseline/scorer work against the 8B program ceiling. The analytical worst-case using current proposed allowances is 8,140,236,560, so resource admission is pending.
- No private checkpoint destination is authorized. Workflow remains candidate-only and absent from `origin/main`; no training dispatch is eligible.
- Continue TASK 007 inference verification, persistence preparation, and engine acceptance packaging while owner-controlled gates remain pending.
