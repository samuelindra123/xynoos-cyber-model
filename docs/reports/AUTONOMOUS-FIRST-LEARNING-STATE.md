# Autonomous First Learning Program State

**Current milestone:** TASK 006-I v4 shortcut and runtime remediation; exact-head CI and independent review pending.

**Implementation branch:** `feat/task-006-i-objective-a-v4-pilot`
**Latest reviewed source head:** `ad58e31d01bdf45720037de01cb8736dd1c62673`
**Current remediation:** local changes not yet committed
**Draft PR:** [#34 — Objective A v4 first-learning pilot](https://github.com/samuelindra123/xynoos-cyber-model/pull/34), based on `feat/task-007-native-inference`.

## Completed evidence

- TASK 006-H2 checkpoint acceptance passed independent review at `58cfa47498adffdfb2b0991982d043e3c56e2338` with exact Foundation CI run [46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477). The journal runtime-overrun correction passed separate review and exact CI at `b6c435e88cc416ca3fb0d2af725efdd0f1782724`.
- Native TASK 007 inference candidate and synthetic software-control verification are recorded in [the inference qualification report](TASK-007-NATIVE-INFERENCE-QUALIFICATION.md). No trained model exists and no training update has run.
- The v4 corpus used at `ad58e31` was held by independent review. A validation lookup that combined the masked operand with tag category reached 11/12 because one opposite-label prefix pair had different tag categories. The trainer's separate timer also omitted journal reservation I/O, and validation did not recheck a runtime deadline after durable work reservation.
- The revised deterministic audit now requires both validation prefix pairs to share tag category and records feature-only lookup maxima: 9/12 for `(masked operand, tag category)`, 10/12 for `(template, masked operand, tag category)`, 10/12 for `(template, middle-digit parity, tag category)`, and 4/6 on the three-digit rows for the masked-operand lookup.

## Current candidate identities and evidence

- Objective A v4 dataset ID: `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523`; manifest SHA-256: `83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1`; task-index SHA-256: `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e`.
- Native tokenizer SHA-256: `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`; fit-record SHA-256: `c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f`.
- The revised corpus has 268 train, 195 validation, and 105 public-test supervised targets. The first 14 training rows still contain 7/7 labels and 95 targets.
- The previous seed-107 baseline and its numeric NLL threshold are retired because the corpus and tokenizer changed. Exact-head CI must recompute the optimizer-free baseline before the protocol and training workflow can freeze a new numeric threshold.
- Local checks passed: Cargo formatting; deterministic v4 generation and independent audit; repository privacy/artifact checks; `git diff --check`. Hosted CI at the prior exact head `ad58e31` passed 213 checks per profile [46355545951](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46355545951), but it does not cover the current remediation. Current exact-head CI is pending.

## Authorization and remaining gates

- Authorized: implementation on this branch, deterministic software controls, project-authored synthetic data, commits, pushes, PR updates, and ordinary Foundation CI.
- Not authorized: merging, main changes, Objective A v4 optimizer updates or dispatch, private artifact transfer, Colab provisioning, paid compute, or release.
- TASK 006-I data/scorer review, baseline remeasurement, resource/workload qualification, private recovery authorization, owner acceptance, and an immutable run-specific training bundle remain pending. The candidate `train-cpu.yml` workflow is not yet shown dispatchable from the default branch.

## Next executable actions

1. Review the complete diff, commit and push the runtime/data corrections, and update PR #34 to that exact head.
2. Read exact-head Foundation CI, including the new baseline values and profile parity; update the protocol and numeric gate from that evidence.
3. Push the frozen pretraining threshold, rerun exact-head CI, and obtain a fresh independent review of the source, data, scorer, runtime, and workflow.
4. Continue engine consolidation, persistence/provider preparation, and eligible inference work. Keep all experiment updates and private transfers behind their explicit authorization gates.
