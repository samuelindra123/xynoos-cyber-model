# Autonomous First Learning Program State

**Current milestone:** TASK 006-I pilot admission; runtime/corpus/threshold review passed, exact-head CI and remaining resource/persistence/provider gates are being completed.

**Implementation branch:** `feat/task-006-i-objective-a-v4-pilot`
**Latest candidate head:** `2d6fcf0cd26de0c54dc7fcdb18ffe53b23e76844` (pushed)
**Latest independent review:** source/data/threshold PASS at `2d6fcf0cd26de0c54dc7fcdb18ffe53b23e76844`; pilot admission remains held.
**Draft PR:** [#34 — Objective A v4 first-learning pilot](https://github.com/samuelindra123/xynoos-cyber-model/pull/34), based on `feat/task-007-native-inference`.

## Completed evidence

- TASK 006-H2 checkpoint acceptance passed independent review at `58cfa47498adffdfb2b0991982d043e3c56e2338` with exact Foundation CI run [46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477). The journal runtime-overrun correction passed separate review and exact CI at `b6c435e88cc416ca3fb0d2af725efdd0f1782724`.
- Native TASK 007 inference candidate and synthetic software-control verification are recorded in [the inference qualification report](TASK-007-NATIVE-INFERENCE-QUALIFICATION.md). No trained model exists and no training update has run.
- The v4 corpus used at `ad58e31` was held by independent review. A validation lookup that combined the masked operand with tag category reached 11/12 because one opposite-label prefix pair had different tag categories. The trainer's separate timer also omitted journal reservation I/O, and validation did not recheck a runtime deadline after durable work reservation.
- The revised deterministic audit requires both validation prefix pairs to share tag category and records feature-only lookup maxima: 10/12 for `(template, masked third digit with shorter operands preserved, tag category)`, 9/12 for `(template, middle-digit parity with one-digit input-parity fallback, tag category)`, 10/12 for a constant fallback, and 4/6 on three-digit rows. Independent review passed both targeted remediations and held pilot admission until a new baseline threshold is recorded.

## Current candidate identities and evidence

- Objective A v4 dataset ID: `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523`; manifest SHA-256: `83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1`; task-index SHA-256: `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e`.
- Native tokenizer SHA-256: `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`; fit-record SHA-256: `c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f`.
- The revised corpus has 268 train, 195 validation, and 105 public-test supervised targets. The first 14 training rows still contain 7/7 labels and 95 targets.
- The previous seed-107 baseline and its numeric NLL threshold are retired because the corpus and tokenizer changed. Exact-head Foundation CI [46357502301](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46357502301) passed 214 checks in debug and release at `8a73ad0`. It reproduced seed-107 completion NLL `5.743580482139373`, greedy `0/12`, full-sequence CE `5.754247577373798` over 195 supervised targets, and forward work `802,405,944` in both profiles. Initialization adds `20,118,280`, for a baseline allowance of `822,524,224`; the predeclared 90% NLL gate is `5.169222433925436`.
- The same CI measured the zero-update checkpoint scorer at `509,742,597` bounded work units and `42,538,860` owned-memory bytes, with a `10,977,899`-byte checkpoint. Debug/release `VmHWM` was `53,411,840` / `51,945,472` bytes, CLI elapsed time was `3,098.14` / `527.90` ms, and load time was `493.77` / `27.76` ms. Full training runtime remains unqualified because experiment optimizer updates are not authorized. The latest audit fixture SHA-256 is `c72729e9e4cfd49ec33d3891c57a45f702ad10d4729636a7ae7e05e5b39b3742`; exact-head Foundation CI run [46358614735](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46358614735) is in progress at `2d6fcf0`.

## Authorization and remaining gates

- Authorized: implementation on this branch, deterministic software controls, project-authored synthetic data, commits, pushes, PR updates, and ordinary Foundation CI.
- Not authorized: merging, main changes, Objective A v4 optimizer updates or dispatch, private artifact transfer, Colab provisioning, paid compute, or release.
- TASK 006-I pilot admission remains pending exact-head CI/review for the newly frozen threshold and stronger audit metrics, plus full workload timing qualification. Private recovery authorization, owner acceptance, and an immutable run-specific training bundle also remain pending. The candidate `train-cpu.yml` workflow is not present on the default branch and is not yet dispatchable there.

## Next executable actions

1. Read exact-head Foundation CI at `2d6fcf0`, confirm debug/release parity and the 214-check gate, and keep PR #34 in draft.
2. Prepare deterministic private-artifact inventory/verification scripts and test them with synthetic local controls; do not transfer real artifacts without an approved destination.
3. Continue engine consolidation, persistence/provider preparation, and eligible inference work. Keep all experiment updates and private transfers behind their explicit authorization gates.
