# Autonomous First Learning Program State

**Current milestone:** TASK 006-I v4 remediation and exact-head verification, followed by eligible TASK 007 inference work.

**Implementation branch:** `feat/task-006-i-objective-a-v4-pilot`
**Latest implementation commit:** `19cc94600fad14cee9a39958dac87bc46a2e4ae5`
**Draft PR:** [#34 — Objective A v4 first-learning pilot](https://github.com/samuelindra123/xynoos-cyber-model/pull/34), based on `feat/task-007-native-inference`.

## Completed evidence

- TASK 006-H2 checkpoint acceptance passed independent review at `58cfa47498adffdfb2b0991982d043e3c56e2338` with exact Foundation CI run [46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477). The journal runtime-overrun correction passed separate review and exact CI at `b6c435e88cc416ca3fb0d2af725efdd0f1782724`.
- The later TASK 006-I v3 candidate was held for validation shortcuts, incomplete success gates, resource/report limits, and checkpoint tail-policy metadata. Those findings apply to the historical candidate, not the current correction.
- The v4 validation cohort now includes opposite-label three-digit pairs sharing prefixes `11` (`113`/`116`, template 4) and `20` (`202`/`203`, template 5). A prefix-only rule is capped at 4/6 three-digit rows and 10/12 overall. The pretraining gates are fixed at completion NLL at most 90% of baseline, greedy accuracy at least 11/12 overall, 5/6 per template, and 5/6 on three-digit rows.
- Current Objective A v4 identities: dataset `aae9a065414a2be90e3e3a86d9e6aab1e3529fc47e89c0fd28cb5cb3eef4ceef`; manifest SHA-256 `3751e389b00058805fc02a95584363cc568ed23cfd0c9012e235487f139d18de`; task-index SHA-256 `bfe520b0d0193fb3022818e75cc039bce9404f946ced094e0a6186de24db68d7`; tokenizer SHA-256 `cb94d8aaa907953d7adb8df4afafade2f832a0733ba36d01e2bfd7c4f08feffb`; tokenizer fit-record SHA-256 `d536bf1af64dcbba4f1f741e4a634ef718f5b709309a641bdc319db4d04f5f28`.
- The seed-107 unchanged-weight baseline is completion NLL `5.743315902064270`, greedy `0/12`, full-sequence CE `5.728765052192065` over 196 supervised tokens, and `802,407,696` forward-work units. The frozen NLL gate is `5.168984311857844`. The first 14 training rows remain 7/7 balanced with 95 supervised targets.
- On the current candidate, `cargo fmt --all -- --check`, the v4 generator and independent audit, tokenizer/data oracle, repository diff hygiene, and `cargo clippy -p xynoos-training --all-targets --locked --offline -- -D warnings` passed. The new validation-runtime-deadline and valid checkpoint tail-mismatch tests passed individually. The optimizer-free baseline test passed with the values above.
- No owner acceptance, merge, real training dispatch, Objective A v4 optimizer update, private artifact transfer, paid compute, Colab provisioning, or model release occurred.

## Current verification and gates

- Exact Foundation CI at `eb4686be6402e3176fa3c4c6d0109545d11dc16b` stopped at Markdown hygiene because the state document used trailing spaces for hard line breaks. Remove those spaces; code and test jobs did not run. The previous pushed head `67748cf1dac0a7589230db0e7e7c7555e24259f0` had failed at Clippy; this revision fixes the stale checkpoint fixture and lint, uses the actual `type` field in validation events, checks the attempt runtime through final validation, records per-attempt runtime, and requires the held-out full-sequence validation event.
- Checkpoint tail-policy production validation is implemented. The new regression writes a valid step-zero `Pad` checkpoint over a `Drop` source and proves resume returns `tail_policy_mismatch` before calling source seek. Fresh independent review is still required.
- Exact scorer resource measurements for the revised dataset and Foundation CI at the current head are pending. The candidate limits remain 600M scorer work units, 64 MiB owned memory, 90 seconds per attempt, 120 seconds per lineage, and 8B total program work. No accepted engine ceiling has changed.
- TASK 006-I source and data review, immutable final configuration binding, provider repetition, private storage authorization/recovery, engine owner acceptance, and a run-specific training authorization remain pending. The candidate workflow is not yet demonstrated dispatchable from the default branch.
- Native inference implementation and verification remain eligible work on the candidate branch; there is no trained XYNOOS weight artifact.

## Next executable actions

1. Push the Markdown hygiene correction; update draft PR #34 to the exact current head.
2. Read the new exact-head Foundation CI. Resolve deterministic failures after identifying their cause.
3. Request fresh independent review of the changed checkpoint/runtime code and the v4 dataset/scorer/workflow at the pushed head.
4. Record current scorer resource results, then continue engine consolidation, persistence/provider preparation, and native inference work that does not require training authorization.
5. Keep all pilot optimizer updates and private transfers behind their explicit authorization gates.
