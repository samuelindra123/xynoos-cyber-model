# Autonomous First Learning Program State

**Current milestone:** v4 scientific remediation and checkpoint/inference review corrections. Implementation candidate `c9449ce9ccc729f0bb7078cb32cef863b67afda2` is committed locally on `feat/task-006-i-objective-a-v4-pilot`. It has not yet been pushed. Exact-head Foundation CI and fresh independent review are pending.

**Base:** TASK 007 candidate `213cb13280a788b15e79e0655cc3e7fbdc5ab9a4`.

**Draft PR:** [#34 — Objective A v4 first-learning pilot](https://github.com/samuelindra123/xynoos-cyber-model/pull/34), base `feat/task-007-native-inference`. Its description still needs to be updated after the next push.

## Completed and accepted evidence

- H2 checkpoint controls were independently reviewed PASS on `58cfa47498adffdfb2b0991982d043e3c56e2338`, with exact Foundation CI run [46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477). The H2 report and bounded resource observations are in [TASK-006-H2](TASK-006-H2-INDEPENDENT-CHECKPOINT-ACCEPTANCE.md). The separate journal overrun defect was corrected and independently reviewed PASS with exact CI at `b6c435e88cc416ca3fb0d2af725efdd0f1782724`; see [H3 journal report](TASK-006-H3-JOURNAL-RUNTIME-OVERRUN.md).
- A later review of the v3 pilot candidate `3a9192eb7f1e816e4ecc4bcaffb850e2d283eb81` returned HOLD. Findings included validation shortcut coverage, incomplete full-validation success gates, runtime/artifact bounds, stale v3 token counts, and scorer locks held across output. TASK 007 review also found incorrect checkpoint tail metadata. These were reviewed against that historical head; they do not certify the present correction.
- Objective A v4 is now identified as dataset `b0f2e2aa5662dd10328faf3e5bf3d4960907196e2294bf99d7b5e92907b2b058`; manifest SHA-256 `32cc2302c875906e333f62e707098e7d54038ff36fd370add59acf093453ef2c`; task-index SHA-256 `48dc56a36adb3a5f40ca24a48db1657048e69e34f966ebeb457830c6acc07dd9`; tokenizer SHA-256 `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`; tokenizer fit-record SHA-256 `8c629e54b128c189071086f99ed64924d2a5c7c0a1890f5a1a1b5d8c1fd47f71`.
- The deterministic first 14 training rows contain seven examples per class and 95 supervised targets. The independent v4 audit bounds listed simple validation rules at no more than 9/12; the first-learning acceptance threshold is now frozen at at least 10/12 overall and at least 5/6 for each held-out template. The exact-seed baseline is completion NLL `5.751715209653498`, greedy `0/12`, full-sequence CE `5.757103305502036` over 194 targets, and `802,404,192` forward-work units. Its 90% NLL cutoff is `5.176543688688148`.
- On clean code commit `c9449ce`, the training CLI suite passed 14/14. The v4 baseline and step-zero checkpoint scorer control matched every row's full-sequence NLL within `1e-6` and greedy token exactly. Scorer bound: `507,700,696` work units; owned-memory bound `42,538,846` bytes; process `VmHWM` `52,973,568` bytes; checkpoint `10,977,899` bytes. Scorer CLI elapsed `9,465.23 ms`; this local software control is not a provider or generic hardware performance claim.
- The focused checkpoint test group passed 13/13, including initial publication/failure controls and bitwise resume trajectory. The dataset stream integration test passed 1/1. Dataset generation, independent audit, repository privacy scan (421 tracked files), `cargo fmt --all -- --check`, and diff hygiene passed.
- The current correction records the actual `Drop`/`Pad` policy in checkpoints, rejects invalid encodings, and checks that resume policy matches its source. The v4 production stream remains `Tail::Pad`; switching to `Drop` discards all 32-token-context training rows because each document is shorter than the context. The scorer now serializes and checks its runtime deadline, releases admission locks before its first stdout write, and the workflow requires finite full-sequence validation, exact coverage, frozen v4 thresholds, and generated-artifact size bounds.

## Pending gates and authorization

- Push `c9449ce` plus this state record, update PR #34, and obtain exact-head Foundation CI. The last exact CI at old head `3a9192e` failed its stale count gate (210 actual versus 207 expected); the Rust profile suites themselves passed. The new count gate expects 211.
- Request fresh read-only independent review of the pushed v4 dataset/scorer/workflow and checkpoint-tail correction. Prior reviews apply to older heads only.
- Resolve any exact-head CI or review findings narrowly, then consolidate and prepare engine acceptance. Main remains unchanged; PR #34 remains draft and unmerged.
- Finish the immutable run bundle only after source review and owner engine acceptance. Exact source/config digests and provider attestation are not yet frozen.
- No private checkpoint destination has owner authorization. Prepare local recovery and transfer scripts, but do not transfer artifacts until an approved destination exists.
- The training workflow is candidate-branch-only and cannot yet be normally dispatched from the default branch. No training authorization names an immutable run bundle.

No Objective A v4 optimizer update, real training dispatch, test-based selection, private artifact transfer, Colab provisioning, paid compute, merge, main modification, or model release occurred. Corpus integrity auditing reads all dataset payloads; the native baseline and scorer do not open public-test payloads.

## Next executable actions

1. Verify the clean local branch and push the implementation commit plus this state update to PR #34.
2. Update the draft PR summary and inspect exact-head Foundation CI.
3. Request fresh independent reviewer passes against the pushed SHA; fix only confirmed defects and revalidate each new exact head.
4. Continue the eligible experiment-bundle, private-persistence preparation, provider-readiness, and TASK 007 inference verification work. Real training, merge, private artifact transfer, and provider allocation remain authorization-gated.
