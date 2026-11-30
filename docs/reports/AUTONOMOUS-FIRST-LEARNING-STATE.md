# Autonomous First Learning Program State

**Current milestone:** Objective A v4 review remediation, baseline freeze, and resource admission. Independent review at clean head `904d02cc41d235f789f0868beba65764665d9c50` returned **HOLD** with reproducible findings. Remediation commits `3ea1c5442d5b3bef6527608e7a71caebfb2506db` and `4bebd6d1549c89e5af268ec48f144ba582cafa58` contain the dataset v3/scorer/workflow fixes and the frozen baseline/protocol correction. Clean-source scorer and baseline controls now pass; fresh exact-head review and CI remain pending.

**Active branch:** `feat/task-006-i-objective-a-v4-pilot`

**Verified implementation revision:** `4bebd6d1549c89e5af268ec48f144ba582cafa58` (the following state-document commit records this verification without changing implementation).

**Base:** TASK 007 candidate `213cb13280a788b15e79e0655cc3e7fbdc5ab9a4`

**Draft PR:** [#34 — Objective A v4 first-learning pilot](https://github.com/samuelindra123/xynoos-cyber-model/pull/34)

## Remediation and verification

- Validation selection now balances first-decimal-digit parity across the two output labels for every two- and three-digit validation pair. Independent audit caps first-digit-parity-only performance at 8/12; length-only remains 6/12.
- Checkpoint cadence is 1. The normal journal budget is 5,492,519,544; one conservative replay envelope is 5,847,062,956, within the 5.9B lineage cap by 52,937,044. A crashed attempt retains its full 90-second reservation, so at most 30 seconds remain within the 120-second cumulative runtime; replay completion is not guaranteed.
- The native scorer preflights memory/work/runtime limits, accounts for source reads and four per-row tokenization passes, validates the exact template × length × class product, and checks payload completion-token alignment. NLL uses cancellation-stable arithmetic.
- The hosted workflow now binds external task-index SHA, runs native validation scoring before runner cleanup, and retains inspection, validation, metric, and report JSON only. It checks checkpoint/config/source identities, final step, nonzero AdamW moments and parameter update, frozen learning criteria, and inference resource limits. Model weights are excluded from uploaded artifacts.
- Exact-source full-sequence baseline passed on clean implementation revision `4bebd6d`: completion NLL `5.743353157547656`, greedy accuracy `0/12`, token-weighted CE `5.754272123906000`, 191 supervised validation tokens, and 802,398,936 forward units. Baseline allowance is 900M; predeclared NLL cutoff is `5.169017841792891`.
- Clean-source synthetic scorer control passed on `4bebd6d` with the lowered 600M cap: 12 NLL values agreed with the full-sequence reference within `1e-6`, all greedy IDs agreed exactly, the memory-limit negative control rejected before dataset access, test payloads were not opened, checkpoint size was 10,977,899 bytes, scorer bound was 501,652,405 work units, owned-memory bound 42,538,871 bytes, and process high-water 42,917,888 bytes. The deterministic control exited successfully in 23.21 seconds.
- Preliminary checks: format, all-target check, clippy, dataset generation/audit, repository privacy checker, and large-offset NLL unit test passed. One stream test exposed a stale hard-coded validation token count (192); it is corrected to the independently audited v3 count 191 and passed. The scorer test still needs a clean-source rerun after the follow-up is committed.

## Current resource and authorization status

The analytical envelope is 5.9B training lineage + two 20,118,280-unit trainer initializations + 900M baseline allowance + 600M scorer cap = `7,440,236,560`, leaving `559,763,440` beneath the 8B program ceiling. This is work admission from bounded controls, not hosted wall-time or RSS qualification. Exact-provider timing/recovery repetitions would apply optimizer updates to the actual pilot dataset and have not been authorized.

No private checkpoint destination is authorized. The workflow is still candidate-only and absent from `origin/main`. Human dataset quality review, engine owner acceptance, private artifact recovery, provider qualification, and explicit authorization naming a frozen experiment bundle remain required. No training update, test-payload read, dispatch, merge, main modification, Colab runtime, paid compute, private artifact transfer, or model release occurred.

## Next executable action

Push the two implementation commits and this verification-state update to PR #34, trigger/retrieve exact-head Foundation CI, and request independent review against that exact pushed head. Then continue the eligible experiment-bundle, persistence/provider-readiness, and TASK 007 verification work. Training dispatch, merge, private artifact transfer, and provider allocation remain unauthorized.
