# Autonomous First Learning Program State

**Updated:** 2026-12-07

**Disposition:** STATE D — no Objective A v4 workload or official training has run. The source/config pair passed hosted validation-only preflight. Training remains blocked by the missing private checkpoint destination/adapter and the required human quality verdict on the 64-row inventory.

## Accepted source, CI, and review

- Consolidated PR [#36](https://github.com/samuelindra123/xynoos-cyber-model/pull/36) was squash-merged. Accepted source/main SHA: `caf4cea7ec0473f04919a924574f08826c0216b1`.
- Foundation CI passed on the reviewed candidate `2d448cf8a818994ddd1a60d0b449842f9680125b` in [run 47862564472](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47862564472), then on accepted main `caf4cea` in [run 47864411398](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47864411398). An earlier exact-head run failed only on Clippy's `too_many_arguments`; commit `2d448cf` groups the existing workflow fields into a struct. No checks were weakened.
- Post-merge identity PR [#38](https://github.com/samuelindra123/xynoos-cyber-model/pull/38) was squash-merged at main SHA `bff2aa39da8ebfcd23a48ad8b1c9d1b9487e73ea`. Its exact-head Foundation CI passed on `41f80088f9a215267ff1fb3f39a097b9589635ec` in [run 47870263061](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47870263061); main CI passed in [run 47871090354](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47871090354). No GitHub approval is claimed.
- Separate read-only review turns examined the admission remediation, Clippy refactor, config binding, and evidence-scope correction. The final review found no actionable defect. Private persistence remains an intentional fail-closed blocker.
- Gemini Flash is not available in this session. The current Codex session is GPT-6-based; its exact subvariant is not exposed. Repository `AGENTS.md` requires independent verification but does not mandate a specific model. The separate reviewer used the inherited session model; no model switch was made.

## Frozen Objective A v4 identity

- Experiment: `xynoos-cyber-0.1-objective-a-v4-first-001`; source revision: `caf4cea7ec0473f04919a924574f08826c0216b1`.
- Dataset: `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523`; tokenizer SHA-256: `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`.
- Seed 107, 14 successful updates, 95 supervised targets, and the existing schedule and data order are unchanged. Baseline completion NLL is `5.743580482139373`; threshold is `5.169222433925436`; baseline full-sequence CE is `5.754247577373798`.
- Rebound tracked config raw SHA-256: `5ced1c127a053315b9f73f358d055984b268b6a15f8501da537d1e0a823f7366`. Native typed SHA-256: `a0613239432a706735524212f7452deebb1fe073d06db6f8beacb78bffd8a9bf`. Local native validation passed against the accepted source using an equivalent temporary config with absolute data paths. Hosted validation-only [preflight run 47872220365](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47872220365) succeeded on main `bff2aa39`; its artifact reported `status=valid`, the exact raw/native digests, source `caf4cea`, dataset/tokenizer identities, 914,400 parameters, and 74 tensors. Validation artifact SHA-256: `f521f4ef997b1f9c394cfec3cc88d8454ace3b4cf74113f07f53f35f074dcc41`. The training execution step was skipped; this preflight performed no optimizer update or checkpoint creation.
- The machine admission record reports `blocked`. Source acceptance, independent review, owner engine acceptance, exact-head/main CI, the conditionally approved resource envelope, and immutable hosted config verification pass. Human protocol acceptance, approved private storage and recovery, the external synthetic recovery exercise, qualifications, and final dispatch authorization remain blocked.

## Persistence and human review blockers

- The training workflow is present on default `main` and fails closed for authorized training until private persistence is configured. Existing `tools/checkpoint_transfer_store.py` provides the POSIX manifest/transfer/restore interface; no provider, destination, credential scope, access list, retention, backup, cleanup, or revocation policy is approved. No external transfer or restore was attempted.
- The required [64-row human review inventory](TASK-006-D1-OBJECTIVE-A-V4-HUMAN-REVIEW-INVENTORY.md) has no human verdict. Automated checks are not a substitute.
- Authorized Objective A executions: 0 qualifications, 0 official runs, 0 Objective A optimizer updates, 0 Objective A work units/runtime, 0 external transfers, and 0 trained checkpoints. No model bundle or trained-weight inference exists. Local regression tests included test-scoped synthetic CLI training; those were not Objective A v4 runs and are excluded from its authorized experiment totals.
- The v4 limits remain unchanged: 8B lineage units, 10B program units and 180 seconds per run; exactly three qualification slots and one official run, each still conditional on all gates.

## Exact next action

Owner: provide a human PASS/FAIL verdict for the 64-row inventory, then identify one private destination accessible to GitHub Actions and approve its identity, readers, least-privilege credential scope, retention/backup, cleanup/revocation, and POSIX durability/locking support or one provider-specific adapter. Keep credentials outside Git and chat. Authorize one bounded synthetic transfer/restore after the adapter is configured. Only after those gates pass may the exactly three authorized qualifications run; the single official run remains conditional on all qualifications passing.

No weights, learning metrics, trained inference, or public release were produced.
