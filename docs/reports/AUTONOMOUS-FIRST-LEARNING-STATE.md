# Autonomous First Learning Program State

**Updated:** 2026-12-05

**Disposition:** STATE D candidate preparation is complete for the authorized work. Exact-head Foundation CI is green at the latest recorded candidate head; independent review and owner acceptance remain open. Resource-policy adoption, merge, off-host persistence, qualification runs, training dispatch, and publication still require owner decisions. No Objective A v4 optimizer update or training dispatch has occurred.

## Repository and candidate

- Accepted `main`: `32eca2b900c4f7a88294f7a24a5dfae0604ae798`.
- Canonical checkout branch: `integration/task-006-007-acceptance-candidate`; source implementation commit: `cfd33e14f1d3816cc8f931a3f611e89706e66dce`. PR #36 records the current candidate head.
- PR [#36](https://github.com/samuelindra123/xynoos-cyber-model/pull/36) is open and draft. It incorporates merged candidate PR #37; neither is merged into `main`.
- Exact-head Foundation CI [run 47403714182](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47403714182) passed at `8640f866b6c15a654d2d3e222ef3459fef989b0a`, including YAML syntax, all 220 debug and 220 release Rust checks, and the admission gate. Run [47396931569](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47396931569) previously exposed a stale 216-check assertion, corrected to 220; [47389080629](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47389080629) exposed the TASK 006-K control's process cap, corrected with an explicit four-process test control. PR #36 records any newer head and its exact-head check; verify both before acceptance. Objective A remains capped at two.
- New resource-admission and transfer code still lacks a separate independent review. No independent review is claimed for the current candidate head.

## Completed engineering and evidence

- The proposed Objective A v4 envelope is implemented as a provisional candidate: 8,000,000,000 lineage work; 10,000,000,000 program work; 180 seconds cumulative runtime; 90 seconds per process; two run/resume starts for Objective A. The existing 64 MiB tensor, 64 MiB autograd, 64 MiB owned-memory, 4 MiB data, 16 MiB checkpoint, and per-operation limits are unchanged. Owner approval has not been recorded.
- Counters remain separate: 14 successful optimizer updates, at most 15 precharged update attempts, two Objective A process starts, and independently reserved runtime. RUN1 checkpoint v3 binds its configured process cap; v1/v2 preserve the historical default of two. The engine default is two; explicitly bounded TASK 006-K controls use four.
- Work accounting: state-present recovery `5,903,882,668`; state-absent recovery `7,101,720,396`; one more replay `1,200,065,952` exceeds remaining lineage headroom `898,279,604`; complete-program recovery requirement `8,641,956,956`; maximum allocated phase ceilings `9,540,236,560`, within the proposed 10B program cap.
- Immutable run: `xynoos-cyber-0.1-objective-a-v4-first-001`; source `cfd33e14f1d3816cc8f931a3f611e89706e66dce`; raw config SHA-256 `d046a1e4e7e5b1d400e8778ba0fd90183e4b8334e030161e06974a07295c5314`; native run-config SHA-256 `dc1e32d25d42741c437be4c079075c92f8d335402fc3e69b1079e78016c0c4bf`.
- Frozen data identities: dataset `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523`; manifest `83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1`; task-index `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e`; tokenizer `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`; fit record `c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f`.
- The frozen protocol keeps seed 107, batch `B=1,T=32`, 14 scheduled updates, 95 supervised targets, completion-NLL baseline `5.743580482139373`, acceptance threshold `5.169222433925436`, and separate full-sequence CE baseline `5.754247577373798`. No threshold changed; public-test results remain diagnostic.
- Native non-training preflight passed at clean source `cfd33e1` using an equivalent temporary config with absolute data paths. It verified the exact experiment, dataset/tokenizer identities, and work totals; it constructed no model, created no checkpoint, and applied no optimizer update. The tracked config raw digest matches the full SHA-256 recorded above.
- Focused checks passed: CLI tests 16/16; TASK 006-K process-synchronized recovery; RUN1 v3 roundtrip and v1/v2 legacy compatibility; process-cap validation; manifest/transfer synthetic tests 28/28; admission-validator tests 3/3; native workflow-identity tests 5/5; complete Python suite 36/36; `cargo fmt --all -- --check`; `git diff --check`; Python bytecode compilation; and repository privacy/artifact checks.
- `tools/checkpoint_transfer_store.py` implements immutable publish, interruption-resumable POSIX staging, SHA-256-verified restore, and exact-identity cleanup requiring explicit approval. Local tests use synthetic temporary data only.
- Machine-checkable admission record `TASK-006-U-TRAINING-ADMISSION.json` records the frozen identities and all required gates. Its owner-dependent gates remain false; it records zero qualification runs, zero optimizer updates, and zero dispatches. `tools/validate_training_admission.py` recomputes repository config/data/tokenizer identities and refuses `ready` while any required condition is pending. The training workflow also compares the native Rust typed-config digest with the frozen digest before any authorized execution.

## Provider, storage, experiment, and release status

- GitHub Actions CPU remains preferred. The candidate workflow checks the frozen identities, policy inputs, work accounting, and runtime limits. It deliberately rejects training while private persistence is unavailable. The workflow is not on default `main`; no hosted validation dispatch or workload qualification has run.
- No private off-host destination is approved or configured. POSIX transfer semantics are implemented and locally tested, but no mount/provider, remote recovery, retention rule, or credential scope has been qualified. No upload or download occurred.
- Objective A qualification runs include real optimizer updates and have not been authorized or run. Actual Objective A optimizer updates: **0**. First-training dispatches: **0**. Trained checkpoints, learning measurements, and trained-weight inference: **none**.
- Release `v0.1.0` is not published. Weight licensing and publication authorization remain separate post-training decisions. No cybersecurity capability or broad language competence is claimed.

## Next executable operation

Keep PR #36 in draft. The next technical action is a separate independent review of the resource-admission, checkpoint process-cap, and private-store transfer changes. Address any review findings with focused checks and exact-head Foundation CI. After review, current-head CI, and owner acceptance pass, only then continue to the approved resource-policy and private-persistence gates. No qualification or training execution is currently authorized.

## Consolidated owner decisions

The exact scope, values, command inputs, storage requirements, and release conditions are in the [consolidated acceptance package](TASK-006-007-ENGINE-ACCEPTANCE-PACKAGE.md). The immediate owner decisions are resource-policy approval; candidate acceptance and squash-merge authorization after CI/review; private destination and synthetic recovery approval; acceptance of the frozen objective and three exact qualification runs; run-specific first-training authorization after all gates; and separate licensing/publication authorization after learning and inference pass.
