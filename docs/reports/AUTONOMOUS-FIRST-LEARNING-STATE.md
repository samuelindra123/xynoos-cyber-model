# Autonomous First Learning Program State

**Updated:** 2026-12-05

**Disposition:** STATE D — resource-admission implementation and experiment preparation are complete locally; exact-head hosted CI, independent review, and consolidated owner gates remain open. No Objective A v4 update or training dispatch has occurred.

## Current repository state

- Accepted `main`: `32eca2b900c4f7a88294f7a24a5dfae0604ae798`.
- Canonical checkout: the repository's sole permanent working tree. Branch: `integration/task-006-007-acceptance-candidate`.
- Resource-admission code revisions are `f66fc003c1adede9bc77a1f126a9a6c8e616e6b5`, `a45d8736899d0b4c0434ea3692e074dd6bb537fe`, `1ade25152bbc7409fb930795912305245a5b5514`, `ca74ea58b43de9efddcc389983fb48c372038f75`, and `03ad05bd036c56bf0ab47ef8c725fa0813f1715d`. The immutable Objective A v4 source binding is `03ad05bd036c56bf0ab47ef8c725fa0813f1715d`; training-only envelope admission preserves non-training validation and scoring.
- PR [#36](https://github.com/samuelindra123/xynoos-cyber-model/pull/36) is open, draft, targets `main`, and includes merged PR #37. Its description now identifies the current candidate, frozen bundle, and owner gates; the exact-head CI status remains available from the PR checks. PR #37 was not separately merged into `main`.
- Latest prior passing Foundation CI: [run 47376002901](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/47376002901), at candidate `f6db132`. The current candidate's exact-head CI status is available from PR #36. Independent review of the new resource-admission changes is pending; no separate reviewer session is available in this execution environment.

## Completed implementation and verification

- `run.journal` v2 durably tracks process starts independently from precharged optimizer-update attempts. Objective A v4 admits two native `run`/`resume` processes total; a third fails closed. Crash recovery charges the outstanding runtime reservation; orderly termination records measured time and releases unused reservation.
- Native CLI and candidate workflow admit the proposed bounded envelope: 8,000,000,000 lineage work, 10,000,000,000 program work, 180 seconds cumulative runtime, 90 seconds per process, two process attempts. Existing 64 MiB tensor, 64 MiB autograd, 64 MiB owned-memory, 4 MiB data, 16 MiB checkpoint, and per-operation work limits are unchanged. Policy remains provisional; Objective A `run`/`resume` requires both `--approve-resource-policy` and `--authorize-training-run`, and the workflow passes them only after its separate approval inputs pass.
- Worst-case state-present recovery is 5,903,882,668 work; state-absent recovery is 7,101,720,396; another validation replay costs 1,200,065,952 and exceeds the remaining lineage headroom of 898,279,604. Complete-program required work is 8,641,956,956; sum of allocated ceilings is 9,540,236,560, below 10B.
- Objective A v4: 14 scheduled successful updates, at most 15 precharged update attempts, and 95 frozen-order supervised targets. No attempt cap is treated as permission for extra process restarts.
- Bundle identities: experiment `xynoos-cyber-0.1-objective-a-v4-first-001`; dataset `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523`; manifest SHA-256 `83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1`; task-index SHA-256 `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e`; tokenizer SHA-256 `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`; fit-record SHA-256 `c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f`.
- Config binds native source `03ad05bd036c56bf0ab47ef8c725fa0813f1715d`, raw JSON SHA-256 `7e0f09f1a56c541ff10a851d3e624ed8d17e6aa14d0d35e70d61704c9b3b9e52`, and native typed run-config SHA-256 `0a7cf41c9246abd218a7fc7610686d5ff9dd287f46966d11cc707f664eb6c6a4`. The native CLI preflight used an ephemeral equivalent config with absolute local data paths; the hosted workflow must validate the tracked canonical file and relative paths.
- Frozen baseline completion NLL is 5.743580482139373; acceptance threshold is 5.169222433925436. Full-sequence CE baseline is separately 5.754247577373798. Public test remains diagnostic. No metric or threshold was changed.
- Focused local checks passed: journal tests (8), process-recovery test, native program-work admission test including the 10B maximum, CLI source/config rejection test, training CLI tests (16 passed), and transfer-manifest tests (17). The explicit CLI authorization-gate test also passed. `cargo fmt --all`, `git diff --check`, embedded workflow Python AST parsing, and native non-training preflight passed. No model was constructed and no update was applied in the preflight.

## Persistence, provider, training, and release

- Local checkpoint manifest/restore preparation exists; 17 synthetic-only manifest tests passed. No private off-host destination is approved, and no upload, download, or external recovery exercise occurred. GitHub artifacts remain public to repository readers and must not contain model weights.
- Preferred provider is GitHub Actions CPU. The training workflow exists only on this candidate branch and must reach accepted `main` before default-branch dispatch; hosted validation-only preflight and complete-workload throughput, memory, and runtime measurements remain pending. The local Colab CLI is version 0.8.0 and exposes run/upload/download commands, but no runtime was started, no credentials were inspected, and no detachment or cleanup capability was tested; `gcloud`, `gsutil`, and `rclone` are unavailable.
- Three qualification runs include Objective A optimizer updates and were not authorized or run. Actual Objective A optimizer updates: **0**. Actual first-training dispatches: **0**. Trained checkpoints, learning results, and trained-weight inference results: **none**.
- Release `v0.1.0` and public weight publication have not occurred. Licensing and publication authorization remain conditional on genuine learning and trained-inference gates.

## Next executable operation

Track exact-head Foundation CI from PR #36, and preserve the PR as a draft pending independent review and owner acceptance. Continue authorized, nondependent engineering only; do not dispatch qualification or training until the consolidated owner gates pass.

## Consolidated owner decisions still required

1. Approve or reject the provisional experiment-specific resource envelope (8B lineage work, 10B complete-program work, 180/90-second runtime caps, two process attempts; existing hard memory and per-operation caps unchanged). If approved, record it separately from run authorization via `approve_resource_policy=true`.
2. Accept the consolidated engine candidate and explicitly authorize PR #36 merge into `main` after exact-head CI and independent review.
3. Designate an access-controlled private checkpoint destination, credential scope, retention/cleanup policy, and authorize the synthetic transfer/restore integrity exercise.
4. Review and accept the Objective A v4 synthetic data/objective, and authorize exactly three isolated full-workload qualification runs that include optimizer updates.
5. After all admission gates pass, authorize first training for this exact experiment, source, provider, configuration, and aggregate budget.
6. If learning and trained inference pass, establish weight licensing and explicitly authorize public release; code licensing alone does not establish weight rights.
