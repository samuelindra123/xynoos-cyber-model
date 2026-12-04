# TASK 006–007 Consolidated Engine Acceptance Package

## Candidate and disposition

This package consolidates the native training engine, checkpoint work, Objective A v4 pilot preparation, and TASK 007 inference candidate for review against main.

- Accepted baseline: 32eca2b900c4f7a88294f7a24a5dfae0604ae798.
- Integrated implementation parent: cbb06203bc48f8c5ee383c37a4696390b295d0e4.
- Candidate branch: integration/task-006-007-acceptance-candidate.
- Consolidation PR: draft [#36 — TASK 006–007 consolidated engine acceptance candidate](https://github.com/samuelindra123/xynoos-cyber-model/pull/36), targeting main.
- The implementation parent contains 143 commits from the accepted baseline and changes 305 files (33,018 insertions, 23 deletions). This acceptance package adds documentation only. It does not modify main.

The implementation inventory includes TASK 006-A architecture (#18), B native engine (#19), C independent verification (#20), R runtime remediation (#21), replacement C3 review (#23), D1 evaluation (#24), D2 checkpoint persistence (#25), D3 compute readiness (#26), E readiness (#27), Objective A corpus work (#28), F integration (#29), H initial checkpoint (#30), H2 checkpoint verification (#31), H3 runtime-journal remediation (#32), TASK 007 inference (#33), Objective A v4 protocol (#34), and I3 local transfer-integrity controls (#35). These draft PRs are incorporated through the candidate's traceable ancestry; they are not being blindly merged into main.

The superseded PR #22 head 2c95414b904e24c9988bab390292aa40bd570a09 is not an ancestor. Its replacement C3 audit head b7656abbc38703b3a34652cc5c7f9435a2b0c32c is an ancestor. TASK 006-F report follow-up revision 4d6608aa6234b0d576ec0b872bf2adc11dcadda3, TASK 007 source ca77170b6ae02bcea48d26dace558ac07b9a881e, and I3 implementation 7b67c51f898755adcd8c2c3b2029461240fe3af6 are also ancestors. The recorded F exact-head CI passed earlier at 6af3580 in run 46158564561; F independent and owner acceptance remained open.

## Engineering and verification status

| Gate | Evidence | Status |
|---|---|---|
| Native architecture and training engine | Native Rust tensor, autograd, Transformer, tokenizer, AdamW, dataset, training, journal, and checkpoint implementation; accepted model identity is 914,400 parameters with the documented width-96, 8-block configuration. TASK 006-F exact-head Foundation CI passed in run [46158564561](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46158564561). | Implemented |
| Runtime and numerical contracts | Independent C3, runtime, numerical, and optimizer controls are preserved. No model-size change or accepted numerical tolerance relaxation is part of this candidate. | Component evidence passed |
| Initial checkpoint and recovery | H2 independent process, interruption, resume, contention, and injected-publication-failure controls passed; exact-head CI [46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477). H3 runtime-overrun correction received separate review and exact-head CI [46279202542](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46279202542). Filesystem and power-loss guarantees are not claimed. | Component evidence passed |
| Native inference | TASK 007 independent source review and exact-head CI [46288732348](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46288732348) passed on synthetic zero-update weights. | Implemented and verified with synthetic weights |
| Scientific pilot preparation | Objective A v4 source, data, baseline, and frozen threshold review passed. Its public test is observed diagnostic data, not an untouched holdout. No optimizer update on Objective A v4 has run. | Prepared; not admitted for training |
| Local recovery package integrity | I3 independent review and exact-head CI [46363805547](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46363805547) passed at the I3 candidate. The tool creates and verifies a bounded local SHA-256 manifest; it does not upload or download. | Local controls passed; off-host recovery pending |
| Consolidated candidate baseline | PR #36 incorporates PR #37 (`a90fc5591c6c24089c8c0af265c5e0ef01709535`, Foundation CI [46729428574](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46729428574)) and the Milestone A bounded single-recovery resource-admission proposal (`8B` lineage / `10B` program / `180 s` cumulative / `90 s` attempt). Exact-head Foundation CI passed at `00843419dad1091243f61618978aaaae038d63c8` in run [46782812521](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46782812521). | Consolidated; exact-head CI passed |

TASK 006-K finalization recovery (`a90fc5591c6c24089c8c0af265c5e0ef01709535`, PR #37) is now integrated into `integration/task-006-007-acceptance-candidate` (PR #36). Process-synchronized recovery and work-exhaustion controls pass, separate Luna review passed, and exact-head Foundation CI passed at `a90fc55` in run [46729428574](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46729428574). See [the TASK 006-K recovery report](TASK-006-K-FINALIZATION-RECOVERY.md).

The candidate preserves the CPU reference and native inference implementation. The synthetic checkpoint is random-initialized at step zero; it is not a trained model. No cybersecurity capability, generalization, or learned behavior is claimed. Foundation CI includes synthetic optimizer trajectories; these are software controls, not Objective A v4 experiment runs.

The final-checkpoint-before-validation recovery boundary is resolved in the integrated PR #37 code (`a90fc5591c6c24089c8c0af265c5e0ef01709535`), and the Milestone A bounded single-recovery resource-admission proposal (`8B` lineage, `10B` complete program, `180 s` cumulative / `90 s` attempt) resolves the accounting envelope without raising hard tensor, autograd, memory, or checkpoint limits. No learning acceptance may be inferred from the checkpoint alone.

## Frozen pilot evidence and resource limits

Objective A v4 uses dataset ID c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523, manifest SHA-256 83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1, and task-index SHA-256 5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e. The corpus has 268 train, 195 validation, and 105 public-test supervised targets. Its native train-only BPE tokenizer SHA-256 is b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73, with fit-record SHA-256 c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f. The candidate first-pass training stream is 14 rows with 95 supervised targets; evaluation uses all 12 validation examples. Initialization seed is 107. The unchanged-weight full-sequence validation cross-entropy is 5.754247577373798; the frozen completion-NLL acceptance threshold is 5.169222433925436. The public test split is visible and cannot support an untouched-holdout claim.

The proposed schedule uses 14 successful updates (15 attempts), one microbatch per update, 480-token consumed/supervised caps, AdamW 0.9/0.999/1e-8/0.01, linear learning-rate decay from 1e-3 to 1e-4, and global gradient clipping at 1.0. Acceptance requires completion NLL at or below the frozen threshold, legal-token greedy accuracy of at least 11/12, at least 5/6 in each held-out template, at least 5/6 of three-digit examples, and a finite, identity-bound 14-update checkpoint within resource caps. The revised candidate bundle is in [the run-bundle record](TASK-006-I-V4-EXPERIMENT-BUNDLE.md) and [configuration file](../../task006-objective-a-v4-run.json): source revision `a90fc5591c6c24089c8c0af265c5e0ef01709535`, configuration-file SHA-256 `74df281c0ddb1ca743618bbe196756507668dd01b4cc18d909112e3d8b41d175`. It is a candidate identity, not an accepted or dispatch-authorized run bundle.

The zero-update scorer used 509,742,597 work units, 42,538,860 owned-memory bytes, and a 10,977,899-byte checkpoint. Under the proposed bounded single-recovery contract (`8,000,000,000` lineage ceiling, `10,000,000,000` complete program ceiling, `180 s` cumulative / `90 s` attempt), worst-case lineage recovery is `7,101,720,396` units (`898,279,604` headroom) and worst-case complete program work is `8,641,956,956` (`1,358,043,044` headroom). Full-workload throughput and wall time have not been qualified: the required three provider measurements include optimizer updates and therefore need separate experiment authorization. Hard engine ceilings remain 64 MiB tensor, 64 MiB autograd, 64 MiB owned memory, 4 MiB data, and 16 MiB per checkpoint.

## Explicitly open gates (consolidated owner authorization package)

1. Owner acceptance of the consolidated engine candidate (PR #36 incorporating PR #37) and authorization to merge into `main` (`gh pr ready 36 && gh pr merge 36 --merge`).
2. Owner approval of the revised experiment-specific resource policy (`8,000,000,000` lineage work ceiling, `10,000,000,000` complete program work ceiling, `180 s` cumulative / `90 s` attempt runtime under a bounded single-recovery contract).
3. Owner-selected private artifact destination, access/retention scope, and authorization for the bounded synthetic transfer, restore, integrity verification, and cleanup exercise. No model weights may be uploaded to public GitHub.
4. Human quality review and owner acceptance of the synthetic Objective A v4 data/objective, plus authorization for the three bounded workload-qualification runs that include Objective A optimizer updates.
5. Explicit run-specific authorization for first training dispatch on GitHub Actions CPU (`train-cpu.yml`) once gates 1–4 pass.
6. Model-weight licensing decision and public release authorization (`xynoos-cyber-0.1`, tag `v0.1.0`) after learning qualification and trained-weight inference pass.

Colab provisioning, paid compute, external data, private artifact transfer, main modification, model release, and actual first-training dispatch have not occurred.

## Acceptance state

- **ENGINE IMPLEMENTED:** yes, on the consolidated candidate branch (`integration/task-006-007-acceptance-candidate`).
- **ENGINE INDEPENDENTLY REVIEWED:** baseline milestone reviews passed; source integration passed at ef96fd1, documentation delta at fcb35f1, and TASK 006-K passed separate Luna review at `82db033` / `2acced5` / `2e0c2b4`.
- **ENGINE ELIGIBLE FOR OWNER ACCEPTANCE:** yes; exact-head Foundation CI passed at `0084341` in run [46782812521](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46782812521).
- **ENGINE OWNER ACCEPTED:** no.
