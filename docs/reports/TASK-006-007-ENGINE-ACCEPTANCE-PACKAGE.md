# TASK 006–007 Consolidated Engine Acceptance Package

## Candidate and disposition

This package consolidates the native training engine, checkpoint work, Objective A v4 pilot preparation, and TASK 007 inference candidate for review against main.

- Accepted baseline: 32eca2b900c4f7a88294f7a24a5dfae0604ae798.
- Integrated implementation parent: cbb06203bc48f8c5ee383c37a4696390b295d0e4.
- Candidate branch: integration/task-006-007-acceptance-candidate.
- Consolidation PR: draft [#36 — TASK 006–007 consolidated engine acceptance candidate](https://github.com/samuelindra123/xynoos-cyber-model/pull/36), targeting main.
- The consolidated candidate preserves its traceable implementation ancestry from the accepted baseline. This revision adds bounded process-attempt and program-work admission, a provisional-policy approval gate in the training workflow, and the corresponding immutable Objective A v4 resource bundle. It does not modify `main`; owner acceptance and merge authorization remain pending.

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
| Consolidated candidate baseline | PR #36 incorporates PR #37 and contains journal-v2 process-attempt limits, native program-work admission, CLI/workflow approval gates, and the immutable v4 resource bundle. The exact candidate revision and current Foundation CI status are recorded in PR #36. | Candidate pushed; exact-head CI status on PR |

TASK 006-K finalization recovery (`a90fc5591c6c24089c8c0af265c5e0ef01709535`, PR #37) is now integrated into `integration/task-006-007-acceptance-candidate` (PR #36). Process-synchronized recovery and work-exhaustion controls pass, separate Luna review passed, and exact-head Foundation CI passed at `a90fc55` in run [46729428574](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46729428574). See [the TASK 006-K recovery report](TASK-006-K-FINALIZATION-RECOVERY.md).

The candidate preserves the CPU reference and native inference implementation. The synthetic checkpoint is random-initialized at step zero; it is not a trained model. No cybersecurity capability, generalization, or learned behavior is claimed. Foundation CI includes synthetic optimizer trajectories; these are software controls, not Objective A v4 experiment runs.

The final-checkpoint-before-validation recovery boundary is resolved in the integrated PR #37 code (`a90fc5591c6c24089c8c0af265c5e0ef01709535`). TASK 006-P now separately enforces at most two run/resume processes, keeps the 15 precharged optimizer-update-attempt ceiling separate, and persists active/reserved runtime in journal v2. The native preflight and workflow check the 8B lineage cap, 10B complete-program cap, one permitted recovery, replay exhaustion, and aggregate phase ceilings without raising hard tensor, autograd, memory, or checkpoint limits. This policy remains provisional pending owner approval. No learning acceptance may be inferred from the checkpoint alone.

## Frozen pilot evidence and resource limits

Objective A v4 uses dataset ID c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523, manifest SHA-256 83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1, and task-index SHA-256 5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e. The corpus has 268 train, 195 validation, and 105 public-test supervised targets. Its native train-only BPE tokenizer SHA-256 is b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73, with fit-record SHA-256 c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f. The candidate first-pass training stream is 14 rows with 95 supervised targets; evaluation uses all 12 validation examples. Initialization seed is 107. The unchanged-weight full-sequence validation cross-entropy is 5.754247577373798; the frozen completion-NLL acceptance threshold is 5.169222433925436. The public test split is visible and cannot support an untouched-holdout claim.

The frozen schedule uses 14 successful updates (at most 15 precharged update attempts), one microbatch per update, and two admitted run/resume processes total. The revised candidate bundle is in [the run-bundle record](TASK-006-I-V4-EXPERIMENT-BUNDLE.md) and [configuration file](../../task006-objective-a-v4-run.json): source revision `f66fc003c1adede9bc77a1f126a9a6c8e616e6b5`, raw configuration SHA-256 `3c1aebde5b22f4e30a6ec4857ce259f200fb34ef6851621bb1bb5a57f62d255e`, native run-configuration SHA-256 `4aee6a947c321c8027b7104ea87d12f57ed4bf07eda34a7bd68175396996b168`. It remains a candidate identity, not an accepted or dispatch-authorized run bundle.

The zero-update scorer used 509,742,597 work units, 42,538,860 owned-memory bytes, and a 10,977,899-byte checkpoint. Under the provisional bounded single-recovery contract, the exact recovery aggregate is `8,641,956,956`; the aggregate of all phase ceilings is `9,540,236,560` under the `10,000,000,000` program ceiling. A third process start and a second validation replay fail closed. Full-workload throughput and wall time have not been qualified: the required three provider measurements include optimizer updates and therefore need separate experiment authorization. Hard engine ceilings remain 64 MiB tensor, 64 MiB autograd, 64 MiB owned memory, 4 MiB data, and 16 MiB per checkpoint.

## Explicitly open gates (consolidated owner authorization package)

1. Owner acceptance of the consolidated engine candidate (PR #36 incorporating PR #37) and authorization to merge into `main` (`gh pr ready 36 && gh pr merge 36 --merge`).
2. Owner approval of the provisional experiment-specific resource policy (`8,000,000,000` lineage work ceiling, `10,000,000,000` program work ceiling, `180 s` cumulative / `90 s` per-process runtime, maximum two run/resume processes). Objective A CLI execution requires `--approve-resource-policy`; the candidate workflow records this separately through `approve_resource_policy=true` and passes the CLI flag only after approval.
3. Owner-selected private artifact destination, access/retention scope, and authorization for the bounded synthetic transfer, restore, integrity verification, and cleanup exercise. No model weights may be uploaded to public GitHub.
4. Human quality review and owner acceptance of the synthetic Objective A v4 data/objective, plus authorization for the three bounded workload-qualification runs that include Objective A optimizer updates.
5. Explicit run-specific authorization for first training dispatch on GitHub Actions CPU (`train-cpu.yml`) once gates 1–4 pass.
6. Model-weight licensing decision and public release authorization (`xynoos-cyber-0.1`, tag `v0.1.0`) after learning qualification and trained-weight inference pass.

Colab provisioning, paid compute, external data, private artifact transfer, main modification, model release, and actual first-training dispatch have not occurred.

## Acceptance state

- **ENGINE IMPLEMENTED:** yes, on the consolidated candidate branch (`integration/task-006-007-acceptance-candidate`).
- **ENGINE INDEPENDENTLY REVIEWED:** baseline milestone reviews and TASK 006-K review passed; the new TASK 006-P resource/journal changes still require a separate reviewer.
- **ENGINE ELIGIBLE FOR OWNER ACCEPTANCE:** pending the new independent review and exact-head Foundation CI.
- **ENGINE OWNER ACCEPTED:** no.
