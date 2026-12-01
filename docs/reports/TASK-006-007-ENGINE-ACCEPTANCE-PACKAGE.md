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
| Consolidated candidate baseline | PR #36 remains draft at 9deee7be1dfa80a630d3ff526c7adbdc9933eed9. Separate source-integration review passed at ef96fd1 and its reviewer-directed docs clarification passed at fcb35f1. Exact-head Foundation CI [46377180320](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46377180320) passed at the current PR #36 head. TASK 006-K and its candidate run-bundle follow-up are proposed separately in PR #37; they are not yet integrated into PR #36. | Baseline review and CI passed; reconciliation pending |

TASK 006-K finalization recovery is implemented at code source commit 82db033cf09620fec8815fec5d21315d33aa97ea and proposed in draft [PR #37](https://github.com/samuelindra123/xynoos-cyber-model/pull/37). Process-synchronized recovery and work-exhaustion controls pass. A separate Luna review passed and exact-head Foundation CI passed at that source revision in [run 46706843220](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46706843220). The correction is not yet integrated into this acceptance candidate. See [the TASK 006-K recovery report](TASK-006-K-FINALIZATION-RECOVERY.md).

The candidate preserves the CPU reference and native inference implementation. The synthetic checkpoint is random-initialized at step zero; it is not a trained model. No cybersecurity capability, generalization, or learned behavior is claimed. Foundation CI includes synthetic optimizer trajectories; these are software controls, not Objective A v4 experiment runs.

The final-checkpoint-before-validation recovery boundary is addressed in PR #37, but is not yet accepted into this candidate. The previous candidate workflow rejected a run without its final validation event; the correction adds checkpoint- and parameter-bound recovery, duplicate protection, and resource accounting. No learning acceptance may be inferred from the checkpoint alone.

## Frozen pilot evidence and resource limits

Objective A v4 uses dataset ID c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523, manifest SHA-256 83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1, and task-index SHA-256 5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e. The corpus has 268 train, 195 validation, and 105 public-test supervised targets. Its native train-only BPE tokenizer SHA-256 is b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73, with fit-record SHA-256 c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f. The candidate first-pass training stream is 14 rows with 95 supervised targets; evaluation uses all 12 validation examples. Initialization seed is 107. The unchanged-weight full-sequence validation cross-entropy is 5.754247577373798; the frozen completion-NLL acceptance threshold is 5.169222433925436. The public test split is visible and cannot support an untouched-holdout claim.

The proposed schedule uses 14 successful updates (15 attempts), one microbatch per update, 480-token consumed/supervised caps, AdamW 0.9/0.999/1e-8/0.01, linear learning-rate decay from 1e-3 to 1e-4, and global gradient clipping at 1.0. Acceptance requires completion NLL at or below the frozen threshold, legal-token greedy accuracy of at least 11/12, at least 5/6 in each held-out template, at least 5/6 of three-digit examples, and a finite, identity-bound 14-update checkpoint within resource caps. A canonical candidate bundle is now prepared in [the run-bundle record](TASK-006-I-V4-EXPERIMENT-BUNDLE.md) and [configuration file](../../task006-objective-a-v4-run.json): source revision 93e1545de3ce5725e48c05f4e740e93c35995d02, configuration-file SHA-256 69508c2313626cbb766ef2f2b77e4c16d00cf834e3542c458e88efed7bf9669d, and native run-configuration SHA-256 95d00e2fa86b101030b40f94569a7e66da99038ababde18b24acbbb786c7ba3d. It is a candidate identity, not an accepted or dispatch-authorized run bundle.

The zero-update scorer used 509,742,597 work units, 42,538,860 owned-memory bytes, and a 10,977,899-byte checkpoint. The conservative 14-update analytical envelope, including initialization, baseline, scorer, and recovery allowances, is 7,440,236,560 of the existing 8,000,000,000-unit budget. Full-workload throughput and wall time have not been qualified: the required three provider measurements include optimizer updates and therefore need separate experiment authorization. The broader engine ceilings remain 24 updates, 768 tokens, 8 billion work units, 64 MiB owned memory, 64 MiB autograd, 4 MiB data, 120 seconds active runtime, 90 seconds per attempt, and 16 MiB per checkpoint.

## Explicitly open gates

1. Owner authorization to integrate PR #37 into the consolidated candidate; K source review and exact-head Foundation CI have passed at source revision 82db033.
2. Owner acceptance of the engine and authorization to merge the candidate into main.
3. An owner-selected private artifact destination, access/retention scope, and authorization for one synthetic transfer interruption/restore/cleanup exercise. No model weights may be uploaded to public GitHub.
4. Authorization for the three bounded workload-qualification runs that include Objective A optimizer updates, as required by the current compute policy.
5. Human quality review and owner acceptance of the synthetic Objective A v4 data/objective; software audit is not a substitute.
6. After engine, workload, data-review, and persistence gates pass, compare the candidate bundle's source revision with the accepted source. Regenerate the bundle if that revision or ancestry changes, then obtain explicit run-specific authorization. The candidate train-cpu.yml is not present on main, its training-enabled path currently fails closed pending private persistence, and it has not been dispatched.

Colab provisioning, paid compute, external data, private artifact transfer, main modification, model release, and actual first-training dispatch have not occurred.

## Acceptance state

- **ENGINE IMPLEMENTED:** yes, on the candidate branch.
- **ENGINE INDEPENDENTLY REVIEWED:** baseline milestone reviews passed; source integration passed at ef96fd1 and the documentation delta passed at fcb35f1. TASK 006-K received a separate Luna review PASS at source revision 82db033.
- **ENGINE ELIGIBLE FOR OWNER ACCEPTANCE:** not yet; TASK 006-K review and exact-head CI passed at source revision 82db033, but PR #37 is not integrated and the reconciled PR #36 head has not been reviewed or CI-qualified.
- **ENGINE OWNER ACCEPTED:** no.
