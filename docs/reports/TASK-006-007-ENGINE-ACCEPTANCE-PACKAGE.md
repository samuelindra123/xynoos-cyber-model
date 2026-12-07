# TASK 006–007 Consolidated Engine Acceptance Package

## Candidate and disposition

This package consolidates the native training engine, checkpoint work, Objective A v4 pilot preparation, and TASK 007 inference candidate for review against main.

- Accepted baseline: 32eca2b900c4f7a88294f7a24a5dfae0604ae798.
- Current candidate head and exact-head Foundation CI are tracked by PR #36.
- Integrated implementation parent: cbb06203bc48f8c5ee383c37a4696390b295d0e4.
- Candidate branch: integration/task-006-007-acceptance-candidate.
- Consolidation PR: draft [#36 — TASK 006–007 consolidated engine acceptance candidate](https://github.com/samuelindra123/xynoos-cyber-model/pull/36), targeting main.
- The consolidated candidate preserves its traceable implementation ancestry from the accepted baseline. It includes bounded process-attempt and program-work admission, a provisional-policy approval gate, the immutable Objective A v4 bundle, RUN1 v3 process-cap binding, and local private-store transfer controls. The owner conditionally authorized acceptance and squash merge after qualifying independent review, defect remediation, exact-head CI, ancestry/identity verification, and repository governance. Those conditions have not passed; `main` is unchanged.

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
| Local private-store transfer | TASK 006-I4 adds immutable POSIX-store publish, interruption-resumable staging, verified restore, and exact-identity cleanup with explicit approval. The local synthetic transfer suite passed 11/11 tests; combined manifest/transfer tests passed 28/28 locally. No remote mount or provider was used. | Local path verified; provider and workflow integration pending |
| Training admission record | `TASK-006-U-TRAINING-ADMISSION.json` pins the run and aggregate budgets. Its deterministic checker rehashes the tracked config, dataset manifest, task-index, tokenizer, and fit record; it also checks gate completeness, private-store details, recovery and qualification dependencies, and blocks training until all required evidence is present. Three checker controls pass; current verdict is `blocked` with 12 owner-dependent conditions open. | Prepared and fail-closed |
| Consolidated candidate baseline | PR #36 incorporates PR #37 and contains journal-v2 process-attempt limits, native program-work admission, CLI/workflow approval gates, and the immutable v4 resource bundle. The exact candidate revision and current Foundation CI status are recorded in PR #36. | Candidate pushed; exact-head CI status on PR |

TASK 006-K finalization recovery (`a90fc5591c6c24089c8c0af265c5e0ef01709535`, PR #37) is now integrated into `integration/task-006-007-acceptance-candidate` (PR #36). Process-synchronized recovery and work-exhaustion controls pass, separate Luna review passed, and exact-head Foundation CI passed at `a90fc55` in run [46729428574](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46729428574). See [the TASK 006-K recovery report](TASK-006-K-FINALIZATION-RECOVERY.md).

The candidate preserves the CPU reference and native inference implementation. The synthetic checkpoint is random-initialized at step zero; it is not a trained model. No cybersecurity capability, generalization, or learned behavior is claimed. Foundation CI includes synthetic optimizer trajectories; these are software controls, not Objective A v4 experiment runs.

The final-checkpoint-before-validation recovery boundary is resolved in the integrated PR #37 code (`a90fc5591c6c24089c8c0af265c5e0ef01709535`). TASK 006-P separately enforces the Objective A v4 two-process cap, keeps the 15 precharged optimizer-update-attempt ceiling separate, and persists active/reserved runtime in journal v2. The native default remains two process attempts; explicitly bounded non-pilot recovery controls can configure up to four. Checkpoint RUN1 v3 now binds this setting, while legacy v1/v2 checkpoints decode with the historical default of two. The native preflight and workflow check the 8B lineage cap, 10B complete-program cap, one permitted recovery, replay exhaustion, and aggregate phase ceilings without raising hard tensor, autograd, memory, or checkpoint limits. This policy remains provisional pending owner approval. No learning acceptance may be inferred from the checkpoint alone.

## Frozen pilot evidence and resource limits

Objective A v4 uses dataset ID c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523, manifest SHA-256 83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1, and task-index SHA-256 5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e. The corpus has 268 train, 195 validation, and 105 public-test supervised targets. Its native train-only BPE tokenizer SHA-256 is b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73, with fit-record SHA-256 c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f. The candidate first-pass training stream is 14 rows with 95 supervised targets; evaluation uses all 12 validation examples. Initialization seed is 107. The unchanged-weight full-sequence validation cross-entropy is 5.754247577373798; the frozen completion-NLL acceptance threshold is 5.169222433925436. The public test split is visible and cannot support an untouched-holdout claim.

The frozen schedule uses 14 successful updates (at most 15 precharged update attempts), one microbatch per update, and two admitted run/resume processes total. The revised candidate bundle is in [the run-bundle record](TASK-006-I-V4-EXPERIMENT-BUNDLE.md) and [configuration file](../../task006-objective-a-v4-run.json): candidate source revision `2e9be5bc02a0e6edcd0686bf312dfc0c5130ff49`, raw configuration SHA-256 `dbd0d235dc9bef90252a6e630f2ad0d18a8ffff31d2f29019746d6979548ab61`, native run-configuration SHA-256 `7452d48e4d30120204733340f538bcb1fa7327245ae715841012b113fc05c824`. These are pre-merge identities only. After merge, bind the final config to the accepted main SHA, recompute raw and typed identities, and verify the pair on a clean hosted checkout. No run is currently admitted.

The zero-update scorer used 509,742,597 work units, 42,538,860 owned-memory bytes, and a 10,977,899-byte checkpoint. Under the provisional bounded single-recovery contract, the exact recovery aggregate is `8,641,956,956`; the aggregate of all phase ceilings is `9,540,236,560` under the `10,000,000,000` program ceiling. A third process start and a second validation replay fail closed. Full-workload throughput and wall time have not been qualified: the required three provider measurements include optimizer updates and therefore need separate experiment authorization. Hard engine ceilings remain 64 MiB tensor, 64 MiB autograd, 64 MiB owned memory, 4 MiB data, and 16 MiB per checkpoint.

## Consolidated owner authorization package

The owner's final authorization dated 2026-12-05 supersedes the earlier
pending status below: the Objective A v4 envelope and exactly three CPU
qualification runs are conditionally authorized, and engine acceptance,
squash merge, and one later first-training run are conditionally authorized
under their stated review, CI, human-review, private-recovery, and experiment
gates. This record does not claim that any condition has passed or that a
training run is currently admitted.

| Decision | Exact scope and action |
|---|---|
| Resource policy | Conditionally authorized for Objective A v4 only: `8,000,000,000` work per lineage; `10,000,000,000` total program work; `180 s` cumulative and `90 s` per process; two run/resume process starts; 14 successful optimizer updates and at most 15 precharged update attempts as separate counters. Preserve 64 MiB tensor, 64 MiB autograd, 64 MiB owned-memory, 4 MiB data, 16 MiB checkpoint, and all per-operation limits. Remove the provisional designation only after independent review and exact-head Foundation CI. The CLI/workflow input is `approve_resource_policy=true`; it is not run authorization. |
| Engine acceptance and merge | Owner conditionally authorized acceptance and squash merge of PR #36 after focused independent review passes, defects are corrected and reverified, exact-head Foundation CI passes, ancestry and implementation identity are verified, and repository governance is satisfied. Then mark ready and squash-merge; verify the resulting `main` SHA and post-merge Foundation CI. |
| Private checkpoint destination | Identify an existing private POSIX mount/directory and its provider; confirm `flock`, file/directory `fsync`, and atomic same-filesystem rename; name permitted readers, credential scope, retention period, cleanup owner, backup rule, and revocation procedure. Authorize one synthetic package exercise covering publish, interruption, SHA-256 verification, restore, native checkpoint inspection, resume, and explicit cleanup. The transfer manifest caps each package at 32 MiB. No cloud account, paid service, or public GitHub artifact is implied. |
| Objective A quality and qualification | Owner conditionally authorized the frozen project-authored synthetic Objective A v4 and exactly three isolated GitHub Actions CPU qualification runs, subject to mandatory human row review and all admission/private-recovery gates. Experiment `xynoos-cyber-0.1-objective-a-v4-first-001`, dataset ID `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523`, and task-index SHA-256 `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e`. Source/config hashes above are provisional pre-merge values and must be replaced by the verified post-merge identity. Aggregate caps across the three runs are `30,000,000,000` program-work units and `540 s` cumulative runtime. Do not tune from qualification outcomes. The runs remain unattempted.
| First-training dispatch | Only after engine acceptance, policy approval, exact-head CI, independent review, immutable identity verification, approved private storage and recovery exercise, and all three qualification runs pass, authorize one run for the same frozen identity. The run may use at most `10,000,000,000` program work, `180 s` cumulative runtime, two process starts, 14 successful updates, and 95 frozen-order supervised targets. `authorize_training_run=true` is a separate, run-specific dispatch approval. The current workflow still fails closed until private persistence is integrated and verified. |
| Weight licensing and publication | After actual learning passes its frozen criteria and trained native inference passes, establish model-weight rights independently of Apache-2.0 code rights. Then explicitly authorize or reject public release `xynoos-cyber-0.1` / `v0.1.0`. Do not publish optimizer checkpoints, journals, recovery data, credentials, or protected evaluations. |

The future workflow invocation, after every prerequisite and separate dispatch
approval is recorded, uses these exact inputs:

```sh
SOURCE_REVISION=ACCEPTED_MAIN_ANCESTOR_SHA
CONFIG_SHA256=POST_MERGE_CONFIG_SHA256
RUN_SLOT=qualification-1
gh workflow run train-cpu.yml --ref main \
  -f config_path=task006-objective-a-v4-run.json \
  -f source_revision="$SOURCE_REVISION" \
  -f config_sha256="$CONFIG_SHA256" \
  -f task_index_sha256=5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e \
  -f run_slot="$RUN_SLOT" \
  -f approve_resource_policy=true \
  -f authorize_training_run=true
```

This is a prepared command, not authorization to run it. It is currently
blocked by the private-persistence guard; the accepted workflow/config branch
and exact digests must be reverified after any merge or bundle update.

## Machine-checkable training admission

The explicit gate record is [TASK-006-U-TRAINING-ADMISSION.json](TASK-006-U-TRAINING-ADMISSION.json). It pins the experiment, source, raw/native config digests, dataset and tokenizer identities, private-store requirements, and aggregate run budgets. Owner-dependent conditions remain false with reasons; actual Objective A optimizer updates, qualification runs, and dispatches are all recorded as zero. `train-cpu.yml` invokes the checker before a training run can proceed and compares the native Rust validation digest with the frozen typed digest before execution; the earlier private-storage guard currently rejects training dispatches before checkout. After updating the record with evidence, check it locally with:

```sh
python3 tools/validate_training_admission.py docs/reports/TASK-006-U-TRAINING-ADMISSION.json
```

Exit code `2` and `admission_status=blocked` are expected until every required gate passes. Invalid identities or inconsistent budget/status fields return exit code `1`. A `ready` result requires every listed condition, including exact accepted source SHA, independent review, private recovery, three completed qualifications, approved aggregate budget, and separate first-training dispatch authorization.

Colab provisioning, paid compute, external data, private artifact transfer, main modification, model release, and actual first-training dispatch have not occurred.

## Acceptance state

- **ENGINE IMPLEMENTED:** yes, on the consolidated candidate branch (`integration/task-006-007-acceptance-candidate`).
- **ENGINE INDEPENDENTLY REVIEWED:** baseline milestone reviews and TASK 006-K review passed; the new TASK 006-P resource/journal changes still require a separate reviewer.
- **ENGINE ELIGIBLE FOR OWNER ACCEPTANCE:** after the current PR head's Foundation CI and a separate independent review pass.
- **ENGINE OWNER ACCEPTED:** no.
