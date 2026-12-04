# TASK 006-I — Objective A v4 Candidate Run Bundle

## Disposition

This is a canonical candidate bundle for the source revision below. It is not
owner-accepted, dispatch-authorized, or ready to run. A later accepted source
revision, configuration change, dataset/tokenizer change, or protocol change
requires a new configuration identity.

The native CLI's non-training `validate` command passed at the exact source
revision below. It did not construct the Transformer, apply an optimizer
update, or create a checkpoint. To keep the attested source checkout clean,
the local preflight used an ephemeral config file whose three data-path fields
were absolute paths to the same checked-out dataset and tokenizer. The typed
run-configuration digest is unaffected by those path fields. The raw SHA-256
below was independently computed from the exact tracked compact JSON bytes.
The hosted workflow must still validate the exact repository-relative config
bytes on the default branch before any optimizer update is permitted.

## Immutable identities

| Field | Value |
|---|---|
| Experiment ID | xynoos-cyber-0.1-objective-a-v4-first-001 |
| Model ID | xynoos-cyber-0.1 |
| Candidate source revision | 03ad05bd036c56bf0ab47ef8c725fa0813f1715d |
| Configuration path | task006-objective-a-v4-run.json |
| Configuration file SHA-256 | 7e0f09f1a56c541ff10a851d3e624ed8d17e6aa14d0d35e70d61704c9b3b9e52 |
| Native run-configuration SHA-256 | 0a7cf41c9246abd218a7fc7610686d5ff9dd287f46966d11cc707f664eb6c6a4 |
| Dataset ID | c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523 |
| Dataset manifest SHA-256 | 83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f613faa912bca787f1 |
| Task-index SHA-256, supplied separately at dispatch | 5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e |
| Tokenizer artifact SHA-256 | b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73 |
| Tokenizer fit-record SHA-256 | c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f |
| Training stream order SHA-256 | 9429a212a0bcf92b37cd312eb4e42390badb097aace97920be3a066a6836678a |
| Validation stream order SHA-256 | 5c18cdc9a893b26a54a390ffa1d524202c3172a447e82023959de5d0981ff63a |

The configuration file is canonical compact JSON with lexicographically
ordered keys and one trailing newline. Source revision is externally bound,
so the configuration does not contain its own commit hash. A future workflow
dispatch must also provide the config-file SHA and task-index SHA, and must
verify that the configuration revision descends from the source revision.

## Frozen candidate protocol

- Architecture: native decoder-only Transformer, 914,400 parameters, 74
  tensors, 8 layers, width 96, 4 heads, feed-forward width 256, vocabulary
  292, maximum model context 128, tied token embedding/output projection.
- Initialization: native random initialization, seed 107; no pretrained
  weights.
- Data order: manifest-backed v4 training stream, B=1 and T=32, BOS/EOS
  boundaries, padded tail handling, deterministic first 14 training records;
  the stream digest above binds the complete order.
- Planned training use: 14 records and 95 supervised BPE targets. The
  configured consumed/supervised limits are ceilings of 480 each, not claims
  about actual use.
- Optimizer: native AdamW, beta1 0.9, beta2 0.999, epsilon 1e-8, weight decay
  0.01.
- Schedule: 14 successful optimizer updates, zero warmup, linear decay from
  1e-3 to 1e-4; 15 is the maximum precharged optimizer-update attempts,
  allowing one failed update beyond the 14-update schedule.
- Process recovery: the separate `max_process_attempts` limit is 2: one
  initial `run` process and at most one `resume` process. `run.journal` v2
  increments this count durably before model work. A third process is rejected
  even if update and runtime budgets remain.
- Runtime reservation: each admitted process reserves
  `min(90 s, remaining cumulative runtime)` before model work. A crash charges
  the full outstanding reservation on resume; orderly completion records
  measured time and releases the unused reservation. The two process slots,
  180-second cumulative cap, and 90-second per-process cap are independent
  constraints.
- Gradient clipping: global norm 1.0.
- Checkpointing: step-zero checkpoint, checkpoint every update, and final
  checkpoint; maximum checkpoint size 16 MiB.
- Validation: one complete 12-example validation pass at update 14, maximum
  384 consumed tokens, 1,000,000,000 forward-work units, 4 MiB source bytes,
  and 32 batch positions. The visible public-test split is not scored.
- Finalization: the TASK 006-K sidecar binds validation to checkpoint and
  parameter identities; resume never repeats a committed optimizer update.
  If interrupted during validation before this sidecar is written, resume
  starts the validation again from batch zero. Under the proposed bounded
  single-recovery contract, one interrupted update plus one state-absent
  validation replay is admitted and a second validation interruption fails
  closed.
- Resource caps (proposed experiment-specific revision): 8,000,000,000
  cumulative training-lineage work units (within the existing 8B engine cap),
  10,000,000,000 complete program work ceiling, 64 MiB owned memory, 64 MiB
  autograd, 4 MiB data, 180 seconds cumulative runtime (admitting one 90s
  interrupted attempt + one 90s recovery attempt), 90 seconds per attempt, and
  the existing 16 MiB engine checkpoint cap. Hard tensor, autograd, memory,
  and checkpoint limits remain unchanged. The executable program-work
  preflight checks both the required recovery total (`8,641,956,956`) and the
  sum of all allocated ceilings (`9,540,236,560`) against the 10B program
  ceiling. The state-absent lineage recovery requirement is `7,101,720,396`,
  leaving `898,279,604`; another `1,200,065,952` validation replay therefore
  fails closed. The runtime journal separately enforces at most two process
  attempts. These resource policy changes remain provisional and require
  explicit owner approval before activation or dispatch. Objective A CLI
  `run`/`resume` also requires `--approve-resource-policy` and
  `--authorize-training-run`; the workflow passes both only after its separate
  approval and dispatch inputs are true.
- Provider: GitHub Actions CPU. Exact full-workload throughput, elapsed time,
  memory peak, and checkpoint publication measurements remain pending.

## Frozen learning criteria

The compatible primary metric is mean full-vocabulary negative log likelihood
of the expected one-token completion. The seed-107 unchanged-weight completion
NLL baseline is 5.743580482139373; the predeclared 90%-of-baseline threshold
is 5.169222433925436. Secondary full-sequence token-weighted CE baseline is
5.754247577373798 over 195 validation targets; it is not substituted for the
completion metric.

Acceptance additionally requires at least 11/12 legal-token greedy
predictions, at least 5/6 within each held-out template, at least 5/6 of
three-digit examples, finite parameters and loss, changed parameter and
AdamW-moment identities, exactly 14 completed updates, intact identity-bound
checkpoint evidence, and compliance with every limit. Thresholds may not be
changed after observing a run. A failed or inconclusive run is preserved as
such; an additional attempt needs separate authorization.

The validation set is small and the public test is visible. This objective
only measures the predeclared synthetic parity task; it does not establish
cybersecurity knowledge, broad language ability, or generalization.

## Persistence, recovery, cancellation, and retention

The native CLI supports resume from an intact artifact root. After restoring
and verifying that complete root, its continuation command is:

    xynoos-train resume --config task006-objective-a-v4-run.json --artifact-root <approved-private-artifact-root>

The path placeholder cannot be resolved until the owner selects a destination.
The candidate GitHub workflow currently uses a per-run ephemeral runner root
and uploads bounded logs/reports only. It does not persist model checkpoints
off-runner or restore them on a later runner. A fail-closed guard rejects
`authorize_training_run=true` before checkout or build while private
persistence is unavailable. No private destination has been approved, so the
workflow's persistence and resume path is not implemented or verified. The
run bundle is not dispatchable until the owner selects an access-controlled
destination, authorizes the synthetic transfer/restore/cleanup exercise, and a
reviewed workflow change implements and verifies that path.

The workflow's 10-minute job timeout and 240-second process wrapper are
outer bounds; the configuration's 180/90-second runtime limits govern the
training lineage. The workflow requires a separate `approve_resource_policy`
input in addition to run-specific training authorization. The CLI execution
  command receives both explicit approval flags only after those inputs pass. GitHub Actions
cancellation and the workflow's TERM path
have not been exercised with private persistence, so survival and artifact
retention after cancellation are not established. Any restored checkpoint
must be verified against its SHA-256 manifest and lineage identity. Private
optimizer checkpoints and journals must not be uploaded to public GitHub
Actions artifacts.

No remote checkpoint retention period or cleanup process is authorized yet.
The owner must select the destination, permitted readers, retention period,
backup rule, cleanup owner, and incident/revocation procedure before a
training run can be admitted.

## Qualification runs and dispatch gate

The required three exact-provider full-workload measurements include real
Objective A v4 optimizer updates. They are experimental runs, not software
tests, and have not been authorized or performed. No final-test data may be
used. Results may not be used to tune or alter this candidate bundle.

The independent source/data/threshold review and software audit are recorded,
but the required human quality review of this synthetic task and owner
acceptance of the data/objective have not been recorded. They are separate
admission gates and cannot be inferred from the passing corpus audit.

The training workflow is currently absent from the default branch, the
private-checkpoint persistence gate is unsatisfied, and the current resource
envelope cannot support worst-case final-validation replay. A validation-only
workflow dispatch was not possible: GitHub's workflow API returned 404 for
this candidate-only workflow because it is not registered on the default
branch. The exact config was validated locally by the native CLI against its
attested source. No dispatch command is valid for this bundle. After an
owner-approved recovery/resource resolution, owner acceptance, default-branch
workflow availability, approved persistence, three authorized exact-provider
measurements, and separate run-specific authorization, the bundle and its
dispatch command must be regenerated with exact source/config/dataset
bindings. The source commit must remain an ancestor of the workflow/config
revision.

## Private storage and qualification procedure

1. **Storage authorization request:** Owner must select one private access-controlled destination (e.g., private GitHub repository/storage or private S3-compatible bucket with scoped credentials), define permitted readers, retention period, and cleanup owner, and authorize a bounded synthetic transfer/restore/cleanup exercise.
2. **Executable transfer procedure:** Using `tools/checkpoint_transfer_manifest.py` on the bounded artifact root (excluding public GitHub Actions artifacts for checkpoints/optimizer state):
   - Seal local transfer manifest with `source_revision`, `config_sha256`, `dataset_id`, `tokenizer_sha256`, and canonical file SHA-256 inventory.
   - Upload synthetic/experiment checkpoint + journal + sidecar to the approved private destination over authenticated transport.
   - Restore to a clean runner directory, verify every SHA-256 entry and directory descriptor, and test `xynoos-train resume --config task006-objective-a-v4-run.json --artifact-root <restored-root>`.
   - Delete synthetic exercise artifacts from the private destination after verification.
3. **Three workload qualification runs:** Once authorized, execute 3 isolated-lineage repetitions of `task006-objective-a-v4-run.json` on GitHub Actions CPU (`train-cpu.yml`), recording actual work, wall-clock runtime, peak memory (`VmHWM`), checkpoint size, and recovery behavior without retuning thresholds.

## Actual status

- Native non-training preflight: passed at source `03ad05bd036c56bf0ab47ef8c725fa0813f1715d`; raw canonical config SHA-256 `7e0f09f1a56c541ff10a851d3e624ed8d17e6aa14d0d35e70d61704c9b3b9e52`; native run-config SHA-256 `0a7cf41c9246abd218a7fc7610686d5ff9dd287f46966d11cc707f664eb6c6a4`; program admission reported `8,641,956,956` required recovery work and `9,540,236,560` maximum admitted work against the 10B ceiling. The preflight used an ephemeral equivalent config with absolute data paths; the hosted workflow must verify the tracked raw digest and repository-relative paths.
- Hosted validation-only workflow preflight: unavailable until the candidate workflow is accepted into the default branch.
- Objective A v4 optimizer updates: none.
- Three provider workload runs: not authorized; not run.
- Resource admission implementation: local synthetic journal and work-envelope tests pass; two process attempts, the distinct 15-update-attempt cap, runtime reservations, state-absent replay, and aggregate work checks are machine-enforced. Policy adoption remains pending explicit owner approval. Independent review and exact-head hosted Foundation CI for these new changes remain pending.
- Private checkpoint persistence and restore: not authorized; procedure prepared.
- Trained model, learning result, and trained-weight inference: none.
- First-training dispatch and public release: not authorized; not run.
