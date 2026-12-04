# TASK 006-D2 — Private Checkpoint Persistence and Recovery

**Status: local recovery controls prepared; private off-host persistence is
not verified.** This work hardens the local artifact boundary and specifies a
recoverable package and transfer protocol. No model weights were uploaded, no
external storage was provisioned, and no provider credential or account
setting was changed.

## Implemented and verified locally

- The CLI now rejects an artifact-root directory if its owner-only permission
  bits are not `0700` on the supported Unix runtime.
- New checkpoint, journal, metrics, report, stop-request, process-identity,
  and handoff files are created owner-only (`0600`). Existing task-006
  checkpoint publication remains sibling-staged, SHA-256 protected, file
  synced, atomically renamed, and followed by a directory sync.
- `inspect-checkpoint` validates the checkpoint checksum, experiment/config
  identity, and checkpoint semantics before printing its digest and counters.
- The exact D2 report inventory is a **recovery set**, not just the checkpoint:

| Artifact | Role | Required for resume | Integrity or handling |
|---|---|---:|---|
| `experiment.json` | Immutable experiment identity and artifact digests | Yes | Preserve byte-for-byte |
| `run.journal` | Monotone work, active/reserved runtime, attempted updates, process attempts, and checkpoint sequence | Yes | Preserve with the checkpoint; v2 is identity-bound |
| `checkpoint.xyckpt` | Parameters, optimizer, scheduler, RNG, counters, and cursor | Yes | SHA-256 verified by the codec and CLI |
| Immutable training config | Model, optimizer, scheduler, budgets, and paths | Yes | Keep with its exact source revision |
| Dataset manifest and payloads | Ordered training/validation/test identity | Yes | Preserve the admitted dataset snapshot |
| Tokenizer artifact and fit record | Tokenizer identity and fit provenance | Yes | Preserve exact bytes and digests |
| `metrics.jsonl` | Structured progress and evaluation events | No | Preserve for audit |
| `final-report.json` or `failure-report.json` | Completion or failure outcome | No | Preserve for audit |
| `handoff.json` and `artifact-integrity.json` | Run identity, budgets, and post-run digest summary | No | Preserve when present |
| `.run.lock`, `process.pid`, `stop.request` | Local process lifecycle state | No | Never restore an active process identity; see recovery steps |

The checkpoint format caps its file at 16 MiB. Dataset and tokenizer limits
remain those of the immutable experiment configuration and manifest; the
external backup must also bound total bytes before transfer.

## Storage evaluation

The repository is public. GitHub Actions artifacts are available to signed-in
users with repository read access, and the current training workflow uploads
bounded logs/reports for three days while explicitly excluding checkpoint
weights. They are not a private checkpoint destination. [GitHub artifact
access](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts)
· [workflow retention controls](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/enabling-features-for-your-repository/managing-github-actions-settings-for-your-repository)

| Option | Observed support and access requirements | Decision |
|---|---|---|
| Owner-controlled local directory | Implemented, mode-checked, atomically checkpointed, and resumable after tested process crashes. It survives only the local storage failure domain. | Use for bounded local validation; insufficient as the sole recovery copy. |
| GitHub Actions artifact or Release | Anyone with repository read access can download artifacts; the repo is public. Release assets are also public. Current workflow omits checkpoint weights and keeps only small reports for three days. | Rejected for private weights. Never publish a checkpoint here. |
| Colab VM filesystem | Installed CLI is `0.8.0`; its `upload`/`download` commands exist, and `run` releases the VM unless `--keep` is used. No VM, transfer, disconnection, durable storage, or cleanup exercise was run. | Ephemeral execution storage only; not an accepted checkpoint store. |
| Google Drive through Colab | Drive mounting requires runtime authorization and access to files in the mounted Drive; Drive operation quotas can cause I/O failures. No mount or permission review was performed. | Candidate only after owner confirms sharing scope and authorizes a transfer exercise. |
| Google Cloud Storage | IAM can restrict bucket/object access; recommended controls include uniform bucket-level access and least-privilege roles. Creating/configuring a bucket needs project permissions; object copy/replace needs object permissions. Project, billing, lifecycle, encryption, IAM, credentials, and costs are not verified. | Preferred remote candidate if an owner-controlled project and budget are approved. No bucket or credential was created. |

References: [Colab FAQ](https://research.google.com/colaboratory/faq.html),
[official Colab CLI command reference](https://github.com/googlecolab/google-colab-cli),
[Cloud Storage IAM](https://docs.cloud.google.com/storage/docs/access-control/using-iam-permissions),
[Cloud Storage access-control overview](https://docs.cloud.google.com/storage/docs/access-control).

The Google Cloud Storage design should use a dedicated bucket or prefix,
uniform bucket-level access, public-access prevention, a narrowly scoped
service identity, immutable object names per experiment/checkpoint sequence,
and a lifecycle rule approved for the intended retention. The minimum role
must support creating and reading the selected objects; replacing objects
also requires delete permission. Storage, request, and transfer costs must be
checked against an owner-approved budget before enabling it.

## Recovery and interrupted-transfer procedure

1. Confirm the prior process is stopped. Run `xynoos-train status` against the
   artifact root and require that it does not report `active`; for a detached
   process, also confirm its OS process is gone. Never restore a live process
   identity.
2. Create a new local destination with `umask 077` and mode `0700`. The CLI
   rejects a broader artifact-root mode. Do not place model files in the Git
   checkout, a public Actions artifact, or a public release.
3. Copy the full recovery set into a **new staging directory**. Do not resume
   from a partially copied directory. Preserve `experiment.json`,
   `run.journal`, checkpoint, config, data manifest/payloads, tokenizer, and
   fit record together. If an upload is interrupted, discard or quarantine
   the incomplete staging prefix and restart into a fresh prefix.
4. Before publishing a transferred set, compare SHA-256 digests for every
   inventoried file to the source inventory. For object storage, upload to a
   unique temporary prefix, verify uploaded object size and digest, then
   publish a small immutable completion manifest last. Never overwrite the
   last verified recovery set in place.
5. Atomically rename the verified local staging directory into its final
   private location on the same filesystem, then sync the directory. For a
   remote provider without atomic directory rename, the completion manifest
   is the publication marker; readers must ignore prefixes without it.
6. Run `xynoos-train status --config <config> --artifact-root <root>` and
   `xynoos-train inspect-checkpoint --config <config> --artifact-root <root>`.
   Verify experiment ID, source revision, run/config digest, dataset digest,
   tokenizer digest, checkpoint SHA-256, checkpoint sequence, and counters
   against the accepted inventory before resume.
7. If `stop.request` exists, confirm the old owner is gone, remove that stale
   request, and sync the artifact directory before resume. Keep the persistent
   `.run.lock` inode; do not delete a lock file to recover ownership. Resume
   with the same immutable config and lineage. If the journal, sidecar,
   checkpoint, or identity disagrees, retain the bytes for diagnosis and do
   not resume.

The protocol relies on provider checksum behavior only as a transfer check;
the local SHA-256 validation and checkpoint decoder remain authoritative.
Provider-side interrupted-upload recovery has **not** been tested.

## TASK 006-I3 local package integrity controls

`tools/checkpoint_transfer_manifest.py` prepares and verifies an owner-only
local staging package. It binds a canonical, deterministic file inventory to
an experiment ID, source commit, config digest, dataset ID, tokenizer digest,
and an externally pinned SHA-256 of the manifest. It rejects broad file or
directory permissions, symlinks, hard links, special files, hidden or
transient process state, unsafe paths, extra or missing files, changed bytes,
and recovery payloads over 32 MiB (a caller may choose a lower cap). The
separate canonical manifest is limited to 1 MiB. It uses only Python's
standard library and performs no network transfer or encryption.

Prepare a new mode-`0700` directory outside the Git checkout, copy the stopped
run's immutable recovery set into it with mode-`0600` files and mode-`0700`
subdirectories, then run:

```sh
python3 tools/checkpoint_transfer_manifest.py create PRIVATE_STAGE \
  --experiment-id EXPERIMENT_ID \
  --source-sha SOURCE_COMMIT_SHA \
  --config-sha256 CONFIG_SHA256 \
  --dataset-id DATASET_ID \
  --tokenizer-sha256 TOKENIZER_SHA256
```

Retain the printed manifest digest through a separately trusted channel. A
future provider adapter must upload payload files to a unique staging prefix,
publish `xy-transfer-manifest.json` last, and never overwrite the last
verified recovery set. Download into a fresh mode-`0700` directory and run
the corresponding verification command with the same five identity values:

```sh
python3 tools/checkpoint_transfer_manifest.py verify PRIVATE_STAGE \
  --manifest-sha256 PINNED_SHA256 \
  --experiment-id EXPERIMENT_ID \
  --source-sha SOURCE_COMMIT_SHA \
  --config-sha256 CONFIG_SHA256 \
  --dataset-id DATASET_ID \
  --tokenizer-sha256 TOKENIZER_SHA256
```

Only after that passes should the native training CLI run `status` and
`inspect-checkpoint` against the immutable config and package. The manifest
proves byte inventory and declared identity; it does not itself prove
checkpoint compatibility, successful restoration, or resumability.

### TASK 006-I4 local POSIX store transfer controls

`tools/checkpoint_transfer_store.py` now adds a provider-neutral local/POSIX
store adapter around the manifest. It supports immutable `publish`, verified
`restore` into a new directory, and exact-identity cleanup gated by
`--approve-cleanup`. Store objects are named from the experiment ID and
manifest digest; an existing object is never overwritten. Publication and
restore use a private staging directory, bounded streaming copies, per-file
SHA-256 checks, directory fsync, and atomic same-filesystem rename. A repeated
command resumes the deterministic staging copy after interruption, reuses
already verified files, and removes only this tool's private scratch files.
Unexpected files, symlinks, hard links, special files, permission changes,
identity mismatch, or manifest mismatch fail closed.

This adapter requires an existing owner-only mode-`0700` POSIX directory that
supports `flock`, file and directory `fsync`, and atomic directory rename.
No cloud mount, provider API, remote credential, or destination has been
configured or tested. Object stores without those semantics need a separate
provider adapter and completion-marker qualification; the workflow continues
to fail closed until that adapter is reviewed and configured.

After a synthetic or authorized package has a verified manifest, publish it
to the selected store:

```sh
python3 tools/checkpoint_transfer_store.py publish PRIVATE_STAGE PRIVATE_POSIX_STORE \
  --manifest-sha256 PINNED_SHA256 \
  --experiment-id EXPERIMENT_ID \
  --source-sha SOURCE_COMMIT_SHA \
  --config-sha256 CONFIG_SHA256 \
  --dataset-id DATASET_ID \
  --tokenizer-sha256 TOKENIZER_SHA256
```

Record the printed immutable `OBJECT_KEY` and manifest digest separately.
Restore into a new directory under an existing owner-only parent:

```sh
python3 tools/checkpoint_transfer_store.py restore PRIVATE_POSIX_STORE "${RESTORE_PARENT:?set the approved absolute private parent}/restored" \
  --manifest-sha256 PINNED_SHA256 \
  --experiment-id EXPERIMENT_ID \
  --source-sha SOURCE_COMMIT_SHA \
  --config-sha256 CONFIG_SHA256 \
  --dataset-id DATASET_ID \
  --tokenizer-sha256 TOKENIZER_SHA256
```

After verification, inspect the restored checkpoint with the native CLI before
resuming. Cleanup verifies the exact identity and manifest again and requires
the printed object key plus an explicit approval flag:

```sh
python3 tools/checkpoint_transfer_store.py delete PRIVATE_POSIX_STORE \
  --object-key OBJECT_KEY --approve-cleanup \
  --manifest-sha256 PINNED_SHA256 \
  --experiment-id EXPERIMENT_ID \
  --source-sha SOURCE_COMMIT_SHA \
  --config-sha256 CONFIG_SHA256 \
  --dataset-id DATASET_ID \
  --tokenizer-sha256 TOKENIZER_SHA256
```

Eleven additional standard-library tests use only temporary synthetic data. They
cover publish/restore, immutable repeat operations, interrupted publish and
restore continuation, stale scratch cleanup, corruption rejection, non-
overwrite behavior, exact-identity cleanup approval, private permissions,
and both CLI commands. Combined with the 17 manifest tests, all 28 local tests
pass. No project checkpoint or trained weight was used.

The earlier seventeen standard-library manifest tests use temporary synthetic files and verify
deterministic manifest generation, synthetic copy verification, byte changes,
missing/extra files, identity and digest mismatch, size and entry admission,
physically bounded unbuffered reads during concurrent file growth, nonblocking
FIFO replacement rejection for payload and manifest, short manifest reads,
descriptor-anchored publication, symlink and hard-link rejection, owner-only
permissions under a restrictive umask, transient lock/staging-state rejection,
CLI behavior, and canonical JSON. They are part of Foundation CI. No project
checkpoint or trained weight was used for this control.

## Retention

Retain the complete recovery set and one independently verified private copy
until the experiment has passed its scientific and engineering acceptance
review, then retain both for at least 30 days. Retain any accepted final model
only under a separately approved owner retention decision. Keep failed-run
diagnostics until the failure has been reviewed; then remove incomplete
staging data and failed checkpoints from every storage location. These are
the proposed project defaults, not an active remote lifecycle policy.

## Remaining owner action and limits

Off-host recovery remains blocked until the owner selects an existing private
POSIX-compatible destination, confirms access controls and retention, and
approves its mount/provider setup and any associated billing/egress. The owner
must confirm support for advisory locking, fsync, and atomic rename or authorize
a separate provider adapter. Then a bounded non-training transfer exercise
must verify upload, interruption recovery, digest comparison, restore,
checkpoint inspection, resume, and approved cleanup. Until this external
exercise passes, do not claim private remote checkpoint persistence or
detached-runtime recovery.

The exact pending owner decision is: name the private destination and its
POSIX mount/provider, confirm locking/fsync/atomic-rename support, approve its
access controls and retention window, and authorize one bounded
synthetic-artifact upload/download/interruption/cleanup exercise. If the
destination needs a new account, permissions, project, credentials, or paid
services, those setup actions require their own explicit authorization.
