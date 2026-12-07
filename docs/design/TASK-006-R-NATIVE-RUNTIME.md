# TASK 006-R — Native Training Runtime

`xynoos-train` is the bounded native entry point in `xynoos-training`. It constructs only the accepted `xynoos-cyber-0.1` model and admits only the standard manifest-backed, fitted-tokenizer stream. Its execution code has no Python, AI-agent, or external ML-framework dependency. The binary and detached-process contract currently targets Linux/POSIX systems with `/proc`, `/dev/null`, `setsid`, same-directory atomic rename, and file/directory sync support.

## Commands

Every command requires an existing absolute artifact-root directory. Unknown commands, arguments, duplicate flags, configuration fields, source kinds, and invalid identities or caps fail with exit code `2`. Successful validation and safe runtime stops return `0`; runtime errors return nonzero after attempting to preserve a failure report. A completely unavailable artifact filesystem can prevent report persistence, in which case stderr carries the diagnostic.

```text
xynoos-train validate --config CONFIG.json --artifact-root ABSOLUTE_DIR
xynoos-train run --config CONFIG.json --artifact-root ABSOLUTE_DIR [--admission-record JSON --run-slot SLOT] [--detach]
xynoos-train resume --config CONFIG.json --artifact-root ABSOLUTE_DIR [--admission-record JSON --run-slot SLOT] [--detach]
xynoos-train status --config CONFIG.json --artifact-root ABSOLUTE_DIR
xynoos-train stop --artifact-root ABSOLUTE_DIR
xynoos-train inspect-checkpoint --config CONFIG.json --artifact-root ABSOLUTE_DIR
xynoos-train generate --config CONFIG.json --artifact-root ABSOLUTE_DIR --prompt TEXT --max-tokens N --seed N --checkpoint-sha256 HEX --tokenizer-sha256 HEX [--temperature F32 --top-k N --work-limit N --memory-limit-bytes N --runtime-limit-seconds N --context-limit N]
```

`validate` checks the bounded configuration, canonical repository identity, compiled/current/configured source revision, tracked and untracked source state, dataset manifest and payload identities, train-bound tokenizer fit, split ordering identities, retained-source reservations, paths and current artifact-root identity. It does not construct the Transformer. Training artifact roots must be outside the source checkout so runtime-owned artifacts cannot make source cleanliness ambiguous. Objective A v4 `run` and `resume` additionally require the tracked admission record beside the config, a phase-valid result from its full Python validator, one of the finite run slots, and the exact manual main-branch GitHub Actions context. The CLI uses the workflow-scoped `GH_TOKEN` to confirm the current in-progress run through the GitHub Actions API; environment variables alone do not authorize execution. The workflow separately checks ordered slot history before launching the native CLI. `run` requires an empty or verified pre-journal initialization root and publishes an immutable experiment sidecar through a staged, no-replace transaction before admission. A restart can discard orphan sidecar staging files or reuse a complete sidecar when no journal, checkpoint, metrics or finalized run state exists. `resume` requires the sidecar and a compatible checkpoint plus the existing valid lineage journal once training has begun; it does not reconstruct work counters from a missing journal. It also validates any published final-validation state against the loaded parameter digest, optimizer step, checkpoint lineage, source, configuration and journal before accepting it. `status` performs bounded read-only checks. `stop` creates `stop.request`; the runtime checks it at safe boundaries. The request remains latched in the artifact directory, so an owner who wants to resume after a graceful requested stop must remove only `stop.request` first. This does not alter the checkpoint or journal counters. `inspect-checkpoint` verifies and decodes bounded checkpoint metadata without constructing a Transformer or changing artifacts.

`run --detach` and `resume --detach` spawn the current executable through `setsid`, direct stdin/stdout away from the controller and append stderr to `process.stderr`. The controller holds `.launch.lock` while it starts the child. The child publishes `process.pid` only after acquiring the lineage journal lock and completing trainer initialization; the controller verifies the process incarnation and observes the held kernel lock before returning. The process identity record contains PID, Linux `/proc` start-time ticks and boot ID, so a reused PID is not treated as the same process. The runtime removes only its own identity record on orderly exit. The child owns subsequent logs, checkpoints, stop checks, failure reports and cleanup. Tests verify that the detached child has its own Linux session and continues after its launching controller exits; this is not a Colab CLI, SSH, remote-filesystem, or provider-runtime persistence claim.

## Immutable JSON configuration schema v2

The UTF-8 JSON file is limited to 16 KiB. Every required key is present; there are no unlimited defaults. Only `evaluation` and `program_work` are optional at the top level. Unknown keys are rejected at every object level. Relative data paths resolve against the config file; absolute paths are accepted by the local CLI. All paths reject parent traversal and symlink components. The manual GitHub workflow requires relative data paths below the configuration directory.

| Field | Required value or constraints |
|---|---|
| `schema_version` | Integer `2` |
| `experiment_id` | Immutable 1–96-character ASCII identifier beginning with a letter or digit; remaining characters limited to letters, digits, `.`, `_`, `-` |
| `repository_id` | Exactly `samuelindra123/xynoos-cyber-model`; the checkout `origin` is normalized and verified against it |
| `source_revision` | Lowercase 40-character Git commit SHA; it must match the build-time SHA and current checkout `HEAD` |
| `source_kind` | Exactly `manifest-v1-stream` |
| `dataset_root` | Standard dataset directory containing the canonical manifest and indexed payloads |
| `tokenizer_artifact`, `tokenizer_fit_record` | Existing regular files; fit record must bind this tokenizer to this dataset’s training split |
| `dataset_id`, `dataset_manifest_sha256`, `tokenizer_sha256` | Exact admitted identities; each digest is lowercase SHA-256 where applicable |
| `optimizer` | Exactly `beta1`, `beta2`, `epsilon`, `weight_decay`; validated by the existing AdamW constructor |
| `schedule` | Exactly `total_updates`, `warmup_updates`, `peak_rate`, `final_rate`; validated by the existing one-based schedule |
| `limits` | Exactly `microbatches_per_update`, `max_updates`, consumed/supervised token caps, cumulative work, owned-memory bytes, cumulative and per-attempt runtime seconds, maximum process attempts (1–4; native default 2), checkpoint cadence and validation cadence; each positive and within existing project maxima. Each experiment binds its own cap. |
| `program_work` | Optional in the generic CLI; when supplied, all work-ceiling and one-recovery fields are required and aggregate checked. The Objective A v4 workflow requires this object and checks its 10B program ceiling. |
| `memory` | Exactly `data_allowance_bytes`; checked with the existing `TrainingMemoryPlan` |
| `autograd` | Exactly byte, value, operation and work caps; values may not exceed existing `ResourceLimits` |
| `gradient_clip` | `null` or a finite positive number |
| `seed` | Unsigned 64-bit integer |

The model ID, architecture, 914,400-parameter/74-tensor inventory, vocabulary 292, context and training shape `[1,32]` are fixed by the executable; they cannot be overridden by configuration. Dataset and tokenizer contents, the train/validation split and stream ordering are revalidated before model construction. Standard sources are prepared before the Transformer and checked against the combined memory allowance for simultaneously retained train and validation streams. Custom in-process `BatchSource` implementations remain trusted research extensions, not an adversarial memory boundary.

The training crate is built with its canonical repository ID and exact Git revision. At command admission it verifies the current checkout origin, `HEAD`, and `git status --porcelain=v1 --untracked-files=all`; it also rejects ignored untracked files under the workspace crates and manifests. The public `attest_source_checkout` API uses the crate's embedded build identity rather than caller-supplied build claims and returns an opaque `SourceIdentity`. Public dataset-backed run-identity construction requires this attestation; unchecked identity construction is crate-private. The verified repository ID and revision are included in the immutable run digest, validation output, sidecar, handoff, metrics and final report.

## Native inference

The generate command loads checkpoint parameters into the project's native CPU Transformer and uses the native tokenizer, forward kernels and autoregressive loop. It requires the immutable experiment config, a regular checkpoint under the artifact root, an inactive training lineage, and explicit lowercase SHA-256 values for both the checkpoint integrity payload and tokenizer artifact. Use `integrity_payload_sha256` from `inspect-checkpoint`; the legacy `sha256` field is retained as an alias. This digest hashes the canonical checkpoint bytes before the fixed 58-byte integrity trailer, and the loader validates that trailer against the digest. It is not the whole-file digest printed by `sha256sum`. The tokenizer hash is available from `validate`. The JSON reports model/configuration identity, parameter digest, prompt and generated token IDs, decoded UTF-8 display text plus exact generated-byte hex, finish reason, resource accounting, timings, and process high-water memory. The CLI holds both `.run.lock` and `.inference.lock` throughout inference, plus `.launch.lock` while admitting it. Holding `.run.lock` excludes direct `Trainer` and journal admission; `.inference.lock` lets `status` distinguish inference from active training. Run/resume admission also checks the inference marker. `status` uses nonblocking lock probes and can reflect a brief admission or release transition. Read-only inspection commands do not acquire the lineage lock. Admission locks are released before writing generated JSON to stdout.

Temperature 0 selects greedy decoding and requires top-k 0. A positive finite temperature selects deterministic seed-controlled sampling; top-k 0 retains all eligible tokens, while a positive top-k is bounded by the vocabulary. BOS is added to the prompt. BOS, PAD and DOC_SEP are excluded from generated candidates; EOS remains eligible, stops generation, and is omitted from displayed text. The model architecture supports context 128, but this no-cache inference path is capped at 48 total prompt-plus-generated tokens: inputs through 47 tokens fit the existing ordinary 100,000,000-unit per-forward ceiling, while 48-token forwards exceed it. The CLI defaults to this effective limit and rejects higher `--context-limit` values. The decoder recomputes the complete prompt-plus-generated prefix for each token; it does not use a KV cache.

Inference admission includes checkpoint loading, tokenizer artifact identity serialization and prompt encoding, and native forward work. The reported `inference_work_bound_units` is scoped to those operations. CLI runtime starts before source/config admission; the requested value must be positive and no greater than both the immutable attempt limit and the 120-second inference ceiling. After preparation, the native inference engine receives only the remaining runtime. Synchronous preparation, kernels, and filesystem operations are checked at safe points and may exceed a nominal deadline before the command rejects further work. CLI `--memory-limit-bytes` is capped at the 128 MiB project ceiling and applies to retained inference state, model loading/generation, prompt, and bounded decoded/JSON output. Transient dataset and tokenizer preparation uses the immutable `TrainingMemoryPlan` in the experiment config; it is a separate admission phase and is reported as `preparation_memory_policy: immutable_training_memory_plan`, not counted in `inference_memory_bound_bytes`. `process_vm_hwm_before_output_bytes` is sampled before JSON serialization, and the final post-output high-water sample is written to stderr as `process_vm_hwm_after_output_bytes`.

The default work limit is the lower of the immutable run cumulative-work cap and 8,000,000,000 units. Admission includes two checkpoint-sized passes, deterministic parameter registration, the maximum tokenizer artifact serialization and encoding work, and the configured maximum work for every possible forward pass before decoding begins; actual forward work is reported separately. This work-unit total excludes CLI source/config admission and response decoding/serialization, which are bounded by the CLI runtime and memory limits. The CLI memory bound takes the maximum of checkpoint-loading and generation/output phases, adding retained dataset metadata, tokenizer fit/artifact state, the prompt, and a bounded output reservation. Process VmHWM is reported separately and is not an application memory cap.

Until a separately authorized learning run produces a trained checkpoint, generation controls use synthetic random-weight, zero-update checkpoints. Such output verifies checkpoint loading and the software path only; it is not evidence of learning or cybersecurity capability.

## Artifact behavior and boundaries

| Artifact | Purpose |
|---|---|
| `experiment.json` | Synced immutable experiment/config identity sidecar |
| `run.journal` | Configuration-bound cumulative resource and attempted-work lineage state |
| `.run.lock` | Persistent OS-backed exclusive advisory lock used by training and inference; it excludes concurrent `Trainer` and journal ownership for the lineage lifetime. Read-only inspection commands do not acquire it. The kernel releases ownership after process death. The path is never unlinked during lock handoff or recovery. |
| `.launch.lock` | Persistent OS-backed exclusive advisory lock that serializes direct and detached admission and remains held by the controller until the child owns `.run.lock`. |
| `.inference.lock` | Persistent OS-backed exclusive advisory marker for native inference; prevents overlapping inference, distinguishes inference from training in `status`, and is checked during run/resume admission. |
| `metrics.jsonl` | Structured identity-bearing progress and lifecycle events |
| `checkpoint.xyckpt` | Canonical bounded checkpoint v1; atomic local publication |
| `handoff.json` | Experiment identity, caps, artifact locations and stop instructions |
| `final-validation.json` | Atomically published final evaluation result bound to the exact evaluated checkpoint payload, parameter digest, optimizer step and experiment identities; its checksum detects accidental file corruption |
| `final-report.json` | Final counters, stop reason, final-validation state, memory and timing observations; failure details when available |
| `failure-report.json` | Separate startup/recovery failure detail; does not overwrite the prior final report or checkpoint |
| `process.stderr` | Detached child stderr, when using `--detach` |
| `process.pid` | Atomically published PID/start-time/boot-ID handshake after journal-lock acquisition; stale identity cleanup compares the process incarnation and never decides lock ownership. |
| `stop.request` | Latched safe-boundary stop request |

The journal format is v2. `process_attempts` counts admitted native `run` and
`resume` processes and is incremented in the durable journal before model
work. `attempted_updates` separately counts precharged optimizer-update
attempts; it is not the count of successful optimizer updates or process
starts. `begin_attempt` reserves `min(per-attempt runtime, remaining
cumulative runtime)`. A crash charges the remaining reservation on resume;
orderly completion records measured time and releases the unused portion.
The Objective A v4 config sets a maximum of two processes (one initial run
plus one recovery). A third start is rejected even when work or runtime
budgets remain.

The lineage journal’s unkeyed SHA-256 detects accidental corruption but does not authenticate the artifact directory. Local artifact storage is trusted. Advisory locks assume the supported local Linux/POSIX filesystem semantics; remote filesystem lock behavior is unsupported. Sidecar initialization writes and syncs a sibling staging file, atomically publishes it without replacing existing identity, syncs the directory and removes staging. An interruption before publication leaves removable staging; an interruption after publication leaves a complete sidecar that can be verified and reused only in the pre-journal state. Symlink checks have TOCTOU limits; hostile directory races and power loss beyond requested sync operations are unsupported. Runtime and shutdown checks are safe-point based. Synchronous kernels and filesystem operations can exceed a nominal runtime deadline.

Final validation is performed on a checkpointed model state. The runtime durably publishes `final-validation.json` before appending its final validation event. On resume, a missing final event can be restored from a valid state record without rerunning evaluation; if the state record is absent, the final evaluation is repeated against the loaded checkpoint and all consumed work and runtime remain charged in `run.journal`. A completed final event without its state record, duplicate event, mismatched parameter digest or checkpoint lineage, malformed metrics log, or corrupted state fails closed. A schedule-complete run that requires final validation is reported successful only after the state and one matching metrics event exist.

Trainer lock contention and lock-recovery failures do not publish `failure-report.json`, because the process did not acquire lineage ownership. Other trainer initialization failures may publish the report even when no checkpoint or journal has yet been established.

Application owned-memory and autograd ledger values are accounting reservations, not a hard process-RSS limit. Process `VmHWM`, when available on Linux, is reported separately. The manual workflow keeps no public checkpoint artifact and deletes ephemeral runner state; an actual experiment needs separate owner authorization for private checkpoint persistence and retrieval.
