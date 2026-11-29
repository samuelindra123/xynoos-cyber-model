# TASK 006-H — Initial Checkpoint and Engine Finalization

**Status: conditional pending exact-head Foundation CI and independent review.** No training was dispatched.

## Baseline and finding

The remediation branch starts at integration candidate `4d6608aa6234b0d576ec0b872bf2adc11dcadda3` (PR #29 head; base `feat/task-006-e-first-training-readiness`). Fresh `Trainer::construct` previously created/began the journal and initialized parameters/AdamW but returned without a checkpoint. A process interruption before the first update/checkpoint therefore left an authoritative journal and no checkpoint; resume returned `resume_checkpoint_missing`. This is a fail-closed state, but not resumable.

## Change and transaction contract

Fresh construction now charges the existing conservative maximum checkpoint I/O allowance (16 MiB work units), then uses the existing journal sync, checkpoint snapshot, streaming codec, integrity digest, staging file, atomic rename, and directory sync to publish checkpoint sequence 1 at cursor/update/token count zero. `Trainer::new` returns only after durable publication, so callers cannot begin an optimizer update first. Resume construction is unchanged.

- Before sidecar: no lineage exists; a new run can start.
- Sidecar before journal: existing admission can safely recognize the incomplete initial sidecar and retry initialization.
- Journal before checkpoint: charged work and runtime reservation remain authoritative; resume fails closed for missing checkpoint and fresh run refuses reuse. Preserve/quarantine the artifact root and require owner-directed abandonment; do not reconstruct or refund it.
- Staging/write/flush or pre-rename failure: no checkpoint is published; journal charges remain. Same fail-closed abandonment contract.
- Rename followed by directory-sync uncertainty: checkpoint may be visible; resume validates the complete checkpoint and journal. Corruption/mismatch fails closed.
- Published step-zero checkpoint / before first update: resume loads exact initial state.
- During/after update: existing journal precharge and checkpoint transaction semantics apply; committed science is not reconstructed from absent state.

## Evidence

A focused existing deterministic trajectory test now loads the checkpoint immediately after `Trainer::new`, verifies step/cursor/committed tokens are zero, sequence is one, initialized parameter bits match the live model, and initial work accounting includes the checkpoint reservation. The existing interrupted/resumed trajectory then completes and compares bitwise state with uninterrupted execution. The bounded reproduction is this constructor-to-checkpoint boundary: before this change, source showed `Trainer::new` returned after model/optimizer initialization without writing `checkpoint.xyckpt`, while resume admission required that path and returned `resume_checkpoint_missing`; the regression test now observes a valid step-zero checkpoint before `run()` is called.

Measured bounded fixture results: checkpoint **10,977,815 bytes**; initialization plus publication **676.97 ms** in the isolated focused run (the full 46-test crate run under concurrent local load observed 1,296.91 ms); step-zero restore **721.29 ms** in the focused run (1,353.44 ms in the full crate run); checkpoint work charge **16,777,216 units**; completed updates **0** at publication. Whole-process VM high-water was **73,908,224 bytes** in the focused test and **168,574,976 bytes** in the full crate run; neither isolates checkpoint memory. The test does not expose an isolated peak owned-memory ledger during constructor publication, so that overhead remains unmeasured. Checkpoint size is measured on the 914,400-parameter candidate architecture fixture; no claim is made that the complete first-training workload is feasible.

Focused command passed: `cargo test -p xynoos-training --locked --offline --lib trainer::tests::uninterrupted_and_checkpoint_resumed_updates_are_bitwise_equivalent -- --exact --show-output` (1 passed). Clean-tree crate run passed: `cargo test -p xynoos-training --locked --offline --lib -- --show-output` (46 passed). Formatting and diff hygiene passed. The earlier pre-commit dirty-tree attempt was rejected by source-attestation tests and is not counted. Foundation CI run [46207664288](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46207664288) passed all job steps on exact source SHA `bb6132ce1b1c47497f8c97818676ff704ee58d07`: workspace formatting/Clippy, all numerical/data/tokenizer oracles, debug and release suites, bitwise trajectory, Rust check-count gate (191 active checks per profile preserved), resource controls, and rustdoc.

## Delivery and remaining gates

Implementation commits: `91f0971` and `4cdda18` (branch `fix/task-006-h-initial-checkpoint`); report and delivery commits follow. Draft PR: https://github.com/samuelindra123/xynoos-cyber-model/pull/30, targeting `feat/task-006-f-integration-assurance`, not main. CI was green for the source implementation head; this report update requires exact-head CI rerun. Independent review must examine publication ordering and the explicit prepublication abandonment contract. Engine eligibility does not authorize first training: TASK 006-G's experiment prerequisites remain blocked.
