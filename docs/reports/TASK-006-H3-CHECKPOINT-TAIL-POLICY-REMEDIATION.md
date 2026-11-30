# TASK 006-H3 — Checkpoint Tail-Policy Remediation

**State:** confirmed checkpoint metadata defect corrected in the candidate. Exact-head Foundation CI and independent review of the correction remain pending. No optimizer update or training dispatch occurred.

## Reproduction and scope

At the pre-remediation v4 candidate (`3a9192eb7f1e816e4ecc4bcaffb850e2d283eb81`), the native dataset stream identity included its `Tail` policy, and the production CLI used `Tail::Pad` so short Objective A records produced batches. Checkpoint `DATA` field 6 was nevertheless hard-coded to `0` (`Drop`); decoding accepted the field but discarded it, and resume did not compare it with the admitted source. The checkpoint therefore misreported its data-stream policy and could not independently prove that the restored stream used the same policy.

Changing the CLI to `Tail::Drop` is not a valid correction: the controlled corpus rows are shorter than the 32-token context and the stream emits zero training batches. The v4 stream regression reproduced that mismatch (`0` batches versus the expected 40) before restoring padding. Keeping `Pad` preserves the intended bounded training stream and its identity digest.

## Correction

The batch stream now exposes its configured tail policy through the trainer's `BatchSource` contract. `CheckpointSnapshot` writes the actual `Drop` or `Pad` value; checkpoint decoding retains the typed value and rejects invalid encodings; `Trainer::resume` compares the checkpoint value with the source before restoring the cursor or admitting updates. The CLI integration control checks that the v4 production checkpoint round-trips `Pad`; the codec control checks `Drop` round-tripping and malformed-field rejection.

This change repairs metadata and resume compatibility validation. It does not change tensor operations, numerical behavior, optimizer semantics, model architecture, or any resource ceiling.

## Candidate verification

- `cargo test -p xynoos-training --bin xynoos-train -- --show-output` on clean source `c9449ce9ccc729f0bb7078cb32cef863b67afda2`: all 14 CLI tests passed, including scorer, stream, and output-lock controls. The stream retained all 40 training and 12 validation rows. Seed-107 baseline: completion NLL `5.751715209653498`, greedy `0/12`, full-sequence CE `5.757103305502036` over 194 tokens, and `802,404,192` forward-work units. No trainer or optimizer update was created.
- The clean-source checkpoint-bound scorer matched every validation row's full-sequence NLL within `1e-6` and every legal-token greedy prediction exactly. The step-zero synthetic checkpoint was 10,977,899 bytes; its scorer bound was 507,700,696 work units, owned-memory bound 42,538,846 bytes, and process `VmHWM` 52,973,568 bytes. Model load, scoring, and full CLI elapsed time were 1,116.33 ms, 8,340.89 ms, and 9,465.23 ms respectively. These local controls do not establish hosted-provider or hardware-profile performance.
- `cargo test -p xynoos-training --lib checkpoint -- --show-output`: 13 passed, including checkpoint codec/failure controls and the bitwise resume trajectory.
- `cargo test -p xynoos-data --test task006_objective_a_v4`: passed.
- Objective A v4 generator, independent audit, repository privacy check, formatting, and diff hygiene passed.

Exact-head hosted CI and independent review of this correction remain required. The prior H2 report continues to describe the historical reviewed checkpoint implementation; this separate later finding does not retroactively alter its recorded test results.
