# TASK 006-I — Objective A v4 Pilot Protocol

**State:** scientific protocol prepared; immutable run bundle, independent acceptance, resource qualification, private recovery, provider readiness, owner acceptance, and run authorization remain open. No optimizer update or training dispatch was performed.

## Purpose and data

This one-run software research control asks whether the native XYNOOS Cyber 0.1 candidate can learn the project-authored synthetic parity task. It does not test cybersecurity knowledge, broad generalization, or production quality.

| Identity | Value |
|---|---|
| Model | `xynoos-cyber-0.1`, native research candidate; 914,400 parameters, 292-token vocabulary, width 96, 8 blocks, 4 heads, FFN 256, context 128 |
| Dataset | Objective A v4, ID `3ea3b9c344aa16d72098cf0a183417f09f91aaf49d2ec830dbaf5b323033486b`; manifest SHA-256 `684b71b41a543b0dd45eae3f87953f39a20982b408aff240d1cdf64d9d36f5e5` |
| Tokenizer | Native train-only BPE, 292 entries; artifact SHA-256 `654f446377862d9dd003c8551be24dc51c77641077229c072737d7426090da92`; fit-record SHA-256 `c03d6d78a56aca068a34a424bbb130e5ae18e61b70c59342c0811b1386d83221` |
| Initialization | Native random initialization, seed `107`; no pretrained weights |
| Evaluation | All 12 validation rows; no public-test payload access, test scoring, test-based selection, or test training |

The 16-row training prefix is deterministic and covers all four training templates exactly four times each, with two even and two odd answers per template. The stream processes 16 padded `B=1, T=32` batches (512 padded positions total). The valid stream positions and supervised targets each total exactly 110 for this prefix. The public test is visible in the repository and is not a hidden holdout; the baseline also reads task-index metadata containing public-test labels, but does not open or score public-test payloads.

## Frozen candidate configuration

The single candidate schedule is 16 updates, one microbatch per update, checkpoint every 4 updates, and full validation only at update 16. The zero-update baseline is recorded separately. Validation occurs once after training to avoid repeated full-split cost or validation-driven model selection. There is no learning-rate sweep, early stopping on validation, checkpoint selection, or follow-up run under this authorization.

| Setting | Value |
|---|---:|
| AdamW beta1 / beta2 / epsilon / weight decay | `0.9 / 0.999 / 1e-8 / 0.01` |
| Linear warmup/decay | total `16`, warmup `0`, peak rate `1e-3`, final rate `1e-4` |
| Gradient clipping | global norm `1.0` |
| Maximum updates | `16` |
| Consumed-token cap / planned use | `512` / `110` valid positions |
| Supervised-token cap / planned use | `512` / `110` targets |
| Cumulative work ceiling | `8,000,000,000` units |
| Owned memory / autograd / data | `64 MiB / 64 MiB / 4 MiB` |
| Checkpoint / active runtime / per-attempt runtime | `16 MiB / 120 s / 90 s` |
| Checkpoint / validation cadence | every `4` / at update `16` only |

## Predeclared success rule

The baseline at seed 107 measured completion-token NLL `5.766701540` over all 292 logits and native-greedy exact class accuracy `0/12`. The final validation will be a success only if all of these conditions hold at the single final checkpoint:

1. Mean full-vocabulary NLL for the expected one-token continuation (`=even` or `=odd`) is at most `5.190032`, a reduction of at least 10% from the unchanged-weight baseline.
2. Native-inference greedy decoding predicts the correct class on at least `9/12` validation rows, with at least `4/6` correct for each of the two held-out validation templates. Greedy decoding filters BOS, PAD, and DOC_SEP and retains the lowest token ID on ties.
3. The final checkpoint loads with matching model, tokenizer, dataset, source, and configuration identities; optimizer step and checkpoint counters equal 16; parameter and AdamW moment digests differ from initialization; all reported losses and parameters are finite.

Full-sequence token-weighted validation cross-entropy is reported as a secondary metric and must be finite. These thresholds are an engineering acceptance rule for one small synthetic control, not a statistical generalization claim. No threshold may be changed after a run begins. A failure or inconclusive result is reported as such; it does not authorize a repeat.

## Work estimate and uncertainty

The current accounting intentionally precharges conservative maxima. The work estimate covers one baseline, the training lineage, one full final validation, and one maximum-size resume charge:

| Component | Calculation | Work units |
|---|---:|---:|
| 16 training batches and updates | 16 × (`32` reader + `100,000,000` ordinary work + `160,000,000` candidate-backward allowance + `296` parameter overhead + `27,434,220` AdamW update) | 4,598,952,768 |
| Zero-update validation baseline | Measured 12-row model forward work | 802,409,448 |
| Final 12-row validation reservation | 12 × (`32` reader + `100,000,000` forward reservation) | 1,200,000,384 |
| Step-zero, four periodic, and final checkpoint charges | 6 × 16 MiB maximum | 100,663,296 |
| One resume precharge | 2 × 16 MiB maximum checkpoint size | 33,554,432 |
| Baseline and training initialization | 2 × measured reference initialization work | 40,236,560 |
| **Estimated total** |  | **6,775,816,888** |
| **Headroom under the 8B ceiling** |  | **1,224,183,112 (15.30%)** |

The training reservation is a conservative policy charge, not a measured v4 optimizer trajectory. Filesystem and tokenizer/configuration reads are not assigned cumulative work by the runtime; the measured baseline forward total excludes that input preparation. The full run has not been timed or repeated in the intended provider. Logging, flush, cleanup, RSS, owned-memory peak, and end-to-end recovery wall time are not established by this arithmetic. The current production workflow also needs an exact, non-self-referential source/config binding before it can qualify this candidate. I2 is therefore **analytically within the ceiling with material uncertainty, but not workload-qualified**. The required three bounded, exact-provider measurements must not be disguised as software tests; they require separate explicit experiment authorization because they perform optimizer updates on the actual pilot data.

## Remaining admission gates

- Independent review of this revision, dataset quality, and the success rule; no human quality review has occurred.
- Final immutable run bundle bound to an exact source SHA, configuration digest, dataset and tokenizer digests, baseline, and acceptance thresholds.
- Three bounded exact-workload provider repetitions and full runtime/memory/recovery evidence, under the existing ceilings.
- An explicitly authorized private checkpoint destination and synthetic transfer/restore exercise; public GitHub artifacts are not private storage.
- Provider workflow with verifiable source/config binding and exact-head readiness.
- Engine acceptance by the owner and a separate explicit authorization for the exact experiment bundle.

No training workflow was dispatched, no optimizer update was executed on this dataset, and no trained artifact exists.
