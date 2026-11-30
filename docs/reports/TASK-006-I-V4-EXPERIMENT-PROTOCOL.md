# TASK 006-I — Objective A v4 First-Learning Protocol

**State:** candidate protocol and acceptance thresholds updated after independent v3 review. V4 data/source review, exact hosted workload qualification, private recovery, engine owner acceptance, immutable source/config binding, and run-specific authorization remain pending. No optimizer update or training dispatch has occurred.

## Objective and evidence boundary

This single bounded pilot asks whether the native XYNOOS Cyber 0.1 candidate can learn a small synthetic integer-parity task. It does not test cybersecurity knowledge, broad reasoning, production language generation, or statistically supported generalization. Validation uses all 12 v4 rows. Public-test payloads are excluded from baseline, scoring, and selection; the split and labels remain visible in Git and are not a hidden holdout. The independent corpus audit reads all payloads for integrity and semantic checks.

## Candidate identities

| Identity | Candidate value |
|---|---|
| Model | `xynoos-cyber-0.1`; native decoder-only Transformer, 914,400 parameters, vocabulary 292, width 96, 8 blocks, 4 heads, FFN 256, context 128 |
| Dataset | Objective A v4; ID `b0f2e2aa5662dd10328faf3e5bf3d4960907196e2294bf99d7b5e92907b2b058`; manifest SHA-256 `32cc2302c875906e333f62e707098e7d54038ff36fd370add59acf093453ef2c` |
| Task index | SHA-256 `48dc56a36adb3a5f40ca24a48db1657048e69e34f966ebeb457830c6acc07dd9` |
| Tokenizer | Native train-only BPE, 292 entries; artifact SHA-256 `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`; fit-record SHA-256 `8c629e54b128c189071086f99ed64924d2a5c7c0a1890f5a1a1b5d8c1fd47f71` |
| Initialization | Native random initialization, seed `107`; no pretrained weights |
| Training prefix | First 14 deterministic training rows: 7 even, 7 odd; template counts 4/4/3/3; digit-length counts 2/4/8; 95 supervised BPE targets |
| Evaluation | All 12 validation payloads; runtime scorer does not open public-test payloads |

The unchanged-weight baseline is seed 107 at optimizer step zero. On the complete v4 validation split, full-vocabulary class-completion NLL is `5.751715209653498`, legal-token greedy accuracy is `0/12`, and full-sequence token-weighted cross-entropy is `5.757103305502036` over 194 supervised tokens. The production `B=1, T=32` padded-stream forward work is `802,404,192`; initialization adds `20,118,280`, for `822,522,472` measured units. The control constructs no trainer and performs no update. A synthetic checkpoint scorer control must match each full-sequence reference NLL within `1e-6` and every greedy token exactly.

The checked-in protocol values below are still candidate settings, not a frozen immutable run bundle. The final clean source SHA, raw configuration-file digest, canonical configuration digest, external source attestation, and dataset/tokenizer bindings must be created after source review and exact-head CI.

## Candidate configuration

The candidate schedule performs 14 successful optimizer updates, one microbatch per update. The attempt cap is 15 to allow one interrupted in-flight update to be retried; the scheduler ends after update 14. The deterministic stream uses the first 14 train rows and `Tail::Pad`, so every short document produces a valid training batch. Each checkpoint records the tail policy and resume validates it. Checkpoints are requested after every update and at finalization. Full validation runs once at update 14. There is no sweep, early stopping, threshold adjustment, checkpoint selection, or follow-up run under this protocol.

| Setting | Candidate value |
|---|---:|
| AdamW beta1 / beta2 / epsilon / weight decay | `0.9 / 0.999 / 1e-8 / 0.01` |
| Linear warmup/decay | total `14`, warmup `0`, peak rate `1e-3`, final rate `1e-4` |
| Gradient clipping | global norm `1.0` |
| Scheduled updates / maximum attempts | `14 / 15` |
| Consumed-token cap / supervised-token cap | `480 / 480`; planned first-pass supervised use is `95` |
| Training-lineage cumulative-work cap | `5,900,000,000` units |
| Owned memory / autograd / data allowance | `64 MiB / 64 MiB / 4 MiB` |
| Checkpoint maximum / active runtime / attempt runtime | `16 MiB / 120 s / 90 s` |
| Checkpoint / validation cadence | every `1` update / final update `14` only |
| Baseline work allowance / validation scorer cap | `900,000,000` / `600,000,000` work units; `64 MiB`; `90 s` |

## Predeclared learning acceptance rule

The final checkpoint meets the controlled learning objective only if every condition below passes:

1. Mean full-vocabulary NLL for the expected one-token `=even` or `=odd` continuation is at most `5.176543688688148`, 90% of the v4 unchanged-weight baseline.
2. Native legal-token greedy decoding is correct on at least `10/12` validation examples and at least `5/6` examples in each held-out validation template. Given these per-template limits, at least `4/6` three-digit examples must also be correct.
3. The final checkpoint binds the accepted source, run configuration, dataset, and tokenizer; it reports 14 completed updates, finite loss and parameter values, changed parameter and AdamW-moment identities, and intact checkpoint integrity. Attempt count may be at most 15 to allow one failed update and recovery.
4. The run respects all runtime, work, memory, token, and checkpoint limits and reports no nonfinite loss or gradient instability.

Full-sequence token-weighted validation cross-entropy is a secondary metric and must be finite; it is not substituted for the predeclared completion NLL. The validation audit bounds length-only and first-digit-parity-only rules at 6/12, second-digit parity with a one-digit fallback at 9/12, a length-conditioned second-digit inversion at 9/12, and digital-root parity at 7/12. The acceptance accuracy therefore excludes these listed single-feature rules. The 12-row validation sample and thresholds are descriptive controls, not statistical generalization evidence. They were set before any training result and may not be changed after dispatch. A failed or inconclusive run is reported without an unauthorized repeat.

## Workload and recovery budget

Work is reserved conservatively by the existing runtime, not extrapolated from throughput. Each one-microbatch update reserves 32 batch-reader units, 100,000,000 ordinary work, 160,000,000 candidate-backward work, 296 parameter units, and 27,434,220 AdamW update units: `287,434,548` per update. Final validation charges 12 forward reservations, 12 batch reads, and the end-of-split lookahead. Each maximum checkpoint publication reserves 16 MiB.

| Component | Calculation | Work units |
|---|---:|---:|
| 14 scheduled updates | 14 × 287,434,548 | 4,024,083,672 |
| Full final validation | 12 × (100,000,000 + 32) + 32 lookahead | 1,200,000,416 |
| Step-zero, 14 update checkpoints, and final reservation | 16 × 16 MiB | 268,435,456 |
| Normal training-lineage journal total | sum above | 5,492,519,544 |
| One interrupted update and resume allowance | failed update + interrupted checkpoint reservation + two maximum checkpoint reads + resumed final reservation | 354,543,412 |
| Normal plus one recovery journal workload |  | 5,847,062,956 |
| Training-lineage configured cap | fixed candidate limit | 5,900,000,000 |

The v4 baseline's `822,522,472` measured units fit the `900,000,000` allowance. The clean-source scorer control at `c9449ce` measured a `507,700,696`-unit work bound: 50,462,686 checkpoint/load, 75,497,472 tokenizer/identity reservation, 381,290,854 forward work, 262,948 source-preparation work, and 186,736 tokenizer-preparation work. It fits the `600,000,000` cap with 92,299,304 units of headroom. The synthetic checkpoint was 10,977,899 bytes; owned-memory bound was 42,538,846 bytes, and process `VmHWM` was 52,973,568 bytes. Load took 1,116.33 ms, scorer execution 8,340.89 ms, and the full CLI path 9,465.23 ms in this local software control. These timings are not provider, hardware-profile, or laptop performance claims. The conservative program envelope remains the `5.9B` training-lineage cap plus two maximum `20,118,280`-unit trainer initializations, the `900M` baseline allowance, and the `600M` scorer cap: `7,440,236,560` units, leaving `559,763,440` below the existing `8B` program ceiling. This is analytical work admission, not provider timing qualification. No accepted engine ceiling is increased.

The journal arithmetic leaves `52,937,044` units below the `5.9B` lineage cap for one bounded replay. It does not guarantee replay completion: a process interruption retains the first attempt's full 90-second runtime reservation, leaving at most 30 seconds under the 120-second cumulative cap. Resume must fail closed if its next attempt cannot fit. This does not establish exact hosted wall time, process RSS, peak owned memory, cancellation, or resumed duration. Exact-provider repetitions perform optimizer updates on this experiment dataset and remain unauthorized; they are not software tests.

## Remaining gates and disposition

- Independent review of v4 data, native scorer, frozen threshold, checkpoint-tail compatibility, workflow caps, and work arithmetic; no human dataset review has occurred.
- Clean source SHA and immutable config bytes/digests, dataset/tokenizer bindings, and a run-bundle attestation.
- Exact-head hosted tests and bounded provider workload/recovery evidence; no optimizer-update rehearsal is authorized.
- Private off-host checkpoint destination and synthetic upload/download integrity and recovery exercise; no compatible authorized destination has been identified.
- Dispatchable default-branch workflow with externally bound source SHA and config digest; the current workflow is on a candidate branch.
- Engine owner acceptance and separate explicit authorization naming this exact experiment bundle and provider.

No training job was dispatched, no optimizer update was applied to Objective A v4, no private artifact was transferred, and no trained model artifact exists. Until every gate passes, this protocol is preparation evidence only.
