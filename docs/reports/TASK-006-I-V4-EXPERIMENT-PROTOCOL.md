# TASK 006-I — Objective A v4 First-Learning Protocol

**State:** candidate protocol and acceptance thresholds updated after independent v3 review. V4 data/source review, exact hosted workload qualification, private recovery, engine owner acceptance, immutable source/config binding, and run-specific authorization remain pending. No optimizer update or training dispatch has occurred.

## Objective and evidence boundary

This single bounded pilot asks whether the native XYNOOS Cyber 0.1 candidate can learn a small synthetic integer-parity task. It does not test cybersecurity knowledge, broad reasoning, production language generation, or statistically supported generalization. Validation uses all 12 v4 rows. Public-test payloads are excluded from baseline, scoring, and selection; the split and labels remain visible in Git and are not a hidden holdout. The independent corpus audit reads all payloads for integrity and semantic checks.

## Candidate identities

| Identity | Candidate value |
|---|---|
| Model | `xynoos-cyber-0.1`; native decoder-only Transformer, 914,400 parameters, vocabulary 292, width 96, 8 blocks, 4 heads, FFN 256, context 128 |
| Dataset | Objective A v4; ID `aae9a065414a2be90e3e3a86d9e6aab1e3529fc47e89c0fd28cb5cb3eef4ceef`; manifest SHA-256 `3751e389b00058805fc02a95584363cc568ed23cfd0c9012e235487f139d18de` |
| Task index | SHA-256 `bfe520b0d0193fb3022818e75cc039bce9404f946ced094e0a6186de24db68d7` |
| Tokenizer | Native train-only BPE, 292 entries; artifact SHA-256 `cb94d8aaa907953d7adb8df4afafade2f832a0733ba36d01e2bfd7c4f08feffb`; fit-record SHA-256 `d536bf1af64dcbba4f1f741e4a634ef718f5b709309a641bdc319db4d04f5f28` |
| Initialization | Native random initialization, seed `107`; no pretrained weights |
| Training prefix | First 14 deterministic training rows: 7 even, 7 odd; template counts 4/4/3/3; digit-length counts 2/4/8; 95 supervised BPE targets |
| Evaluation | All 12 validation payloads; runtime scorer does not open public-test payloads |

The unchanged-weight baseline is seed 107 at optimizer step zero. On the complete frozen v4 validation split, full-vocabulary class-completion NLL is `5.743315902064270`, legal-token greedy accuracy is `0/12`, and full-sequence token-weighted cross-entropy is `5.728765052192065` over 196 supervised tokens. The production `B=1, T=32` padded-stream forward work is `802,407,696`; initialization adds `20,118,280`, for `822,525,976` measured units. The control constructs no trainer and performs no update. A synthetic checkpoint scorer control must match each full-sequence reference NLL within `1e-6` and every greedy token exactly. The absolute NLL gate is frozen at 90% of baseline: `5.168984311857844`, before any training result is observed.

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

1. Mean full-vocabulary NLL for the expected one-token `=even` or `=odd` continuation is at most `5.168984311857844`, 90% of the v4 unchanged-weight baseline.
2. Native legal-token greedy decoding is correct on at least `11/12` validation examples, at least `5/6` in each held-out template, and at least `5/6` of the three-digit examples. The validation set contains two opposite-label pairs with the same two-digit prefix; a classifier that ignores the final operand digit can score at most `4/6` on the three-digit rows and `10/12` overall, even if all shorter rows are correct.
3. The final checkpoint binds the accepted source, run configuration, dataset, and tokenizer; it reports 14 completed updates, finite loss and parameter values, changed parameter and AdamW-moment identities, and intact checkpoint integrity. Attempt count may be at most 15 to allow one failed update and recovery.
4. The run respects all runtime, work, memory, token, and checkpoint limits and reports no nonfinite loss or gradient instability.

Full-sequence token-weighted validation cross-entropy is a secondary metric and must be finite; it is not substituted for the predeclared completion NLL. The validation audit also records length-only, leading-digit, positional-digit, and digital-root controls. The 12-row validation sample and thresholds are descriptive controls, not statistical generalization evidence. They are frozen before any training result and may not be changed after dispatch. A failed or inconclusive run is reported without an unauthorized repeat.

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

The revised v4 baseline uses `822,525,976` measured units and fits the `900,000,000` allowance. The `600,000,000` scorer work cap, `64 MiB` owned-memory cap, and `90 s` runtime cap remain candidate limits; exact scorer-resource measurements for this revised dataset are pending exact-head hosted CI. Earlier scorer measurements used the predecessor v4 validation cohort and are not carried forward as evidence for this dataset identity. The conservative analytical program envelope remains the `5.9B` training-lineage cap plus two maximum `20,118,280`-unit trainer initializations, the `900M` baseline allowance, and the `600M` scorer cap: `7,440,236,560` units, leaving `559,763,440` below the existing `8B` program ceiling. This is analytical work admission, not provider timing qualification. No accepted engine ceiling is increased.

The journal arithmetic leaves `52,937,044` units below the `5.9B` lineage cap for one bounded replay. It does not guarantee replay completion: a process interruption retains the first attempt's full 90-second runtime reservation, leaving at most 30 seconds under the 120-second cumulative cap. Resume must fail closed if its next attempt cannot fit. This does not establish exact hosted wall time, process RSS, peak owned memory, cancellation, or resumed duration. Exact-provider repetitions perform optimizer updates on this experiment dataset and remain unauthorized; they are not software tests.

## Remaining gates and disposition

- Independent review of v4 data, native scorer, frozen threshold, checkpoint-tail compatibility, workflow caps, and work arithmetic; no human dataset review has occurred.
- Clean source SHA and immutable config bytes/digests, dataset/tokenizer bindings, and a run-bundle attestation.
- Exact-head hosted tests and bounded provider workload/recovery evidence; no optimizer-update rehearsal is authorized.
- Private off-host checkpoint destination and synthetic upload/download integrity and recovery exercise; no compatible authorized destination has been identified.
- Dispatchable default-branch workflow with externally bound source SHA and config digest; the current workflow is on a candidate branch.
- Engine owner acceptance and separate explicit authorization naming this exact experiment bundle and provider.

No training job was dispatched, no optimizer update was applied to Objective A v4, no private artifact was transferred, and no trained model artifact exists. Until every gate passes, this protocol is preparation evidence only.
