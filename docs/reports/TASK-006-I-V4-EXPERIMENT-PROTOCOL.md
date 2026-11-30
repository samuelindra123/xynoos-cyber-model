# TASK 006-I — Objective A v4 First-Learning Protocol

**State:** corrected protocol candidate; independent review, exact hosted workload qualification, private recovery, engine owner acceptance, and run-specific authorization remain pending. No optimizer update or training dispatch has occurred.

## Objective and evidence boundary

This single bounded pilot asks whether the native XYNOOS Cyber 0.1 candidate can learn a small synthetic parity task. It does not test cybersecurity knowledge, broad reasoning, production language generation, or statistically supported generalization. The public test split is visible in Git and is not a hidden holdout. It is excluded from model selection; the runtime reads its labels from task-index metadata but does not open its payloads.

## Immutable scientific identities

| Identity | Candidate value |
|---|---|
| Model | `xynoos-cyber-0.1`; native decoder-only Transformer, 914,400 parameters, vocabulary 292, width 96, 8 blocks, 4 heads, FFN 256, context 128 |
| Dataset | Objective A v4 v3, ID `2c833b0cd69b40cfce27aa6843da3d378ac37bb1c8a90bacde761c3fc1a8c22c`; manifest SHA-256 `f9fdae32396173da88070696643d464a20e45a95337d9f4e1aa280c99c2ef103` |
| Task index | SHA-256 `cd903273ddb7263e15f351b81ec2585efdf8a0bd4de19b5269a02bfb8b4d690f` |
| Tokenizer | Native train-only BPE, 292 entries; artifact SHA-256 `ec4eb6fbdde8e8a0f7587dc97725ca2c5ad2889f4cc3ace2b21a15a7ee0a6fa7`; fit-record SHA-256 `608232fae592ed7667bdca4730622474fb3ee6c9b9982c230d81889c4428f3aa` |
| Initialization | Native random initialization, seed `107`; no pretrained weights |
| Training prefix | First 14 deterministic training rows: 7 even, 7 odd; template counts 4/4/3/3; 73 supervised BPE targets |
| Evaluation | All 12 validation payloads; no test-payload reads, test scoring, or test-based selection |

The unchanged-weight v3 baseline must be regenerated on the exact candidate source. The prior v2 baseline is historical and is not used to set v3 thresholds. The baseline control checks all validation rows, full-vocabulary class-completion NLL, native legal-token greedy accuracy, full-sequence token-weighted cross-entropy, and forward work against the production `B=1, T=32` stream without constructing a trainer. The candidate scorer control compares every row's NLL and greedy token to that full-sequence reference.

## Frozen candidate configuration

The candidate schedule performs 14 successful optimizer updates, one microbatch per update. The hard attempt cap is 15 so one interrupted in-flight update can be retried on resume; the scheduler still ends after update 14. The deterministic train stream does not repeat or sample beyond its first 14 rows. Checkpoints are requested after every update and at finalization. This bounds lost work to one update if interruption occurs before publication. Full validation runs once at update 14; there is no sweep, early stopping, threshold adjustment, checkpoint selection, or follow-up run under this protocol.

| Setting | Candidate value |
|---|---:|
| AdamW beta1 / beta2 / epsilon / weight decay | `0.9 / 0.999 / 1e-8 / 0.01` |
| Linear warmup/decay | total `14`, warmup `0`, peak rate `1e-3`, final rate `1e-4` |
| Gradient clipping | global norm `1.0` |
| Scheduled updates / maximum attempts | `14 / 15` |
| Consumed-token cap / supervised-token cap | `480 / 480` (15 attempts × 32 positions; planned first-pass use is 73 each) |
| Training-lineage cumulative-work cap | `5,900,000,000` units |
| Owned memory / autograd / data allowance | `64 MiB / 64 MiB / 4 MiB` |
| Checkpoint maximum / active runtime / attempt runtime | `16 MiB / 120 s / 90 s` |
| Checkpoint / validation cadence | every `1` update / final update `14` only |
| Baseline and validation scorer cap | `1,100,000,000` inference work units, `64 MiB`, `90 s` |

The source commit SHA, raw configuration-file SHA-256, and canonical run-configuration digest must be bound after the implementation source commit is frozen. The repository candidate config must be committed after that source revision so neither digest depends on the commit that contains itself.

## Predeclared learning acceptance rule

The final checkpoint succeeds only if every condition below passes:

1. Mean full-vocabulary NLL for the expected one-token `=even` or `=odd` continuation is at most `5.181253836758498`, exactly 90% of the unchanged-weight baseline above.
2. Native legal-token greedy decoding is correct on at least `9/12` validation examples and at least `4/6` examples in each of the two held-out validation templates.
3. The final checkpoint binds the accepted source, run configuration, dataset, and tokenizer; it reports 14 completed optimizer updates, finite loss and parameter values, changed parameter and AdamW-moment identities, and intact checkpoint integrity. Attempt count may be at most 15 to allow one failed update and recovery.
4. Runtime, work, memory, token, and checkpoint limits are respected; no nonfinite loss or gradient instability is reported.

Full-sequence token-weighted validation cross-entropy is secondary and must be finite. Validation limits a length-only shortcut to 6/12 and a first-decimal-digit-parity-only shortcut to 8/12; one-digit examples necessarily reveal parity in their first digit. Both validation templates are unseen during training. These thresholds are descriptive acceptance criteria for one small authored control, not evidence of broad generalization. They are frozen before any training result and may not be changed after dispatch. A failed or inconclusive run is reported without an unauthorized repeat.

## Workload and recovery budget

Training work is reserved conservatively by the existing runtime, not inferred from throughput. Each one-microbatch update reserves 32 units for reading, 100,000,000 ordinary work, 160,000,000 candidate-backward work, 296 parameter units, and 27,434,220 AdamW update units: `287,434,548` per update. Final validation charges 12 forward reservations, 12 batch reads, and the 13th end-of-split lookahead. Each maximum checkpoint publication reserves 16 MiB.

| Component | Calculation | Work units |
|---|---:|---:|
| 14 scheduled updates | 14 × 287,434,548 | 4,024,083,672 |
| Full final validation | 12 × (100,000,000 + 32) + 32 lookahead | 1,200,000,416 |
| Step-zero, every one of 14 update checkpoints, and final reservation | 16 × 16 MiB | 268,435,456 |
| Normal training-lineage journal total | sum above | 5,492,519,544 |
| One interrupted update and resume allowance | failed update + interrupted periodic checkpoint reservation + two maximum-size checkpoint reads + resumed final reservation | 354,543,412 |
| Normal plus one recovery journal workload |  | 5,847,062,956 |
| Training-lineage configured cap | fixed experiment limit | 5,900,000,000 |

The v2 baseline's measured work is not carried forward: v3 tokenizer identity and all measured controls must be recalculated. One initial trainer construction and one resume reconstruction each add at most `20,118,280` initialization units outside the journal. The native scorer has a separate `1,100,000,000` cap that includes checkpoint loading, tokenizer identity, initialization, native forward passes, and a deterministic bound for its four CLI tokenization passes per validation row. A conservative upper bound using the 5.9B training cap, both trainer initializations, 1.1B baseline allowance, and 1.1B scorer allowance totals `8,140,236,560`, exceeding the current 8B program ceiling. The v3 run bundle is therefore not yet resource-admitted; exact baseline and scorer work must be reconciled before an owner decision. No accepted ceiling is increased here.

The journal arithmetic leaves `52,937,044` units below the 5.9B lineage cap for one bounded replay. It does not guarantee replay completion: a process interruption retains the first attempt's full 90-second runtime reservation, leaving at most 30 seconds under the 120-second cumulative cap. Resume must fail closed if its next attempt cannot fit. This does not establish exact hosted wall time, RSS, peak owned memory, cancellation, or resumed duration. Exact-provider repetitions perform optimizer updates on this experiment dataset and remain unauthorized; they are not run as software tests.

## Remaining gates and disposition

- Independent review of the current dataset, native scorer, frozen threshold, and work arithmetic; no human quality review has occurred.
- Exact clean source SHA, immutable config bytes/digest, dataset/tokenizer bindings, and run-bundle attestation.
- Three bounded candidate-provider workload repetitions with runtime and resource evidence; not authorized/performed.
- Private off-host checkpoint destination and synthetic upload/download integrity and recovery exercise; no compatible authorized destination has been identified.
- Dispatchable default-branch workflow with externally bound source SHA and config digest; the current workflow file is candidate-branch-only and cannot yet be dispatched normally.
- Engine owner acceptance and a separate explicit authorization naming this exact experiment bundle and provider.

No training job was dispatched, no optimizer update was applied to Objective A v4, no private artifact was transferred, and no trained model artifact exists. Until all gates pass, this protocol is preparation evidence only.
