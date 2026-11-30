# TASK 006-I — Objective A v4 First-Learning Protocol

**State:** corrected protocol candidate; independent review, exact hosted workload qualification, private recovery, engine owner acceptance, and run-specific authorization remain pending. No optimizer update or training dispatch has occurred.

## Objective and evidence boundary

This single bounded pilot asks whether the native XYNOOS Cyber 0.1 candidate can learn a small synthetic parity task. It does not test cybersecurity knowledge, broad reasoning, production language generation, or statistically supported generalization. The public test split is visible in Git and is not a hidden holdout. It is excluded from model selection; the runtime reads its labels from task-index metadata but does not open its payloads.

## Immutable scientific identities

| Identity | Candidate value |
|---|---|
| Model | `xynoos-cyber-0.1`; native decoder-only Transformer, 914,400 parameters, vocabulary 292, width 96, 8 blocks, 4 heads, FFN 256, context 128 |
| Dataset | Objective A v4 v2, ID `d740f2bc9a4d062bb87b982f7fa23f0b5cd65d03227f8863affe76012e19d63c`; manifest SHA-256 `cd0cac5ab62939cf792d6b7833e17bac91d50faf67855a6f96981429ea790690` |
| Task index | SHA-256 `544de1ddd0ddb70995d58784e42dabe82dff00a0bcf63f9cd8e0dfc3763ca6bc` |
| Tokenizer | Native train-only BPE, 292 entries; artifact SHA-256 `c642589d438b8802083379f9d9e0a416fcd018b54576f487e68fb31e8cf71ced`; fit-record SHA-256 `8decd11b27554f99c3ccef51c82d0ac4fdbd2e273b8e3f22163f3e63dad80340` |
| Initialization | Native random initialization, seed `107`; no pretrained weights |
| Training prefix | First 14 deterministic training rows: 7 even, 7 odd; template counts 4/4/3/3; 73 supervised BPE targets |
| Evaluation | All 12 validation payloads; no test-payload reads, test scoring, or test-based selection |

The unchanged-weight baseline is seed 107, optimizer step zero. On all 12 validation rows, full-vocabulary class-completion NLL is `5.756948707509442`, native legal-token greedy class accuracy is `0/12`, and full-sequence token-weighted cross-entropy is `5.731623746454716`. Its measured 12-batch forward work is `802,400,688` units. The baseline stream control asserts the prompt and completion positions against the production `B=1, T=32` stream and does not construct a trainer.

## Frozen candidate configuration

The candidate schedule performs 14 successful optimizer updates, one microbatch per update. The hard attempt cap is 15 so one interrupted in-flight update can be retried on resume; the scheduler still ends after update 14. The deterministic train stream does not repeat or sample beyond its first 14 rows. Checkpoints are requested every 4 updates and at finalization. Full validation runs once at update 14; there is no sweep, early stopping, threshold adjustment, checkpoint selection, or follow-up run under this protocol.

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
| Checkpoint / validation cadence | every `4` updates / final update `14` only |
| Baseline and validation scorer cap | `1,100,000,000` inference work units, `64 MiB`, `90 s` |

The source commit SHA, raw configuration-file SHA-256, and canonical run-configuration digest must be bound after the implementation source commit is frozen. The repository candidate config must be committed after that source revision so neither digest depends on the commit that contains itself.

## Predeclared learning acceptance rule

The final checkpoint succeeds only if every condition below passes:

1. Mean full-vocabulary NLL for the expected one-token `=even` or `=odd` continuation is at most `5.181253836758498`, exactly 90% of the unchanged-weight baseline above.
2. Native legal-token greedy decoding is correct on at least `9/12` validation examples and at least `4/6` examples in each of the two held-out validation templates.
3. The final checkpoint binds the accepted source, run configuration, dataset, and tokenizer; it reports 14 completed optimizer updates, finite loss and parameter values, changed parameter and AdamW-moment identities, and intact checkpoint integrity. Attempt count may be at most 15 to allow one failed update and recovery.
4. Runtime, work, memory, token, and checkpoint limits are respected; no nonfinite loss or gradient instability is reported.

Full-sequence token-weighted validation cross-entropy is secondary and must be finite. The balanced validation digit-length strata limit a length-only shortcut to 6/12. Both validation templates are unseen during training. These thresholds are descriptive acceptance criteria for one small authored control, not evidence of broad generalization. They are frozen before any training result and may not be changed after dispatch. A failed or inconclusive run is reported without an unauthorized repeat.

## Workload and recovery budget

Training work is reserved conservatively by the existing runtime, not inferred from throughput. Each one-microbatch update reserves 32 units for reading, 100,000,000 ordinary work, 160,000,000 candidate-backward work, 296 parameter units, and 27,434,220 AdamW update units: `287,434,548` per update. Final validation charges 12 forward reservations, 12 batch reads, and the 13th end-of-split lookahead. Each maximum checkpoint publication reserves 16 MiB.

| Component | Calculation | Work units |
|---|---:|---:|
| 14 scheduled updates | 14 × 287,434,548 | 4,024,083,672 |
| Full final validation | 12 × (100,000,000 + 32) + 32 lookahead | 1,200,000,416 |
| Step-zero, periodic at 4/8/12, and final checkpoint charges | 5 × 16 MiB | 83,886,080 |
| Normal training-lineage journal total | sum above | 5,307,970,168 |
| One interrupted update and resume journal allowance | failed attempt + 2 checkpoint reads + next attempt's final-checkpoint reservation | 337,766,196 |
| Normal plus one recovery journal workload |  | 5,645,736,364 |
| Training-lineage configured cap | fixed experiment limit | 5,900,000,000 |

The separately measured baseline uses 20,118,280 initialization work plus 802,400,688 validation forward work, or `822,518,968` units. One initial trainer construction and one resume reconstruction each add at most the measured `20,118,280` initialization units outside the journal. The native scorer has a separate `1,100,000,000` cap that includes checkpoint loading, tokenizer identity, initialization, and forward passes. Summing the conservative training cap, both trainer initializations, baseline, and scorer cap gives `7,862,755,528` units, leaving `137,244,472` under the 8-billion program ceiling. Dataset/config reads are bounded separately (16 KiB config, 4 MiB data allowance, 64 KiB task-index, 8 MiB tokenizer identity allowance); those I/O bytes are not journal work charges.

This is an analytical admission calculation plus a zero-update baseline measurement, not a full-run qualification. It does not establish exact hosted wall time, RSS, peak owned memory, checkpoint timing under the candidate provider, cancellation, or resumed end-to-end duration. The configured 120-second/90-second limits remain unqualified until bounded exact-provider repetitions are authorized. Since those repetitions perform optimizer updates on this experiment dataset, they are not run as software tests.

## Remaining gates and disposition

- Independent review of the current dataset, native scorer, frozen threshold, and work arithmetic; no human quality review has occurred.
- Exact clean source SHA, immutable config bytes/digest, dataset/tokenizer bindings, and run-bundle attestation.
- Three bounded candidate-provider workload repetitions with runtime and resource evidence; not authorized/performed.
- Private off-host checkpoint destination and synthetic upload/download integrity and recovery exercise; no compatible authorized destination has been identified.
- Dispatchable default-branch workflow with externally bound source SHA and config digest; the current workflow file is candidate-branch-only and cannot yet be dispatched normally.
- Engine owner acceptance and a separate explicit authorization naming this exact experiment bundle and provider.

No training job was dispatched, no optimizer update was applied to Objective A v4, no private artifact was transferred, and no trained model artifact exists. Until all gates pass, this protocol is preparation evidence only.
