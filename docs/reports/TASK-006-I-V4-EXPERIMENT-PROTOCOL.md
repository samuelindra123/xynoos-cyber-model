# TASK 006-I — Objective A v4 First-Learning Protocol

**State:** v4 candidate data was revised after independent review found a tag-category shortcut. The deterministic corpus, feature-lookup audit, unchanged-weight baseline, and numeric NLL threshold passed source/data/threshold review at `2d6fcf0`; Foundation CI run [46358614735](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46358614735) passed all 214 checks in debug and release at that head. The docs-only candidate head `d6588a6` passed [run 46358966894](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46358966894). An immutable candidate run bundle is now recorded in [the bundle report](TASK-006-I-V4-EXPERIMENT-BUNDLE.md) and [root-level configuration](../../task006-objective-a-v4-run.json), bound to source `93e1545de3ce5725e48c05f4e740e93c35995d02` and configuration SHA-256 `69508c2313626cbb766ef2f2b77e4c16d00cf834e3542c458e88efed7bf9669d`. Human data/objective review, owner engine acceptance, full workload qualification, private persistence, default-branch workflow availability, and run-specific authorization remain pending. No optimizer update or training dispatch has occurred.

## Objective and evidence boundary

This single bounded pilot asks whether the native XYNOOS Cyber 0.1 candidate can learn a small synthetic integer-parity task. It does not test cybersecurity knowledge, broad reasoning, production language generation, or statistically supported generalization. Validation uses all 12 v4 rows. Public-test payloads are excluded from baseline, scoring, and selection; the split and labels remain visible in Git and are not a hidden holdout. The independent corpus audit reads all payloads for integrity and semantic checks.

## Candidate identities

| Identity | Candidate value |
|---|---|
| Model | `xynoos-cyber-0.1`; native decoder-only Transformer, 914,400 parameters, vocabulary 292, width 96, 8 blocks, 4 heads, FFN 256, context 128 |
| Dataset | Objective A v4; ID `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523`; manifest SHA-256 `83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1` |
| Task index | SHA-256 `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e` |
| Tokenizer | Native train-only BPE, 292 entries; artifact SHA-256 `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73`; fit-record SHA-256 `c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f` |
| Initialization | Native random initialization, seed `107`; no pretrained weights |
| Training prefix | First 14 deterministic training rows: 7 even, 7 odd; template counts 4/4/3/3; digit-length counts 2/4/8; 95 supervised BPE targets |
| Evaluation | All 12 validation payloads; runtime scorer does not open public-test payloads |

The unchanged-weight baseline is seed 107 at optimizer step zero. The previous cohort's baseline is retired because tag-category changes altered training text, the train-only tokenizer, and validation tokenization. Exact-head Foundation CI [46357502301](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46357502301) reproduced the new baseline identically in debug and release: completion NLL `5.743580482139373`, legal-token greedy accuracy `0/12`, full-sequence token-weighted cross-entropy `5.754247577373798` over 195 supervised targets, and padded-stream forward work `802,405,944`. Initialization adds `20,118,280` units, for a measured baseline allowance of `822,524,224`. The baseline control constructs no trainer and performs no update. A synthetic checkpoint scorer control matched each full-sequence reference NLL within `1e-6` and every greedy token exactly.

The predeclared NLL rule is 90% of baseline; the resulting numeric threshold is `5.169222433925436`. It is frozen before any optimizer update. The same exact-head CI measured the step-zero scorer at `509,742,597` bounded work units and `42,538,860` application-owned bytes in both profiles. Checkpoint size was `10,977,899` bytes. Process `VmHWM` was `53,411,840` bytes in debug and `51,945,472` in release. Debug/release CLI elapsed time was `3,098.14 ms` / `527.90 ms`; model-load time was `493.77 ms` / `27.76 ms`. These are hosted software-control measurements, not a full training-runtime qualification or a laptop-specific performance claim.

The candidate protocol values below are bound by the tracked run configuration and candidate bundle. Native non-training validation accepted the exact configuration file at the attested source revision; it constructed no model and applied no update. This bundle is not owner-accepted or dispatchable. Regenerate it if an accepted merge changes source ancestry, configuration, dataset/tokenizer, or protocol identities.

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

1. Mean full-vocabulary NLL for the expected one-token `=even` or `=odd` continuation is at most `5.169222433925436`, 90% of the new unchanged-weight baseline.
2. Native legal-token greedy decoding is correct on at least `11/12` validation examples, at least `5/6` in each held-out template, and at least `5/6` of the three-digit examples. Opposite-label pairs `113`/`116` and `202`/`203` share their two-digit prefix, template, and tag category. The independent audit bounds maximum lookup accuracy at 4/6 on three-digit rows for final-digit-masked features, 10/12 overall for `(template, masked third digit while preserving shorter operands, tag category)`, 9/12 for `(template, middle-digit parity with one-digit input-parity fallback, tag category)`, and 10/12 for the same parity lookup with a constant one-digit fallback. A simpler `(operand // 10, tag category)` lookup reaches 9/12. These diagnostics leave the audited shortcut families below the 11/12 overall gate; the small visible validation set cannot rule out every heuristic or memorization strategy.
3. The final checkpoint binds the accepted source, run configuration, dataset, and tokenizer; it reports 14 completed updates, finite loss and parameter values, changed parameter and AdamW-moment identities, and intact checkpoint integrity. Attempt count may be at most 15 to allow one failed update and recovery.
4. The run respects all runtime, work, memory, token, and checkpoint limits and reports no nonfinite loss or gradient instability.

Full-sequence token-weighted validation cross-entropy is a secondary metric and must be finite; it is not substituted for the predeclared completion NLL. The validation audit also records length-only, leading-digit, positional-digit, digital-root, and tag-aware lookup controls. The 12-row validation sample and thresholds are descriptive controls, not statistical generalization evidence. They are frozen before any training result and may not be changed after dispatch. A failed or inconclusive run is reported without an unauthorized repeat.

## Workload and recovery budget

Work is reserved conservatively by the existing runtime, not extrapolated from throughput. Each one-microbatch update reserves 32 batch-reader units, 100,000,000 ordinary work, 160,000,000 candidate-backward work, 296 parameter units, and 27,434,220 AdamW update units: `287,434,548` per update. Final validation charges 12 forward reservations, 12 batch reads, and the end-of-split lookahead. Each maximum checkpoint publication reserves 16 MiB.

| Component | Calculation | Work units |
|---|---:|---:|
| 14 scheduled updates | 14 × 287,434,548 | 4,024,083,672 |
| Full final validation | 12 × (100,000,000 + 32) + 32 lookahead | 1,200,000,416 |
| Step-zero, 14 update checkpoints, and final reservation | 16 × 16 MiB | 268,435,456 |
| Final-validation state publication | maximum sidecar size | 65,536 |
| Normal training-lineage journal total | sum above, including state publication | 5,492,585,080 |
| One interrupted update and resume allowance | failed update + interrupted checkpoint reservation + two maximum checkpoint reads + resumed final reservation | 354,543,412 |
| Resume metrics-log read after interrupted update | maximum metrics-log bytes | 2,097,152 |
| Finalization resume checkpoint read | 2 × 16 MiB checkpoint size cap | 33,554,432 |
| Finalization resume final-checkpoint reservation | maximum checkpoint publication | 16,777,216 |
| One interrupted finalization recovery I/O | state read + two maximum metrics reads + event republish | 4,325,376 |
| Normal plus one update and state-present finalization recovery |  | 5,903,882,668 |
| Training-lineage configured cap | fixed candidate limit | 5,900,000,000 |
| Amount above cap for state-present recovery | 5,903,882,668 − 5,900,000,000 | 3,882,668 |
| Additional charged work if validation or sidecar publication is interrupted | one full reserved validation pass + retained sidecar precharge | 1,200,065,952 |
| Normal plus update retry and state-absent validation replay | 5,903,882,668 − 2,228,224 + 1,200,065,952 | 7,101,720,396 |
| Amount above the configured lineage cap | 7,101,720,396 − 5,900,000,000 | 1,201,720,396 |

The new baseline uses `822,524,224` measured units and fits its `900,000,000` allowance. The step-zero scorer uses `509,742,597` bounded work units and `42,538,860` bounded owned-memory bytes, below the `600,000,000` work and `64 MiB` memory limits. Its debug/release elapsed times are reported above. The candidate full training schedule has not been timed because optimizer updates on this experiment dataset are not authorized; its resource admission remains based on deterministic worst-case work reservations and exact stream bounds. The `5.9B` training-lineage limit, `900M` baseline allowance, `600M` scorer cap, and existing `8B` program ceiling remain unchanged. The nominal cap-based analytical envelope (not including the state-absent validation replay below) is `5,900,000,000 + 2×20,118,280 + 900,000,000 + 600,000,000 = 7,440,236,560` units, leaving `559,763,440` below the existing `8B` ceiling. This is work admission, not a full provider-time qualification. No accepted engine ceiling is increased.

The `5,903,882,668` envelope covers one interrupted update plus the state-present/event-missing finalization path, including the second resume's checkpoint read and final-checkpoint reservation. It already exceeds the lineage cap by `3,882,668`. It does not cover interruption during validation before the final-validation state is published, including the narrow window after validation returns and its 65,536-unit sidecar precharge is durable but before atomic publication completes. In those cases, prior reservations remain charged, the state is absent, and resume reloads the checkpoint and reruns validation from the first batch. The publication-window precharge is also retained, adding 65,536 units to the failed attempt beyond the full 1,200,000,416-unit validation pass. Replacing state-present-only recovery I/O with the state-absent resume read gives a worst-case lineage total of `7,101,720,396`, exceeding the configured `5.9B` cap by `1,201,720,396`. The broad cap-based envelope including baseline and scoring allowances would require `8,641,956,956`, exceeding the `8B` program ceiling by `641,956,956`. The runtime fails closed when a replay cannot fit; it cannot guarantee successful recovery under the current work limits. A hard crash retains the active-attempt reservation: the first 90-second interruption leaves at most 30 seconds under the 120-second cumulative runtime cap; a second hard interruption in that remainder consumes it and prevents a third resume. Full replay duration remains unqualified. The v4 bundle is therefore not resource-admissible or dispatchable under its current recovery requirement. Do not increase a limit or dispatch under this bundle. The owner must authorize a scoped recovery/configuration change and a new immutable identity before training can proceed.

## Remaining gates and disposition

- Independent source/data/threshold review and exact-head Foundation CI are complete for the frozen v4 baseline and threshold; no human dataset review has occurred.
- Owner acceptance of the source and candidate run bundle; if integration changes source ancestry, regenerate and revalidate the bundle. The hosted validation-only workflow preflight remains unavailable until the candidate workflow is accepted into the default branch.
- Three bounded candidate-provider measurements of the complete training workload, plus deterministic resource/recovery evidence; the actual Objective A v4 optimizer-update rehearsal is not authorized.
- Private off-host checkpoint destination and synthetic upload/download integrity and recovery exercise; no compatible authorized destination has been identified.
- Default-branch workflow availability and verified private checkpoint persistence. The candidate workflow's training-enabled path currently fails closed until an approved destination and tested persistence/restore path are configured.
- Engine owner acceptance and separate explicit authorization naming this exact experiment bundle and provider.

No training job was dispatched, no optimizer update was applied to Objective A v4, no private artifact was transferred, and no trained model artifact exists. Until every gate passes, this protocol is preparation evidence only.
