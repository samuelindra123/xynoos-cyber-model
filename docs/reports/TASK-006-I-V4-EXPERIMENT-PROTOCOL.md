# TASK 006-I — Objective A v4 First-Learning Protocol

**State (2026-12-05):** The v4 corpus audit, unchanged-weight baseline, and frozen threshold retain their prior review evidence; the required human row-quality review remains pending. The Objective A v4 envelope remains limited to 8B lineage work and 10B total program work, with separate process, update-attempt, runtime-reservation, and recovery-exhaustion limits. The pre-merge candidate config targets source `2e9be5bc02a0e6edcd0686bf312dfc0c5130ff49`, which contains the v4 CLI admission guard. Its raw SHA-256 is `dbd0d235dc9bef90252a6e630f2ad0d18a8ffff31d2f29019746d6979548ab61`; the equivalent native typed SHA-256 is `7452d48e4d30120204733340f538bcb1fa7327245ae715841012b113fc05c824`. A native non-training probe passed using an equivalent config with absolute data paths; the exact tracked source/config pair still needs clean hosted validation after merge and rebinding to the accepted main SHA. The last separate review failed on a stale pinned source, spoofable workflow context, and run-receipt content binding. The first two have targeted code corrections; receipt-to-private-manifest verification is deferred until an approved adapter exists. Gemini 3.8 Flash High is unavailable in this environment, so no qualifying independent re-review is recorded. Foundation CI run `47404960870` passed only on the earlier head `4ab4eb9`; current remediations have no exact-head run. The owner conditionally authorized the v4 envelope and three workload runs, but policy adoption, exact-head CI, human row review, approved private storage, and external recovery remain pending. No Objective A update or training dispatch has occurred.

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

The candidate protocol values below are bound by the tracked run configuration and candidate bundle. Native non-training validation passed at the attested source revision; it constructed no model and applied no update. For local validation, only the three data-path fields were changed in an ephemeral config so the source checkout remained clean; the raw digest was computed from the exact tracked config. The hosted preflight must verify repository-relative paths and the exact tracked-file digest. This bundle is not owner-accepted or dispatchable. Regenerate it if an accepted merge changes source ancestry, configuration, dataset/tokenizer, or protocol identities.

## Candidate configuration

The candidate schedule performs 14 successful optimizer updates, one microbatch per update. The 15-update-attempt cap counts precharged AdamW update attempts, including a failed update; it does not count process starts. A separate `max_process_attempts=2` allows one initial `run` plus at most one `resume`. The journal increments this process counter durably before model work, and any third process fails closed even if work or runtime remains. The deterministic stream uses the first 14 train rows and `Tail::Pad`, so every short document produces a valid training batch. Each checkpoint records the tail policy and resume validates it. Checkpoints are requested after every update and at finalization. Full validation runs once at update 14. There is no sweep, early stopping, threshold adjustment, checkpoint selection, or follow-up run under this protocol.

| Setting | Candidate value |
|---|---:|
| AdamW beta1 / beta2 / epsilon / weight decay | `0.9 / 0.999 / 1e-8 / 0.01` |
| Linear warmup/decay | total `14`, warmup `0`, peak rate `1e-3`, final rate `1e-4` |
| Gradient clipping | global norm `1.0` |
| Scheduled updates / maximum attempts | `14 / 15` |
| Maximum admitted run/resume processes | `2` total: initial process plus one recovery |
| Consumed-token cap / supervised-token cap | `480 / 480`; planned first-pass supervised use is `95` |
| Training-lineage cumulative-work cap (proposed) | `8,000,000,000` units (raised from `5,900,000,000`; within hard engine 8B cap) |
| Complete program work cap (proposed) | `10,000,000,000` units (covers 8B lineage + init + baseline + scorer) |
| Owned memory / autograd / data allowance | `64 MiB / 64 MiB / 4 MiB` (unchanged hard engine caps) |
| Checkpoint maximum / active runtime / attempt runtime | `16 MiB` / `180 s` (proposed, was `120 s`) / `90 s` |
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
| Training-lineage configured cap (prior / proposed) | bounded single-recovery proposal | 5,900,000,000 / 8,000,000,000 |
| Additional charged work if validation or sidecar publication is interrupted | one full reserved validation pass + retained sidecar precharge | 1,200,065,952 |
| Normal plus update retry and state-absent validation replay | 5,903,882,668 − 2,228,224 + 1,200,065,952 | 7,101,720,396 |
| Lineage headroom under proposed 8B cap | 8,000,000,000 − 7,101,720,396 | 898,279,604 |
| Complete program total (worst-case lineage + 2×init + baseline + scorer) | 7,101,720,396 + 40,236,560 + 900,000,000 + 600,000,000 | 8,641,956,956 |
| Complete program headroom under proposed 10B cap | 10,000,000,000 − 8,641,956,956 | 1,358,043,044 |
| Complete allocated ceilings | 8,000,000,000 lineage + 40,236,560 init + 900,000,000 baseline + 600,000,000 scorer | 9,540,236,560 |
| Program ceiling headroom after all allocated ceilings | 10,000,000,000 − 9,540,236,560 | 459,763,440 |

The new baseline uses `822,524,224` measured units and fits its `900,000,000` allowance. The step-zero scorer uses `509,742,597` bounded work units and `42,538,860` bounded owned-memory bytes, below the `600,000,000` work and `64 MiB` memory limits. Its debug/release elapsed times are reported above. The candidate full training schedule has not been timed because optimizer updates on this experiment dataset are not authorized; its resource admission remains based on deterministic worst-case work reservations and exact stream bounds. Hard engine limits (tensor 64 MiB, autograd 64 MiB / 160M backward work, checkpoint 16 MiB, owned memory 64 MiB, data 4 MiB) remain unchanged.

The native `validate` command and the candidate workflow both check the immutable program-work object. They verify that the lineage ceiling matches the run config; required state-present and state-absent recovery totals fit the lineage cap; the second validation replay exceeds the remaining lineage allowance; and both the exact recovery aggregate and full sum of allocated phase ceilings fit the 10B program cap.

Under the proposed bounded single-recovery contract (`8,000,000,000` lineage ceiling, `10,000,000,000` complete program ceiling, `90 s` per-process cap, `180 s` cumulative runtime cap, and two process attempts):
- **Work admission:** The `8,000,000,000` lineage ceiling admits one interrupted update (`356,640,564`) plus one state-absent validation/sidecar-publication replay (`7,101,720,396` total), leaving `898,279,604` units. Because a second validation replay requires `1,200,065,952 > 898,279,604`, a second interruption fails closed. Including `2×20,118,280` initialization, `900,000,000` baseline, and `600,000,000` scorer, worst-case complete program work is `8,641,956,956` (and cap-based `9,540,236,560`), within the proposed `10,000,000,000` program ceiling.
- **Runtime admission:** `begin_attempt` durably reserves `min(90 s, remaining cumulative runtime)` before model work. A crash charges the outstanding reservation in full; orderly completion records measured runtime and releases the unused reservation. The 180-second cumulative cap admits two worst-case 90-second process slots. The independent two-process limit rejects a third start even after two short orderly processes. These revised experiment-specific limits are provisional and require explicit owner approval before activation or training dispatch. Objective A CLI execution also requires a phase-approved `--admission-record`, an ordered `--run-slot`, and the exact main-branch manual workflow context; the workflow verifies slot history and phase readiness before passing them.

## Remaining gates and disposition

- Independent source/data/threshold review and exact-head Foundation CI are complete for the frozen v4 baseline and threshold; no human dataset review has occurred.
- Owner conditionally authorized engine acceptance and merge, contingent on separate review, defect correction, governance, and exact-head Foundation CI. The hosted validation-only workflow preflight remains unavailable until the candidate workflow is accepted into the default branch.
- Owner conditionally authorized exactly three complete Objective A v4 CPU qualification runs, with all prerequisites and private recovery gates still required. No qualification dispatch is eligible yet.
- Private off-host checkpoint destination and synthetic upload/download integrity and recovery exercise; no compatible authorized destination has been identified.
- Default-branch workflow availability and verified private checkpoint persistence. The candidate workflow's training-enabled path currently fails closed until an approved destination and tested persistence/restore path are configured.
- The v4-only resource envelope and three qualification attempts are conditionally authorized by the owner. The policy remains provisional until independent re-review and exact-head CI pass. The native CLI requires both resource/run flags, the tracked admission record, finite slot, the full Python admission result, and an authenticated in-progress GitHub Actions run for Objective A `run`/`resume` commands.
- Engine owner acceptance and separate explicit authorization naming this exact experiment bundle and provider.

No training job was dispatched, no optimizer update was applied to Objective A v4, no private artifact was transferred, and no trained model artifact exists. Until every gate passes, this protocol is preparation evidence only.
