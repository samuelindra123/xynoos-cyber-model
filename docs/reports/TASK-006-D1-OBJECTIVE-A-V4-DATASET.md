# TASK 006-D1 — Objective A v4 Dataset Audit

**State:** synthetic dataset v4 candidate. Independent review of this revision, human quality review, engine acceptance, resource qualification, private recovery, and experiment admission remain pending. No optimizer update was performed.

## Dataset identity

| Artifact | Identity |
|---|---|
| Dataset ID | `b0f2e2aa5662dd10328faf3e5bf3d4960907196e2294bf99d7b5e92907b2b058` |
| Manifest SHA-256 | `32cc2302c875906e333f62e707098e7d54038ff36fd370add59acf093453ef2c` |
| Task-index SHA-256 | `48dc56a36adb3a5f40ca24a48db1657048e69e34f966ebeb457830c6acc07dd9` |
| Document registry SHA-256 | `3371c26a335452cfe243f557d28eaaad556ab30c1aaff36a92005d2f27d9caa5` |
| Tokenizer artifact SHA-256 | `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73` |
| Tokenizer fit-record SHA-256 | `8c629e54b128c189071086f99ed64924d2a5c7c0a1890f5a1a1b5d8c1fd47f71` |
| Independent audit fixture SHA-256 | `4d70cba87b345f859c20ddc8257a19d0ae43a29300aa6854269d867079083e15` |

The corpus contains 40 training, 12 validation, and 12 public-test records. The native tokenizer has 292 entries and 32 merges fitted only on the training split. Dataset and source revision are both `4`. The native manifest validator's SHA-256 group split contract is preserved; deterministic, domain-separated selection and feature quotas choose examples within each split.

## Construction and independent checks

The task classifies integers from 0 through 255 as even or odd. Training templates 0–3, validation templates 4–5, and public-test templates 6–7 are disjoint. Both held-out splits contain six rows per template and are balanced by label. Validation has two one-digit, four two-digit, and six three-digit inputs, with three examples per class at each digit length overall. Its per-template class/length quotas are fixed in the native generator and independently reproduced by the standard-library audit.

The first 14 deterministic training records contain seven examples per class, template counts 4/4/3/3, digit-length counts 2/4/8, and 95 supervised BPE targets. For each class, its four three-digit examples cover all four combinations of middle-digit parity and digital-root parity relative to the label. This prevents those single-feature rules from fitting the training prefix exactly. Two-digit prefix rows also include matching and mismatching digital-root controls.

The audit computes these validation shortcut ceilings: length only 6/12, first-digit parity 6/12, second-digit parity with first-digit fallback on one-digit inputs 9/12, second-digit parity inverted for three-digit inputs 9/12, and digital-root parity 7/12. The middle-digit parity rule is correct on 3/6 three-digit examples. The predeclared pilot accuracy threshold of 10/12 therefore excludes each listed simple shortcut by itself. These controls are finite diagnostics over this authored dataset, not proof against every heuristic or memorization strategy.

Each of the 64 answers appears once after its input, all generation prompt prefixes end on BPE boundaries, and each `=even` or `=odd` continuation is one token (IDs 276 and 277). Payloads contain 4–18 BPE tokens. With the production native `B=1, T=32` padded stream, every record is retained without truncation; supervised targets total 268 train, 194 validation, and 105 public test. All answer starts fall inside a BPE token, so strict answer-only loss is unavailable. The controlled scorer measures the one-token class continuation over the complete vocabulary; full-sequence token-weighted validation cross-entropy is reported separately.

The runtime baseline and scorer read validation payloads only; task-index metadata includes public-test labels. The independent corpus integrity audit reads every payload to reproduce hashes, boundaries, and semantic checks. The public-test payloads are in Git and are neither secret nor an untouched holdout; they are excluded from model selection. Data are project-authored synthetic examples and have not received human quality review.

## Reproducibility and limits

The generator, independent audit, tokenizer oracle, and repository checker are deterministic and bounded. The audit checks artifact provenance and hashes, native split membership, class and digit-length quotas, the first-14 training prefix feature coverage, template separation, duplicate and semantic-input overlap, tokenizer fitting and boundaries, shortcut controls, and the expected report. The accepted v3 audit remains historical; v4 supersedes it as the current candidate but is not yet admitted for training.

This small authored corpus can support a narrow parity-learning engineering control after all review and admission gates pass. It cannot establish statistical generalization, broad reasoning, cybersecurity knowledge, or production capability. No external corpus was acquired and no training update or test-based selection occurred.
