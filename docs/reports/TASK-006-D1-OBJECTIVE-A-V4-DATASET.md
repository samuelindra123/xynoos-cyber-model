# TASK 006-D1 — Objective A v4 Dataset Audit

**State:** synthetic dataset v4 candidate. Independent review of this revision, human quality review, engine acceptance, resource qualification, private recovery, and experiment admission remain pending. No optimizer update was performed.

## Dataset identity

| Artifact | Identity |
|---|---|
| Dataset ID | `aae9a065414a2be90e3e3a86d9e6aab1e3529fc47e89c0fd28cb5cb3eef4ceef` |
| Manifest SHA-256 | `3751e389b00058805fc02a95584363cc568ed23cfd0c9012e235487f139d18de` |
| Task-index SHA-256 | `bfe520b0d0193fb3022818e75cc039bce9404f946ced094e0a6186de24db68d7` |
| Document registry SHA-256 | `94a5af6e9ea642cd3abaf772e8f5dbb0b55be5f92e87af421381f097a1dbd272` |
| Tokenizer artifact SHA-256 | `cb94d8aaa907953d7adb8df4afafade2f832a0733ba36d01e2bfd7c4f08feffb` |
| Tokenizer fit-record SHA-256 | `d536bf1af64dcbba4f1f741e4a634ef718f5b709309a641bdc319db4d04f5f28` |
| Independent audit fixture SHA-256 | `1b86b18a007b21673b74bda6e369a136dc084034f536ebf476e96d500aad40c8` |

The corpus contains 40 training, 12 validation, and 12 public-test records. The native tokenizer has 292 entries and 32 merges fitted only on the training split. Dataset and source revision are both `4`. The native manifest validator's SHA-256 group split contract is preserved; deterministic, domain-separated selection and feature quotas choose examples within each split.

## Construction and independent checks

The task classifies integers from 0 through 255 as even or odd. Training templates 0–3, validation templates 4–5, and public-test templates 6–7 are disjoint. Both held-out splits contain six rows per template and are balanced by label. Validation has two one-digit, four two-digit, and six three-digit inputs; by digit length, it has one even and one odd one-digit input, two per class at two digits, and three per class at three digits. Its per-template class/length quotas are fixed in the native generator and independently reproduced by the standard-library audit.

The first 14 deterministic training records contain seven examples per class, template counts 4/4/3/3, digit-length counts 2/4/8, and 95 supervised BPE targets. For each class, its four three-digit examples cover all four combinations of middle-digit parity and digital-root parity relative to the label. This prevents those single-feature rules from fitting the training prefix exactly. Two-digit prefix rows also include matching and mismatching digital-root controls.

The validation cohort includes opposite-label three-digit pairs sharing the same two-digit prefix (`113`/`116` in template 4 and `202`/`203` in template 5). A classifier using only the two-digit prefix can score at most 4/6 on the three-digit examples and 10/12 overall even if it classifies every shorter input correctly. The predeclared pilot threshold is at least 11/12 overall, at least 5/6 for each held-out template, and at least 5/6 on three-digit examples. The audit also bounds length only, leading-digit parity, positional-digit, and digital-root rules. These controls are finite diagnostics over this authored dataset, not proof against every heuristic or memorization strategy.

Each of the 64 answers appears once after its input, all generation prompt prefixes end on BPE boundaries, and each `=even` or `=odd` continuation is one token (IDs 276 and 277). Payloads contain 4–18 BPE tokens. With the production native `B=1, T=32` padded stream, every record is retained without truncation; supervised targets total 268 train, 196 validation, and 105 public test. All answer starts fall inside a BPE token, so strict answer-only loss is unavailable. The controlled scorer measures the one-token class continuation over the complete vocabulary; full-sequence token-weighted validation cross-entropy is reported separately.

The runtime baseline and scorer read validation payloads only; task-index metadata includes public-test labels. The independent corpus integrity audit reads every payload to reproduce hashes, boundaries, and semantic checks. The public-test payloads are in Git and are neither secret nor an untouched holdout; they are excluded from model selection. Data are project-authored synthetic examples and have not received human quality review.

## Reproducibility and limits

The generator, independent audit, tokenizer oracle, and repository checker are deterministic and bounded. The audit checks artifact provenance and hashes, native split membership, class and digit-length quotas, the first-14 training prefix feature coverage, template separation, duplicate and semantic-input overlap, tokenizer fitting and boundaries, shortcut controls, and the expected report. The accepted v3 audit remains historical; v4 supersedes it as the current candidate but is not yet admitted for training.

This small authored corpus can support a narrow parity-learning engineering control after all review and admission gates pass. It cannot establish statistical generalization, broad reasoning, cybersecurity knowledge, or production capability. No external corpus was acquired and no training update or test-based selection occurred.
