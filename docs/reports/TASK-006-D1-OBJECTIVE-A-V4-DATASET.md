# TASK 006-D1 — Objective A v4 Dataset Audit

**State:** synthetic dataset v4 candidate. Its corpus integrity, leakage, source/data, and threshold review passed; the independent review was recorded at `2d6fcf0` with exact-head Foundation CI [46358614735](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46358614735). Human quality review and owner acceptance, engine acceptance, full workload qualification, private recovery, and experiment admission remain pending. No optimizer update was performed.

## Dataset identity

| Artifact | Identity |
|---|---|
| Dataset ID | `c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523` |
| Manifest SHA-256 | `83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1` |
| Task-index SHA-256 | `5e26769e4907e0029e7b4566db77095a2ae5bce447f28eba0460dce9e948f29e` |
| Document registry SHA-256 | `c81681bcfc0e54bafd98620396d28939b60dd2b923fcf6bdfa78d278e04a7bde` |
| Tokenizer artifact SHA-256 | `b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73` |
| Tokenizer fit-record SHA-256 | `c8fd7f73db88d939434515945ac6cae7088a1fc2cac41d2873fcad3256a7077f` |
| Independent audit fixture SHA-256 | `c72729e9e4cfd49ec33d3891c57a45f702ad10d4729636a7ae7e05e5b39b3742` |

The corpus contains 40 training, 12 validation, and 12 public-test records. The native tokenizer has 292 entries and 32 merges fitted only on the training split. Dataset and source revision are both `4`. The native manifest validator's SHA-256 group split contract is preserved; deterministic, domain-separated selection and feature quotas choose examples within each split.

## Construction and independent checks

The task classifies integers from 0 through 255 as even or odd. Training templates 0–3, validation templates 4–5, and public-test templates 6–7 are disjoint. Both held-out splits contain six rows per template and are balanced by label. Validation has two one-digit, four two-digit, and six three-digit inputs; by digit length, it has one even and one odd one-digit input, two per class at two digits, and three per class at three digits. Its per-template class/length quotas are fixed in the native generator and independently reproduced by the standard-library audit.

The first 14 deterministic training records contain seven examples per class, template counts 4/4/3/3, digit-length counts 2/4/8, and 95 supervised BPE targets. For each class, its four three-digit examples cover all four combinations of middle-digit parity and digital-root parity relative to the label. This prevents those single-feature rules from fitting the training prefix exactly. Two-digit prefix rows also include matching and mismatching digital-root controls.

The validation cohort includes opposite-label three-digit pairs sharing the same two-digit prefix (`113`/`116` in template 4 and `202`/`203` in template 5). Each pair shares its tag category, so a validation-fit lookup that masks the final operand digit and uses tag category reaches at most 4/6 on the three-digit rows. The independent audit measures maximum lookup accuracies of 10/12 for `(template, masked third digit while preserving shorter operands, tag category)`, 9/12 for `(template, middle-digit parity with one-digit input-parity fallback, tag category)`, and 10/12 for the same parity lookup with a constant one-digit fallback. A simpler `(operand // 10, tag category)` lookup reaches 9/12. These remain below the predeclared overall threshold of 11/12; the pilot also requires 5/6 per held-out template and 5/6 on three-digit examples. The audit separately bounds length-only, leading-digit parity, positional-digit, and digital-root rules. These are finite diagnostics over this authored dataset, not proof against every heuristic or memorization strategy.

Each of the 64 answers appears once after its input, all generation prompt prefixes end on BPE boundaries, and each `=even` or `=odd` continuation is one token (IDs 276 and 277). Payloads contain 4–18 BPE tokens. With the production native `B=1, T=32` padded stream, every record is retained without truncation; supervised targets total 268 train, 195 validation, and 105 public test. All answer starts fall inside a BPE token, so strict answer-only loss is unavailable. The controlled scorer measures the one-token class continuation over the complete vocabulary; full-sequence token-weighted validation cross-entropy is reported separately.

The runtime baseline and scorer read validation payloads only; task-index metadata includes public-test labels. The independent corpus integrity audit reads every payload to reproduce hashes, boundaries, and semantic checks. The public-test payloads are in Git and are neither secret nor an untouched holdout; they are excluded from model selection. Data are project-authored synthetic examples and have not received human quality review.

## Reproducibility and limits

The generator, independent audit, tokenizer oracle, and repository checker are deterministic and bounded. The audit checks artifact provenance and hashes, native split membership, class and digit-length quotas, the first-14 training prefix feature coverage, template separation, duplicate and semantic-input overlap, tokenizer fitting and boundaries, shortcut controls, and the expected report. The accepted v3 audit remains historical; v4 supersedes it as the current candidate but is not yet admitted for training.

This small authored corpus can support a narrow parity-learning engineering control after all review and admission gates pass. It cannot establish statistical generalization, broad reasoning, cybersecurity knowledge, or production capability. No external corpus was acquired and no training update or test-based selection occurred.
