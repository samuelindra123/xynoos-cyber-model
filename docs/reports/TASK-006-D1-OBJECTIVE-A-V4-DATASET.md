# TASK 006-D1 — Objective A v4 Dataset Audit

**State:** synthetic dataset v3 candidate; independent review of this revision, human quality review, engine acceptance, resource qualification, private recovery, and experiment admission remain pending. No optimizer update was performed.

## Dataset identity

| Artifact | Identity |
|---|---|
| Dataset ID | `2c833b0cd69b40cfce27aa6843da3d378ac37bb1c8a90bacde761c3fc1a8c22c` |
| Manifest SHA-256 | `f9fdae32396173da88070696643d464a20e45a95337d9f4e1aa280c99c2ef103` |
| Task-index SHA-256 | `cd903273ddb7263e15f351b81ec2585efdf8a0bd4de19b5269a02bfb8b4d690f` |
| Document registry SHA-256 | `f55b0dbab29761d91581a935a1edf9473d3ded2750902b9d711f9675544a7c74` |
| Tokenizer artifact SHA-256 | `ec4eb6fbdde8e8a0f7587dc97725ca2c5ad2889f4cc3ace2b21a15a7ee0a6fa7` |
| Tokenizer fit-record SHA-256 | `608232fae592ed7667bdca4730622474fb3ee6c9b9982c230d81889c4428f3aa` |
| Independent audit fixture SHA-256 | `7771cbeba640458618567cb106c813be23b043a013c80b42afd1f0ad3e525c89` |

The source registry SHA-256 is `f78cc27413c589b962a8c253fc111658baa5746a71da167099247b3504e52a99`. The tokenizer has 292 entries, including 32 BPE merges fitted only on the 40 training records. The dataset version and source revision are both `3`.

## Construction and independent checks

The controlled task classifies integers from 0 through 255 as even or odd. The corpus contains 40 training, 12 validation, and 12 public test examples. Four prompt templates are reserved for training, two for validation, and two for test. Each split is balanced by class and by template. Validation and test each contain exactly one example for every combination of decimal operand length (1, 2, or 3 digits) and answer class within each template. The independent audit also balances the parity of the first decimal digit across the two labels for each two- and three-digit validation pair. A classifier using only operand length reaches at most 6/12; one using only first-digit parity reaches at most 8/12. The one-digit examples necessarily expose parity in their first digit, so the 8/12 bound is not chance performance.

The 14-row training prefix used by the candidate schedule is class-balanced 7/7 and includes all four training templates with counts 4, 4, 3, and 3. The first 16 rows contain four rows per template, two examples per class per template, and equal operand-length distributions for both classes within each template. The independent audit verifies these prefix properties as well as the deterministic selection and ordering.

Semantic input groups retain the dataset validator's `sha256-group` split contract. A separately versioned split seed and domain-separated selection hash choose examples within strata defined by decimal length, target, and split; validation additionally selects balanced first-digit-parity strata. The native generator and independent standard-library implementation reconstruct those choices. All tags are unique; tag-category quotas match between classes within each template. The task uses a shared `=` completion delimiter. The audit found no cross-split duplicate semantic input or exact prompt; maximum cross-split character-trigram Jaccard similarity is recorded in the fixture and remains below the fixed 0.82 diagnostic threshold.

All 64 prompt prefixes end on BPE boundaries, and each `=even` or `=odd` continuation is one token (IDs 276 and 277). Payloads contain 4–18 BPE tokens. The native `B=1, T=32` stream retains every row without truncation: supervised targets are 267 train, 191 validation, and 106 test. The label starts inside a token in all examples, so strict label-only training loss is unavailable; the protocol instead scores the one-token class continuation over the complete vocabulary. The unchanged-weight control and native inference scorer both use the same legal-token greedy rule.

The baseline reads task-index metadata that includes public-test labels, but does not open or score public-test payloads. The test split is visible in the public repository and is not an untouched hidden holdout. It is excluded from model selection. The independent audit is automated and AI-authored; no human quality review has occurred.

## Reproducibility and limits

`python3 tools/task006_objective_a_v4.py --check`, `python3 tools/task006_objective_a_v4_audit.py --check`, and `python3 tools/check_repository.py` passed for this revision. The audit fixture is independently recomputed by standard-library code and checks provenance, hashes, split membership, class, length and first-digit-parity balance, tag assignments, template separation, duplicates, tokenizer fitting, token boundaries, shortcut accuracy, and the expected report.

This corpus is a small, project-authored synthetic software control. It can support a narrowly scoped parity-learning pilot after review and admission gates pass. It cannot establish statistical generalization, broad reasoning, cybersecurity knowledge, or production capability. Objective A v3 remains a historical control and is not admitted for rule-learning evaluation.
