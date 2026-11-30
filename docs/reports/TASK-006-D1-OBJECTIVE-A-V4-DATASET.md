# TASK 006-D1 — Objective A v4 Dataset Audit

**State:** remediated synthetic dataset candidate; independent review of the current revision, human quality review, engine acceptance, resource qualification, private recovery, and experiment admission remain pending. No optimizer update was performed.

## Dataset identity

| Artifact | Identity |
|---|---|
| Dataset ID | `d740f2bc9a4d062bb87b982f7fa23f0b5cd65d03227f8863affe76012e19d63c` |
| Manifest SHA-256 | `cd0cac5ab62939cf792d6b7833e17bac91d50faf67855a6f96981429ea790690` |
| Task-index SHA-256 | `544de1ddd0ddb70995d58784e42dabe82dff00a0bcf63f9cd8e0dfc3763ca6bc` |
| Document registry SHA-256 | `b5af95de5fd7b3d6e2a20cca7ef7a4ff9872bd280be33b0b1874b31768d7d27b` |
| Tokenizer artifact SHA-256 | `c642589d438b8802083379f9d9e0a416fcd018b54576f487e68fb31e8cf71ced` |
| Tokenizer fit-record SHA-256 | `8decd11b27554f99c3ccef51c82d0ac4fdbd2e273b8e3f22163f3e63dad80340` |
| Independent audit fixture SHA-256 | `046c9ea675c01b377678b6740e12375dd6fe8c9dbdfd9270d17acdfe55fbb332` |

The source registry SHA-256 is `ac41fa14ca357c81924c3756607397fc4da44ce1e5a158050b9b8fd411fabb9e`. The tokenizer has 292 entries, including 32 BPE merges fitted only on the 40 training records. The dataset version and source revision are both `2`.

## Construction and independent checks

The controlled task classifies integers from 0 through 255 as even or odd. The corpus contains 40 training, 12 validation, and 12 public test examples. Four prompt templates are reserved for training, two for validation, and two for test. Each split is balanced by class and by template. Validation and test each contain exactly one example for every combination of decimal operand length (1, 2, or 3 digits) and answer class within each template. A length-only classifier therefore reaches at most 6/12 validation accuracy.

The 14-row training prefix used by the candidate schedule is class-balanced 7/7 and includes all four training templates with counts 4, 4, 3, and 3. The first 16 rows contain four rows per template, two examples per class per template, and equal operand-length distributions for both classes within each template. The independent audit verifies these prefix properties as well as the deterministic selection and ordering.

Semantic input groups retain the dataset validator's `sha256-group` split contract. A separately versioned seed and a domain-separated selection hash choose examples within strata defined by decimal length, target, and split. The native and independent standard-library implementations reconstruct the split and selection. All tags are unique; tag-category quotas match between classes within each template. The task uses a shared `=` completion delimiter. The audit found no cross-split duplicate semantic input or exact prompt; maximum cross-split character-trigram Jaccard similarity was 0.535714, below the fixed 0.82 diagnostic threshold.

All 64 prompt prefixes end on BPE boundaries, and each `=even` or `=odd` continuation is one token (IDs 276 and 277). Payloads contain 4–18 BPE tokens. The native `B=1, T=32` stream retains every row without truncation: supervised targets are 263 train, 192 validation, and 103 test. The label starts inside a token in all examples, so strict label-only training loss is unavailable; the protocol instead scores the one-token class continuation over the complete vocabulary. The unchanged-weight control and native inference scorer both use the same legal-token greedy rule.

The baseline reads task-index metadata that includes public-test labels, but does not open or score public-test payloads. The test split is visible in the public repository and is not an untouched hidden holdout. It is excluded from model selection. The independent audit is automated and AI-authored; no human quality review has occurred.

## Reproducibility and limits

`python3 tools/task006_objective_a_v4.py --check`, `python3 tools/task006_objective_a_v4_audit.py --check`, and `python3 tools/check_repository.py` passed for this revision. The audit fixture is independently recomputed by standard-library code and checks provenance, hashes, split membership, class and length balance, tag assignments, template separation, duplicates, tokenizer fitting, token boundaries, and the expected report.

This corpus is a small, project-authored synthetic software control. It can support a narrowly scoped parity-learning pilot after review and admission gates pass. It cannot establish statistical generalization, broad reasoning, cybersecurity knowledge, or production capability. Objective A v3 remains a historical control and is not admitted for rule-learning evaluation.
