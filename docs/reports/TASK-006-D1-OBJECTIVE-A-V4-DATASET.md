# TASK 006-D1 — Objective A v4 Dataset Audit

**State:** Remediated synthetic parity dataset candidate; independent review of this revision, human quality review, resource qualification, and experiment admission remain pending.

## Dataset identity

- Dataset ID: `3ea3b9c344aa16d72098cf0a183417f09f91aaf49d2ec830dbaf5b323033486b`
- Manifest SHA-256: `684b71b41a543b0dd45eae3f87953f39a20982b408aff240d1cdf64d9d36f5e5`
- Tokenizer artifact SHA-256: `654f446377862d9dd003c8551be24dc51c77641077229c072737d7426090da92`
- Tokenizer fit record SHA-256: `c03d6d78a56aca068a34a424bbb130e5ae18e61b70c59342c0811b1386d83221`
- Independent audit fixture SHA-256: `1d18614854491f567001b5138e029596d6347e81f4f5dc484043078e6441957c`
- Unchanged-weight baseline control source: `eb102809cc7f6fe9198e5ec2efce883ee5b2f38b`

## Construction and checks

V4 tests one rule: classify an integer from 0 through 255 as `even` or `odd`. Its 64 project-authored examples split into 40 training, 12 validation, and 12 public test rows. Each split is balanced 50/50 by answer. Every template is also balanced: five examples of each class for each of four training templates, and three examples of each class for each held-out template. Templates are exclusive to their assigned split, while every template uses the same `=` completion delimiter.

The deterministic generator selects unique semantic input groups by a versioned SHA-256 split and assigns examples across templates in round-robin order. Every prefix keeps template counts within one row and keeps each template's answer counts within one. The first 24 training rows contain six examples from each training template, so an early capped run cannot see only a subset of the training syntax.

Each row has one unique printable case tag. Tag categories (lowercase letter, digit, or punctuation) are assigned with domain-separated hashes and equal category quotas for even and odd examples within every template. The audit independently reconstructs the assignment, checks raw and case-folded uniqueness, and verifies category counts. A tag's category therefore does not identify the answer; unique tag values do not repeat across examples. The tags also keep all 64 generation prompts at verified BPE token boundaries, with identical standalone and full-sequence-prefix encodings.

The separate standard-library audit recomputes provenance, hashes, split assignment, task answers and prompt text, class and tag-category balance, prefix ordering, duplicate diagnostics, tokenizer fitting, BPE spans, and the expected fixture. It found no cross-split exact duplicates, semantic input overlap, or pairs at or above the 0.82 character-trigram threshold; the maximum measured similarity was 0.551724. The tokenizer has 292 entries, including 32 BPE merges fitted only on the 40 training records.

Payloads encode to 5–18 BPE tokens. The runtime adds BOS and EOS and emits one padded `B=1, T=32` sample per document. Full-stream supervised target counts are 274 training, 197 validation, and 114 test positions. The Objective A data test verifies train-only tokenizer identity, EOS placement, padding and loss masks, zero dropped tails, all rows yielded, and exact deterministic batch replay. A second test exercises the production CLI stream configuration on the v4 train and validation splits without constructing a trainer or performing an optimizer update; it confirms 40 and 12 nonempty batches respectively.

The label text begins inside a BPE token in all 64 rows because the delimiter and label may merge, so strict label-only training loss is unavailable. However, each complete first continuation (`=even` or `=odd`) is exactly one BPE token, with stable IDs 276 and 277, in all rows. The controlled-task metrics are full-vocabulary next-token negative log likelihood for that completion token and exact class accuracy under the native inference decoder's greedy policy (forbidden-token filtering and lowest-token-ID tie breaking), evaluated at each verified validation prompt. The baseline control asserts that each prompt prefix and completion target match the corresponding production stream positions. Full-sequence token-weighted validation cross-entropy remains a secondary language-modeling metric. None of these metrics demonstrates cybersecurity capability or broad generalization.

## Limits and disposition

This is an AI-authored synthetic software control with one task family, one source, and small held-out splits. The public test is visible in Git, has not been used for model selection, and is not a hidden holdout. The audit and engineering review are automated; no human quality review has occurred.

The dataset supports preparation of a narrow controlled parity-learning experiment after the remaining scientific, resource, persistence, provider, engine acceptance, and run authorization gates pass. It cannot establish statistical generalization, broad reasoning, cybersecurity knowledge, or production capability. V3 remains a historical software control and is not admitted for rule-learning evaluation because of its semantic progression split defect and previously observed public test.

The clean-source, zero-update baseline control used the native Transformer with random initialization seed 107. On all 12 validation prompts, completion-token NLL over all 292 logits was `5.766701540`, native-greedy exact class accuracy was `0/12`, full-sequence token-weighted cross-entropy was `5.754650636`, and measured model forward work was `802,409,448` units. The model's weights were unchanged. The control loads the complete task-index metadata, including public-test labels, reads training payloads to fit the tokenizer, and opens and scores validation payloads. It does not open or score public-test payloads, construct a trainer, or apply an optimizer update. The public test remains visible in Git and is not a hidden holdout. These are reproducible initial metrics, not a training result or an acceptance threshold. No training dispatch or trained artifact was produced.
