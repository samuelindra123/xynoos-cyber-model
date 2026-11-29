# TASK 006-D1 — Objective A v4 Dataset Audit

**State:** Synthetic parity dataset candidate prepared; independent review, human quality review, and experiment admission remain pending.

## Dataset identity

- Dataset ID: `163ea2b964cf8624b392639e5afa7de53532eefd6420d2d84e5d85df6fb1307b`
- Manifest SHA-256: `de5cc988439cca5889cb26df53f56f7f77fc07f6d327308b53eff894961b6e16`
- Tokenizer artifact SHA-256: `5c40bba8717ed999d5f261ceba11422c54c6f482384591c54054d045a0fae82f`
- Tokenizer fit record SHA-256: `f04b80eef16ea9c7fd8b5521f4bb9d61032bf0767eae63aa359c44a3c1e61026`
- Independent audit fixture SHA-256: `1884d51ba10506d60394fdd3b421d9e8463a2038b6dfcc15a8fe89edbae963a2`

## Construction and checks

V4 narrows the first learning question to one rule: classify an integer from 0 through 255 as `even` or `odd`. The 64 selected rows are split into 40 training, 12 validation, and 12 public test examples. Every split is balanced 50/50 by answer. Training uses four exclusive prompt templates, with five examples per answer in each template. Validation and test each use two other templates, with three examples per answer in each template. Input values and prompt templates do not cross splits.

Input groups are assigned by the versioned SHA-256 group split and selected in stable group-hash order. The generator is deterministic. A separate standard-library audit recomputes provenance, payload and manifest hashes, unique semantic input groups, exact prompt text and parity answers, split assignments, template reservations, class balance, duplicate diagnostics, tokenizer fitting, BPE spans, and the expected audit fixture. It found zero cross-split exact duplicates, zero input overlap, and zero pairs at or above the 0.82 character-trigram threshold; the maximum measured Jaccard score was 0.592593.

Each example includes a deterministic one-character case tag assigned by input-group hash order. The tag is unique in the 64-row corpus and is not derived from the parity label. It makes the answer delimiter boundary-safe: all 64 generation prompts end at a BPE token boundary, and independently tokenizing each prompt produces the same tokens as the full-sequence prefix. The completion starts with the template delimiter followed by the class label, such as `=even`. This allows an inference prompt to end before the delimiter without duplicating tokenizer bytes.

The tokenizer contains 292 entries (260 byte and special-token entries plus 32 BPE merges). The audit independently recomputes the merges from the 40 training records and verifies zero held-out rows in tokenizer fitting. Payloads encode to 5–12 BPE tokens. The Rust stream test checks manifest and tokenizer identity, deterministic `B=1, T=16` streams, one padded window per record, and 274/111/142 supervised target positions for train/validation/test.

The class label itself starts inside a BPE token for 40 training and validation rows because the delimiter and label can merge. Therefore strict answer-only loss is not currently supported. The planned primary metric remains full-sequence token-weighted validation cross-entropy; generated class accuracy may be reported separately using the verified generation prompts. Do not describe answer-bearing loss as strict label-only loss.

## Limits and disposition

This is an AI-authored synthetic software control with one task family, one project source, and small held-out splits. The public test is in Git, is not a hidden holdout, and has not been used for model selection. Dataset construction and automated auditing are not model evaluation. The independent implementation review and a human quality review have not yet occurred.

The data can support a narrow controlled parity-learning experiment after the remaining scientific, resource, persistence, provider, engine-acceptance, and run-authorization gates pass. It cannot establish statistical generalization, broad reasoning, cybersecurity knowledge, or production capability. The v3 data remains unchanged as a historical software control and is not admitted for rule-learning evaluation due its semantic progression split defect and previously observed public test.

No model baseline, optimizer update, experiment dispatch, or trained artifact was produced by this dataset preparation. The next eligible action is separate review of this exact candidate, followed by a frozen experiment protocol and unchanged-weight validation baseline. Training remains gated on engine owner acceptance and explicit run-specific authorization.
