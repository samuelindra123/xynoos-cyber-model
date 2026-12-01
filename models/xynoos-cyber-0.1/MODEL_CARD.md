# XYNOOS Cyber 0.1 — Model Card Draft

**Document status:** Pre-release research documentation. No trained checkpoint
exists, and this is not a model release.

## Model details

- Name: XYNOOS Cyber 0.1
- Canonical identifier: xynoos-cyber-0.1
- Proposed release class: Experimental research model
- Architecture: Native decoder-only Transformer implemented in Rust
- Reference size: 914,400 parameters across 74 tensors
- Configuration: 8 layers, hidden size 96, 4 attention heads, feed-forward size
  256, vocabulary size 292, maximum context 128, tied token embeddings and
  output projection, RMSNorm, RoPE, causal attention, and SwiGLU
- Initialization: Random native initialization; no pretrained weights
- Artifact status: No trained weights, release checkpoint, or model checksum

## Intended use

If a trained artifact later passes the frozen experiment criteria, its initial
scope will be research on the project-authored synthetic integer-parity task
described in the Objective A v4 protocol. The current repository state has no
trained weights and is not ready for model use.

Do not present or use this candidate as a cybersecurity assistant, general
language model, production system, or source of operational security advice.

## Training data and procedure

The proposed Objective A v4 corpus is project-authored synthetic parity data.
It contains 40 training examples, 12 validation examples, and 12 public-test
examples. The test split is visible in the repository and is not a blind
holdout. The proposed first pass uses the first 14 deterministic training
records and 95 supervised BPE targets. The train-only tokenizer contains 292
entries.

The data/objective has not received the required human quality review or owner
acceptance for training admission.

The frozen candidate protocol specifies random initialization with seed 107,
14 successful native Rust optimizer updates, AdamW with beta values
0.9/0.999, epsilon 1e-8, weight decay 0.01, linear learning-rate decay from
1e-3 to 1e-4, and global gradient clipping at 1.0. This is a proposed run
configuration only. No Objective A v4 optimizer update or training dispatch
has occurred.

Dataset ID:
c7e2fa98741a12a349073017149c7d1151c6fbc31a7f1cb24e3ba4da6540d523.

Dataset manifest SHA-256:
83c635204c42c354729e97b38dbccc6cc6fb1b3068d4f61343faa912bca787f1.

Tokenizer SHA-256:
b6ff9cc26ca63d4ac5be139f2114aa0d9b3bd65a94b99fff01245030e2446c73.

## Evaluation

No trained checkpoint has been evaluated. The predeclared completion-token
negative log-likelihood baseline is 5.743580482139373, and the frozen
acceptance threshold is 5.169222433925436. These are unchanged-weight baseline
and proposed acceptance values, not training results.

The acceptance protocol also requires at least 11/12 correct legal-token
greedy predictions, at least 5/6 within each held-out template and among
three-digit examples, a finite identity-bound 14-update checkpoint, and
compliance with every resource limit. The visible public test is diagnostic
only. An inconclusive or failed run must be reported as such and cannot be
repeated or retuned without a new authorization.

Native CPU inference has been exercised with a synthetic zero-update
checkpoint. It has not been qualified with trained weights. See the
[TASK 007 inference report](../../docs/reports/TASK-007-NATIVE-INFERENCE-QUALIFICATION.md).

## Limitations

- The only proposed learning objective is a small synthetic parity task.
- The visible dataset and small validation set do not establish broad
  generalization or rule learning beyond the predeclared controls.
- No cybersecurity corpus, domain training, or cybersecurity evaluation is
  included.
- No language competence, safety, production reliability, or comparative model
  performance is established.
- Trained-weight loading, generation, throughput, and memory use remain
  unmeasured.

## Compute and runtime

The engine is CPU-first and enforces bounded work, memory, token, update, and
runtime limits. Candidate experiment ceilings and synthetic zero-update
measurements are documented in the [Objective A v4 protocol](../../docs/reports/TASK-006-I-V4-EXPERIMENT-PROTOCOL.md)
and [inference qualification report](../../docs/reports/TASK-007-NATIVE-INFERENCE-QUALIFICATION.md).
They do not describe a trained model's resource requirements.

## Licensing and distribution

The repository source code is Apache-2.0 licensed. The model-weight license,
dataset licensing review, and distribution permissions are separate and
unresolved. No checkpoint or weight artifact is included or authorized for
publication. A public release requires completed provenance, artifact
integrity, licensing, inference, evaluation, and owner-approval gates.

## Release status

No release tag, model weights, or public release URL is available. Proposed
release tag v0.1.0 must not be created until the training and experimental
release criteria are satisfied and publication is explicitly authorized.
