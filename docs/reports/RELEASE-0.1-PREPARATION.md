# XYNOOS Cyber 0.1 — Experimental Release Preparation

## Current disposition

Release preparation is documentation-only. No Objective A v4 training has
run, no trained checkpoint exists, trained-weight inference is unqualified,
and no release is authorized. Do not tag, publish a release, or distribute
weights from this candidate.

The model identifier xynoos-cyber-0.1 and experimental 0.x classification
match [the model versioning policy](../MODEL_VERSIONING.md). Proposed Git tag
v0.1.0 is consistent with an experimental 0.1 generation but remains
uncreated. It does not assert capability or publication.

## Prepared material

- [Pre-release model card](../../models/xynoos-cyber-0.1/MODEL_CARD.md) records
  the architecture, proposed data and training protocol, predeclared criteria,
  current limitations, and licensing status without presenting baseline
  values as learned results.
- [Objective A v4 protocol](TASK-006-I-V4-EXPERIMENT-PROTOCOL.md) contains the
  synthetic-task rationale, dataset/tokenizer identity, candidate schedule,
  metric definitions, thresholds, and resource arithmetic.
- [Objective A v4 candidate run bundle](TASK-006-I-V4-EXPERIMENT-BUNDLE.md)
  and its canonical JSON configuration bind the proposed source, task stream,
  dataset, tokenizer, optimizer, limits, evaluation, and predeclared criteria.
  Native non-training validation passed at the attested source without
  constructing a model or applying updates. To keep the source checkout clean,
  local validation used an ephemeral equivalent config with absolute data
  paths; the raw SHA-256 is from the exact tracked canonical file. The hosted
  workflow must still validate the exact repository-relative file. Resource
  policy approval, private persistence, qualification, engine acceptance,
  and run authorization remain open; the bundle is not dispatchable.
- [Native inference report](TASK-007-NATIVE-INFERENCE-QUALIFICATION.md)
  documents software-path behavior using a synthetic zero-update checkpoint.
- The native project CLI supports checkpoint inspection and inference. An
  inference-only export format is not implemented; a training checkpoint is
  the actual native artifact format and includes optimizer state.
- Source code is licensed under Apache-2.0. Model-weight, dataset, and any
  generated artifact licensing require separate review.

## Draft release checklist (Milestone H)

- **Code vs. weight/dataset licensing:** Repository source code is Apache-2.0 (`LICENSE`). Model weights (`xynoos-cyber-0.1`) and synthetic dataset (`task006-objective-a-v4`) require separate explicit owner licensing/provenance approval prior to public distribution.
- **Exclusion invariant:** Optimizer journals, private recovery checkpoints, credentials, and private/hidden evaluation artifacts must never be published.
- **Draft reproduction command (post-acceptance):**
  `xynoos-train run --config task006-objective-a-v4-run.json --artifact-root <approved-private-artifact-root> --admission-record <admission.json> --run-slot <qualification-1|qualification-2|qualification-3|first-training>`
  followed by native inference verification:
  `xynoos-train infer --checkpoint <qualified-checkpoint> --prompt "..."`
- **Draft release tag & title:** `v0.1.0` — `XYNOOS Cyber 0.1 (Experimental Synthetic Parity Release)` (tag creation and publication blocked until learning qualification, trained-weight inference, and owner publication approval pass).

## Release gates still open

- Owner acceptance and integration of the engine candidate, including TASK
  006-K exact-head review and Foundation CI.
- Three exact-provider workload measurements that include Objective A v4
  optimizer updates; those runs require explicit authorization.
- An owner-selected private persistence destination and authorization for a
  synthetic interrupted-transfer, restore, and cleanup exercise.
- A dispatchable workflow on the default branch and verified private
  checkpoint persistence. The candidate workflow uploads bounded logs and
  reports only; it does not persist model checkpoints off the runner. A
  fail-closed guard currently rejects training-enabled dispatches until an
  approved persistence destination and tested restore path exist.
- Explicit authorization for the exact accepted source, immutable run bundle,
  provider, and training dispatch; explicit approval of the provisional
  resource policy is recorded separately through `approve_resource_policy`; the native Objective A `run`/`resume` commands require both explicit policy and run-authorization flags.
- A genuine completed run that meets every frozen learning and resource
  criterion, followed by trained-weight native inference qualification.
- Artifact checksum, data provenance and rights review, weight-license
  decision, reproduction instructions, resource measurements, and explicit
  publication authorization.

## Artifact and release record

| Item | Status |
|---|---|
| Model identifier | xynoos-cyber-0.1 |
| Model version | Experimental 0.1 |
| Proposed tag | v0.1.0; not created |
| Trained checkpoint | Does not exist |
| Inference-only artifact | Not implemented |
| SHA-256 manifest | Not applicable until an authorized trained artifact exists |
| Trained learning metrics | Not measured |
| Trained-weight inference | Not measured |
| Release URL | None |
| Publication approval | Not recorded |

If the run fails or is inconclusive, preserve the negative result privately and
do not publish a successful-model release. Do not substitute the synthetic
zero-update control checkpoint.
