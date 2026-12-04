# TASK 007 — Native Inference Qualification

**Status: candidate implementation and synthetic software-path verification passed; no trained model is available.**

## Revision and review evidence

| Item | Evidence |
|---|---|
| Candidate branch | `feat/task-007-native-inference` |
| Latest source revision | `ca77170b6ae02bcea48d26dace558ac07b9a881e` |
| Implementation review | Separate read-only review passed at code revision `9b11e64d014cb287710de4a302c6b2890155298d`; the later `ca77170` change corrected documentation only. |
| Draft PR | [#33 — TASK 007: native CPU inference and generation](https://github.com/samuelindra123/xynoos-cyber-model/pull/33), stacked on the TASK 006-H3 candidate |
| Exact-head Foundation CI | [Run 46288732348](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46288732348), all workflow steps passed at `ca77170b6ae02bcea48d26dace558ac07b9a881e`; 205 Rust checks passed across debug and release profiles. |

This is a draft candidate. It has not been merged or owner-accepted. TASK 006-H3 is also still a draft dependency, and `main` remains unchanged.

## Native inference path

- Loads the project's canonical checkpoint into the native CPU Transformer and requires explicit checkpoint-payload and tokenizer identities.
- Uses native forward-only logits, greedy decoding, and deterministic seed-controlled sampling with bounded top-k support.
- Rejects invalid or non-finite inputs, reserved-token candidates, context overflow, work exhaustion, memory exhaustion, incompatible identities, and corrupted checkpoints.
- Applies a total generation context cap of 48 tokens under the current 100,000,000-unit per-forward ceiling; a 47-token forward is admitted and a 48-token forward is rejected.
- Uses a shared `.run.lock` with an inference marker to exclude both direct `Trainer` and CLI training admission during generation. Lock-admission errors do not publish a failure report. The CLI releases admission locks before writing JSON to stdout.
- Keeps configuration, tokenizer, checkpoint payload, model parameter, and generated-byte identities explicit in its machine-readable output.

The model architecture is unchanged: decoder-only Transformer, width 96, eight blocks, four heads, FFN width 256, vocabulary 292, 914,400 parameters, tied token embeddings/output weights, RMSNorm, RoPE, causal attention, and SwiGLU. The decoder recomputes the full prefix for every token and has no KV cache.

## Verification

Local validation on the implementation head passed `cargo fmt --all -- --check`, all-target Clippy with warnings denied, and all 10 `xynoos-train` binary unit tests. Focused checks passed for loss-free forward parity, greedy and sampling fixtures, reserved-token filtering, context/work admission, help parsing, active-lineage exclusion, and CLI identity handling.

The exact process control used a deterministic synthetic step-zero checkpoint with zero optimizer updates. It verified checkpoint load, parameter identity, tokenizer identity, repeatable generated token IDs/text, active-training rejection, inspect-digest compatibility, and resource report fields. It is software-control evidence only.

| Measurement | Synthetic-control observation |
|---|---:|
| Checkpoint size | 10,977,899 bytes |
| CLI inference work bound | 208,124,563 units |
| Reported inference memory bound | 41,994,215 bytes |
| Process VM high-water sample before JSON output | 20,140,032 bytes |
| Checkpoint load | 995.95 ms |
| First generated token | 497.11 ms |
| Three-token generation | 1,557.65 ms; 1.926 tokens/second |

These timings describe one local synthetic-control run, not a provider guarantee or a hardware profile. Process high-water and application memory accounting are reported separately. Preparation uses the immutable training `TrainingMemoryPlan`; its transient allocations are explicitly outside the inference memory field. Synchronous safe-point work can exceed a nominal deadline, and the CLI passes only the remaining deadline to model loading/generation.

## Model and training status

The checkpoint was created from deterministic random initialization with optimizer step zero. It is not trained and must not be presented as an intelligent, cybersecurity-capable, or learned model. No optimizer update, training dispatch, Colab runtime, private artifact transfer, merge, or model release occurred.

**Qualification result:** ENGINE AND INFERENCE PREPARED. REAL TRAINED MODEL NOT YET AVAILABLE.

The full native inference software path is verified with a synthetic control artifact. Outcome A (a trained model demonstrating the predeclared controlled objective) remains unavailable until the engine, experiment, private persistence, provider, resource, and owner-authorization gates pass.
