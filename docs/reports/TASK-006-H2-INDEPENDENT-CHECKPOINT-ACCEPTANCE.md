# TASK 006-H2 Independent Checkpoint Acceptance

## Verdict

**PASS — checkpoint initialization, interruption, resume, contention, and injected publication-failure controls passed independent source review and exact-head hosted CI.** This verdict covers TASK 006-H checkpoint acceptance; it is not owner acceptance of the engine or authorization to train.

## Revisions and evidence

- H2 audit source: `58cfa47498adffdfb2b0991982d043e3c56e2338`, based on H `22b177a6e28e78f24fe62bb1e336836d1f6a794f` and integration candidate `4d6608aa6234b0d576ec0b872bf2adc11dcadda3`.
- Audit commits: `b57dcf9`, `14325f6`, `58cfa47`; implementation branch `audit/task-006-h2-independent-checkpoint`.
- Draft audit PR: [#31](https://github.com/samuelindra123/xynoos-cyber-model/pull/31), stacked on H PR [#30](https://github.com/samuelindra123/xynoos-cyber-model/pull/30).
- Exact H2 Foundation CI: [run 46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477), success at `58cfa47498adffdfb2b0991982d043e3c56e2338` (193 Rust checks in each debug/release profile, plus all workflow gates).
- Independent GPT-6.2 Sol source review: PASS for controls A–E at `58cfa47`; review did not claim kernel, filesystem, or power-loss fault coverage.

## Acceptance controls

1. **Before publication:** subprocess abrupt exits after journal initialization and after step-zero checkpoint-work precharge leave no valid checkpoint. Resume fails closed, the persistent lock-file inode remains, and charged work/runtime is not refunded. The documented boundary is owner-directed abandonment when no valid checkpoint was ever published; recovery of nonexistent authoritative state is not required.
2. **After step-zero publication:** a subprocess exit leaves sequence 1 and zero completed updates. Inspection verifies all seeded parameter bits, zero AdamW moments, initial bias-correction state, scheduler position, dataset cursor/order, dataset/tokenizer/source/config identities, scientific counters, checkpoint integrity, and sequence.
3. **Interrupted trajectory:** a new process resumes the step-zero lineage, completes two bounded updates, and matches an uninterrupted control bitwise for parameters, moments, optimizer/scheduler positions, tokens, cursor, losses, and update metrics. Recovery work and runtime are compared separately and remain higher, as expected.
4. **Concurrent resume:** a Unix-socket barrier holds one process after it owns the resume lock while a contender attempts the same lineage. The contender returns `RunLockContended`; the holder exits without an optimizer update.
5. **Failure boundaries:** deterministic test-only injection covers stream serialization, write, flush, file sync, rename, and directory-sync uncertainty through `Trainer::new`. Before-rename failures retain charges, clean staging, and leave no resumable checkpoint. Post-rename uncertainty leaves a valid, resumable step-zero checkpoint. These are software-injected failures, not actual kernel/filesystem failures.

The procedures do not claim SIGKILL, device loss, filesystem corruption, or power-loss guarantees. Keep the persistent `.run.lock`; do not remove it to recover an interrupted run. For prepublication abandonment, retain the journal and diagnostics, record the immutable experiment identity and failure, and obtain an owner-directed decision before archiving/removing the incomplete lineage. See [TASK 006-H finalization](TASK-006-H-ENGINE-FINALIZATION.md).

## Resource observations and limits

The bounded local control reported:

- Checkpoint size: **10,977,815 bytes**.
- Initial checkpoint work reservation: **16,777,216 units**.
- Initialization plus publication: **995.94 ms**; publication alone: **634.75 ms**.
- Restore: **1,014.49 ms**.
- Training-owned ledger peak: **23,006,592 bytes**; autograd-ledger peak: **18,314,232 bytes**.
- Process `VmHWM` at the recorded point: **60,006,400 bytes**.
- Snapshot metadata capacity: **8,847 bytes** against the existing 256 KiB runtime-metadata allowance; checkpoint writer buffer: **64 KiB**.

These are local software-control observations, not provider or laptop performance claims. Incremental checkpoint-specific memory overhead was not isolated: the metadata and writer-buffer observations bound known buffers, while the process high-water includes the full process and does not identify an incremental checkpoint delta. No production memory-accounting subsystem was added for measurement.

## Related H3 finding

Independent review identified a separate journal defect: a correctly persisted runtime overrun with zero reservation was rejected by read-side validation. The deterministic reproduction is preserved before correction in H3 commit `4b93b91`; the narrow correction is at `b6c435e`. GPT-6.2 Sol reviewed that correction PASS, and exact-head Foundation CI [run 46279202542](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46279202542) passed at `b6c435e88cc416ca3fb0d2af725efdd0f1782724`. The correction preserves measured elapsed runtime, permits inspection/reopening only for exhausted zero-reservation state, rejects a subsequent training attempt with typed `RuntimeLimit`, and continues to reject a positive over-cap reservation. This is a separate H3 remediation gate and does not change the H2 checkpoint-control verdict.

## Remaining project gates

H2 checkpoint acceptance and H3 source review/CI are complete. The candidate still needs engine consolidation and owner acceptance; scientific experiment review and resource qualification; an authorized private recovery destination and transfer exercise; compute-provider qualification; and the full native inference implementation/verification. No owner acceptance, PR merge, private artifact transfer, actual training dispatch, paid compute, or public model release is recorded.
