# TASK 006-H3 Journal Runtime-Overrun Reproduction

## Verdict

**Confirmed production defect.** A journal can persist measured runtime above its configured lineage cap with no remaining reservation, then reject that same valid record during inspection or resume. This prevents recovery and clean reporting of an exhausted run.

## Reproduction

- Frozen source under test: H2 `58cfa47498adffdfb2b0991982d043e3c56e2338`.
- Initial reproduction test: `reproduces_elapsed_runtime_overrun_journal_self_rejection` in `crates/xynoos-training/src/journal.rs`; it was committed before the correction so the original failure remains reviewable in history.
- Control: configure one-second total and attempt runtime limits, begin an attempt, and set the private monotonic start instant to two seconds before the test's current instant. This avoids sleeping and makes the overrun deterministic.
- Observation: `sync_runtime()` successfully persists actual elapsed time above one second and sets `reserved_runtime_ns` to zero. After dropping the journal and releasing its lock, `RunJournal::inspect` returns `Checkpoint("run_journal_counter_progression")` for the checksum-valid record written by that journal.
- Local command: `CARGO_BUILD_JOBS=1 CARGO_INCREMENTAL=0 cargo test -p xynoos-training --locked --offline --lib reproduces_elapsed_runtime_overrun_journal_self_rejection -- --show-output`.
- Result: passed as a defect-reproduction control; it asserted the original erroneous rejection.

## Scope and correction contract

This demonstrates a journal recovery/validation defect. It does not demonstrate that optimizer work was admitted after the runtime cap or that training exceeded an operation admission check. The journal currently preserves actual elapsed runtime, which is required to avoid refunds.

The remediation must preserve the recorded elapsed value and every existing limit. A zero-reservation journal whose active time exceeds the cap must remain inspectable and reopenable as exhausted state; a subsequent training attempt must be rejected with typed `RuntimeLimit`. A positive reservation that would place active plus reserved runtime over the cap must remain invalid. No runtime clamping, refund, or cap increase is acceptable.

## H2 context

The exact H2 source `58cfa47498adffdfb2b0991982d043e3c56e2338` passed Foundation CI run [46278258477](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46278258477). The independent checkpoint controls passed review. This H3 issue is separate from the checkpoint publication and process-recovery controls.

## Correction candidate

The validator now permits active runtime above the cap only when the outstanding reservation is zero. Journal inspection and reopening succeed, while the existing `begin_attempt` admission path computes no remaining runtime and returns `RuntimeLimit` before trainer model restoration or optimizer work. Positive reservations that put active plus reserved runtime over the cap remain invalid.

The replacement regression control verifies that the overrun is inspectable and journal-reopenable, that actual runtime and zero reservation persist, that a subsequent training attempt returns the typed limit error without refunding or clamping the recorded value, and that an over-cap positive reservation remains rejected. All seven journal unit tests and all-target training-crate Clippy pass locally. Independent source review and exact correction-head Foundation CI passed at `b6c435e88cc416ca3fb0d2af725efdd0f1782724`; the CI verifies the source correction before this report's wording update.

This candidate does not certify itself and does not authorize training dispatch.
