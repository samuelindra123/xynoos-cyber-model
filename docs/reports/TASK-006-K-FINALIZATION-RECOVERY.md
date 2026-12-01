# TASK 006-K — Final Validation Recovery

## Status

The scoped recovery correction is implemented at source commit
82db033cf09620fec8815fec5d21315d33aa97ea. A separate Luna review passed at
that exact source revision, and exact-head Foundation CI passed in run
[46706843220](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46706843220).
Draft PR
[PR #37](https://github.com/samuelindra123/xynoos-cyber-model/pull/37) proposes
it for the consolidated acceptance candidate. Independent review and
exact-head CI cover the code source revision; a documentation/config-only
follow-up will receive its own exact-head check. The correction is not yet
integrated into PR #36.

## Defect and correction

The prior runtime could publish the last scheduled optimizer checkpoint, stop
before the required final validation event, and then resume at schedule
completion without validating. The workflow rejected the missing event, but
the run could not recover its finalization.

The runtime now writes an atomic, bounded final-validation state record binding
the result to the experiment, source, configuration, dataset, tokenizer,
optimizer step, checkpoint sequence and digest, parameter digest, scientific
counters, journal work/runtime counters, and full validation event. Resume
revalidates that state against the loaded checkpoint and journal. It reruns
validation if no authoritative result exists, or restores the event from a
verified durable state if only event publication was interrupted. It does not
repeat a committed optimizer update. Resource reservations remain charged.
Malformed, mismatched, truncated, missing-authoritative, or duplicate state
fails closed.

The CPU workflow now requires the durable state and matching final event,
checks their identity against the final checkpoint inspection, and includes
the bounded state record in the integrity inventory and uploaded reports.
This workflow remains a candidate-only workflow and is absent from the
default branch.

## Verification

The implementation passed cargo clippy -j 1 -p xynoos-training --all-targets
--locked -- -D warnings; formatting and git diff --check pass. The
Foundation CI run also passed its workspace Clippy, debug/release tests,
numerical oracles, data audits, and exact 216-test count.

Both TASK 006-K controls passed at the final code source revision; the
process-synchronized control is
trainer::tests::k_final_validation_recovery_is_idempotent_and_process_synchronized.
It uses explicit Unix-socket handshakes
interrupt and recover at these boundaries:

- After the final scheduled checkpoint and before validation starts.
- During validation, after a work reservation is durable.
- After the validation state is durable but before its metrics event is logged.
- After validation and its event but before final-report publication.

It also checks deterministic validation against the same parameters, exact
optimizer/model-state equivalence to the uninterrupted control, no repeated
optimizer update, idempotent repeated finalization, journal monotonicity,
duplicate/corrupt/missing state rejection, and concurrent resume admission.

The companion control is
trainer::tests::k_final_validation_work_exhaustion_never_publishes_success.
The two controls passed serially in 196.09 seconds. Exhaustion during
finalization retains charged work and emits no final-validation state or
successful schedule-complete report.

The first exact-head CI attempt, run 46705601817, failed in Clippy on a
needless Option reborrow, two argument-count lints, and two redundant test
borrows. These were corrected without changing recovery behavior. The final
source head passed Clippy and every Foundation CI step in run 46706843220.

These software controls use the existing synthetic fixture; they are not
Objective A v4 experiments and do not constitute training evidence.

## Gate disposition

- Finalization recovery: implemented and locally verified.
- Independent review: PASS by a separate Luna reviewer at 82db033.
- Exact-head Foundation CI: PASS at 82db033 in run 46706843220.
- Integration into the consolidated candidate: pending review and owner
  authorization to merge PR #37 into the candidate branch.
- Main modification, Objective A v4 training, private artifact transfer, and
  public release: not performed.
