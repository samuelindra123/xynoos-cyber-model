# TASK 006-K — Final Validation Recovery

## Status

The scoped recovery correction was implemented at source commit
82db033cf09620fec8815fec5d21315d33aa97ea. A separate Luna review passed at
that exact source revision, and exact-head Foundation CI passed in run
[46706843220](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46706843220).
Workflow identity corrections are included through code-bearing candidate
`2acced5020105312f85375d60a1f99788fdc0e96` in draft PR [PR #37](https://github.com/samuelindra123/xynoos-cyber-model/pull/37); exact-head Foundation CI passed in run
[46720110800](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46720110800).
Review identified workload-arithmetic omissions, corrected in the resource
protocol and bundle. If validation is interrupted before the final state
sidecar is written, resume repeats validation and prior work remains charged.
The current v4 limits do not admit that worst-case replay; the runtime fails
closed, so this candidate cannot claim successful recovery for that boundary.
The corrected arithmetic passed separate review at `2e0c2b4`, and exact-head
Foundation CI passed in run
[46728219556](https://github.com/samuelindra123/xynoos-cyber-model/actions/runs/46728219556).
The code correction is not integrated into PR #36.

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
the bounded state record in the integrity inventory and uploaded reports. It
checks the raw configuration-file digest against native validation output,
uses the native run-configuration digest for runtime state/report/event
binding, and validates source, repository, dataset, tokenizer, and model IDs
on structured metrics records. This workflow remains candidate-only and is
absent from the default branch. Training still fails closed until approved
private checkpoint persistence and recovery are implemented.

For the frozen v4 run configuration, the state-present/event-missing recovery
path with a second maximum checkpoint reload and final-checkpoint reservation
is 5,903,882,668 work units, 3,882,668 above its 5.9B lineage cap. The
state-absent path after interruption during validation or in the 65,536-unit
sidecar-precharge/publication window can require up to 7,101,720,396 work
units with one interrupted update, exceeding the cap by 1,201,720,396.
Including the established baseline and score allowances would reach
8,641,956,956, above the 8B program ceiling by 641,956,956. A 90-second
interrupted attempt leaves at most 30 seconds under the 120-second cumulative
runtime cap; a second hard interruption consumes that remainder and prevents
a third resume. Replay duration has not been measured. These are admission
limits for this experiment bundle, not a code path that emits false success.
Owner direction or a reviewed recovery/configuration revision is required
before training dispatch.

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
recovery-code source head passed Clippy and every Foundation CI step in run
46706843220. The workflow identity controls passed the local 21-test Python
suite and exact-head Foundation CI run 46720110800 at code-bearing head
2acced5. The later resource-accounting correction passed separate review at
`2e0c2b4` and exact-head Foundation CI run 46728219556.

These software controls use the existing synthetic fixture; they are not
Objective A v4 experiments and do not constitute training evidence.

## Gate disposition

- Finalization recovery: implemented and locally verified; the frozen v4
  bundle cannot guarantee recovery after a state-absent validation interruption
  within its current work/runtime caps.
- Recovery-code independent review: PASS by a separate Luna reviewer at
  82db033. Workflow identity review passed at code-bearing head `2acced5`;
  resource-accounting review passed at `2e0c2b4`.
- Recovery-code exact-head Foundation CI: PASS at 82db033 in run 46706843220.
  Workflow identity CI: PASS at 2acced5 in run 46720110800. Corrected
  resource-documentation exact-head CI: PASS at 2e0c2b4 in run 46728219556.
- Integration into the consolidated candidate: pending owner authorization to
  integrate PR #37 into PR #36, followed by exact-head review and CI.
- Main modification, Objective A v4 training, private artifact transfer, and
  public release: not performed.
