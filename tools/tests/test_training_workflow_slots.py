"""Synthetic controls for finite Objective A v4 GitHub Actions run slots."""

import unittest

from tools.training_workflow_slots import RunSlotError, verify_run_slot


def run(slot, run_id, *, event="workflow_dispatch", title=None):
    return {
        "id": run_id,
        "event": event,
        "display_title": title or f"XYNOOS Objective A v4 {slot} {'a' * 64}",
        "conclusion": "success",
        "head_sha": "c" * 40,
        "run_attempt": 1,
    }


class TrainingWorkflowSlotsTests(unittest.TestCase):
    def verify(self, history, **overrides):
        current_run_id = overrides.get("current_run_id", "99")
        run_evidence = []
        for item in history:
            if str(item.get("id", "")) == current_run_id:
                continue
            title = item.get("display_title", "")
            matched_slot = next(
                (
                    candidate
                    for candidate in (
                        "qualification-1",
                        "qualification-2",
                        "qualification-3",
                        "first-training",
                    )
                    if title.startswith(f"XYNOOS Objective A v4 {candidate} ")
                ),
                None,
            )
            if matched_slot is not None:
                run_evidence.append(
                    {
                        "run_id": str(item["id"]),
                        "run_slot": matched_slot,
                        "run_attempt": item.get("run_attempt", 1),
                        "head_sha": item.get("head_sha", "c" * 40),
                        "conclusion": item.get("conclusion"),
                        "config_raw_sha256": "a" * 64,
                    }
                )
        values = {
            "slot": "qualification-1",
            "config_sha256": "a" * 64,
            "authorized": True,
            "run_attempt": 1,
            "ref": "refs/heads/main",
            "current_run_id": "99",
            "workflow_runs": {"workflow_runs": history},
            "run_evidence": run_evidence,
        }
        values.update(overrides)
        return verify_run_slot(**values)

    def test_one_training_attempt_can_consume_each_frozen_slot(self):
        histories = {
            "qualification-1": [],
            "qualification-2": [run("qualification-1", 10)],
            "qualification-3": [run("qualification-1", 10), run("qualification-2", 11)],
            "first-training": [
                run("qualification-1", 10),
                run("qualification-2", 11),
                run("qualification-3", 12),
            ],
        }
        for slot, history in histories.items():
            result = self.verify(history, slot=slot)
            self.assertEqual(result["slot"], slot)
            self.assertTrue(result["authorized"])

    def test_any_previous_status_consumes_the_slot(self):
        for conclusion in ("success", "failure", "cancelled", None):
            previous = run("qualification-1", 10)
            previous["conclusion"] = conclusion
            with self.assertRaisesRegex(RunSlotError, "already attempted"):
                self.verify([previous])

    def test_changed_config_hash_does_not_allow_repeating_a_slot(self):
        previous = run(
            "qualification-1", 10, title=f"XYNOOS Objective A v4 qualification-1 {'b' * 64}"
        )
        with self.assertRaisesRegex(RunSlotError, "unidentifiable training slot"):
            self.verify([previous])

    def test_current_run_is_ignored_but_workflow_reruns_are_rejected(self):
        current = run("qualification-1", 99)
        self.assertTrue(self.verify([current])["authorized"])
        with self.assertRaisesRegex(RunSlotError, "reruns are prohibited"):
            self.verify([current], run_attempt=2)

    def test_only_main_and_the_finite_slots_can_train(self):
        with self.assertRaisesRegex(RunSlotError, "only from main"):
            self.verify([], ref="refs/heads/candidate")
        with self.assertRaisesRegex(RunSlotError, "four finite run slots"):
            self.verify([], slot="qualification-4")

    def test_validation_only_runs_use_a_nontraining_slot(self):
        self.assertFalse(
            self.verify([], slot="preflight", authorized=False)["authorized"]
        )
        with self.assertRaisesRegex(RunSlotError, "validation-only"):
            self.verify([], slot="qualification-1", authorized=False)

    def test_only_one_preflight_is_allowed_and_it_must_precede_training(self):
        prior_preflight = run("preflight", 10)
        with self.assertRaisesRegex(RunSlotError, "preflight slot was already attempted"):
            self.verify(
                [prior_preflight], slot="preflight", authorized=False
            )
        with self.assertRaisesRegex(RunSlotError, "must precede every training slot"):
            self.verify(
                [run("qualification-1", 10)],
                slot="preflight",
                authorized=False,
            )
        with self.assertRaisesRegex(RunSlotError, "multiple preflight attempts"):
            self.verify(
                [prior_preflight, run("preflight", 11)],
                slot="qualification-1",
            )

    def test_unidentifiable_prior_dispatch_history_fails_closed(self):
        with self.assertRaisesRegex(RunSlotError, "unidentifiable dispatch"):
            self.verify([{"id": 10, "event": "workflow_dispatch"}])

    def test_later_slots_require_prior_success(self):
        failed = run("qualification-1", 10)
        failed["conclusion"] = "failure"
        with self.assertRaisesRegex(RunSlotError, "requires successful prior slot"):
            self.verify([failed], slot="qualification-2")
        with self.assertRaisesRegex(RunSlotError, "requires successful prior slot"):
            self.verify([], slot="first-training")

    def test_prior_run_must_have_a_receipt_bound_to_github_metadata(self):
        previous = run("qualification-1", 10)
        with self.assertRaisesRegex(RunSlotError, "does not match GitHub"):
            self.verify([previous], slot="qualification-2", run_evidence=[])

        receipt = {
            "run_id": "10",
            "run_slot": "qualification-1",
            "run_attempt": 1,
            "head_sha": "d" * 40,
            "conclusion": "success",
            "config_raw_sha256": "a" * 64,
        }
        with self.assertRaisesRegex(RunSlotError, "differs from GitHub"):
            self.verify([previous], slot="qualification-2", run_evidence=[receipt])


if __name__ == "__main__":
    unittest.main()
