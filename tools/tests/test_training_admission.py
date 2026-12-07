"""Synthetic controls for Objective A v4 admission and run receipts."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.validate_training_admission import verify_record

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RECORD_PATH = REPOSITORY_ROOT / "docs/reports/TASK-006-U-TRAINING-ADMISSION.json"
VALIDATOR_PATH = REPOSITORY_ROOT / "tools/validate_training_admission.py"


def _record():
    return copy.deepcopy(json.loads(RECORD_PATH.read_text(encoding="utf-8")))


def _set_condition(record, name, passed, *, reference=None):
    condition = record["conditions"][name]
    condition["passed"] = passed
    condition["evidence"] = "synthetic fixture evidence" if passed else "synthetic pending fixture"
    condition["evidence_ref"] = reference or f"test-fixture:{name}"


def _approved_synthetic_storage(record):
    record["private_storage"] = {
        "backup_rule": "synthetic fixture only",
        "cleanup_owner": "synthetic fixture owner",
        "credential_scope": "no credentials used",
        "destination_id": "temporary synthetic directory",
        "permitted_readers": ["synthetic fixture owner"],
        "posix_features": {
            "atomic_same_filesystem_directory_rename": True,
            "directory_fsync": True,
            "file_fsync": True,
            "flock": True,
        },
        "provider": "synthetic fixture",
        "retention_days": 1,
        "revocation_procedure": "temporary directory cleanup",
    }


def _receipt(record, slot, run_id, *, conclusion="success", work=1_000_000_000):
    successful = conclusion == "success"
    digest = lambda letter: letter * 64
    return {
        "checkpoint_sha256": digest("a") if successful else None,
        "config_raw_sha256": record["experiment"]["config_raw_sha256"],
        "conclusion": conclusion,
        "head_sha": record["experiment"]["source_revision"],
        "optimizer_updates": 14 if successful else 0,
        "private_manifest_sha256": digest("b") if successful else None,
        "program_work_units": work,
        "run_attempt": 1,
        "run_id": str(run_id),
        "run_slot": slot,
        "runtime_ns": 60_000_000_000 if successful else 0,
        "supervised_targets": 95 if successful else 0,
    }


def _refresh_observed(record):
    receipts = record["run_evidence"]
    qualifications = [item for item in receipts if item["run_slot"].startswith("qualification-")]
    official = [item for item in receipts if item["run_slot"] == "first-training"]
    record["observed"].update(
        {
            "qualification_runs_attempted": len(qualifications),
            "qualification_runs_completed": sum(item["conclusion"] == "success" for item in qualifications),
            "qualification_program_work_units": sum(item["program_work_units"] for item in qualifications),
            "qualification_runtime_ns": sum(item["runtime_ns"] for item in qualifications),
            "qualification_optimizer_updates": sum(item["optimizer_updates"] for item in qualifications),
            "qualification_checkpoints": sum(item["checkpoint_sha256"] is not None for item in qualifications),
            "first_training_dispatches": len(official),
            "first_training_program_work_units": sum(item["program_work_units"] for item in official),
            "first_training_runtime_ns": sum(item["runtime_ns"] for item in official),
            "first_training_optimizer_updates": sum(item["optimizer_updates"] for item in official),
            "trained_checkpoints": sum(
                item["conclusion"] == "success" and item["checkpoint_sha256"] is not None
                for item in official
            ),
            "private_external_transfer_events": 1,
        }
    )
    record["observed"]["objective_a_optimizer_updates"] = (
        record["observed"]["qualification_optimizer_updates"]
        + record["observed"]["first_training_optimizer_updates"]
    )


class TrainingAdmissionTests(unittest.TestCase):
    def _run(self, record_path, phase=None):
        command = [sys.executable, str(VALIDATOR_PATH), str(record_path)]
        if phase is not None:
            command.extend(("--phase", phase))
        return subprocess.run(command, check=False, capture_output=True, text=True)

    def _write(self, directory, record):
        path = Path(directory) / "admission.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        return path

    def test_frozen_record_verifies_identity_and_reports_open_gates(self):
        result = self._run(RECORD_PATH)
        self.assertEqual(result.returncode, 2, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["admission_status"], "blocked")
        self.assertTrue(report["identity_verified"])
        self.assertEqual(report["observed"]["objective_a_optimizer_updates"], 0)
        self.assertEqual(
            set(report["blocking_conditions"]),
            {
                "external_recovery_exercise_passed",
                "first_training_dispatch_authorized",
                "immutable_configuration_verified",
                "private_checkpoint_destination_approved",
                "scientific_protocol_accepted",
                "synthetic_recovery_exercise_authorized",
                "three_workload_qualifications_passed",
            },
        )

    def test_ready_status_requires_receipts_for_all_four_runs(self):
        record = _record()
        record["accepted_source_sha"] = record["experiment"]["source_revision"]
        record["run_evidence"] = [
            _receipt(record, "qualification-1", 101),
            _receipt(record, "qualification-2", 102),
            _receipt(record, "qualification-3", 103),
            _receipt(record, "first-training", 104),
        ]
        _refresh_observed(record)
        _approved_synthetic_storage(record)
        for name in record["conditions"]:
            _set_condition(record, name, True)
        record["admission_status"] = "ready"
        with tempfile.TemporaryDirectory() as temporary:
            result = verify_record(
                self._write(temporary, record), allow_test_evidence=True
            )
        self.assertEqual(result["admission_status"], "ready")
        self.assertEqual(result["observed"]["qualification_runs_completed"], 3)
        self.assertEqual(result["observed"]["objective_a_optimizer_updates"], 56)

    def test_record_cannot_claim_a_different_configuration_digest(self):
        record = _record()
        record["experiment"]["config_raw_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as temporary:
            result = self._run(self._write(temporary, record))
        self.assertEqual(result.returncode, 1)
        self.assertIn("tracked configuration SHA-256 differs", result.stderr)

    def test_qualification_phase_can_open_before_results_exist(self):
        record = _record()
        record["accepted_source_sha"] = record["experiment"]["source_revision"]
        for name in record["conditions"]:
            _set_condition(record, name, True)
        _set_condition(record, "three_workload_qualifications_passed", False)
        _set_condition(record, "first_training_dispatch_authorized", False)
        _approved_synthetic_storage(record)
        record["observed"]["private_external_transfer_events"] = 1
        record["admission_status"] = "blocked"
        with tempfile.TemporaryDirectory() as temporary:
            path = self._write(temporary, record)
            qualification = verify_record(
                path, phase="qualification", allow_test_evidence=True
            )
            first_training = verify_record(
                path, phase="first-training", allow_test_evidence=True
            )
        self.assertEqual(qualification["phase_status"], "ready")
        self.assertEqual(qualification["admission_status"], "blocked")
        self.assertEqual(first_training["phase_status"], "blocked")
        self.assertIn(
            "first_training_dispatch_authorized",
            first_training["phase_blocking_conditions"],
        )

    def test_observed_counters_are_derived_from_run_receipts(self):
        record = _record()
        record["observed"]["first_training_dispatches"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            result = self._run(self._write(temporary, record))
        self.assertEqual(result.returncode, 1)
        self.assertIn("differs from the bound run receipts", result.stderr)

    def test_per_run_work_cap_is_checked_on_each_receipt(self):
        record = _record()
        record["run_evidence"] = [
            _receipt(
                record,
                "qualification-1",
                101,
                conclusion="timed_out",
                work=10_000_000_001,
            )
        ]
        with tempfile.TemporaryDirectory() as temporary:
            result = self._run(self._write(temporary, record))
        self.assertEqual(result.returncode, 1)
        self.assertIn("per-run program-work cap", result.stderr)

    def test_fixture_and_empty_typed_references_are_rejected_by_production_cli(self):
        record = _record()
        record["conditions"]["aggregate_experiment_budget_approved"][
            "evidence_ref"
        ] = "test-fixture:must-not-pass-production-cli"
        with tempfile.TemporaryDirectory() as temporary:
            result = self._run(self._write(temporary, record))
        self.assertEqual(result.returncode, 1)
        self.assertIn("typed, nonempty evidence reference", result.stderr)

        record = _record()
        record["conditions"]["aggregate_experiment_budget_approved"][
            "evidence_ref"
        ] = "owner-instruction:"
        with tempfile.TemporaryDirectory() as temporary:
            result = self._run(self._write(temporary, record))
        self.assertEqual(result.returncode, 1)
        self.assertIn("typed, nonempty evidence reference", result.stderr)


if __name__ == "__main__":
    unittest.main()
