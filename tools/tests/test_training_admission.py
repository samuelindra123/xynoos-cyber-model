"""Synthetic controls for the machine-checkable first-training admission gate."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RECORD_PATH = REPOSITORY_ROOT / "docs/reports/TASK-006-U-TRAINING-ADMISSION.json"
VALIDATOR_PATH = REPOSITORY_ROOT / "tools/validate_training_admission.py"


class TrainingAdmissionTests(unittest.TestCase):
    def _run(self, record_path):
        return subprocess.run(
            [sys.executable, str(VALIDATOR_PATH), str(record_path)],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_frozen_record_verifies_identity_and_reports_all_open_gates(self):
        result = self._run(RECORD_PATH)
        self.assertEqual(result.returncode, 2, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["admission_status"], "blocked")
        self.assertTrue(report["identity_verified"])
        self.assertEqual(report["observed"]["objective_a_optimizer_updates"], 0)
        self.assertIn("resource_policy_approved", report["blocking_conditions"])
        self.assertIn("private_checkpoint_destination_approved", report["blocking_conditions"])
        self.assertIn("first_training_dispatch_authorized", report["blocking_conditions"])

    def test_ready_status_requires_every_condition_and_the_exact_accepted_source(self):
        record = json.loads(RECORD_PATH.read_text(encoding="utf-8"))
        record["admission_status"] = "ready"
        record["accepted_source_sha"] = record["experiment"]["source_revision"]
        record["observed"]["qualification_runs_attempted"] = 3
        record["observed"]["qualification_runs_completed"] = 3
        record["observed"]["qualification_program_work_units"] = 30_000_000_000
        record["observed"]["qualification_runtime_ns"] = 540_000_000_000
        record["observed"]["qualification_optimizer_updates"] = 42
        record["observed"]["qualification_checkpoints"] = 3
        record["observed"]["objective_a_optimizer_updates"] = 42
        record["observed"]["private_external_transfer_events"] = 1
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
        for condition in record["conditions"].values():
            condition["passed"] = True
            condition["evidence"] = "synthetic admission-validator fixture"
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "admission.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = self._run(path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["admission_status"], "ready")

    def test_record_cannot_claim_a_different_configuration_digest(self):
        record = copy.deepcopy(json.loads(RECORD_PATH.read_text(encoding="utf-8")))
        record["experiment"]["config_raw_sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "admission.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = self._run(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("tracked configuration SHA-256 differs", result.stderr)

    def test_observed_run_slots_and_aggregate_budgets_cannot_exceed_authorization(self):
        record = copy.deepcopy(json.loads(RECORD_PATH.read_text(encoding="utf-8")))
        record["observed"]["first_training_dispatches"] = 2
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "admission.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = self._run(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("one-run authorization", result.stderr)

        record = copy.deepcopy(json.loads(RECORD_PATH.read_text(encoding="utf-8")))
        record["observed"]["qualification_runs_attempted"] = 3
        record["observed"]["qualification_program_work_units"] = 30_000_000_001
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "admission.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = self._run(path)
        self.assertEqual(result.returncode, 1)
        self.assertIn("aggregate authorization", result.stderr)


if __name__ == "__main__":
    unittest.main()
