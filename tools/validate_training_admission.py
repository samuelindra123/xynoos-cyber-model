"""Verify the frozen Objective A v4 identities and compute admission status."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

try:
    from tools.checkpoint_transfer_manifest import MAX_TOTAL_BYTES
except ModuleNotFoundError:  # Direct execution places tools/ rather than the repository root on sys.path.
    from checkpoint_transfer_manifest import MAX_TOTAL_BYTES

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORD = REPOSITORY_ROOT / "docs/reports/TASK-006-U-TRAINING-ADMISSION.json"
HEX_40 = re.compile(r"[0-9a-f]{40}\Z")
HEX_64 = re.compile(r"[0-9a-f]{64}\Z")
REQUIRED_CONDITIONS = frozenset(
    {
        "accepted_source_sha_confirmed",
        "aggregate_experiment_budget_approved",
        "dataset_tokenizer_verified",
        "engine_accepted_by_owner",
        "exact_head_foundation_ci_passed",
        "external_recovery_exercise_passed",
        "first_training_dispatch_authorized",
        "immutable_configuration_verified",
        "independent_review_completed",
        "private_checkpoint_destination_approved",
        "resource_policy_approved",
        "scientific_protocol_accepted",
        "synthetic_recovery_exercise_authorized",
        "three_workload_qualifications_authorized",
        "three_workload_qualifications_passed",
    }
)
RUN_EVIDENCE_FIELDS = frozenset(
    {
        "checkpoint_sha256",
        "config_raw_sha256",
        "conclusion",
        "head_sha",
        "optimizer_updates",
        "private_manifest_sha256",
        "program_work_units",
        "run_attempt",
        "run_id",
        "run_slot",
        "runtime_ns",
        "supervised_targets",
    }
)
RUN_SLOTS = {
    "qualification-1": 1,
    "qualification-2": 2,
    "qualification-3": 3,
    "first-training": 4,
}
SUCCESSFUL_CONCLUSION = "success"
KNOWN_CONCLUSIONS = frozenset(
    {
        "action_required",
        "cancelled",
        "failure",
        "neutral",
        "skipped",
        "stale",
        "startup_failure",
        "success",
        "timed_out",
    }
)
EVIDENCE_PREFIXES = (
    "github-actions:",
    "human-review:",
    "owner-instruction:",
    "private-store:",
    "repository:",
    "review-session:",
)
OWNER_INSTRUCTION_REF = re.compile(
    r"\d{4}-\d{2}-\d{2}#section-\d+(?:\.[A-Z])?(?:-\d+(?:\.[A-Z])?)?\Z"
)
GITHUB_ACTION_REF = re.compile(r"\d+#head_sha=[0-9a-f]{40}\Z")
SHA256_REF = re.compile(r"(?:sha256|manifest_sha256|recovery_sha256)=[0-9a-f]{64}\Z")
PRIVATE_DESTINATION_REF = re.compile(r"destination=[A-Za-z0-9._:/-]+\Z")
HUMAN_REVIEW_REF = re.compile(r"[A-Za-z0-9._/-]+#verdict=PASS\Z")
REVIEW_SESSION_REF = re.compile(r"[A-Za-z0-9._/-]+#verdict=PASS\Z")
QUALIFICATION_CONDITIONS = REQUIRED_CONDITIONS - {
    "first_training_dispatch_authorized",
    "three_workload_qualifications_passed",
}


class AdmissionRecordError(ValueError):
    """The admission record or its bound repository identity is invalid."""


def _read_json(path, limit):
    path = Path(path)
    try:
        info = path.lstat()
    except OSError as error:
        raise AdmissionRecordError(f"required file is unavailable: {path.name}") from error
    if path.is_symlink() or not path.is_file() or info.st_size > limit:
        raise AdmissionRecordError(f"required file is unsafe or oversized: {path.name}")
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AdmissionRecordError(f"required JSON file is invalid: {path.name}") from error
    return raw, value


def _repository_file(relative_path, *, base=REPOSITORY_ROOT, limit=MAX_TOTAL_BYTES):
    if not isinstance(relative_path, str):
        raise AdmissionRecordError("repository file path must be a string")
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise AdmissionRecordError("repository file path must be relative without parent traversal")
    current = Path(base)
    for component in relative.parts:
        if component in {"", "."}:
            continue
        current = current / component
        if current.is_symlink():
            raise AdmissionRecordError("repository identity path may not contain symlinks")
    try:
        resolved = current.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise AdmissionRecordError("repository identity file is unavailable") from error
    if resolved == Path(base).resolve(strict=True) or Path(base).resolve(strict=True) not in resolved.parents:
        raise AdmissionRecordError("repository identity path escapes the repository")
    try:
        info = resolved.stat()
    except OSError as error:
        raise AdmissionRecordError("repository identity file is unavailable") from error
    if not resolved.is_file() or info.st_size > limit:
        raise AdmissionRecordError("repository identity file is not a bounded regular file")
    return resolved.read_bytes()


def _sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def _repository_directory(relative_path, *, base=REPOSITORY_ROOT):
    if not isinstance(relative_path, str):
        raise AdmissionRecordError("repository directory path must be a string")
    relative = Path(relative_path)
    if relative.is_absolute() or not relative.parts or ".." in relative.parts:
        raise AdmissionRecordError("repository directory path must be relative without parent traversal")
    base_path = Path(base).resolve(strict=True)
    current = base_path
    for component in relative.parts:
        if component in {"", "."}:
            continue
        current = current / component
        if current.is_symlink():
            raise AdmissionRecordError("repository identity path may not contain symlinks")
    try:
        resolved = current.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise AdmissionRecordError("repository identity directory is unavailable") from error
    if resolved == base_path or base_path not in resolved.parents or not resolved.is_dir():
        raise AdmissionRecordError("repository identity path is not a contained directory")
    return resolved


def _expect(condition, message):
    if not condition:
        raise AdmissionRecordError(message)


def _valid_evidence_reference(reference, *, allow_test_evidence):
    if allow_test_evidence and reference.startswith("test-fixture:"):
        suffix = reference[len("test-fixture:") :]
        return bool(suffix) and not any(character.isspace() for character in suffix)
    if reference.startswith("pending:"):
        suffix = reference[len("pending:") :]
        return bool(suffix) and not any(character.isspace() for character in suffix)
    for prefix in EVIDENCE_PREFIXES:
        if not reference.startswith(prefix):
            continue
        suffix = reference[len(prefix) :]
        if not suffix or any(character.isspace() for character in suffix):
            return False
        if prefix == "owner-instruction:":
            return OWNER_INSTRUCTION_REF.fullmatch(suffix) is not None
        if prefix == "github-actions:":
            return GITHUB_ACTION_REF.fullmatch(suffix) is not None
        if prefix == "private-store:":
            return (
                SHA256_REF.fullmatch(suffix) is not None
                or PRIVATE_DESTINATION_REF.fullmatch(suffix) is not None
            )
        if prefix in {"human-review:", "review-session:"}:
            pattern = HUMAN_REVIEW_REF if prefix == "human-review:" else REVIEW_SESSION_REF
            return pattern.fullmatch(suffix) is not None
        if prefix == "repository:":
            path, separator, digest = suffix.partition("#")
            relative = Path(path)
            return (
                not relative.is_absolute()
                and bool(relative.parts)
                and ".." not in relative.parts
                and (not separator or re.fullmatch(r"sha256=[0-9a-f]{64}", digest) is not None)
            )
    return False


def verify_record(record_path, phase="status", *, allow_test_evidence=False):
    if phase not in {"status", "qualification", "first-training"}:
        raise AdmissionRecordError("unsupported admission phase")
    _, record = _read_json(record_path, 1024 * 1024)
    _expect(isinstance(record, dict) and record.get("schema_version") == 2, "unsupported admission schema")
    _expect(
        set(record)
        == {
            "accepted_source_sha",
            "admission_status",
            "budget",
            "conditions",
            "experiment",
            "observed",
            "private_storage",
            "run_evidence",
            "schema_version",
        },
        "admission fields differ from schema",
    )

    experiment = record["experiment"]
    _expect(
        isinstance(experiment, dict)
        and set(experiment)
        == {
            "config_path",
            "config_raw_sha256",
            "config_typed_sha256",
            "dataset_id",
            "dataset_manifest_sha256",
            "experiment_id",
            "model_id",
            "source_revision",
            "task_index_sha256",
            "tokenizer_fit_record_sha256",
            "tokenizer_sha256",
        },
        "experiment identity fields differ from schema",
    )
    _expect(HEX_40.fullmatch(experiment["source_revision"] or "") is not None, "source revision is malformed")
    for field in (
        "config_raw_sha256",
        "config_typed_sha256",
        "dataset_id",
        "dataset_manifest_sha256",
        "task_index_sha256",
        "tokenizer_fit_record_sha256",
        "tokenizer_sha256",
    ):
        _expect(HEX_64.fullmatch(experiment[field] or "") is not None, f"{field} is malformed")

    config_raw = _repository_file(experiment["config_path"], limit=16 * 1024)
    _expect(_sha256(config_raw) == experiment["config_raw_sha256"], "tracked configuration SHA-256 differs from admission record")
    try:
        config = json.loads(config_raw)
    except json.JSONDecodeError as error:
        raise AdmissionRecordError("tracked configuration JSON is invalid") from error
    canonical_config = (json.dumps(config, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    _expect(config_raw == canonical_config, "tracked configuration is not canonical compact JSON")
    _expect(config.get("experiment_id") == experiment["experiment_id"], "configuration experiment ID differs")
    _expect(experiment["model_id"] == "xynoos-cyber-0.1", "model identity differs from the accepted candidate")
    _expect(config.get("repository_id") == "samuelindra123/xynoos-cyber-model", "configuration repository identity differs")
    _expect(config.get("source_revision") == experiment["source_revision"], "configuration source revision differs")
    _expect(config.get("dataset_id") == experiment["dataset_id"], "configuration dataset ID differs")
    _expect(config.get("dataset_manifest_sha256") == experiment["dataset_manifest_sha256"], "configuration manifest identity differs")
    _expect(config.get("tokenizer_sha256") == experiment["tokenizer_sha256"], "configuration tokenizer identity differs")

    dataset_root = _repository_directory(config.get("dataset_root"))
    manifest_raw = _repository_file("manifest.json", base=dataset_root, limit=64 * 1024)
    task_index_raw = _repository_file("task-index.json", base=dataset_root, limit=64 * 1024)
    _expect(_sha256(manifest_raw) == experiment["dataset_manifest_sha256"], "dataset manifest SHA-256 differs")
    _expect(_sha256(task_index_raw) == experiment["task_index_sha256"], "task-index SHA-256 differs")
    try:
        task_index = json.loads(task_index_raw)
    except json.JSONDecodeError as error:
        raise AdmissionRecordError("task-index JSON is invalid") from error
    _expect(task_index.get("dataset_id") == experiment["dataset_id"], "task-index dataset ID differs")
    _expect(task_index.get("dataset_manifest_sha256") == experiment["dataset_manifest_sha256"], "task-index manifest identity differs")
    _expect(task_index.get("tokenizer_artifact_sha256") == experiment["tokenizer_sha256"], "task-index tokenizer identity differs")

    for field, identity_field in (
        ("tokenizer_artifact", "tokenizer_sha256"),
        ("tokenizer_fit_record", "tokenizer_fit_record_sha256"),
    ):
        raw = _repository_file(config.get(field), limit=1024 * 1024)
        _expect(_sha256(raw) == experiment[identity_field], f"{field} SHA-256 differs")

    budget = record["budget"]
    _expect(set(budget) == {"first_training", "qualification"}, "budget fields differ from schema")
    limits = config["limits"]
    schedule = config["schedule"]
    program = config["program_work"]
    first = budget["first_training"]
    _expect(
        first
        == {
            "max_cumulative_runtime_seconds": limits["max_runtime_seconds"],
            "max_lineage_work_units": limits["cumulative_work"],
            "max_process_attempts": limits["max_process_attempts"],
            "max_program_work_units": program["ceiling"],
            "max_runtime_per_process_seconds": limits["max_attempt_runtime_seconds"],
            "max_successful_updates": schedule["total_updates"],
            "max_update_attempts": limits["max_updates"],
            "supervised_targets": 95,
        },
        "first-training budget differs from the frozen config",
    )
    qualification = budget["qualification"]
    run_count = qualification.get("run_count") if isinstance(qualification, dict) else None
    _expect(
        qualification
        == {
            "max_aggregate_cumulative_runtime_seconds": run_count * first["max_cumulative_runtime_seconds"] if isinstance(run_count, int) else None,
            "max_aggregate_program_work_units": run_count * first["max_program_work_units"] if isinstance(run_count, int) else None,
            "max_manifest_bytes_per_run": MAX_TOTAL_BYTES,
            "run_count": 3,
        },
        "qualification budget differs from three frozen runs",
    )

    conditions = record["conditions"]
    _expect(isinstance(conditions, dict) and set(conditions) == REQUIRED_CONDITIONS, "admission conditions are missing or unexpected")
    blocking = []
    for name, value in conditions.items():
        _expect(
            isinstance(value, dict)
            and set(value) == {"evidence", "evidence_ref", "passed"},
            f"condition {name} has invalid fields",
        )
        _expect(isinstance(value["passed"], bool), f"condition {name} must have a boolean result")
        _expect(isinstance(value["evidence"], str) and bool(value["evidence"].strip()), f"condition {name} requires evidence or a pending reason")
        evidence_ref = value["evidence_ref"]
        _expect(isinstance(evidence_ref, str) and bool(evidence_ref.strip()), f"condition {name} requires an evidence reference")
        _expect(
            _valid_evidence_reference(
                evidence_ref, allow_test_evidence=allow_test_evidence
            ),
            f"condition {name} requires a typed, nonempty evidence reference",
        )
        if not value["passed"]:
            blocking.append(name)

    observed = record["observed"]
    _expect(
        isinstance(observed, dict)
        and set(observed)
        == {
            "first_training_dispatches",
            "first_training_optimizer_updates",
            "first_training_program_work_units",
            "first_training_runtime_ns",
            "objective_a_optimizer_updates",
            "private_external_transfer_events",
            "qualification_checkpoints",
            "qualification_optimizer_updates",
            "qualification_program_work_units",
            "qualification_runs_attempted",
            "qualification_runs_completed",
            "qualification_runtime_ns",
            "trained_checkpoints",
        },
        "observed-result fields differ from schema",
    )
    for name, value in observed.items():
        _expect(isinstance(value, int) and not isinstance(value, bool) and value >= 0, f"observed {name} must be a nonnegative integer")

    run_evidence = record["run_evidence"]
    _expect(isinstance(run_evidence, list), "run_evidence must be a list")
    receipts = {}
    receipt_ids = set()
    for receipt in run_evidence:
        _expect(isinstance(receipt, dict) and set(receipt) == RUN_EVIDENCE_FIELDS, "run-evidence fields differ from schema")
        slot = receipt["run_slot"]
        _expect(isinstance(slot, str) and slot in RUN_SLOTS, "run evidence has an unknown training slot")
        _expect(slot not in receipts, "run evidence repeats a finite training slot")
        receipts[slot] = receipt
        run_id = receipt["run_id"]
        _expect(isinstance(run_id, str) and run_id.isdecimal(), "run evidence ID must be decimal text")
        _expect(run_id not in receipt_ids, "run evidence repeats a workflow run ID")
        receipt_ids.add(run_id)
        _expect(
            isinstance(receipt["run_attempt"], int)
            and not isinstance(receipt["run_attempt"], bool)
            and receipt["run_attempt"] == 1,
            "workflow reruns are not permitted in run evidence",
        )
        _expect(isinstance(receipt["head_sha"], str) and HEX_40.fullmatch(receipt["head_sha"]) is not None, "run evidence head SHA is malformed")
        _expect(receipt["config_raw_sha256"] == experiment["config_raw_sha256"], "run evidence config SHA differs from admission")
        _expect(isinstance(receipt["conclusion"], str) and receipt["conclusion"] in KNOWN_CONCLUSIONS, "run evidence conclusion is invalid")
        for field in ("program_work_units", "runtime_ns", "optimizer_updates", "supervised_targets"):
            _expect(isinstance(receipt[field], int) and not isinstance(receipt[field], bool) and receipt[field] >= 0, f"run evidence {field} must be a nonnegative integer")
        for field in ("checkpoint_sha256", "private_manifest_sha256"):
            digest = receipt[field]
            _expect(digest is None or (isinstance(digest, str) and HEX_64.fullmatch(digest) is not None), f"run evidence {field} is malformed")
        if receipt["conclusion"] == SUCCESSFUL_CONCLUSION:
            _expect(receipt["program_work_units"] > 0 and receipt["runtime_ns"] > 0, "successful run evidence requires positive work and runtime")
            _expect(receipt["optimizer_updates"] == first["max_successful_updates"], "successful run evidence has an incomplete update schedule")
            _expect(receipt["supervised_targets"] == first["supervised_targets"], "successful run evidence has the wrong supervised-target count")
            _expect(receipt["checkpoint_sha256"] is not None, "successful run evidence requires a final checkpoint digest")
            _expect(receipt["private_manifest_sha256"] is not None, "successful run evidence requires a private-store manifest digest")
        _expect(receipt["program_work_units"] <= first["max_program_work_units"], "run evidence exceeds the per-run program-work cap")
        _expect(receipt["runtime_ns"] <= first["max_cumulative_runtime_seconds"] * 1_000_000_000, "run evidence exceeds the per-run runtime cap")

    ordered_slots = sorted(receipts, key=RUN_SLOTS.__getitem__)
    _expect(ordered_slots == list(receipts), "run evidence must be recorded in slot order")
    for slot, required_prior in (
        ("qualification-2", ("qualification-1",)),
        ("qualification-3", ("qualification-1", "qualification-2")),
        ("first-training", ("qualification-1", "qualification-2", "qualification-3")),
    ):
        if slot in receipts:
            _expect(
                all(
                    prior in receipts and receipts[prior]["conclusion"] == SUCCESSFUL_CONCLUSION
                    for prior in required_prior
                ),
                f"run evidence slot {slot} lacks successful required prior slots",
            )

    qualification_receipts = [
        receipts[slot] for slot in receipts if slot.startswith("qualification-")
    ]
    official_receipts = [
        receipts[slot] for slot in receipts if slot == "first-training"
    ]
    derived_observed = {
        "qualification_runs_attempted": len(qualification_receipts),
        "qualification_runs_completed": sum(r["conclusion"] == SUCCESSFUL_CONCLUSION for r in qualification_receipts),
        "qualification_program_work_units": sum(r["program_work_units"] for r in qualification_receipts),
        "qualification_runtime_ns": sum(r["runtime_ns"] for r in qualification_receipts),
        "qualification_optimizer_updates": sum(r["optimizer_updates"] for r in qualification_receipts),
        "qualification_checkpoints": sum(r["checkpoint_sha256"] is not None for r in qualification_receipts),
        "first_training_dispatches": len(official_receipts),
        "first_training_program_work_units": sum(r["program_work_units"] for r in official_receipts),
        "first_training_runtime_ns": sum(r["runtime_ns"] for r in official_receipts),
        "first_training_optimizer_updates": sum(r["optimizer_updates"] for r in official_receipts),
        "trained_checkpoints": sum(r["conclusion"] == SUCCESSFUL_CONCLUSION and r["checkpoint_sha256"] is not None for r in official_receipts),
    }
    derived_observed["objective_a_optimizer_updates"] = (
        derived_observed["qualification_optimizer_updates"]
        + derived_observed["first_training_optimizer_updates"]
    )
    for name, value in derived_observed.items():
        _expect(observed[name] == value, f"observed {name} differs from the bound run receipts")
    _expect(observed["qualification_runs_attempted"] <= qualification["run_count"], "qualification attempt count exceeds its authorization")
    _expect(observed["qualification_runs_completed"] <= observed["qualification_runs_attempted"], "completed qualification runs exceed attempted runs")
    _expect(observed["first_training_dispatches"] <= 1, "first-training dispatch count exceeds its one-run authorization")
    _expect(observed["trained_checkpoints"] <= observed["first_training_dispatches"], "trained checkpoints exceed first-training dispatches")
    _expect(observed["qualification_checkpoints"] <= observed["qualification_runs_attempted"], "qualification checkpoints exceed attempted runs")
    _expect(observed["qualification_optimizer_updates"] <= 14 * observed["qualification_runs_attempted"], "qualification optimizer updates exceed the attempted-run cap")
    _expect(observed["qualification_optimizer_updates"] >= 14 * observed["qualification_runs_completed"], "completed qualification runs lack their full optimizer updates")
    _expect(observed["qualification_checkpoints"] >= observed["qualification_runs_completed"], "completed qualification runs lack final checkpoints")
    _expect(observed["first_training_optimizer_updates"] <= 14 * observed["first_training_dispatches"], "first-training optimizer updates exceed the one-run cap")
    if observed["trained_checkpoints"] > 0:
        _expect(observed["first_training_optimizer_updates"] == 14, "trained checkpoint lacks the complete first-training schedule")
    _expect(
        observed["objective_a_optimizer_updates"]
        == observed["qualification_optimizer_updates"] + observed["first_training_optimizer_updates"],
        "Objective A optimizer update total differs from its qualification and first-training totals",
    )
    _expect(observed["qualification_program_work_units"] <= qualification["max_aggregate_program_work_units"], "qualification work exceeds its aggregate authorization")
    _expect(observed["qualification_runtime_ns"] <= qualification["max_aggregate_cumulative_runtime_seconds"] * 1_000_000_000, "qualification runtime exceeds its aggregate authorization")
    _expect(observed["first_training_program_work_units"] <= first["max_program_work_units"], "first-training work exceeds its run authorization")
    _expect(observed["first_training_runtime_ns"] <= first["max_cumulative_runtime_seconds"] * 1_000_000_000, "first-training runtime exceeds its run authorization")
    _expect(
        observed["qualification_program_work_units"] + observed["first_training_program_work_units"]
        <= qualification["max_aggregate_program_work_units"] + first["max_program_work_units"],
        "combined qualification and first-training work exceeds its authorization",
    )
    _expect(
        observed["qualification_runtime_ns"] + observed["first_training_runtime_ns"]
        <= (qualification["max_aggregate_cumulative_runtime_seconds"] + first["max_cumulative_runtime_seconds"]) * 1_000_000_000,
        "combined qualification and first-training runtime exceeds its authorization",
    )
    if observed["private_external_transfer_events"] > 0:
        _expect(conditions["private_checkpoint_destination_approved"]["passed"], "external transfer requires an approved private destination")
        _expect(conditions["synthetic_recovery_exercise_authorized"]["passed"], "external transfer requires synthetic exercise authorization")
    if conditions["synthetic_recovery_exercise_authorized"]["passed"]:
        _expect(conditions["private_checkpoint_destination_approved"]["passed"], "synthetic recovery authorization requires an approved private destination")
    if conditions["three_workload_qualifications_authorized"]["passed"]:
        _expect(conditions["aggregate_experiment_budget_approved"]["passed"], "qualification authorization requires its aggregate budget approval")
    if observed["qualification_runs_attempted"] > 0:
        _expect(conditions["three_workload_qualifications_authorized"]["passed"], "qualification attempts require explicit authorization")
        qualification_prerequisites = REQUIRED_CONDITIONS - {
            "three_workload_qualifications_authorized",
            "three_workload_qualifications_passed",
            "first_training_dispatch_authorized",
        }
        _expect(
            all(conditions[name]["passed"] for name in qualification_prerequisites),
            "qualification attempts require accepted engine, protocol, resource policy, and private recovery gates",
        )
    if conditions["three_workload_qualifications_passed"]["passed"]:
        _expect(observed["qualification_runs_completed"] == qualification["run_count"], "all three qualification results are required")
        _expect(conditions["three_workload_qualifications_authorized"]["passed"], "qualification results require explicit run authorization")
        _expect(conditions["external_recovery_exercise_passed"]["passed"], "qualifications require tested external checkpoint recovery")
    _expect(observed["first_training_dispatches"] == 0 or conditions["first_training_dispatch_authorized"]["passed"], "training dispatch is recorded without dispatch authorization")

    storage = record["private_storage"]
    _expect(
        isinstance(storage, dict)
        and set(storage)
        == {
            "backup_rule",
            "cleanup_owner",
            "credential_scope",
            "destination_id",
            "permitted_readers",
            "posix_features",
            "provider",
            "retention_days",
            "revocation_procedure",
        },
        "private-storage fields differ from schema",
    )
    feature_names = {
        "atomic_same_filesystem_directory_rename",
        "directory_fsync",
        "file_fsync",
        "flock",
    }
    features = storage["posix_features"]
    _expect(isinstance(features, dict) and set(features) == feature_names, "private-storage POSIX capabilities differ from schema")
    _expect(all(isinstance(value, bool) for value in features.values()), "private-storage capabilities must be booleans")
    if conditions["private_checkpoint_destination_approved"]["passed"]:
        _expect(
            all(
                isinstance(storage[name], str) and bool(storage[name].strip())
                for name in ("backup_rule", "cleanup_owner", "credential_scope", "destination_id", "provider", "revocation_procedure")
            ),
            "approved private storage requires exact destination and lifecycle details",
        )
        _expect(
            isinstance(storage["permitted_readers"], list)
            and bool(storage["permitted_readers"])
            and all(isinstance(reader, str) and reader.strip() for reader in storage["permitted_readers"]),
            "approved private storage requires an explicit reader list",
        )
        _expect(isinstance(storage["retention_days"], int) and not isinstance(storage["retention_days"], bool) and storage["retention_days"] > 0, "approved private storage requires a positive retention period")
        _expect(all(features.values()), "approved private storage must support all required POSIX operations")
    else:
        _expect(
            all(storage[name] is None for name in ("backup_rule", "cleanup_owner", "credential_scope", "destination_id", "provider", "retention_days", "revocation_procedure"))
            and storage["permitted_readers"] == []
            and not any(features.values()),
            "unapproved private storage must not contain a configured destination",
        )
    if conditions["external_recovery_exercise_passed"]["passed"]:
        _expect(conditions["private_checkpoint_destination_approved"]["passed"], "external recovery requires an approved private destination")
        _expect(conditions["synthetic_recovery_exercise_authorized"]["passed"], "external recovery requires synthetic exercise authorization")
        _expect(observed["private_external_transfer_events"] > 0, "external recovery requires a completed transfer event")
    if observed["first_training_optimizer_updates"] > 0 or observed["trained_checkpoints"] > 0:
        _expect(conditions["first_training_dispatch_authorized"]["passed"], "training artifacts require first-training dispatch authorization")

    if conditions["accepted_source_sha_confirmed"]["passed"]:
        _expect(record.get("accepted_source_sha") == experiment["source_revision"], "accepted source SHA does not match the frozen run")
    else:
        _expect(record.get("accepted_source_sha") is None, "unaccepted source SHA must be null")
    if conditions["engine_accepted_by_owner"]["passed"]:
        _expect(conditions["accepted_source_sha_confirmed"]["passed"], "engine acceptance requires an accepted source SHA")
    if conditions["first_training_dispatch_authorized"]["passed"]:
        prerequisites = REQUIRED_CONDITIONS - {"first_training_dispatch_authorized"}
        _expect(all(conditions[name]["passed"] for name in prerequisites), "first-training authorization requires every admission prerequisite")
    expected_status = "ready" if not blocking else "blocked"
    _expect(record.get("admission_status") == expected_status, "admission status does not match its conditions")
    phase_conditions = (
        REQUIRED_CONDITIONS
        if phase == "first-training" or phase == "status"
        else QUALIFICATION_CONDITIONS
    )
    phase_blocking = sorted(
        name for name in phase_conditions if not conditions[name]["passed"]
    )
    phase_status = "ready" if not phase_blocking else "blocked"
    return {
        "admission_status": expected_status,
        "blocking_conditions": sorted(blocking),
        "experiment_id": experiment["experiment_id"],
        "identity_verified": True,
        "observed": observed,
        "phase": phase,
        "phase_blocking_conditions": phase_blocking,
        "phase_status": phase_status,
        "source_revision": experiment["source_revision"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", nargs="?", type=Path, default=DEFAULT_RECORD)
    parser.add_argument(
        "--phase",
        choices=("status", "qualification", "first-training"),
        default="status",
        help="required gate set; qualification can be ready before its results exist",
    )
    args = parser.parse_args(argv)
    try:
        result = verify_record(args.record, phase=args.phase)
    except (OSError, TypeError, KeyError, AdmissionRecordError) as error:
        print(f"training admission record: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["phase_status"] == "ready" else 2


if __name__ == "__main__":
    raise SystemExit(main())
