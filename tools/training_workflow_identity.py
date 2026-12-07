"""Identity checks shared by bounded training-workflow controls."""

import re


_HEX_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_HEX_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def native_run_config_sha256(validation_report, raw_config_sha256, source_sha):
    """Return the native config digest after checking its raw-file provenance."""
    if not isinstance(validation_report, dict) or validation_report.get("status") != "valid":
        raise ValueError("native configuration validation report is missing or invalid")
    if not _HEX_SHA256.fullmatch(raw_config_sha256 or ""):
        raise ValueError("raw configuration digest must be a lowercase SHA-256 value")
    if not _HEX_COMMIT.fullmatch(source_sha or ""):
        raise ValueError("source revision must be a lowercase commit SHA")
    if validation_report.get("source_revision") != source_sha:
        raise ValueError("native validation report is bound to a different source revision")
    if validation_report.get("configuration_file_sha256") != raw_config_sha256:
        raise ValueError("native validation report is bound to different configuration bytes")
    run_config_sha256 = validation_report.get("run_config_sha256")
    if not isinstance(run_config_sha256, str) or not _HEX_SHA256.fullmatch(run_config_sha256):
        raise ValueError("native run-configuration digest is missing or malformed")
    return run_config_sha256


def require_native_run_config_sha256(
    validation_report, raw_config_sha256, source_sha, expected_run_config_sha256
):
    """Require native validation to match the frozen typed configuration digest."""
    if not _HEX_SHA256.fullmatch(expected_run_config_sha256 or ""):
        raise ValueError("expected native run-configuration digest must be a lowercase SHA-256 value")
    observed = native_run_config_sha256(
        validation_report, raw_config_sha256, source_sha
    )
    if observed != expected_run_config_sha256:
        raise ValueError("native run-configuration digest differs from the frozen experiment identity")
    return observed


def require_admitted_experiment_config(
    admission, config_path, raw_config_sha256, config
):
    """Bind the dispatched JSON and its non-native fields to admission."""
    if not isinstance(admission, dict) or not isinstance(config, dict):
        raise ValueError("admission and experiment configuration must be objects")
    experiment = admission.get("experiment")
    if not isinstance(experiment, dict):
        raise ValueError("admission experiment identity is missing")
    if config_path != experiment.get("config_path"):
        raise ValueError("dispatched configuration path differs from admission")
    if raw_config_sha256 != experiment.get("config_raw_sha256"):
        raise ValueError("dispatched configuration digest differs from admission")
    for config_field, admission_field in (
        ("experiment_id", "experiment_id"),
        ("dataset_id", "dataset_id"),
        ("dataset_manifest_sha256", "dataset_manifest_sha256"),
        ("tokenizer_sha256", "tokenizer_sha256"),
        ("source_revision", "source_revision"),
    ):
        if config.get(config_field) != experiment.get(admission_field):
            raise ValueError(f"dispatched {config_field} differs from admission")
    return True


def final_validation_uses_run_config(final_validation_state, run_config_sha256):
    """Bind final validation state to the native digest, not the raw JSON hash."""
    return (
        isinstance(final_validation_state, dict)
        and final_validation_state.get("config_sha256") == run_config_sha256
    )


def matches_run_identity(record, expected_identity):
    """Check the wrapper identity fields on a structured runtime record."""
    return isinstance(record, dict) and all(
        record.get(field) == value for field, value in expected_identity.items()
    )


def require_exact_foundation_ci(workflow_run_pages, head_sha):
    """Require the latest Foundation CI result to pass on the exact config head."""
    if not _HEX_COMMIT.fullmatch(head_sha or ""):
        raise ValueError("configuration head must be a lowercase commit SHA")
    pages = workflow_run_pages if isinstance(workflow_run_pages, list) else [workflow_run_pages]
    if not pages or any(not isinstance(page, dict) for page in pages):
        raise ValueError("Foundation CI run history is invalid")
    candidates = []
    for page in pages:
        runs = page.get("workflow_runs")
        if not isinstance(runs, list) or any(not isinstance(run, dict) for run in runs):
            raise ValueError("Foundation CI run history page is invalid")
        candidates.extend(
            run
            for run in runs
            if run.get("name") == "Foundation CI" and run.get("head_sha") == head_sha
        )
    if not candidates:
        raise ValueError("Foundation CI has no result for the exact configuration head")
    latest = max(candidates, key=lambda run: int(run.get("id", 0)))
    if latest.get("status") != "completed" or latest.get("conclusion") != "success":
        raise ValueError("latest Foundation CI result for the exact head did not pass")
    return str(latest["id"])
