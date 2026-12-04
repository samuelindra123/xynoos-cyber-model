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
