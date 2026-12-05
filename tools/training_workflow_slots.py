"""Fail-closed finite admission for Objective A v4 Actions runs."""

import argparse
import json
import re
import sys


RUN_SLOTS = frozenset(
    {"qualification-1", "qualification-2", "qualification-3", "first-training"}
)
RUN_TITLE_PREFIX = "XYNOOS Objective A v4 "
_HEX_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class RunSlotError(ValueError):
    """A requested workflow run slot is invalid or already consumed."""


def _workflow_run_pages(value):
    pages = value if isinstance(value, list) else [value]
    if not pages or any(not isinstance(page, dict) for page in pages):
        raise RunSlotError("workflow run history response is invalid")
    runs = []
    for page in pages:
        page_runs = page.get("workflow_runs")
        if not isinstance(page_runs, list) or any(not isinstance(run, dict) for run in page_runs):
            raise RunSlotError("workflow run history page is invalid")
        runs.extend(page_runs)
    return runs


def verify_run_slot(
    *, slot, config_sha256, authorized, run_attempt, ref, current_run_id, workflow_runs
):
    """Validate a preflight or consume one frozen training slot exactly once."""
    if not isinstance(authorized, bool):
        raise RunSlotError("training authorization must be boolean")
    if not isinstance(run_attempt, int) or isinstance(run_attempt, bool) or run_attempt < 1:
        raise RunSlotError("workflow run attempt is invalid")
    if not isinstance(current_run_id, str) or not current_run_id.isdecimal():
        raise RunSlotError("workflow run ID is invalid")
    if not isinstance(slot, str):
        raise RunSlotError("workflow run slot is invalid")
    if not _HEX_SHA256.fullmatch(config_sha256 or ""):
        raise RunSlotError("workflow requires a lowercase configuration SHA-256")
    if ref != "refs/heads/main":
        raise RunSlotError("workflow dispatches are permitted only from main")
    if run_attempt != 1:
        raise RunSlotError("workflow reruns are prohibited; every attempt consumes its slot")
    if not authorized:
        if slot != "preflight":
            raise RunSlotError("validation-only dispatches must use the preflight slot")
    elif slot not in RUN_SLOTS:
        raise RunSlotError("authorized training requires one of the four finite run slots")

    previous = {}
    preflight_seen = False
    for run in _workflow_run_pages(workflow_runs):
        if str(run.get("id", "")) == current_run_id:
            continue
        if run.get("event") != "workflow_dispatch":
            continue
        title = run.get("display_title")
        if not isinstance(title, str):
            raise RunSlotError("workflow run history contains an unidentifiable dispatch")
        if not title.startswith(RUN_TITLE_PREFIX):
            raise RunSlotError("workflow run history contains an unidentifiable dispatch")
        if title.startswith(RUN_TITLE_PREFIX + "preflight "):
            if title != f"{RUN_TITLE_PREFIX}preflight {config_sha256}":
                raise RunSlotError("workflow history contains a preflight for a different configuration")
            if preflight_seen:
                raise RunSlotError("workflow history contains multiple preflight attempts")
            preflight_seen = True
            continue
        matched_slot = next(
            (
                used_slot
                for used_slot in RUN_SLOTS
                if title.startswith(RUN_TITLE_PREFIX + used_slot + " ")
            ),
            None,
        )
        if matched_slot is None or title != f"{RUN_TITLE_PREFIX}{matched_slot} {config_sha256}":
            raise RunSlotError("workflow run history contains an unidentifiable training slot")
        if matched_slot in previous:
            raise RunSlotError(f"training slot {matched_slot} has multiple recorded attempts")
        previous[matched_slot] = run
    if not authorized:
        if preflight_seen:
            raise RunSlotError("preflight slot was already attempted")
        if previous:
            raise RunSlotError("preflight must precede every training slot")
        return {"slot": slot, "authorized": False, "previous_training_attempts": 0}
    if slot in previous:
        raise RunSlotError(f"training slot {slot} was already attempted")
    required_prior = {
        "qualification-2": ("qualification-1",),
        "qualification-3": ("qualification-1", "qualification-2"),
        "first-training": ("qualification-1", "qualification-2", "qualification-3"),
    }.get(slot, ())
    for required_slot in required_prior:
        prior = previous.get(required_slot)
        if prior is None or prior.get("conclusion") != "success":
            raise RunSlotError(
                f"training slot {slot} requires successful prior slot {required_slot}"
            )
    return {
        "slot": slot,
        "authorized": True,
        "previous_training_attempts": len(previous),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--authorized", choices=("true", "false"), required=True)
    parser.add_argument("--run-attempt", required=True, type=int)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    try:
        history = json.load(sys.stdin)
        result = verify_run_slot(
            slot=args.slot,
            config_sha256=args.config_sha256,
            authorized=args.authorized == "true",
            run_attempt=args.run_attempt,
            ref=args.ref,
            current_run_id=args.run_id,
            workflow_runs=history,
        )
    except (OSError, json.JSONDecodeError, RunSlotError) as error:
        print(f"training run-slot admission: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
