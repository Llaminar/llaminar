#!/usr/bin/env python3
## @file wait_for_master_image_gate.py
# @brief Wait for exact master image publication from a push or explicit CI run.
"""Wait for exact master image publication from a push or explicit CI run.

Release certification cannot use a mutable ``master`` tag or assume GitHub
scheduled image CI before certification started. Both supported triggers
execute the same build and publication transaction in ``ci.yml``. Explicit
runs admit an exact source after documentation/CI maintenance skipped push CI.
This metadata-only wait consumes no accelerator lease; the later certification
jobs pull source-pinned ``master-<sha>`` tags and reauthenticate labels.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time


def github_json(endpoint: str, *fields: str) -> dict:
    """Read GitHub API metadata with the workflow's short-lived token."""
    command = ["gh", "api", "--method", "GET", endpoint]
    for field in fields:
        command.extend(("-f", field))
    return json.loads(subprocess.check_output(command, text=True))


def matching_ci_runs(response: dict, revision: str) -> list[dict]:
    """Select exact master publication runs from the canonical CI endpoint.

    Args:
        response: Workflow-run metadata already scoped to ``ci.yml``.
        revision: Full source commit required by release certification.

    Returns:
        Push or explicit manual runs for that commit on master. Other
        branches, revisions and triggers cannot admit the release source.
    """
    return [run for run in response.get("workflow_runs", [])
            if run.get("head_sha") == revision and run.get("head_branch") == "master"
            and run.get("event") in {"push", "workflow_dispatch"}]


def wait_for_image_gate(repository: str, revision: str, timeout_seconds: int,
                        poll_seconds: int = 20, *, allow_ancestor: bool = False) -> int:
    """Wait for the same exact-source publication contract on either CI trigger.

    Args:
        repository: GitHub owner/repository holding the canonical workflow.
        revision: Full master commit required by release certification.
        timeout_seconds: Maximum metadata-admission wait.
        poll_seconds: Delay between workflow metadata reads.
        allow_ancestor: Allow certifying an older commit on protected master history.

    Returns:
        Identifier of a successful exact-source master image publication.

    Raises:
        ValueError: Master has moved (unless ``allow_ancestor``), revision is
            outside protected master history, or all exact-source runs finished red.
        TimeoutError: Publication did not finish within the admission budget.
    """
    branch = github_json(f"repos/{repository}/branches/master")
    if allow_ancestor:
        comparison = github_json(f"repos/{repository}/compare/{revision}...{branch['commit']['sha']}")
        if comparison.get('status') not in ('ahead', 'identical'):
            raise ValueError('release image source is outside protected master history')
    elif branch.get("commit", {}).get("sha") != revision:
        raise ValueError("release revision is no longer the current master branch tip")
    deadline = time.monotonic() + timeout_seconds
    observed = None
    while True:
        response = github_json(
            f"repos/{repository}/actions/workflows/ci.yml/runs",
            "branch=master", f"head_sha={revision}", "per_page=20")
        runs = matching_ci_runs(response, revision)
        if allow_ancestor and branch['commit']['sha'] != revision and not runs:
            raise ValueError('historical master source has no image publication; choose a published master commit')
        complete = [run for run in runs if run.get("status") == "completed"]
        passed = [run for run in complete if run.get("conclusion") == "success"]
        if passed:
            identifier = int(passed[0]["id"])
            print(f"[release-cert] exact master image gate passed run={identifier} revision={revision}",
                  flush=True)
            return identifier
        active = [run for run in runs if run.get("status") != "completed"]
        if complete and not active:
            raise ValueError("exact master image gate completed without publishing both ISAs")
        state = (runs[0].get("status"), runs[0].get("conclusion")) if runs else ("queued", None)
        if state != observed:
            print(f"[release-cert] waiting for exact master image gate revision={revision} "
                  f"state={state[0]} conclusion={state[1]}", flush=True)
            observed = state
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("exact master image gate did not complete within the wait budget")
        time.sleep(min(poll_seconds, remaining))


def main(argv: list[str] | None = None) -> int:
    """Validate immutable identity before waiting for the ordinary master CI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=4 * 60 * 60)
    parser.add_argument('--allow-ancestor', action='store_true',
                        help='admit a historical protected-master commit already published by CI')
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("--repository requires OWNER/REPO")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision requires a full Git SHA")
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    wait_for_image_gate(args.repository, args.revision, args.timeout_seconds,
                        allow_ancestor=args.allow_ancestor)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, TimeoutError, OSError, subprocess.SubprocessError) as error:
        print(f"[release-cert] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
