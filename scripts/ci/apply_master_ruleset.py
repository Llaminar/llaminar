#!/usr/bin/env python3
## @file apply_master_ruleset.py
# @brief Install exact trunk-based master branch protection from the source-owned PR gates.
"""Install exact trunk-based master branch protection from the source-owned PR gates.

Llaminar uses trunk-based development on ``master`` with vetted release tags.
The ``master`` ruleset requires all three image-bound PR checks (AVX2 Unit +
hardware preflight, AVX512 Unit + host, ARM64 build and Unit + host) and blocks
direct human pushes, deletion and force pushes. Repository administrators may
explicitly bypass checks through a PR; the dedicated release-evidence deploy key
also publishes upward-only certified benchmark high-water marks on ``master``.
Never grant the general GitHub Actions app bypass: it also arms ordinary PR
auto-merge. Run without ``--apply`` to inspect the proposed rulesets.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

from wait_for_master_image_gate import github_json

MASTER_RULESET_ID = 15240606
OWNER_RULESET_ID = 26798917
MASTER_OWNER_RULESET_NAME = "Master owner approval"
MASTER_REF = "refs/heads/master"
GITHUB_ACTIONS_APP_ID = 15368
MASTER_REQUIRED_CHECKS = (
    "PR / Unit + hardware preflight (AVX2)",
    "PR / Unit + host (AVX512)",
    "ARM64 build and Unit + host",
)
RELEASE_CERTIFICATION_PHASES = (
    "Admit RC master commit and wait for published images",
    "Parallel QFN Xeon certification (4xMI50 || 2xRTX 3090)",
    "Tag vetted GHCR images, publish full release, and untag RC",
    "Publish release documentation and certificates",
    "Update README with latest release and Docker images",
)
RELEASE_DEPLOY_KEY_TITLE = "llaminar-release-evidence"
RELEASE_DEPLOY_KEY_BYPASS = [{"actor_id": None, "actor_type": "DeployKey",
                              "bypass_mode": "always"}]
# GitHub's built-in repository administrator role is 5. PR-only bypass keeps
# direct human pushes, deletion and force pushes protected.
MASTER_BYPASS_ACTORS = [*RELEASE_DEPLOY_KEY_BYPASS,
                        {"actor_id": 5, "actor_type": "RepositoryRole",
                         "bypass_mode": "pull_request"}]


def proposed_master_ruleset(current: dict) -> dict:
    """Require all trunk PR gates on master with explicit admin PR and release-key exceptions."""
    if (current.get("target") != "branch" or current.get("name") != "master"
            or current.get("conditions", {}).get("ref_name", {}).get("include")
            != ["~DEFAULT_BRANCH"]):
        raise ValueError("repository master ruleset identity changed; review manually")
    types = {rule["type"] for rule in current["rules"]}
    allowed = {"deletion", "non_fast_forward", "required_linear_history",
               "pull_request", "required_status_checks"}
    if not {"deletion", "non_fast_forward"}.issubset(types) or not types.issubset(allowed):
        raise ValueError("master ruleset contains an unknown or missing guard")
    if any(actor not in MASTER_BYPASS_ACTORS
           for actor in current.get("bypass_actors", [])):
        raise ValueError("master ruleset has an unrelated bypass actor")
    rules = [rule for rule in current["rules"] if rule["type"] in
             {"deletion", "non_fast_forward", "required_linear_history"}]
    rules.extend([
        {"type": "pull_request", "parameters": {
            "required_approving_review_count": 0,
            "dismiss_stale_reviews_on_push": False,
            "required_reviewers": [],
            "require_code_owner_review": False,
            "dismissal_restriction": {"enabled": False, "allowed_actors": []},
            "require_last_push_approval": False,
            "required_review_thread_resolution": False,
            "require_extra_approval_for_unattributed_changes": True,
            "allowed_merge_methods": ["squash"],
        }},
        {"type": "required_status_checks", "parameters": {
            "strict_required_status_checks_policy": True,
            "do_not_enforce_on_create": False,
            "required_status_checks": [
                {"context": context, "integration_id": GITHUB_ACTIONS_APP_ID}
                for context in MASTER_REQUIRED_CHECKS],
        }},
    ])
    return {"name": current["name"], "target": current["target"],
            "enforcement": "active", "bypass_actors": MASTER_BYPASS_ACTORS,
            "conditions": current["conditions"], "rules": rules}


proposed_ruleset = proposed_master_ruleset


def proposed_owner_ruleset(current: dict) -> dict:
    """Restrict the sole-owner approval policy strictly to trunk master."""
    if current.get("name") != "Owner approval" or current.get("target") != "branch":
        raise ValueError("owner approval ruleset identity changed")
    proposed = {key: current[key] for key in ("name", "target", "enforcement", "bypass_actors", "conditions", "rules")}
    proposed = json.loads(json.dumps(proposed))
    include = proposed["conditions"]["ref_name"]["include"]
    if MASTER_REF not in include:
        raise ValueError("owner approval must still protect master")
    proposed["conditions"]["ref_name"]["include"] = [MASTER_REF]
    return proposed


def master_owner_policy(owner: dict, app_id: int) -> dict:
    """Clone only owner review for master auto-merge. The app receives no CI exception."""
    if (owner["enforcement"] != "active" or [r["type"] for r in owner["rules"]] != ["pull_request"]
            or owner["rules"][0]["parameters"]["required_approving_review_count"] < 1
            or not owner["rules"][0]["parameters"].get("required_reviewers")
            or app_id <= 0 or app_id == GITHUB_ACTIONS_APP_ID
            or any(a["actor_type"] == "Integration" for a in owner["bypass_actors"])):
        raise ValueError("expected an active human review rule and a dedicated app")
    return {**owner, "name": MASTER_OWNER_RULESET_NAME,
            "conditions": {"ref_name": {"include": [MASTER_REF], "exclude": []}},
            "bypass_actors": [*owner["bypass_actors"],
                              {"actor_type": "Integration", "actor_id": app_id, "bypass_mode": "exempt"}]}


def verify_policy(installed: dict, planned: dict) -> None:
    """Verify rule content including exception membership, independent of actor order."""
    keys = planned.keys() - {"bypass_actors"}
    if (any(installed.get(k) != planned[k] for k in keys)
            or {json.dumps(a, sort_keys=True) for a in installed["bypass_actors"]} !=
               {json.dumps(a, sort_keys=True) for a in planned["bypass_actors"]}):
        raise ValueError(f"installed policy differs from {planned['name']}")


def install_policy(endpoint: str, planned: dict) -> None:
    """Write a ruleset and compare the installed policy verbatim with the proposal."""
    subprocess.run(["gh", "api", "--method", "PUT", endpoint, "--input", "-"],
                   input=json.dumps(planned), text=True, check=True,
                   stdout=subprocess.DEVNULL)
    verify_policy(github_json(endpoint), planned)


def owner_protection(repository: str, *, allow_bot: bool, apply: bool) -> dict:
    """Keep sole-owner review on master, optionally granting llaminar-bot review exemption."""
    endpoint = f"repos/{repository}/rulesets"
    existing = github_json(f"{endpoint}/{OWNER_RULESET_ID}")
    owner = proposed_owner_ruleset(existing)
    if not allow_bot:
        return owner
    installations = github_json(f"orgs/{repository.split('/')[0]}/installations", "per_page=100")
    apps = [app for app in installations["installations"] if app["app_slug"] == "llaminar-bot"]
    if (len(apps) != 1 or apps[0].get("suspended_at") or apps[0]["repository_selection"] not in ("selected", "all")
            or apps[0]["permissions"] != {"contents": "write", "pull_requests": "write", "metadata": "read"}):
        raise ValueError("install the private llaminar-bot with the documented repository permissions")
    app = github_json("apps/llaminar-bot")
    if (app["id"] != apps[0]["app_id"] or app["owner"]["type"] != "Organization"
            or app["owner"]["login"].lower() != repository.split("/")[0].lower()):
        raise ValueError("llaminar-bot must be owned by the repository organization")
    planned = {**master_owner_policy(owner, app["id"]), "name": owner["name"]}
    print(json.dumps({"owner": planned}, indent=2, sort_keys=True))
    if apply:
        install_policy(f"{endpoint}/{OWNER_RULESET_ID}", planned)
    return planned


def require_dedicated_release_key(repository: str) -> None:
    """Reject broad deploy-key bypass if another writable key is installed."""
    keys = github_json(f"repos/{repository}/keys")
    writable = [key for key in keys if not key["read_only"]]
    if (len(writable) != 1 or writable[0]["title"] != RELEASE_DEPLOY_KEY_TITLE
            or not writable[0].get("enabled", False)):
        raise ValueError("master high-water bypass requires exactly one writable deploy key: "
                         + RELEASE_DEPLOY_KEY_TITLE)


def main(argv: list[str] | None = None) -> int:
    """Show or apply one audited repository-admin ruleset update for trunk master."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="Llaminar/llaminar")
    parser.add_argument("--apply", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--master-only", action="store_true",
                       help="Update the master CI ruleset only")
    scope.add_argument("--owner-auto-merge-only", action="store_true",
                       help="Allow the registered llaminar-bot to bypass master owner review only")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("--repository requires OWNER/REPO")
    master_endpoint = f"repos/{args.repository}/rulesets/{MASTER_RULESET_ID}"
    if args.master_only:
        master = proposed_master_ruleset(github_json(master_endpoint))
        print(json.dumps({"master": master}, indent=2, sort_keys=True))
        if args.apply:
            require_dedicated_release_key(args.repository)
            install_policy(master_endpoint, master)
            print("[master-ruleset] active master policy verified", flush=True)
        return 0
    if args.owner_auto_merge_only:
        owner_protection(args.repository, allow_bot=True, apply=args.apply)
        return 0
    owner = owner_protection(args.repository, allow_bot=False, apply=False)
    master = proposed_master_ruleset(github_json(master_endpoint))
    owner_endpoint = f"repos/{args.repository}/rulesets/{OWNER_RULESET_ID}"
    print(json.dumps({"master": master, "owner": owner}, indent=2, sort_keys=True))
    if args.apply:
        require_dedicated_release_key(args.repository)
        install_policy(master_endpoint, master)
        print("[master-ruleset] active master policy verified", flush=True)
        install_policy(owner_endpoint, owner)
        print("[master-ruleset] active owner approval policy verified", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"[master-ruleset] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
