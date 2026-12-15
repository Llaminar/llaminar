#!/usr/bin/env python3
## @file publish_release_readme.py
# @brief Fast-forward master README.md to advertise the newly published vetted release and Docker images.
"""Fast-forward master README.md to advertise the newly published vetted release and Docker images.

Runs only *after* a vetted release and its immutable GHCR image tags are live.
The commit modifies ``README.md`` only (with ``[skip ci]``), preserving linear
history on ``master`` via the dedicated ``llaminar-release-evidence`` deploy key.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))

from production_artifacts import write_json
import promote_rc_release as promoter
import rc_release_contract as contract


def git(*arguments: str, env: dict | None = None, input_bytes: bytes | None = None) -> str:
    """Run git against the repository root without mutating the working tree."""
    return subprocess.check_output(
        ["git", *arguments], cwd=ROOT, env=env, input=input_bytes,
    ).decode().strip()


def git_file(revision: str, path: str) -> bytes:
    """Read exact tracked bytes from a Git commit."""
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)


def commit_readme_payload(
    parent: str,
    readme_bytes: bytes,
    *,
    release_tag: str,
    certified_source: str,
) -> str:
    """Create a single-parent commit updating only README.md on top of parent."""
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", certified_source, parent], cwd=ROOT,
    ).returncode != 0:
        raise ValueError("Current master does not descend from the certified release commit")
    with tempfile.TemporaryDirectory(prefix="llaminar-readme-index-") as directory:
        env = {
            **os.environ,
            "GIT_INDEX_FILE": str(Path(directory) / "index"),
            "GIT_AUTHOR_NAME": "Llaminar release",
            "GIT_COMMITTER_NAME": "Llaminar release",
            "GIT_AUTHOR_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
            "GIT_COMMITTER_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
        }
        git("read-tree", parent, env=env)
        blob = git("hash-object", "-w", "--stdin", input_bytes=readme_bytes)
        git("update-index", "--add", "--cacheinfo", "100644", blob, "README.md", env=env)
        tree = git("write-tree", env=env)
        return git(
            "commit-tree", tree, "-p", parent,
            "-m", f"docs(readme): advertise release {release_tag} and Docker images [skip ci]",
            env=env,
        )


def publish(
    *,
    repository: str,
    rc_tag: str,
    revision: str,
    proof_dir: Path,
    push_url: str | None,
    run_url: str,
    published_date: str | None = None,
    plan_only: bool = False,
) -> dict:
    """Validate RC proof, render updated README.md, and fast-forward master."""
    release_tag = contract.parse_rc_tag(rc_tag)
    if git("rev-parse", "HEAD") != revision:
        raise ValueError("Checked-out HEAD does not match the certified master revision")
    tree = git("rev-parse", f"{revision}^{{tree}}")
    _, triad, certificate, lanes = promoter.load_and_validate_proof(
        proof_dir.resolve(strict=True),
        repository=repository,
        revision=revision,
        tree=tree,
        rc_tag=rc_tag,
    )
    if not published_date:
        recorded = str(certificate.get("recorded_at_utc") or "")
        published_date = (
            recorded[:10]
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", recorded)
            else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        )
    block = contract.render_readme_latest_release(
        release_tag=release_tag,
        revision=revision,
        published_date=published_date,
        repository=repository,
        triad=triad,
        lanes=lanes,
        run_url=run_url,
    )
    if plan_only:
        current = revision
    else:
        git("fetch", "origin", "refs/heads/master")
        current = git("rev-parse", "FETCH_HEAD")
    existing_bytes = git_file(current, "README.md")
    updated_text = contract.readme_with_latest_release(existing_bytes.decode("utf-8"), block)
    updated_bytes = updated_text.encode("utf-8")
    if updated_bytes == existing_bytes:
        return {
            "schema": 1,
            "repository": repository,
            "release_tag": release_tag,
            "source_sha": revision,
            "head_sha": current,
            "reused": True,
            "pushed": False,
        }
    if plan_only:
        return {
            "schema": 1,
            "repository": repository,
            "release_tag": release_tag,
            "source_sha": revision,
            "head_sha": current,
            "reused": False,
            "pushed": False,
            "readme_preview": updated_text,
        }
    if not push_url:
        raise ValueError("--push-url is required unless --plan-only is set")
    committed = commit_readme_payload(
        current,
        updated_bytes,
        release_tag=release_tag,
        certified_source=revision,
    )
    git("push", push_url, f"{committed}:refs/heads/master")
    return {
        "schema": 1,
        "repository": repository,
        "release_tag": release_tag,
        "source_sha": revision,
        "head_sha": committed,
        "reused": False,
        "pushed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--rc-tag", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--proof-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--push-url", help="Dedicated release deploy-key SSH remote")
    parser.add_argument("--run-url", default="")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("--repository requires OWNER/REPO")
    if not contract.SHA40_RE.fullmatch(args.revision):
        parser.error("--revision requires a 40-hex commit SHA")
    expected_push_url = f"git@github.com:{args.repository}.git"
    if not args.plan_only and args.push_url != expected_push_url:
        parser.error("--push-url must be the exact repository SSH URL")
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"README publication output already exists: {output}")
    output.mkdir(parents=True)
    receipt = publish(
        repository=args.repository,
        rc_tag=args.rc_tag,
        revision=args.revision,
        proof_dir=args.proof_dir,
        push_url=args.push_url,
        run_url=args.run_url,
        plan_only=args.plan_only,
    )
    preview = receipt.pop("readme_preview", None)
    if preview is not None:
        (output / "README.preview.md").write_text(preview, encoding="utf-8")
    write_json(output / "readme-publication.json", receipt)
    print(
        f"[release-readme] release={receipt['release_tag']} master={receipt['head_sha']} "
        f"reused={receipt['reused']} pushed={receipt['pushed']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"[release-readme] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
