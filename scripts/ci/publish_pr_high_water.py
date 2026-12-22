#!/usr/bin/env python3
## @file publish_pr_high_water.py
# @brief Commit a certified release's upward-only benchmark marks to master with skip-ci.
"""Commit a certified release's upward-only benchmark marks to master with skip-ci.

This runs only *after* a vetted release has been published on ``master``.
The commit contains only benchmark evidence and its README presentation, never
rebuilt inference code, and fast-forwards ``master`` without rewriting history.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from production_artifacts import digest, ratchet, write_json
import publish_master_release as release
import rc_release_contract as rc_contract
import run_published_image_suite as suite

ROOT = Path(__file__).resolve().parents[2]
HIGH_WATER = "benchmarks/production/high_water.json"


def git(*arguments: str, env: dict | None = None, input_bytes: bytes | None = None) -> str:
    """Use the repository's existing authenticated origin without rewriting it."""
    return subprocess.check_output(["git", *arguments], cwd=ROOT, env=env,
                                   input=input_bytes).decode().strip()


def git_file(revision: str, path: str) -> bytes:
    """Read tracked bytes exactly, including significant trailing whitespace."""
    return subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT)


def proposed_payloads(
    evidence: dict,
    baseline: dict,
    master_tip: str,
    tip_baseline: dict,
    *,
    release_tag: str | None = None,
    published_date: str | None = None,
) -> dict[str, bytes]:
    """Recompute one cross-ISA ratchet from the certified source baseline."""
    if any(report["baseline_digest"] != digest(baseline)
           for report in evidence["benchmarks"].values()):
        raise ValueError("release benchmarks used a different source high-water baseline")
    rows = [row for isa in suite.ISAS for row in evidence["benchmarks"][isa]["cells"]]
    _, comparisons = ratchet(baseline, rows)
    if not all(comparison["passed"] for comparison in comparisons):
        raise ValueError("red benchmark cannot advance high water")
    if tip_baseline['regression_threshold_pct'] != baseline['regression_threshold_pct']:
        raise ValueError('master changed benchmark policy while the release was being certified')
    # Later master marks may exceed this certified commit's baseline. Keep
    # those upward-only values; never overwrite a concurrent gain.
    proposed, _ = ratchet(tip_baseline, rows)
    result = evidence["result"]
    readme = suite.readme_with_results(
        git_file(master_tip, "README.md").decode(), result)
    if (release_tag is not None
            and rc_contract.README_RELEASE_BEGIN in readme
            and rc_contract.README_RELEASE_END in readme):
        source = evidence["pair"]["source"]["revision"]
        repo = evidence["pair"]["repository"]
        block = rc_contract.render_readme_latest_release(
            release_tag=release_tag,
            revision=source,
            published_date=published_date or "",
            repository=repo,
        )
        readme = rc_contract.readme_with_latest_release(readme, block)
    return {
        HIGH_WATER: (json.dumps(proposed, indent=2, sort_keys=True) + "\n").encode(),
        str(suite.REPORT_DIRECTORY / "results.json"):
            (json.dumps(result, indent=2, sort_keys=True) + "\n").encode(),
        str(suite.REPORT_DIRECTORY / "benchmarks.svg"):
            (evidence["benchmark_directory"] / "benchmarks.svg").read_bytes(),
        "README.md": readme.encode(),
    }


def commit_payloads(parent: str, payloads: dict[str, bytes], certified_source: str) -> str:
    """Record one fast-forward benchmark evidence commit on master."""
    if subprocess.run(['git', 'merge-base', '--is-ancestor', certified_source, parent], cwd=ROOT).returncode != 0:
        raise ValueError('current master does not descend from the certified release commit')
    with tempfile.TemporaryDirectory(prefix="llaminar-benchmark-index-") as directory:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(directory) / "index"),
               "GIT_AUTHOR_NAME": "Llaminar benchmarks",
               "GIT_COMMITTER_NAME": "Llaminar benchmarks",
               "GIT_AUTHOR_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com",
               "GIT_COMMITTER_EMAIL": "41898282+github-actions[bot]@users.noreply.github.com"}
        git("read-tree", parent, env=env)
        for path, content in payloads.items():
            blob = git("hash-object", "-w", "--stdin", input_bytes=content)
            git("update-index", "--add", "--cacheinfo", "100644", blob, path, env=env)
        tree = git("write-tree", env=env)
        return git("commit-tree", tree, "-p", parent,
                   "-m", f"benchmarks: certified high water for {certified_source[:12]} [skip ci]", env=env)


def publish(repository: str, master_sha: str, output: Path,
            push_url: str) -> dict:
    """Reauthenticate master release proof and fast-forward master with high-water marks."""
    if git("rev-parse", "HEAD") != master_sha:
        raise ValueError("high-water checkout is not the released master commit")
    master_tree = git("rev-parse", f"{master_sha}^{{tree}}")
    run = release.certified_release_run(repository, master_sha)
    proof = release.download_proof(repository, int(run['id']), master_sha, output)
    evidence = release.validate_proof(proof['preflight'], proof['benchmarks'], repository, master_sha, master_tree,
        coding_directory=proof['opencode'], accuracy_directory=proof['accuracy'],
        source_directory=proof['source'])
    if json.loads((proof['release-eligibility'] / 'release-certificate.json').read_text()) != release.release_certificate(evidence):
        raise ValueError('release eligibility certificate changed before high-water publication')
    evidence['benchmark_directory'] = proof['benchmarks']
    source = evidence['pair']['source']['revision']
    git('fetch', 'origin', 'refs/heads/master')
    current = git('rev-parse', 'FETCH_HEAD')
    baseline = json.loads(git_file(source, HIGH_WATER))
    latest = json.loads(git_file(current, HIGH_WATER))
    release_tag = None
    published_date = None
    try:
        rel_rows = release.github_json(f"repos/{repository}/releases", "per_page=100")
        matched = next(
            (r for r in rel_rows if not r.get("draft") and r.get("target_commitish") == master_sha
             and rc_contract.is_final_release_tag(r.get("tag_name", ""))),
            None,
        )
        if matched is not None:
            release_tag = matched["tag_name"]
            published_date = str(matched.get("published_at") or "")[:10]
    except Exception:
        pass
    payloads = proposed_payloads(
        evidence, baseline, current, latest,
        release_tag=release_tag, published_date=published_date,
    )
    if all(git_file(current, path) == content for path, content in payloads.items()):
        return dict(schema=2, master_sha=master_sha, head_sha=current, source_sha=source, reused=True)
    committed = commit_payloads(current, payloads, source)
    git('push', push_url, f'{committed}:refs/heads/master')
    return dict(schema=2, master_sha=master_sha, head_sha=committed, source_sha=source, reused=False)


def main(argv: list[str] | None = None) -> int:
    """Leave a compact receipt; a failed fast-forward never rewrites master."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--master-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--push-url", required=True,
                        help="Dedicated release deploy-key SSH remote")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("--repository requires OWNER/REPO")
    if not re.fullmatch(r"[0-9a-f]{40}", args.master_sha):
        parser.error("--master-sha requires a full Git SHA")
    expected_push_url = f"git@github.com:{args.repository}.git"
    if args.push_url != expected_push_url:
        parser.error("--push-url must be the exact repository SSH URL")
    args.output = args.output.resolve()
    if args.output.exists():
        raise ValueError("high-water output already exists; preserve evidence and choose a new path")
    args.output.mkdir(parents=True)
    receipt = publish(args.repository, args.master_sha, args.output, args.push_url)
    write_json(args.output / "high-water-publication.json", receipt)
    print(f"[high-water] master={receipt['head_sha']} reused={receipt['reused']}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"[high-water] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
