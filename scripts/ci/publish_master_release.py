#!/usr/bin/env python3
## @file publish_master_release.py
# @brief Publish a vetted release tag on a certified master commit and alias its exact images.
"""Publish a vetted release tag on a certified master commit and alias its exact images.

Full releases are vetted tags anchored directly on protected ``master`` history.
Preflight, numerical panels, OpenCode stress and benchmarks are revalidated from
the successful ``release-certification.yml`` run's compact artifacts before any
release image tag or GitHub release is written. Mutable ``master`` tags stay
bound to the certified runtime pair; version/date tags and full-SHA tags remain
immutable evidence of what was released.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from production_artifacts import digest, write_json
import run_published_image_suite as suite
from run_image_gate import remote_image_id
from wait_for_master_image_gate import github_json
from opencode_evidence import validate_matrix as validate_coding_matrix
import release_source
from release_accuracy_evidence import admit_accuracy

ROOT = Path(__file__).resolve().parents[2]
DATE_TAG = re.compile(r"(?P<day>\d{4}-\d{2}-\d{2})\.(?P<sequence>[1-9]\d*)")
RELEASE_TAG = re.compile(
    r"(?:v[0-9]+(?:\.[0-9]+)*(?:-[A-Za-z0-9._-]+)?|\d{4}-\d{2}-\d{2}\.[1-9]\d*)"
)


def git(*arguments: str) -> str:
    """Read the complete checked-out master history without changing it."""
    return subprocess.check_output(["git", *arguments], cwd=ROOT, text=True).strip()


def certified_release_run(repository: str, master_sha: str) -> dict:
    """Find the successful release-certification.yml run for this exact master commit."""
    title = f"release certification — {master_sha}"
    for page in range(1, 21):
        response = github_json(
            f"repos/{repository}/actions/workflows/release-certification.yml/runs",
            "event=workflow_dispatch", "branch=master", "per_page=100", f"page={page}")
        runs = response.get("workflow_runs", [])
        matching = [run for run in runs if run.get("display_title") == title
                    and run.get("event") == "workflow_dispatch"
                    and run.get("head_branch") == "master"
                    and run.get("status") == "completed"
                    and run.get("conclusion") == "success"]
        if matching:
            return matching[0]
        if len(runs) < 100:
            break
    raise ValueError("master commit has no successful release-certification preflight/accuracy/coding/benchmark run")


def download_proof(repository: str, run_id: int, master_sha: str,
                   output: Path) -> dict[str, Path]:
    """Download all independently authenticated phases from one exact certification run."""
    result = {}
    for lane in ('source', 'preflight', 'accuracy', 'opencode', 'benchmarks', 'release-eligibility'):
        destination = output / lane
        destination.mkdir()
        subprocess.run(['gh', 'run', 'download', str(run_id), '--repo', repository,
                        '--name', f'release-{lane}-{master_sha}', '--dir', str(destination)], check=True)
        result[lane] = destination
    return result


def validate_proof(preflight_directory: Path, benchmark_directory: Path,
                   repository: str, master_sha: str, master_tree: str, *, coding_directory: Path,
                   accuracy_directory: Path, source_directory: Path) -> dict:
    """Replay master source lineage and the preflight → accuracy → stress → benchmark chain."""
    source = json.loads((source_directory / 'source.json').read_text())
    admitted_sha = release_source.validate(source, repository, master_sha, master_tree)
    pair = json.loads((preflight_directory / 'images.json').read_text())
    suite.validate_pair(pair)
    if (pair.get('repository', '').lower() != repository.lower() or pair.get('branch') != 'master'
            or pair['source']['revision'] != admitted_sha or pair['source']['tree'] != master_tree
            or pair.get('workflow_revision') != admitted_sha):
        raise ValueError('master tree or release source differs from certified image source')
    manifest, prerequisites = suite.admit_preflight(preflight_directory, pair)
    accuracy = admit_accuracy(accuracy_directory, preflight_directory, pair, manifest, prerequisites)
    coding = validate_coding_matrix(json.loads((coding_directory / 'opencode.json').read_text()),
                                    pair, manifest, prerequisites, accuracy)
    result, reports = suite.admit_benchmarks(benchmark_directory, pair, manifest, prerequisites, release_preflight=True)
    expected = {'accuracy_reports': {isa: digest(accuracy[isa]) for isa in suite.ISAS},
                'opencode_digest': digest(coding)}
    if result.get('release_predecessors') != expected:
        raise ValueError('release benchmarks did not consume the completed accuracy and stress proof')
    return {'release_source': source, 'pair': pair, 'manifest': manifest, 'prerequisites': prerequisites,
            'preflight_receipt': json.loads((preflight_directory / 'preflight-receipt.json').read_text()),
            'accuracy': accuracy, 'benchmarks': reports, 'result': result, 'coding': coding,
            'accuracy_receipt': json.loads((accuracy_directory / 'accuracy-receipt.json').read_text())}


def release_certificate(evidence: dict) -> dict:
    """Bind all release phases to the same immutable master commit and runtime image pair."""
    return dict(schema='llaminar.release-certificate.v2', complete=True, passed=True,
                release_source=evidence['release_source'], images_digest=digest(evidence['pair']),
                manifest_digest=digest(evidence['manifest']),
                preflight_receipt_digest=digest(evidence['preflight_receipt']),
                accuracy_receipt_digest=digest(evidence['accuracy_receipt']),
                prerequisites_reports={isa: digest(evidence['prerequisites'][isa]) for isa in suite.ISAS},
                accuracy_reports={isa: digest(evidence['accuracy'][isa]) for isa in suite.ISAS},
                opencode_digest=digest(evidence['coding']), benchmark_result_digest=digest(evidence['result']))


def release_tag(day: str, releases: list[dict], master_sha: str,
                explicit_tag: str | None = None) -> tuple[str, str | None]:
    """Validate an explicit vetted tag or assign the next UTC date sequence."""
    valid_releases = [r for r in releases if RELEASE_TAG.fullmatch(r.get("tag_name", ""))]
    if explicit_tag is not None:
        if not RELEASE_TAG.fullmatch(explicit_tag):
            raise ValueError(f"unsupported release tag format: {explicit_tag}")
        for release in valid_releases:
            if release.get("tag_name") == explicit_tag:
                if not release.get("draft"):
                    raise ValueError(f"release tag already published: {explicit_tag}")
                if release.get("target_commitish") != master_sha:
                    raise ValueError(f"draft release tag {explicit_tag} targets a different master commit")
                return explicit_tag, previous_release_tag(valid_releases, explicit_tag)
        for release in valid_releases:
            if release.get("target_commitish") == master_sha and not release.get("draft"):
                raise ValueError("this master commit already has a published release")
        return explicit_tag, previous_release_tag(valid_releases)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
        raise ValueError("release day must use UTC YYYY-MM-DD")
    dated = [release for release in valid_releases if DATE_TAG.fullmatch(release.get("tag_name", ""))]
    for release in dated:
        if release.get("target_commitish") == master_sha:
            if not release.get("draft"):
                raise ValueError("this master commit already has a published release")
            return release["tag_name"], previous_release_tag(valid_releases, release["tag_name"])
    sequence = max((int(match.group("sequence")) for release in dated
                    if (match := DATE_TAG.fullmatch(release["tag_name"]))
                    and match.group("day") == day), default=0) + 1
    return f"{day}.{sequence}", previous_release_tag(valid_releases)


def previous_release_tag(releases: list[dict], exclude: str | None = None) -> str | None:
    """Use the latest published release, never an abandoned draft."""
    published = [release for release in releases
                 if not release.get("draft") and release.get("tag_name") != exclude]
    if not published:
        return None
    return max(published, key=lambda release: release.get("published_at") or "")["tag_name"]


def master_image_tags(repository: str, master_sha: str, tag: str,
                      isa: str) -> tuple[str, str, str]:
    """Return immutable release tag, full-master-SHA tag and mutable master tag for one ISA."""
    if isa not in suite.ISAS or not re.fullmatch(r"[0-9a-f]{40}", master_sha):
        raise ValueError("invalid master image identity")
    image = f"ghcr.io/{repository.lower()}"
    suffix = "-avx2" if isa == "AVX2" else ""
    return (f"{image}:{tag}{suffix}",
            f"{image}:master-{master_sha}{suffix}",
            f"{image}:master{suffix}")


def release_alias_tags(repository: str, extra_tags: list[str], isa: str) -> list[str]:
    """Admit docker/metadata-action release aliases for one ISA.

    Aliases are movable pointers (for example ``latest``) that name the
    certified repository; the AVX2 sibling gets the same ``-avx2`` suffix as the
    release, source-pinned and ``master`` tags. Source pins and the ``master``
    grammar stay owned by ``master_image_tags`` and are rejected here.
    """
    if isa not in suite.ISAS:
        raise ValueError("invalid release alias ISA")
    image = f"ghcr.io/{repository.lower()}"
    suffix = "-avx2" if isa == "AVX2" else ""
    aliases = []
    for reference in extra_tags:
        prefix, _, tag = reference.rpartition(":")
        if prefix != image or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,122}", tag):
            raise ValueError(f"release alias {reference!r} is not a valid tag of {image}")
        if tag == "master" or tag.startswith(("master-", "sha-")) or RELEASE_TAG.fullmatch(tag):
            raise ValueError(f"release alias {reference!r} shadows a release or source-pinned tag")
        if f"{reference}{suffix}" not in aliases:
            aliases.append(f"{reference}{suffix}")
    return aliases


def commit_changes(previous_tag: str | None, master_sha: str) -> list[str]:
    """List every post-release commit subject; omit the unbounded first history."""
    if previous_tag is None:
        return []
    subprocess.run(["git", "merge-base", "--is-ancestor", previous_tag, master_sha],
                   cwd=ROOT, check=True)
    subjects = git("log", "--format=%h %s", f"{previous_tag}..{master_sha}")
    return subjects.splitlines() if subjects else []


def release_notes(tag: str, previous_tag: str | None, changes: list[str],
                  evidence: dict, repository: str, run_url: str, master_sha: str) -> str:
    """Keep the bootstrap release brief; later notes cover the exact Git range."""
    base = f"https://github.com/{repository}/releases/download/{tag}"
    lines = [f"# Llaminar {tag}", "", "## Changes", ""]
    if previous_tag is None:
        lines.append("Initial vetted release on master proven on both shipping CPU ISAs.")
    elif changes:
        lines.extend(f"- {subject}" for subject in changes)
    else:
        lines.append("No source changes since the preceding release.")
    lines.extend(["", "## Certification evidence", "",
                  f"The [master release certification run]({run_url}) passed complete production preflight, frozen-history PyTorch panels, OpenCode stress and benchmark gates.",
                  "The attached reports contain per-cell outcomes, throughput samples and exact image digests.", ""])
    for isa in suite.ISAS:
        measured = len(evidence["benchmarks"][isa]["cells"])
        lines.append(f"- {isa}: complete Unit/production preflight; {measured}/{measured} benchmark cells. "
                     f"[Preflight JSON]({base}/production-preflight-{isa.lower()}.json), "
                     f"[benchmark JSON]({base}/benchmark-{isa.lower()}.json).")
    for isa in suite.ISAS:
        lines.append(f"- {isa} numerical accuracy: [panel rows]({base}/accuracy-rows-{isa.lower()}.csv), "
                     f"[prompt-balanced prefill/decode summaries]({base}/accuracy-summary-{isa.lower()}.csv), "
                     f"[complete accuracy evidence]({base}/accuracy-evidence-{isa.lower()}.zip).")
    lines.append(f"- [Test run]({base}/test-run.json), [release certificate]({base}/release-certificate.json), "
                 f"[master release source]({base}/release-source.json).")
    lines.extend([f"- [Benchmark numbers]({base}/benchmark-results.json) and "
                  f"[chart]({base}/benchmarks.svg).",
                  f"- {evidence['coding']['expected_jobs']} complete OpenCode app sessions: "
                  f"[coding proof]({base}/opencode.json). Model-authored app quality is reported separately "
                  "from engine/protocol correctness; tool errors must remain below 5%.",
                  "", "## Images", ""])
    for isa in suite.ISAS:
        tagged, pinned, mutable = master_image_tags(repository, master_sha, tag, isa)
        digest_ref = evidence["pair"]["images"][isa]["registry_ref"]
        lines.append(f"- {isa}: `{tagged}` · `{pinned}` · `{mutable}` · source `{digest_ref}`")
    lines.extend(["", f"Master source tree: `{evidence['pair']['source']['tree']}`.", ""])
    return "\n".join(lines)


def release_asset_sources(e2e: Path, benchmarks: Path, *, model_kld: bool = False) -> dict[str, Path]:
    """Name the public evidence once for legacy release archive documentation."""
    sources = {
        "image-pair.json": e2e / "images.json",
        "matrix.json": e2e / "manifest.json",
        "e2e-receipt.json": e2e / "e2e-receipt.json",
        "benchmark-results.json": benchmarks / "results.json",
        "benchmarks.svg": benchmarks / "benchmarks.svg",
    }
    for isa in suite.ISAS:
        sources[f"e2e-{isa.lower()}.json"] = e2e / isa.lower() / "e2e.json"
        sources[f"benchmark-{isa.lower()}.json"] = benchmarks / isa.lower() / "benchmarks.json"
        if model_kld:
            sources[f"kld-{isa.lower()}.json"] = e2e / isa.lower() / 'kld/kld-canaries.json'
    return sources


def release_asset_names(*, legacy_rc: bool = False) -> list[str]:
    """Own the compact release publication/download contract, including numerical CSVs."""
    source_name = 'rc-source.json' if legacy_rc else 'release-source.json'
    cert_name = 'release-candidate.json' if legacy_rc else 'release-certificate.json'
    names = ['image-pair.json', 'matrix.json', 'all-cells.json', 'preflight-receipt.json',
             'benchmark-results.json', 'benchmarks.svg', 'opencode.json', source_name,
             cert_name, 'accuracy-receipt.json', 'test-run.json']
    for isa in suite.ISAS:
        suffix = isa.lower()
        names.extend(f'{prefix}-{suffix}.{extension}' for prefix, extension in (
            ('benchmark', 'json'), ('production-preflight', 'json'), ('accuracy-retirement', 'json'),
            ('accuracy-rows', 'csv'), ('accuracy-summary', 'csv'), ('accuracy', 'json'), ('accuracy-evidence', 'zip')))
    return sorted(names)


def release_assets(preflight: Path, benchmarks: Path, coding: Path, accuracy: Path,
                   source: Path, certificate: Path, output: Path) -> list[Path]:
    """Publish panel CSVs, test runs and complete compact proof with every release."""
    import zipfile
    assets = output / 'assets'
    assets.mkdir()
    sources = {'image-pair.json': preflight / 'images.json', 'matrix.json': preflight / 'manifest.json',
               'all-cells.json': preflight / 'all-cells.json',
               'preflight-receipt.json': preflight / 'preflight-receipt.json',
               'benchmark-results.json': benchmarks / 'results.json', 'benchmarks.svg': benchmarks / 'benchmarks.svg'}
    for isa in suite.ISAS:
        sources[f'benchmark-{isa.lower()}.json'] = benchmarks / isa.lower() / 'benchmarks.json'
    sources.update({'opencode.json': coding / 'opencode.json', 'release-source.json': source / 'source.json',
                    'release-certificate.json': certificate / 'release-certificate.json',
                    'accuracy-receipt.json': accuracy / 'accuracy-receipt.json'})
    for isa in suite.ISAS:
        sources[f'production-preflight-{isa.lower()}.json'] = preflight / 'prerequisites' / isa.lower() / 'prerequisites/prerequisites.json'
        sources[f'accuracy-retirement-{isa.lower()}.json'] = accuracy / isa.lower() / 'outer-cleanup.json'
        panel = accuracy / isa.lower() / 'panel'
        for name in ('accuracy-rows', 'accuracy-summary'):
            sources[f'{name}-{isa.lower()}.csv'] = panel / (name + '.csv')
        sources[f'accuracy-{isa.lower()}.json'] = panel / 'panel.json'
        with zipfile.ZipFile(assets / f'accuracy-evidence-{isa.lower()}.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(panel.rglob('*')):
                if path.is_file() and not path.is_symlink() and path.suffix in ('.csv', '.json', '.log', '.txt'):
                    archive.write(path, path.relative_to(panel))
    for name, path in sources.items():
        shutil.copyfile(path, assets / name)
    return sorted(assets.iterdir())


def promote_tag(alias: str, image: dict, *, immutable: bool) -> None:
    """Alias exact registry bytes and reject a conflicting immutable ref."""
    existing = remote_image_id(alias)
    if existing == image["id"]:
        return
    if immutable and existing is not None:
        raise ValueError(f"immutable release image tag already has different bytes: {alias}")
    subprocess.run(["docker", "buildx", "imagetools", "create",
                    "--prefer-index=false", "--tag", alias,
                    image["registry_ref"]], check=True)
    if remote_image_id(alias) != image["id"]:
        raise ValueError(f"registry tag did not resolve to certified image bytes: {alias}")


def publish(repository: str, master_sha: str, tag: str, notes: Path,
            assets: list[Path], evidence: dict, draft_exists: bool,
            extra_tags: list[str] | None = None) -> None:
    """Create a draft, promote immutable release refs, attach proof, then publish."""
    if draft_exists:
        subprocess.run(["gh", "release", "edit", tag, "--repo", repository,
                        "--notes-file", str(notes)], check=True)
    else:
        subprocess.run(["gh", "release", "create", tag, "--repo", repository,
                        "--target", master_sha, "--title", f"Llaminar {tag}",
                        "--notes-file", str(notes), "--draft"], check=True)
    for isa in suite.ISAS:
        image = evidence["pair"]["images"][isa]
        tagged, pinned, _ = master_image_tags(repository, master_sha, tag, isa)
        promote_tag(tagged, image, immutable=True)
        promote_tag(pinned, image, immutable=True)
        for alias in release_alias_tags(repository, extra_tags or [], isa):
            promote_tag(alias, image, immutable=False)
    subprocess.run(["gh", "release", "upload", tag, "--repo", repository,
                    "--clobber", *(str(asset) for asset in assets)], check=True)
    subprocess.run(["gh", "release", "edit", tag, "--repo", repository,
                    "--draft=false", "--latest"], check=True)


def main(argv: list[str] | None = None) -> int:
    """Authenticate a certified master commit's proof and publish one vetted release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--master-sha", required=True)
    parser.add_argument("--tag", help="Explicit vetted release tag (e.g. v1.0.0 or YYYY-MM-DD.N)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true",
                        help="validate and render without writing registry or GitHub release state")
    parser.add_argument("--extra-tags", action="append", dest="extra_tags", default=[],
                        help="docker/metadata-action reference (e.g. ghcr.io/owner/repo:latest) "
                             "promoted as a movable alias; AVX2 receives the -avx2 suffix")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("--repository requires OWNER/REPO")
    if not re.fullmatch(r"[0-9a-f]{40}", args.master_sha):
        parser.error("--master-sha requires a full Git SHA")
    try:
        for isa in suite.ISAS:
            release_alias_tags(args.repository, args.extra_tags, isa)
    except ValueError as error:
        parser.error(str(error))
    args.output = args.output.resolve()
    if args.output.exists():
        raise ValueError("release output already exists; preserve evidence and choose a new path")
    args.output.mkdir(parents=True)
    if git("rev-parse", "HEAD") != args.master_sha:
        raise ValueError("release checkout is not the requested master commit")
    master_tree = git("rev-parse", f"{args.master_sha}^{{tree}}")
    run = certified_release_run(args.repository, args.master_sha)
    proof = download_proof(args.repository, int(run['id']), args.master_sha, args.output)
    evidence = validate_proof(proof['preflight'], proof['benchmarks'], args.repository, args.master_sha, master_tree,
                              coding_directory=proof['opencode'], accuracy_directory=proof['accuracy'],
                              source_directory=proof['source'])
    certificate = json.loads((proof['release-eligibility'] / 'release-certificate.json').read_text())
    if certificate != release_certificate(evidence):
        raise ValueError('master release proof differs from its successful release eligibility certificate')
    releases = github_json(f"repos/{args.repository}/releases", "per_page=100")
    date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tag, previous = release_tag(date, releases, args.master_sha, explicit_tag=args.tag)
    changes = commit_changes(previous, args.master_sha)
    notes = args.output / "release-notes.md"
    notes.write_text(release_notes(tag, previous, changes, evidence,
                                   args.repository, run["html_url"], args.master_sha))
    assets = release_assets(proof['preflight'], proof['benchmarks'], proof['opencode'], proof['accuracy'],
                            proof['source'], proof['release-eligibility'], args.output)
    receipt = {"schema": 2, "master_sha": args.master_sha, "master_tree": master_tree,
               "source_sha": evidence['pair']['source']['revision'],
               "certification_run": run["id"],
               "tag": tag, "previous_tag": previous, "image_pair_digest": digest(evidence["pair"]),
               "benchmark_result_digest": digest(evidence["result"]),
               "coding_result_digest": digest(evidence['coding']),
               "accuracy_reports": certificate['accuracy_reports'],
               "certification_run_url": run['html_url'],
               "published": False}
    write_json(args.output / "master-release.json", receipt)
    test_run = args.output / 'assets/test-run.json'
    write_json(test_run, {k: v for k, v in receipt.items() if k != 'published'})
    assets.append(test_run)
    if {path.name for path in assets} != set(release_asset_names()):
        raise ValueError("release asset inventory differs from the release publication contract")
    if not args.plan_only:
        draft_exists = any(release.get("tag_name") == tag and release.get("draft")
                           for release in releases)
        publish(args.repository, args.master_sha, tag, notes, assets, evidence, draft_exists,
                args.extra_tags)
        receipt["published"] = True
        write_json(args.output / "master-release.json", receipt)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"[master-release] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
