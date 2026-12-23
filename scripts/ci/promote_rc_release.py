#!/usr/bin/env python3
## @file promote_rc_release.py
# @brief Revalidate parallel QFN RC certification, tag all 3 vetted GHCR images, publish full release, and untag the RC.
"""Revalidate parallel QFN + Qwen4-35B-A3B RC certification, tag all 3 vetted GHCR images, publish full release, and untag the RC.

This promoter runs only after ``run_rc_qfn_certification.py`` succeeds across
all configured Xeon hardware lanes (QFN ``4xmi50``, ``8xmi50``, ``2x3090`` and
Qwen4-35B-A3B ``qwen4-35b-4xmi50``, ``qwen4-35b-1xmi50``, ``qwen4-35b-2x3090``,
``qwen4-35b-1x3090``). It never rebuilds an image or weakens a gate:
1. Revalidates protected ``master`` ancestry, all 3 GHCR image identities
   (``AVX512``, ``AVX2``, ``ARM64``), and every lane's reports (KLD, benchmark,
   and 10-phase OpenCode stress on every lane).
2. Aliases the exact already-published GHCR image digests to ``<tag>``,
   ``<tag>-avx2``, and ``<tag>-arm64`` via ``docker buildx imagetools create``.
3. Creates and publishes the full GitHub release + final git tag ``<tag>``
   with all certification reports and charts attached.
4. Deletes the temporary RC tag ``refs/tags/<rc_tag>`` only after all promoted
   image tags and the full GitHub release are live.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))

from production_artifacts import digest, write_json
from publish_master_release import commit_changes, git, previous_release_tag, promote_tag
import rc_release_contract as contract
import release_source
from wait_for_master_image_gate import github_json


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_validate_proof(
    proof_dir: Path,
    *,
    repository: str,
    revision: str,
    tree: str,
    rc_tag: str,
) -> tuple[dict, dict, dict, dict]:
    """Read and cryptographically revalidate the entire RC certification bundle."""
    release_tag = contract.parse_rc_tag(rc_tag)
    source = json.loads((proof_dir / "release-source.json").read_text())
    admitted = release_source.validate(source, repository, revision, tree)
    if admitted != revision:
        raise ValueError("Admitted release source differs from requested master commit")
    triad = json.loads((proof_dir / "images.json").read_text())
    certificate = json.loads((proof_dir / "rc-certificate.json").read_text())
    if certificate.get("release_source_digest") != digest(source):
        raise ValueError("RC certificate source digest differs from release-source.json")
    lanes: dict[str, dict[str, dict]] = {}
    for lane_id in contract.RC_LANE_IDS:
        kld = json.loads((proof_dir / f"kld-{lane_id}.json").read_text())
        # Verify attached KLD CSV files match their recorded SHA-256 digests.
        files = kld.get("files") or {}
        for key, sha_key in (("rows_csv", "rows_csv_sha256"), ("summary_csv", "summary_csv_sha256")):
            csv_path = proof_dir / str(files.get(key, ""))
            if not csv_path.is_file() or _sha256_file(csv_path) != files.get(sha_key):
                raise ValueError(f"KLD CSV integrity mismatch for {lane_id} ({key})")
        lanes[lane_id] = {
            "kld": kld,
            "benchmark": json.loads((proof_dir / f"benchmark-{lane_id}.json").read_text()),
            "opencode": json.loads((proof_dir / f"opencode-{lane_id}.json").read_text()),
        }
    contract.validate_rc_certificate(
        certificate,
        repository=repository,
        revision=revision,
        tree=tree,
        triad=triad,
        lanes=lanes,
        expected_rc_tag=rc_tag,
        expected_release_tag=release_tag,
    )
    svg = proof_dir / "benchmarks.svg"
    if not svg.is_file() or "<svg" not in svg.read_text(encoding="utf-8"):
        raise ValueError("Missing or invalid benchmarks.svg in RC proof bundle")
    return source, triad, certificate, lanes


def delete_rc_tag(repository: str, rc_tag: str) -> bool:
    """Delete refs/tags/<rc_tag> from GitHub; returns True if deleted, False if already absent."""
    contract.parse_rc_tag(rc_tag)
    check = subprocess.run(
        ["gh", "api", f"repos/{repository}/git/ref/tags/{rc_tag}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode != 0:
        return False
    subprocess.run(
        ["gh", "api", "--method", "DELETE", f"repos/{repository}/git/refs/tags/{rc_tag}"],
        check=True,
    )
    return True


def stage_assets(proof_dir: Path, test_run_doc: dict, output: Path) -> list[Path]:
    """Assemble the exact public release asset inventory without mutating proof_dir."""
    assets_dir = output / "assets"
    assets_dir.mkdir(parents=True)
    for name in contract.rc_release_asset_names():
        if name == "test-run.json":
            continue
        src = proof_dir / name
        if not src.is_file():
            raise ValueError(f"Missing required RC release asset: {name}")
        shutil.copyfile(src, assets_dir / name)
    write_json(assets_dir / "test-run.json", test_run_doc)
    assets = sorted(assets_dir.iterdir())
    if [p.name for p in assets] != contract.rc_release_asset_names():
        raise ValueError("Staged release assets differ from the RC release publication contract")
    return assets


def promote_and_publish(
    *,
    repository: str,
    revision: str,
    rc_tag: str,
    release_tag: str,
    notes_path: Path,
    assets: list[Path],
    triad: dict,
    draft_exists: bool,
) -> dict:
    """Alias all 3 vetted GHCR images, publish the full GitHub release + tag, then untag RC."""
    promoted_tags = contract.promoted_release_image_tags(repository, release_tag)
    if draft_exists:
        subprocess.run(
            ["gh", "release", "edit", release_tag, "--repo", repository, "--notes-file", str(notes_path)],
            check=True,
        )
    else:
        subprocess.run(
            [
                "gh", "release", "create", release_tag,
                "--repo", repository,
                "--target", revision,
                "--title", f"Llaminar {release_tag}",
                "--notes-file", str(notes_path),
                "--draft",
            ],
            check=True,
        )
    for variant in contract.SHIPPING_IMAGE_VARIANTS:
        image = triad["images"][variant]
        promote_tag(promoted_tags[variant], image, immutable=True)
        # Re-assert source-pinned tag still resolves to the exact vetted bytes.
        promote_tag(image["tag"], image, immutable=True)
    subprocess.run(
        ["gh", "release", "upload", release_tag, "--repo", repository, "--clobber", *(str(p) for p in assets)],
        check=True,
    )
    subprocess.run(
        ["gh", "release", "edit", release_tag, "--repo", repository, "--draft=false", "--latest"],
        check=True,
    )
    rc_deleted = delete_rc_tag(repository, rc_tag)
    return {
        "promoted_images": promoted_tags,
        "rc_tag_deleted": rc_deleted,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--rc-tag", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--proof-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-url", default="local")
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Validate proof and render release assets without mutating GHCR or GitHub",
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("--repository requires OWNER/REPO")
    if not contract.SHA40_RE.fullmatch(args.revision):
        parser.error("--revision requires a 40-hex commit SHA")
    release_tag = contract.parse_rc_tag(args.rc_tag)

    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Promotion output directory already exists: {output}")
    output.mkdir(parents=True)

    if git("rev-parse", "HEAD") != args.revision:
        raise ValueError("Checked-out HEAD does not match the certified master revision")
    tree = git("rev-parse", f"{args.revision}^{{tree}}")

    _, triad, certificate, lanes = load_and_validate_proof(
        args.proof_dir.resolve(strict=True),
        repository=args.repository,
        revision=args.revision,
        tree=tree,
        rc_tag=args.rc_tag,
    )

    releases = github_json(f"repos/{args.repository}/releases", "per_page=100")
    draft_exists = False
    for existing in releases:
        if existing.get("tag_name") == release_tag:
            if not existing.get("draft"):
                raise ValueError(f"Final release tag is already published: {release_tag}")
            if existing.get("target_commitish") != args.revision:
                raise ValueError(f"Draft release {release_tag} targets a different commit")
            draft_exists = True
        elif existing.get("target_commitish") == args.revision and not existing.get("draft"):
            raise ValueError(f"Commit {args.revision} already has a published release: {existing.get('tag_name')}")

    previous = previous_release_tag(releases, exclude=release_tag)
    changes = commit_changes(previous, args.revision)
    notes_path = output / "release-notes.md"
    notes_path.write_text(
        contract.render_rc_release_notes(
            release_tag=release_tag,
            rc_tag=args.rc_tag,
            previous_tag=previous,
            changes=changes,
            certificate=certificate,
            triad=triad,
            lanes=lanes,
            repository=args.repository,
            run_url=args.run_url,
        ),
        encoding="utf-8",
    )

    receipt = {
        "schema": 3,
        "certificate_schema": contract.RC_CERTIFICATE_SCHEMA,
        "repository": args.repository,
        "master_sha": args.revision,
        "master_tree": tree,
        "source_sha": args.revision,
        "rc_tag": args.rc_tag,
        "tag": release_tag,
        "previous_tag": previous,
        "images_digest": digest(triad),
        "certificate_digest": digest(certificate),
        "certification_run_url": args.run_url,
        "published": False,
        "rc_tag_deleted": False,
    }
    test_run_doc = {k: v for k, v in receipt.items() if k not in ("published", "rc_tag_deleted")}
    assets = stage_assets(args.proof_dir.resolve(strict=True), test_run_doc, output)
    write_json(output / "rc-promotion.json", receipt)

    if not args.plan_only:
        outcome = promote_and_publish(
            repository=args.repository,
            revision=args.revision,
            rc_tag=args.rc_tag,
            release_tag=release_tag,
            notes_path=notes_path,
            assets=assets,
            triad=triad,
            draft_exists=draft_exists,
        )
        receipt["published"] = True
        receipt["rc_tag_deleted"] = outcome["rc_tag_deleted"]
        receipt["promoted_images"] = outcome["promoted_images"]
        write_json(output / "rc-promotion.json", receipt)
        print(
            f"[rc-promote] PUBLISHED {release_tag} (images: {', '.join(outcome['promoted_images'].values())}; "
            f"rc_tag_deleted={outcome['rc_tag_deleted']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as error:
        print(f"[rc-promote] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
