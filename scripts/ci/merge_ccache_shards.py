#!/usr/bin/env python3
## @file merge_ccache_shards.py
#  @brief Authenticate and merge fan-out ccache + GPU guard-receipt shard deltas into one cache dir.
"""Verify every expected compile-shard receipt and unpack its ccache delta safely.

Used by the final Docker integration job before seeding BuildKit's
`llaminar-ccache` mount. Fails closed if any expected shard is missing, belongs
to a different CPU ISA or Git source tree, or contains unsafe tar members.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tarfile

from build_compile_shard import is_exportable_ccache_relpath


def parse_expected_spec(spec: str) -> list[tuple[str, int, int]]:
    """Parse specs like 'cuda:4,rocm:4,cpp:1' into (kind, index, count) tuples."""
    expected: list[tuple[str, int, int]] = []
    seen_kinds: set[str] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"invalid expected shard spec token (need kind:count): {token!r}")
        kind, count_text = token.split(":", 1)
        kind = kind.strip()
        count = int(count_text.strip())
        if kind not in ("cuda", "rocm", "cpp") or count <= 0:
            raise ValueError(f"invalid expected shard spec: {token!r}")
        if kind in seen_kinds:
            raise ValueError(f"duplicate shard kind in spec: {kind!r}")
        seen_kinds.add(kind)
        for index in range(count):
            expected.append((kind, index, count))
    if not expected:
        raise ValueError("expected shard spec must name at least one shard")
    return expected


def safe_merge_tar(tar_path: Path, dest_dir: Path) -> tuple[int, int]:
    """Extract only safe, mergeable regular files from @p tar_path into @p dest_dir."""
    merged_files = 0
    merged_receipts = 0
    dest_root = dest_dir.resolve()
    with tarfile.open(tar_path, "r") as archive:
        for member in archive.getmembers():
            raw_name = member.name
            if raw_name in ("", ".", "./"):
                continue
            if raw_name.startswith("/"):
                raise ValueError(f"shard tar {tar_path} contains disallowed path: {member.name!r}")
            rel = raw_name[2:] if raw_name.startswith("./") else raw_name
            if not rel:
                continue
            if not member.isreg():
                raise ValueError(f"shard tar {tar_path} contains non-regular member: {member.name!r}")
            if not is_exportable_ccache_relpath(rel):
                raise ValueError(f"shard tar {tar_path} contains disallowed path: {member.name!r}")
            target = (dest_root / rel).resolve()
            if dest_root not in target.parents:
                raise ValueError(f"shard tar {tar_path} escapes destination root: {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            src = archive.extractfile(member)
            if src is None:
                continue
            tmp_target = target.with_name(f".merge-{target.name}.tmp")
            with src, tmp_target.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
            tmp_target.replace(target)
            merged_files += 1
            if rel.startswith("llaminar-guard-receipts/"):
                merged_receipts += 1
    return merged_files, merged_receipts


def merge_shards(
    shards_dir: Path,
    ccache_dir: Path,
    cpu_isa: str,
    source_tree: str,
    expected_spec: str,
    *,
    cleanup: bool = False,
) -> dict:
    """Authenticate every shard receipt and merge all delta tarballs into @p ccache_dir."""
    expected = parse_expected_spec(expected_spec)
    ccache_dir.mkdir(parents=True, exist_ok=True)

    discovered: dict[tuple[str, int, int], tuple[Path, Path, dict]] = {}
    for receipt_path in sorted(shards_dir.rglob("shard-receipt.json")):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("schema") != 1:
            raise ValueError(f"unsupported shard receipt schema in {receipt_path}: {receipt}")
        if receipt.get("cpu_isa") != cpu_isa:
            raise ValueError(
                f"shard receipt ISA mismatch in {receipt_path}: expected {cpu_isa}, got {receipt.get('cpu_isa')}"
            )
        if source_tree and receipt.get("source_tree") != source_tree:
            raise ValueError(
                f"shard receipt source_tree mismatch in {receipt_path}: "
                f"expected {source_tree}, got {receipt.get('source_tree')}"
            )
        key = (str(receipt["kind"]), int(receipt["shard_index"]), int(receipt["shard_count"]))
        if key in discovered:
            raise ValueError(f"duplicate shard receipt for {key}")
        tar_path = receipt_path.with_name("ccache-delta.tar")
        if not tar_path.is_file():
            raise ValueError(f"missing ccache-delta.tar beside {receipt_path}")
        discovered[key] = (receipt_path, tar_path, receipt)

    missing = [key for key in expected if key not in discovered]
    if missing:
        raise ValueError(f"missing expected compile shards: {missing}")

    total_files = 0
    total_receipts = 0
    total_targets = 0
    for key in expected:
        _, tar_path, receipt = discovered[key]
        files, guard_receipts = safe_merge_tar(tar_path, ccache_dir)
        total_files += files
        total_receipts += guard_receipts
        total_targets += int(receipt.get("target_count", 0))
        if cleanup:
            tar_path.unlink(missing_ok=True)

    summary = {
        "cpu_isa": cpu_isa,
        "source_tree": source_tree,
        "shards_merged": len(expected),
        "compiled_targets_covered": total_targets,
        "merged_ccache_files": total_files,
        "merged_guard_receipts": total_receipts,
    }
    print(
        f"[merge-ccache-shards] isa={cpu_isa} shards={len(expected)} "
        f"targets={total_targets} merged_files={total_files} "
        f"merged_guard_receipts={total_receipts}",
        flush=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards-dir", required=True)
    parser.add_argument("--ccache-dir", required=True)
    parser.add_argument("--cpu-isa", required=True)
    parser.add_argument("--source-tree", default="")
    parser.add_argument("--expected", required=True, help="e.g. cuda:4,rocm:4,cpp:1")
    parser.add_argument("--cleanup", action="store_true", help="delete shard tarballs after merging")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    merge_shards(
        Path(args.shards_dir),
        Path(args.ccache_dir),
        args.cpu_isa,
        args.source_tree,
        args.expected,
        cleanup=args.cleanup,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
