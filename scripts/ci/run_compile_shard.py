#!/usr/bin/env python3
## @file run_compile_shard.py
#  @brief Host CI driver that builds one compile shard via BuildKit and verifies its exported delta.
"""Drive scripts/ci/Dockerfile.shard against an authenticated toolchain OCI context."""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import ci_failure_summary
import toolchain_cache

ROOT = Path(__file__).resolve().parents[2]
SHARD_DOCKERFILE = ROOT / "scripts/ci/Dockerfile.shard"


def current_source_tree() -> str:
    return subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD^{tree}"],
        text=True,
    ).strip()


def build_command(args: argparse.Namespace, source_tree: str, toolchain_args: list[str], nonce: str) -> list[str]:
    command = [
        "docker", "buildx", "build",
        "--progress=plain",
        "--file", str(SHARD_DOCKERFILE),
        "--target", "export",
        "--output", f"type=local,dest={args.output}",
    ]
    if args.network:
        command.extend(["--network", args.network])
    if args.platform:
        command.extend(["--platform", args.platform])
    build_dir = args.build_dir or (
        "build_v2_integration"
        if args.build_type in ("Integration", "Integration+Release")
        else "build_v2_release"
    )
    command.extend([
        "--build-arg", f"LLAMINAR_BUILD_TYPE={args.build_type}",
        "--build-arg", f"LLAMINAR_BUILD_DIR={build_dir}",
        "--build-arg", f"LLAMINAR_CMAKE_TARGETS={args.cmake_targets}",
        "--build-arg", f"LLAMINAR_CPU_ISA={args.cpu_isa}",
        "--build-arg", f"LLAMINAR_CUDA_ARCHS={args.cuda_archs}",
        "--build-arg", f"LLAMINAR_ENABLE_CUDA={args.enable_cuda}",
        "--build-arg", f"LLAMINAR_ENABLE_ROCM={args.enable_rocm}",
        "--build-arg", f"ROCM_RUNTIME_GPU_TARGETS={args.rocm_gpu_targets}",
        "--build-arg", f"LLAMINAR_BUILD_JOBS={args.build_jobs}",
        "--build-arg", f"LLAMINAR_CCACHE_MAXSIZE={args.ccache_maxsize}",
        "--build-arg", f"LLAMINAR_SOURCE_TREE={source_tree}",
        "--build-arg", f"LLAMINAR_SHARD_KIND={args.kind}",
        "--build-arg", f"LLAMINAR_SHARD_INDEX={args.shard_index}",
        "--build-arg", f"LLAMINAR_SHARD_COUNT={args.shard_count}",
        "--build-arg", f"LLAMINAR_SHARD_NONCE={nonce}",
        *toolchain_args,
        str(ROOT),
    ])
    return command


def resolve_toolchain_args(args: argparse.Namespace, source_tree: str) -> list[str]:
    if args.toolchain_context:
        return ["--build-context", args.toolchain_context]
    return toolchain_cache.build_context_arguments(args.cpu_isa, source_tree)


def verify_export(output_dir: Path, args: argparse.Namespace, source_tree: str) -> dict:
    receipt_path = output_dir / "shard-receipt.json"
    tar_path = output_dir / "ccache-delta.tar"
    if not receipt_path.is_file() or not tar_path.is_file():
        raise ValueError(f"compile shard export is incomplete in {output_dir}")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if (
        receipt.get("schema") != 1
        or receipt.get("cpu_isa") != args.cpu_isa
        or receipt.get("source_tree") != source_tree
        or receipt.get("kind") != args.kind
        or receipt.get("shard_index") != args.shard_index
        or receipt.get("shard_count") != args.shard_count
    ):
        raise ValueError(f"compile shard receipt identity mismatch: {receipt}")
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-isa", required=True)
    parser.add_argument("--kind", choices=("cuda", "rocm", "cpp"), required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--build-type", default="Release")
    parser.add_argument("--build-dir", default="")
    parser.add_argument("--cmake-targets", default="llaminar2")
    parser.add_argument("--cuda-archs", default="80;86;89;90")
    parser.add_argument("--enable-cuda", choices=("ON", "OFF"), default="ON")
    parser.add_argument("--enable-rocm", choices=("ON", "OFF"), default="ON")
    parser.add_argument("--rocm-gpu-targets", default="")
    parser.add_argument("--build-jobs", default="")
    parser.add_argument("--ccache-maxsize", default="8G")
    parser.add_argument("--network", default="")
    parser.add_argument("--platform", default="")
    parser.add_argument("--toolchain-context", default="")
    parser.add_argument("--source-tree", default="")
    args = parser.parse_args(argv)
    if args.shard_count <= 0 or not (0 <= args.shard_index < args.shard_count):
        parser.error("invalid shard index/count")
    return args


## Output lines kept for failure classification; registry and auth errors print near the end.
FAILURE_TAIL_LINES = 4000


def run_streamed(command: list[str], label: str) -> None:
    """Run the build, passing its output through unchanged; on failure, name an infrastructure cause.

    A registry rate limit or authentication failure looks like any other failed compile in the
    job log. The classification is report-only (summary + annotation); the failure still raises.
    """
    tail: deque[str] = deque(maxlen=FAILURE_TAIL_LINES)
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace", bufsize=1) as process:
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            tail.append(line)
        returncode = process.wait()
    if returncode != 0:
        sys.stdout.flush()
        ci_failure_summary.emit(*ci_failure_summary.classify_markdown(label, "".join(tail)))
        raise subprocess.CalledProcessError(returncode, command)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source_tree = args.source_tree or current_source_tree()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    toolchain_args = resolve_toolchain_args(args, source_tree)
    command = build_command(args, source_tree, toolchain_args, uuid.uuid4().hex)
    print(
        f"[compile-shard] isa={args.cpu_isa} shard={args.kind}-{args.shard_index}/{args.shard_count} "
        f"tree={source_tree[:12]}",
        flush=True,
    )
    run_streamed(command, f"Compile shard {args.cpu_isa} {args.kind}-{args.shard_index}")
    receipt = verify_export(output_dir, args, source_tree)
    print(
        f"[compile-shard] verified targets={receipt['target_count']}/{receipt['total_kind_targets']} "
        f"new_ccache_files={receipt['new_ccache_files']} "
        f"new_guard_receipts={receipt['new_guard_receipts']} "
        f"delta_bytes={receipt['delta_bytes']} elapsed_seconds={receipt['elapsed_seconds']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
