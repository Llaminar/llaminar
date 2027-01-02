#!/usr/bin/env python3
## @file build_compile_shard.py
#  @brief Configure Release llaminar2, compile one balanced object shard, and export its ccache delta.
"""Compile one deterministic slice of llaminar2 objects inside the admitted toolchain.

Each fan-out worker executes this driver inside the exact same toolchain image,
working directory (/src), CMake configure command, and compiler wrapper chain
(ccache + gpu_spill_guard + gpu_text_guard) as the canonical Dockerfile Release
stage. Because every compiled object and content-addressed GPU guard receipt is
keyed by exact compiler inputs and artifact bytes, merging disjoint shard deltas
into the final runtime job yields ~100% ccache and guard-receipt hits without
altering Dockerfile's runtime build, link, strip, or OCI provenance contracts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import heapq
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time

SCHEMA = 1
VALID_KINDS = ("cuda", "rocm", "cpp")
CPP_OBJECT_SUFFIXES = (".cpp.o", ".c.o", ".cc.o", ".cxx.o")
INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)
EXCLUDED_CCACHE_BASENAMES = frozenset({"stats", "stats.lock", "ccache.conf"})
DEFAULT_WEIGHTS_PATH = Path(__file__).resolve().with_name("compile_shard_weights.json")
MEASURED_WEIGHT_SCALE = 100


def classify_object_target(target: str) -> str | None:
    """Classify one Ninja target into a shardable compile kind, excluding link objects."""
    if not target.endswith(".o"):
        return None
    if target.endswith(".cu.o"):
        return "cuda"
    if target.endswith(".hip.o"):
        return "rocm"
    if target.endswith(CPP_OBJECT_SUFFIXES):
        return "cpp"
    # Explicitly skip device-link artifacts such as cmake_device_link.o which
    # depend on every GPU object and belong exclusively to the final link stage.
    return None


def discover_llaminar2_objects(
    build_dir: Path,
    target: str = "llaminar2",
    *,
    targets: list[str] | tuple[str, ...] | None = None,
) -> dict[str, list[str]]:
    """Query Ninja for every transitive compiled object required by @p target(s)."""
    selected = list(targets) if targets else [target]
    output = subprocess.check_output(
        ["ninja", "-C", str(build_dir), "-t", "inputs", *selected],
        text=True,
    )
    grouped: dict[str, set[str]] = {kind: set() for kind in VALID_KINDS}
    for raw_line in output.splitlines():
        item = raw_line.strip()
        if not item:
            continue
        kind = classify_object_target(item)
        if kind is not None:
            grouped[kind].add(item)
    return {kind: sorted(paths) for kind, paths in grouped.items()}


def _target_group_prefix(obj_target: str) -> str:
    """Group object targets by their CMake target directory (sharing order-only deps)."""
    if ".dir/" in obj_target:
        return obj_target.split(".dir/", 1)[0] + ".dir"
    return obj_target


def _forbidden_cross_backend_suffixes(kind: str) -> tuple[str, ...]:
    """Return Ninja input suffixes forbidden inside a shard of @p kind."""
    if kind == "cpp":
        return (".cu.o", ".hip.o", "device_link.o")
    if kind == "cuda":
        return (".hip.o", "device_link.o")
    if kind == "rocm":
        return (".cu.o", "device_link.o")
    return ()


def _is_core_library_artifact(path: str) -> bool:
    """Return True if @p path refers to the linked llaminar2_core library."""
    return (
        path in ("libllaminar2_core.so", "libllaminar2_core.a")
        or path.endswith(("/libllaminar2_core.so", "/libllaminar2_core.a"))
    )


def _pulls_in_core_library(prefix: str, inputs: list[str]) -> bool:
    """Return True if a non-core target group transitively depends on llaminar2_core.

    When CUDA and ROCm are both disabled (e.g. CPU-only AMX PR shards), CMake's
    order-only link edge on `libllaminar2_core.so` / `libllaminar2_core.a` no
    longer pulls in `.cu.o` or `.hip.o`. Without deferring these downstream
    executable/test objects to the final assembly job, every shard containing
    even one test or binary object compiles all ~850 `llaminar2_core` objects
    redundantly (causing multi-hour compiles and 180m timeouts).
    """
    if prefix == "CMakeFiles/llaminar2_core.dir":
        return False
    return any(
        line.startswith("CMakeFiles/llaminar2_core.dir/") or _is_core_library_artifact(line)
        for line in inputs
    )


def filter_isolated_targets(
    build_dir: Path, kind: str, targets: list[str]
) -> tuple[list[str], list[str]]:
    """Exclude target groups whose Ninja order-only deps pull in forbidden cross-backend objects or llaminar2_core.

    Top-level executable or Integration test targets can depend via CMake order-only
    edges on `libllaminar2_core.so` -> `libcuda_backend.a` + `librocm_backend.a`
    (or on all ~850 `llaminar2_core` objects directly in CPU-only builds).
    Leaving those few downstream test/wrapper objects for the final assembly job
    (which has all core and backend objects cached) keeps every `cpp`, `cuda`,
    and `rocm` shard strictly isolated with zero cross-backend or full-core recompilation.
    """
    forbidden_suffixes = _forbidden_cross_backend_suffixes(kind)
    if not forbidden_suffixes:
        return sorted(targets), []

    by_prefix: dict[str, list[str]] = defaultdict(list)
    for target in targets:
        by_prefix[_target_group_prefix(target)].append(target)

    kept: list[str] = []
    skipped: list[str] = []
    for prefix, members in sorted(by_prefix.items()):
        probe = members[0]
        inputs = subprocess.check_output(
            ["ninja", "-C", str(build_dir), "-t", "inputs", probe],
            text=True,
        ).splitlines()
        if any(line.endswith(forbidden_suffixes) for line in inputs) or (
            kind == "cpp" and _pulls_in_core_library(prefix, inputs)
        ):
            skipped.extend(members)
        else:
            kept.extend(members)
    return sorted(kept), sorted(skipped)


def filter_independent_cpp_targets(build_dir: Path, cpp_targets: list[str]) -> tuple[list[str], list[str]]:
    """Backward-compatible wrapper filtering cross-backend dependencies for C++ shards."""
    return filter_isolated_targets(build_dir, "cpp", cpp_targets)


def verify_shard_isolation(build_dir: Path, kind: str, shard_targets: list[str]) -> None:
    """Fail fast if a shard's Ninja closure leaks forbidden cross-backend or full-core compiles."""
    if not shard_targets:
        return
    forbidden_suffixes = _forbidden_cross_backend_suffixes(kind)
    if not forbidden_suffixes:
        return
    inputs = subprocess.check_output(
        ["ninja", "-C", str(build_dir), "-t", "inputs", *shard_targets],
        text=True,
    ).splitlines()
    forbidden = [x for x in inputs if x.endswith(forbidden_suffixes)]
    if kind == "cpp":
        forbidden.extend(x for x in inputs if _is_core_library_artifact(x))
    if forbidden:
        raise RuntimeError(
            f"shard kind={kind} leaked {len(forbidden)} forbidden cross-backend/core Ninja dependency(s): "
            f"{forbidden[:5]}"
        )


def resolve_object_source_path(obj_target: str, source_root: Path, build_dir: Path) -> Path | None:
    """Map a Ninja object target path back to its primary source file for LPT weighting."""
    if not obj_target.endswith(".o"):
        return None
    stem = obj_target[:-2]
    marker = ".dir/"
    if marker in stem:
        rel = stem.split(marker, 1)[1]
        # CMake encodes parent directory segments in Ninja object paths as `__`.
        rel_norm = Path(*(".." if part == "__" else part for part in Path(rel).parts))
        subdir = obj_target.split("CMakeFiles/", 1)[0] if "CMakeFiles/" in obj_target else ""
        resolved_src = source_root.resolve()
        repo_root = resolved_src.parents[1] if len(resolved_src.parents) >= 2 else resolved_src.parent
        candidates: list[Path] = [source_root / rel_norm]
        if subdir:
            candidates.append(source_root / subdir / rel_norm)
            candidates.append(repo_root / subdir / rel_norm)
        candidates.append(repo_root / rel_norm)
        if rel.startswith("src/"):
            candidates.append(repo_root / rel.removeprefix("src/"))
        if not rel.startswith("__"):
            candidates.append(Path("/") / rel)
        for candidate in candidates:
            try:
                if candidate.is_file():
                    return candidate.resolve()
            except OSError:
                continue
        # FetchContent targets under _deps/<name>-build/.../CMakeFiles/<t>.dir/<rel>
        if obj_target.startswith("_deps/"):
            dep_build = obj_target.split("/", 2)[1]
            dep_src = dep_build.removesuffix("-build") + "-src"
            for probe in (
                build_dir / "_deps" / dep_src / rel_norm,
                build_dir / "_deps" / dep_src / "src" / rel_norm,
            ):
                if probe.is_file():
                    return probe
    return None


def _compute_include_weight(
    path: Path,
    source_root: Path,
    file_size_cache: dict[Path, int],
    direct_includes_cache: dict[Path, list[Path]],
    memo: dict[Path, int],
    visiting: set[Path],
) -> int:
    """Estimate compile work via transitive local #include byte size (memoized)."""
    resolved = path.resolve()
    if resolved in memo:
        return memo[resolved]
    if resolved in visiting or not resolved.is_file():
        return 0
    visiting.add(resolved)
    if resolved not in file_size_cache:
        try:
            file_size_cache[resolved] = resolved.stat().st_size
        except OSError:
            file_size_cache[resolved] = 0
    total = file_size_cache[resolved]
    if resolved not in direct_includes_cache:
        includes: list[Path] = []
        try:
            text = resolved.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = ""
        for match in INCLUDE_RE.finditer(text):
            inc = match.group(1)
            for base in (resolved.parent, source_root):
                candidate = (base / inc).resolve()
                if candidate.is_file():
                    includes.append(candidate)
                    break
        direct_includes_cache[resolved] = includes
    for child in direct_includes_cache[resolved]:
        total += _compute_include_weight(
            child, source_root, file_size_cache, direct_includes_cache, memo, visiting
        )
    visiting.remove(resolved)
    memo[resolved] = total
    return total


def load_measured_target_weights(path: Path = DEFAULT_WEIGHTS_PATH) -> dict[str, int]:
    """Load committed per-object measured compile-time weights for LPT shard balancing."""
    if not path.is_file():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema") != 1:
        raise ValueError(f"unsupported compile shard weights schema in {path}")
    raw_targets = document.get("targets")
    if not isinstance(raw_targets, dict):
        raise ValueError(f"compile shard weights missing targets map in {path}")
    weights: dict[str, int] = {}
    for name, value in raw_targets.items():
        if not isinstance(name, str) or not name or type(value) is not int or value <= 0:
            raise ValueError(f"invalid compile shard weight entry in {path}: {name!r}={value!r}")
        weights[name] = value
    return weights


def estimate_target_weights(
    targets: list[str],
    source_root: Path,
    build_dir: Path,
    *,
    measured_weights: dict[str, int] | None = None,
) -> dict[str, int]:
    """Compute deterministic positive compile weights for LPT shard balancing.

    Heavy template-instantiated CUDA/HIP shards can take 10x longer per header
    byte than thin wrappers. When committed measured weights exist for objects
    in @p targets, use those measured weights directly and project any newly
    added unmeasured objects in the same batch onto the same scale via the
    median measured-to-include-bytes ratio. When no targets match measured
    weights (for example C++ shards or isolated unit fixtures), fall back to
    exact unique transitive `#include` bytes.
    """
    profile = load_measured_target_weights() if measured_weights is None else measured_weights
    file_size_cache: dict[Path, int] = {}
    direct_includes_cache: dict[Path, list[Path]] = {}
    include_weights: dict[str, int] = {}
    for target in targets:
        src = resolve_object_source_path(target, source_root, build_dir)
        weight = 1
        if src is not None:
            # Cap recursive include expansion weight at exact transitive unique
            # bytes visited for this TU so megakernel shards naturally outweigh
            # thin host adapters without double-counting shared headers.
            visited: set[Path] = set()
            stack = [src.resolve()]
            total = 0
            while stack:
                cur = stack.pop()
                if cur in visited or not cur.is_file():
                    continue
                visited.add(cur)
                if cur not in file_size_cache:
                    try:
                        file_size_cache[cur] = cur.stat().st_size
                    except OSError:
                        file_size_cache[cur] = 0
                total += file_size_cache[cur]
                if cur not in direct_includes_cache:
                    includes: list[Path] = []
                    try:
                        text = cur.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        text = ""
                    resolved_src = source_root.resolve()
                    repo_root = resolved_src.parents[1] if len(resolved_src.parents) >= 2 else resolved_src.parent
                    for match in INCLUDE_RE.finditer(text):
                        inc = match.group(1)
                        for base in (cur.parent, resolved_src, repo_root, repo_root / "tests" / "v2"):
                            candidate = (base / inc).resolve()
                            if candidate.is_file():
                                includes.append(candidate)
                                break
                    direct_includes_cache[cur] = includes
                stack.extend(direct_includes_cache[cur])
            weight = max(1, total)
        include_weights[target] = weight

    matched = [target for target in targets if Path(target).name in profile]
    if not matched:
        return include_weights

    ratios = [
        profile[Path(target).name] / include_weights[target]
        for target in matched
        if include_weights[target] > 1
    ]
    fallback_scale = statistics.median(ratios) if ratios else (1.0 / 1000.0)
    median_measured = statistics.median(profile[Path(target).name] for target in matched)
    weights: dict[str, int] = {}
    for target in targets:
        measured = profile.get(Path(target).name)
        if measured is not None:
            weights[target] = max(1, int(measured) * MEASURED_WEIGHT_SCALE)
        elif include_weights[target] > 1:
            weights[target] = max(1, int(round(include_weights[target] * fallback_scale * MEASURED_WEIGHT_SCALE)))
        else:
            weights[target] = max(1, int(round(median_measured * MEASURED_WEIGHT_SCALE)))
    return weights


def partition_targets_lpt(
    targets: list[str],
    shard_count: int,
    weights: dict[str, int] | None = None,
) -> list[list[str]]:
    """Deterministically partition @p targets into @p shard_count balanced shards.

    Longest-Processing-Time (LPT) greedy assignment sorts targets by
    (-weight, target_name) and places each onto the lightest shard bin, breaking
    ties by lowest shard index. This spreads heavy megakernel shards evenly
    across parallel workers while keeping the partition 100% deterministic.
    """
    if shard_count <= 0:
        raise ValueError(f"shard_count must be positive, got {shard_count}")
    deduped = sorted(set(targets))
    weight_map = weights or {}
    ordered = sorted(deduped, key=lambda item: (-max(1, int(weight_map.get(item, 1))), item))
    heap: list[tuple[int, int]] = [(0, idx) for idx in range(shard_count)]
    heapq.heapify(heap)
    buckets: list[list[str]] = [[] for _ in range(shard_count)]
    for item in ordered:
        load, idx = heapq.heappop(heap)
        buckets[idx].append(item)
        heapq.heappush(heap, (load + max(1, int(weight_map.get(item, 1))), idx))
    return [sorted(bucket) for bucket in buckets]


def is_exportable_ccache_relpath(rel_posix: str) -> bool:
    """Return True iff @p rel_posix is a safe, mergeable ccache object or guard receipt."""
    if not rel_posix or rel_posix.startswith("/") or rel_posix.startswith("../") or "/../" in rel_posix:
        return False
    parts = Path(rel_posix).parts
    if not parts or ".." in parts:
        return False
    if parts[0] == "tmp":
        return False
    if parts[-1] in EXCLUDED_CCACHE_BASENAMES:
        return False
    if parts[-1].startswith(".tmp") or parts[-1].endswith(".tmp"):
        return False
    return True


def snapshot_ccache_files(ccache_dir: Path) -> dict[str, tuple[int, int]]:
    """Record existing regular files in @p ccache_dir as relpath -> (size, mtime_ns)."""
    existing: dict[str, tuple[int, int]] = {}
    if not ccache_dir.is_dir():
        return existing
    for root, dirs, files in os.walk(ccache_dir):
        dirs[:] = [d for d in dirs if d != "tmp"]
        root_path = Path(root)
        for name in files:
            full = root_path / name
            if full.is_symlink():
                continue
            rel = full.relative_to(ccache_dir).as_posix()
            if is_exportable_ccache_relpath(rel):
                try:
                    st = full.stat()
                except OSError:
                    continue
                existing[rel] = (st.st_size, st.st_mtime_ns)
    return existing


def select_delta_files(
    before: dict[str, tuple[int, int]],
    after: dict[str, tuple[int, int]],
) -> list[str]:
    """Select newly created cache blobs/receipts plus newly written or updated manifests.

    Result blobs (*R) and SHA-256 guard receipts are content-addressed and
    immutable once present (ccache only updates mtime on LRU hits), so exporting
    only newly created paths avoids re-uploading gigabytes of cache hits. Direct-
    mode manifests (*M, typically ~1 KiB) can be appended in place when a header
    changes under an unchanged primary source file, so any new or size/mtime-
    updated manifest is included as well.
    """
    selected: list[str] = []
    for rel, (size, mtime_ns) in after.items():
        prev = before.get(rel)
        if prev is None:
            selected.append(rel)
            continue
        prev_size, prev_mtime_ns = prev
        if size != prev_size or (
            (rel.endswith("M") or rel.startswith("llaminar-guard-receipts/v1/hip-inputs/"))
            and mtime_ns != prev_mtime_ns
        ):
            selected.append(rel)
    return sorted(selected)


def export_ccache_delta(
    ccache_dir: Path,
    before_files: dict[str, tuple[int, int]],
    tar_path: Path,
) -> tuple[int, int, int]:
    """Archive newly created ccache blobs, updated manifests, and GPU guard receipts."""
    after_files = snapshot_ccache_files(ccache_dir)
    delta_files = select_delta_files(before_files, after_files)
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    new_guard_receipts = 0
    with tarfile.open(tar_path, "w") as archive:
        for rel in delta_files:
            full = ccache_dir / rel
            if not full.is_file() or full.is_symlink():
                continue
            info = archive.gettarinfo(str(full), arcname=rel)
            if not info.isreg():
                continue
            # Normalize ownership and timestamps for deterministic, portable extraction.
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            with full.open("rb") as handle:
                archive.addfile(info, handle)
            if rel.startswith("llaminar-guard-receipts/"):
                new_guard_receipts += 1
    delta_bytes = tar_path.stat().st_size if tar_path.is_file() else 0
    return len(delta_files), new_guard_receipts, delta_bytes


def configure_release_build(
    args: argparse.Namespace,
    *,
    build_type: str | None = None,
    build_dir: str | Path | None = None,
) -> None:
    """Run the exact canonical Release or Integration CMake configure matching Dockerfile."""
    env = os.environ.copy()
    if args.ccache_maxsize:
        env["CCACHE_MAXSIZE"] = args.ccache_maxsize
    if args.ccache_dir:
        env["CCACHE_DIR"] = str(args.ccache_dir)

    rocm_gpu_targets = ""
    if args.enable_rocm == "ON":
        rocm_gpu_targets = subprocess.check_output(
            ["bash", "scripts/docker/rocm-image-targets.sh", args.rocm_gpu_targets],
            text=True,
            env=env,
        ).strip()

    effective_type = build_type or args.build_type
    effective_dir = str(build_dir or args.build_dir)
    is_integration = effective_type == "Integration"
    cmake_cmd = [
        "cmake",
        "-B", effective_dir,
        "-S", str(args.source_dir),
        "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM:FILEPATH={subprocess.check_output(['sh', '-c', 'command -v ninja'], text=True).strip()}",
        f"-DCMAKE_BUILD_TYPE={effective_type}",
    ]
    if is_integration:
        cmake_cmd.append("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
    cmake_cmd.extend([
        f"-DHAVE_CUDA={args.enable_cuda}",
        f"-DHAVE_ROCM={args.enable_rocm}",
        f"-DLLAMINAR_CPU_ISA={args.cpu_isa}",
        "-DLLAMINAR_SHARED_CORE=ON",
    ])
    if not is_integration:
        cmake_cmd.append("-DLLAMINAR_BUILD_TESTS=OFF")
    cmake_cmd.extend([
        f"-DCMAKE_CUDA_ARCHITECTURES={args.cuda_archs}",
        f"-DCMAKE_HIP_ARCHITECTURES={rocm_gpu_targets}",
    ])
    if args.enable_rocm == "ON":
        cmake_cmd.extend([
            "-DRCCL_PROTOCOL_BUILD_DIR=/src/external/rccl/build",
            "-DRCCL_INCLUDE_DIR=/src/external/rccl/build/include",
            "-DRCCL_LIBRARY=/usr/local/lib/librccl.so.1",
            "-DRCCL_FINAL_ALLOCATION_REPORT=/src/rccl-allocation-evidence/final-allocation.json",
            "-DRCCL_FINAL_ALLOCATION_RECEIPT=/src/rccl-allocation-evidence/build.txt",
        ])
    if args.target_arch == "arm64":
        cmake_cmd.append("-DUSE_ONNX_HEURISTIC=OFF")
    if args.kind == "rocm":
        cmake_cmd.append("-DLLAMINAR_COMPILE_SHARD_KIND=rocm")

    print(
        f"==> [shard {args.kind}-{args.shard_index}/{args.shard_count}] "
        f"cmake configure ({effective_type} -> {effective_dir})",
        flush=True,
    )
    subprocess.run(cmake_cmd, check=True, env=env)


def _compile_single_phase(
    args: argparse.Namespace,
    *,
    build_type: str,
    build_dir: Path,
    cmake_targets: list[str],
    env: dict[str, str],
) -> tuple[int, int]:
    """Configure (unless skipped), partition, and compile one build phase."""
    if not args.skip_configure:
        configure_release_build(args, build_type=build_type, build_dir=build_dir)

    grouped = discover_llaminar2_objects(build_dir, targets=cmake_targets)
    kind_targets, skipped_cross = filter_isolated_targets(build_dir, args.kind, grouped[args.kind])
    if skipped_cross:
        print(
            f"==> [shard {args.kind}-{args.shard_index}/{args.shard_count}] "
            f"({build_type}) deferred {len(skipped_cross)} cross-backend dependent {args.kind} object(s): "
            f"{skipped_cross[:5]}",
            flush=True,
        )
    weights = estimate_target_weights(kind_targets, Path(args.source_dir), build_dir)
    shards = partition_targets_lpt(kind_targets, args.shard_count, weights=weights)
    my_targets = shards[args.shard_index]
    verify_shard_isolation(build_dir, args.kind, my_targets)

    print(
        f"==> [shard {args.kind}-{args.shard_index}/{args.shard_count}] ({build_type}) "
        f"selected {len(my_targets)}/{len(kind_targets)} {args.kind} object(s) "
        f"(cuda={len(grouped['cuda'])}, rocm={len(grouped['rocm'])}, cpp={len(grouped['cpp'])})",
        flush=True,
    )

    if my_targets:
        ninja_cmd = ["ninja", "-C", str(build_dir)]
        if args.build_jobs:
            ninja_cmd.extend(["-j", str(args.build_jobs)])
        ninja_cmd.extend(my_targets)
        subprocess.run(ninja_cmd, check=True, env=env)
    return len(my_targets), len(kind_targets)


def run_shard(args: argparse.Namespace) -> dict:
    """Configure (unless skipped), compile one shard, and export its ccache delta."""
    started = time.monotonic()
    ccache_dir = Path(args.ccache_dir or os.environ.get("CCACHE_DIR", "/root/.ccache"))
    ccache_dir.mkdir(parents=True, exist_ok=True)
    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    before_files = snapshot_ccache_files(ccache_dir)
    env = os.environ.copy()
    env["CCACHE_DIR"] = str(ccache_dir)
    if args.ccache_maxsize:
        env["CCACHE_MAXSIZE"] = args.ccache_maxsize

    cmake_targets = [tok for tok in str(args.cmake_target).split() if tok]
    if args.build_type == "Integration+Release":
        phases = [
            ("Integration", Path("build_v2_integration"), cmake_targets),
            ("Release", Path("build_v2_release"), ["llaminar2"]),
        ]
    else:
        phases = [(args.build_type, Path(args.build_dir), cmake_targets)]

    total_selected = 0
    total_kind = 0
    for phase_idx, (phase_type, phase_dir, phase_targets) in enumerate(phases):
        selected_count, kind_count = _compile_single_phase(
            args,
            build_type=phase_type,
            build_dir=phase_dir,
            cmake_targets=phase_targets,
            env=env,
        )
        total_selected += selected_count
        total_kind += kind_count
        # Reclaim intermediate build objects before a second phase on tight cloud VMs.
        if phase_idx + 1 < len(phases) and not args.skip_configure and phase_dir.exists():
            shutil.rmtree(phase_dir)

    print(f"==> [shard {args.kind}-{args.shard_index}/{args.shard_count}] ccache stats", flush=True)
    subprocess.run(["ccache", "-s"], check=False, env=env)

    tar_path = export_dir / "ccache-delta.tar"
    new_files, new_guard_receipts, delta_bytes = export_ccache_delta(
        ccache_dir, before_files, tar_path
    )
    elapsed = round(time.monotonic() - started, 3)
    receipt = {
        "schema": SCHEMA,
        "cpu_isa": args.cpu_isa,
        "source_tree": args.source_tree,
        "kind": args.kind,
        "shard_index": args.shard_index,
        "shard_count": args.shard_count,
        "target_count": total_selected,
        "total_kind_targets": total_kind,
        "new_ccache_files": new_files,
        "new_guard_receipts": new_guard_receipts,
        "delta_bytes": delta_bytes,
        "elapsed_seconds": elapsed,
    }
    receipt_path = export_dir / "shard-receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"==> [shard {args.kind}-{args.shard_index}/{args.shard_count}] done: "
        f"new_ccache_files={new_files}, new_guard_receipts={new_guard_receipts}, "
        f"delta_bytes={delta_bytes}, elapsed_seconds={elapsed}",
        flush=True,
    )
    return receipt


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", default="build_v2_release")
    parser.add_argument("--source-dir", default="src/v2")
    parser.add_argument("--cmake-target", default="llaminar2")
    parser.add_argument("--build-type", default="Release")
    parser.add_argument("--cpu-isa", required=True)
    parser.add_argument("--target-arch", default="amd64")
    parser.add_argument("--cuda-archs", default="80;86;89;90")
    parser.add_argument("--enable-cuda", choices=("ON", "OFF"), default="ON")
    parser.add_argument("--enable-rocm", choices=("ON", "OFF"), default="ON")
    parser.add_argument("--rocm-gpu-targets", default="")
    parser.add_argument("--build-jobs", default="")
    parser.add_argument("--ccache-dir", default="")
    parser.add_argument("--ccache-maxsize", default="16G")
    parser.add_argument("--source-tree", default="")
    parser.add_argument("--kind", choices=VALID_KINDS, required=True)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--export-dir", required=True)
    parser.add_argument("--skip-configure", action="store_true")
    args = parser.parse_args(argv)
    if args.shard_count <= 0:
        parser.error("--shard-count must be positive")
    if not (0 <= args.shard_index < args.shard_count):
        parser.error("--shard-index must be in [0, shard-count)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_shard(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
