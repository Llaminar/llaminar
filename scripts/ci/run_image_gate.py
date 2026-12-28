#!/usr/bin/env python3
## @file run_image_gate.py
# @brief Build the master runtime images and exercise the PR test inventories in scoped containers.
"""Build and optionally validate/publish both master runtime images.

This intentionally small gate is distinct from the full production
certification pipeline. A push to master selects build-only publication of
AVX512 and AVX2 full-backend runtimes without compiling or running test images.
Hosted jobs stage one verified image each. A final job publishes both by digest.
The separate PR gate runs the complete CMake-owned Unit inventory and the
canonical host preflight lane inside a device-free container. AVX2 PRs also
require every hardware-qualified production preflight test in a separate GPU container.
Neither policy discovers models, stages a corpus, launches a server, runs
mathematical parity, E2E, remote MPI, or a benchmark, and it never calls an
image a certified release artifact.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

import docker_paths
import platform
from run_pr_tests import AMX_REPORT_SCOPE, ARM64_REPORT_SCOPE, PRTestScope
from production_artifacts import CPUISA, digest, image_identity, write_json, validate_preflight_qualification
from run_production_cross_host_e2e import CPU_ISA_FEATURES
from run_production_pipeline import (
    AMX_ISA, ARM64_PR_ISA, IMAGE_ISAS, TestRunnerInventory, ImageRole, SHIPPING_ISAS, build,
    logged_container_command, require_image, run, source_identity,
)

ROOT = Path(__file__).resolve().parents[2]
AMX_CPU_FEATURES: frozenset[str] = (
    CPU_ISA_FEATURES[CPUISA.AVX512] | frozenset({"amx_tile", "amx_int8", "amx_bf16"})
)


class PRGPUCoverage(str, Enum):
    """Explicit accelerator requirement; missing GPUs never change the policy."""

    NONE = "none"
    CUDA_ROCM = "CUDA+ROCm"

    @property
    def validation(self) -> str:
        """Name the complete requested PR evidence without implying release approval."""
        return "unit-and-host" if self is PRGPUCoverage.NONE else "unit-and-hardware-preflight"


def pr_test_inventory(isa: str) -> TestRunnerInventory:
    """The PR test-runner inventory of one ISA: AMX runs amx-pr, ARM64 arm64-pr, others model-free."""
    if isa not in IMAGE_ISAS:
        raise ValueError(f"unknown image CPU ISA {isa!r}")
    if isa == ARM64_PR_ISA:
        return TestRunnerInventory.ARM64_PR
    if isa == AMX_ISA:
        return TestRunnerInventory.AMX_PR
    return TestRunnerInventory.MODEL_FREE


def pr_host_report_scope(isa: str) -> str:
    """The scope a host shard's pr-tests.json declares for one ISA."""
    inv = pr_test_inventory(isa)
    if inv is TestRunnerInventory.ARM64_PR:
        return ARM64_REPORT_SCOPE
    if inv is TestRunnerInventory.AMX_PR:
        return AMX_REPORT_SCOPE
    return PRTestScope.HOST.value


def require_host_cpu_isa(isa: str) -> None:
    """Reject incompatible PR test execution before spending time compiling.

    Reuse the shipped CPU feature contract instead of inferring support from
    the runner size or CPU model. Every visible CPU must support the requested
    image; a partial feature set cannot authorize unrestricted test workers.
    Build-only publication deliberately does not require native ISA support.
    """
    if isa == ARM64_PR_ISA:
        # AArch64 lists "Features" per CPU; NEON is the mandatory Advanced SIMD (asimd).
        if platform.machine() != "aarch64":
            raise ValueError(f"{isa} PR tests require a native AArch64 runner")
        rows = re.findall(r"^Features[ \t]*:[ \t]*(.*)$", Path("/proc/cpuinfo").read_text(), re.M)
        if not rows or any("asimd" not in row.split() for row in rows):
            raise ValueError(f"{isa} PR tests require Advanced SIMD on every visible CPU")
        return
    required = AMX_CPU_FEATURES if isa == AMX_ISA else CPU_ISA_FEATURES[CPUISA(isa)]
    rows = re.findall(r"^flags[ \t]*:[ \t]*(.*)$", Path("/proc/cpuinfo").read_text(), re.M)
    if not rows:
        raise ValueError(f"{isa} PR tests require explicit x86 CPU flags from the runner")
    common = set.intersection(*(set(row.split()) for row in rows))
    missing = sorted(required - common)
    if missing:
        raise ValueError(f"{isa} PR tests cannot run on this runner; missing CPU flags: {', '.join(missing)}")


def runtime_tag(base: str, isa: str) -> str:
    """Return the tag for one explicitly named image ISA (ARM64 uses -arm64, AMX uses -amx)."""
    if isa not in IMAGE_ISAS:
        raise ValueError("image publication requires an explicit image ISA")
    if not isinstance(base, str) or not base or any(character.isspace() for character in base):
        raise ValueError("image tag must be a nonempty Docker reference without whitespace")
    return base + {"AVX2": "-avx2", AMX_ISA: "-amx", ARM64_PR_ISA: "-arm64"}.get(isa, "")


def revision_tag(base: str, isa: str, revision: str) -> str:
    """Name one source-pinned sibling without changing the public ISA grammar."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("image publication requires a full Git revision")
    return runtime_tag(f"{base}-{revision}", isa)


OCI_TAGS_ENV = "LLAMINAR_OCI_TAGS"
SHA_TAG = re.compile(r"sha-([0-9a-f]{40})")


def extra_runtime_tags(extra_tags: list[str], base: str, revision: str) -> list[str]:
    """Admit docker/metadata-action references published beside the master tags.

    ``--extra-tags`` and ``LLAMINAR_OCI_TAGS`` (one full reference per line, as
    emitted by ``docker/metadata-action``) are merged. Each must name the
    master repository with a valid OCI tag, must not shadow the gate's own
    ``master`` grammar, and a ``sha-<revision>`` tag must name the admitted
    source revision. The tags name the default (AVX512) image; the AVX2
    sibling receives the same ``-avx2`` suffix as every other public tag.
    """
    repository, _, master = base.rpartition(":")
    tags = [*extra_tags, *(line.strip() for line in os.environ.get(OCI_TAGS_ENV, "").splitlines())]
    admitted: list[str] = []
    for reference in filter(None, tags):
        prefix, _, tag = reference.rpartition(":")
        if prefix != repository or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,122}", tag):
            raise ValueError(f"extra tag {reference!r} is not a valid tag of {repository!r}")
        if tag == master or tag.startswith(master + "-") or tag.endswith("-staging"):
            raise ValueError(f"extra tag {reference!r} shadows the master publication grammar")
        if (match := SHA_TAG.fullmatch(tag)) is None and tag.startswith("sha-"):
            raise ValueError(f"extra tag {reference!r} is not a full-revision sha-<sha> tag")
        if match is not None and match.group(1) != revision:
            raise ValueError(f"extra tag {reference!r} does not name the admitted revision {revision}")
        if reference not in admitted:
            admitted.append(reference)
    return admitted


def admit_extra_aliases(extra_tags: list[str], isa: str, runtime: str) -> list[tuple[str, bool, str | None]]:
    """Resolve one ISA's aliases and reject a conflicting immutable source pin.

    ``sha-<revision>`` aliases are source pins like ``master-<revision>``: an
    existing alias naming different bytes is fatal. Other aliases are movable.
    Returns ``(alias, immutable, existing_image_id)`` in publication order.
    """
    aliases = []
    for reference in extra_tags:
        alias = runtime_tag(reference, isa)
        immutable = SHA_TAG.fullmatch(reference.rpartition(":")[2]) is not None
        existing = remote_image_id(alias)
        if immutable and existing is not None and existing != runtime:
            raise ValueError(f"source-pinned tag {alias} already names different image bytes")
        aliases.append((alias, immutable, existing))
    return aliases


def remote_image_id(tag: str) -> str | None:
    """Read a registry tag's config digest before writing a source-pinned alias.

    A missing manifest is the only admissible cache miss; auth or transport
    errors must never masquerade as permission to overwrite a ref tag.
    """
    probe = subprocess.run(["docker", "buildx", "imagetools", "inspect", "--raw", tag],
                           capture_output=True, text=True, check=False)
    if probe.returncode != 0:
        if any(marker in probe.stderr.lower() for marker in ("not found", "manifest unknown")):
            return None
        raise subprocess.CalledProcessError(probe.returncode, probe.args,
                                            output=probe.stdout, stderr=probe.stderr)
    manifest = json.loads(probe.stdout)
    identity = manifest.get("config", {}).get("digest")
    if not isinstance(identity, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", identity):
        raise ValueError("source-pinned registry tag is not a single-platform image")
    return identity


def _run_pr_scope(
    images: dict,
    directory: Path,
    scope: PRTestScope,
    *,
    shard_index: int = 0,
    shard_count: int = 1,
    backends_override: str | None = None,
    prefix_override: str | None = None,
    extra_pr_args: tuple[str, ...] = (),
    expected_lanes: tuple[str, ...] | None = None,
    expect_report: bool = True,
) -> dict:
    """Run one container with exactly its declared CPU or GPU ownership.

    The test runner already contains its immutable model-free executable inventory
    and installed receipt.  Bind only the evidence directory; attaching models
    or a corpus would make this deliberately model-free PR gate depend on
    a second, undocumented input surface.
    """
    image = images[ImageRole.TEST_RUNNER.value]["id"]
    image_revision = (images[ImageRole.TEST_RUNNER.value].get("labels") or {}).get(
        "org.opencontainers.image.revision", "")
    if not (len(image_revision) == 40 and
            all(c in "0123456789abcdef" for c in image_revision)):
        image_revision = ""
    prefix = prefix_override or ("pr-tests" if scope is PRTestScope.HOST else "pr-tests/gpu")
    backends = backends_override or scope.backends
    name = "llaminar-" + prefix.replace("/", "-") + "-" + uuid.uuid4().hex
    command = ["python3", "scripts/ci/run_pr_tests.py",
               "--build-dir", "build_v2_integration",
               "--installed-build-receipt", "/src/installed-tests.json",
               "--output", f"/ci-results/{prefix}"]
    # The authenticated image label selects the inventory; ARM64/AMX admit scoped Unit + host only.
    inventory_label = (images[ImageRole.TEST_RUNNER.value].get("labels") or {}).get(
        "org.llaminar.test_runner_inventory")
    arm64 = inventory_label == TestRunnerInventory.ARM64_PR.value
    amx_pr = inventory_label == TestRunnerInventory.AMX_PR.value
    if arm64:
        if scope is not PRTestScope.HOST:
            raise ValueError("the ARM64 PR test-runner admits only the Unit + host scope")
        command.append("--arm64")
    elif amx_pr:
        if scope is not PRTestScope.HOST:
            raise ValueError("the AMX PR test-runner admits only the Unit + host scope")
        command.append("--amx")
    if scope is PRTestScope.GPU:
        command += ["--scope", scope.value]
    elif shard_count > 1:
        command += ["--shard-index", str(shard_index), "--shard-count", str(shard_count)]
    command += list(extra_pr_args)
    # Unit and host never see device nodes. The later GPU scope requires both
    # vendors through the same Docker device/group authority as production.
    # Death tests intentionally trap in subprocesses. A core dump for each trap
    # can exhaust the replay deadline on hosts with a crash-reporting service.
    # Mount writable tmpfs volumes on CTest's Testing/ and mpi-sessions/
    # directories and give each container an isolated writable HOME under
    # /ci-results so a cloud-built test-runner image executes cleanly across
    # runners with different host UIDs and across concurrent single-vendor GPU
    # containers.
    home_rel = f"{prefix}-home"
    (directory / home_rel).mkdir(parents=True, exist_ok=True)
    launch = ["docker", "run", "--rm", "--name", name, "--ulimit", "core=0:0",
              "--tmpfs", "/src/build_v2_integration/Testing:rw,mode=1777",
              "--tmpfs", "/src/build_v2_integration/tests/v2/mpi-sessions:rw,exec,mode=1777",
              "-e", f"HOME=/ci-results/{home_rel}",
              "-e", "PYTHONDONTWRITEBYTECODE=1",
              *docker_paths.device_args(image, backends, user=f"{os.getuid()}:{os.getgid()}"),
              *(part for group in os.getgroups() for part in ("--group-add", str(group))),
              *docker_paths.mounts([(directory, "/ci-results", False)]),
              *(["-e", f"LLAMINAR_IMAGE_REVISION={image_revision}"]
                if image_revision else []),
              "-w", "/src", image,
              *logged_container_command(command, f"/ci-results/{prefix}.process.log")]
    try:
        run(launch, directory / f"{prefix}.log")
    finally:
        subprocess.run(["docker", "rm", "-f", name], check=False, timeout=30,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not expect_report:
        return {}
    report_path = directory / prefix / "pr-tests.json"
    report = json.loads(report_path.read_text())
    lanes_expected = expected_lanes if expected_lanes is not None else scope.lanes
    expected_scope = (ARM64_REPORT_SCOPE if arm64
                      else AMX_REPORT_SCOPE if amx_pr
                      else scope.value)
    if (report.get("scope") != expected_scope or report.get("complete") is not True
            or report.get("return_code") != 0
            or set(report.get("lanes", {})) != set(lanes_expected)):
        raise ValueError(f"PR {scope.value} receipt is incomplete or unsuccessful")
    for lane in report["lanes"].values():
        tests = lane.get("tests", [])
        if (lane.get("complete") is not True or lane.get("return_code") != 0
                or (not tests and (scope is PRTestScope.GPU or shard_count == 1))
                or lane.get("test_count") != len(tests)
                or len(set(tests)) != len(tests)):
            raise ValueError(f"PR {scope.value} lane is incomplete or unsuccessful")
    return report


def run_parallel_gpu_preflight(images: dict, directory: Path) -> dict:
    """Observe CUDA+ROCm qualification once, run CUDA || ROCm in parallel, then exclusive."""
    obs_prefix = "pr-tests/gpu/observe"
    _run_pr_scope(
        images,
        directory,
        PRTestScope.GPU,
        backends_override="CUDA+ROCm",
        prefix_override=obs_prefix,
        extra_pr_args=("--observe-only",),
        expect_report=False,
    )
    qual_container_path = f"/ci-results/{obs_prefix}/qualification.json"
    qual_host_path = directory / obs_prefix / "qualification.json"
    frozen = json.loads(qual_host_path.read_text(encoding="utf-8"))
    qualification = frozen["qualification"]
    validate_preflight_qualification(qualification.get("registered"), qualification)
    skips_src = directory / obs_prefix / "hardware-skips.xml"
    if skips_src.is_file():
        (directory / "pr-tests/gpu/hardware-skips.xml").write_bytes(skips_src.read_bytes())

    def _run_vendor(lane: str, backend: str) -> tuple[str, dict | None, BaseException | None]:
        try:
            rep = _run_pr_scope(
                images,
                directory,
                PRTestScope.GPU,
                backends_override=backend,
                prefix_override=f"pr-tests/gpu/{lane}",
                extra_pr_args=("--qualification-file", qual_container_path, "--gpu-lanes", lane),
                expected_lanes=(lane,),
            )
            return lane, rep, None
        except BaseException as exc:
            return lane, None, exc

    # Run CUDA (NVIDIA) and ROCm (AMD) single-vendor preflight containers concurrently.
    results: dict[str, dict] = {}
    errors: list[BaseException] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(_run_vendor, "cuda", "CUDA"),
            pool.submit(_run_vendor, "rocm", "ROCm"),
        ]
        for fut in futures:
            lane, rep, err = fut.result()
            if err is not None:
                errors.append(err)
            elif rep is not None:
                results[lane] = rep["lanes"][lane]

    # Run exclusive/mixed-vendor tests only after both single-vendor containers retired.
    _, exc_rep, exc_err = _run_vendor("exclusive", "CUDA+ROCm")
    if exc_err is not None:
        errors.append(exc_err)
    elif exc_rep is not None:
        results["exclusive"] = exc_rep["lanes"]["exclusive"]

    merged = {
        "schema": 1,
        "scope": PRTestScope.GPU.value,
        "parallel_gpu_vendors": True,
        "complete": not errors and set(results) == set(PRTestScope.GPU.lanes),
        "return_code": 0 if not errors else 8,
        "qualification": qualification,
        "lanes": results,
    }
    write_json(directory / "pr-tests/gpu/pr-tests.json", merged)
    if errors:
        raise errors[0]
    return merged


def pull_and_authenticate_staged_test_runner(
    registry_ref: str,
    source: dict,
    isa: str,
    directory: Path,
) -> dict:
    """Pull a cloud-staged PR test-runner by immutable digest and prove source/ISA labels."""
    if not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", registry_ref):
        raise ValueError(f"staged PR test-runner must be a digest-pinned reference: {registry_ref!r}")
    run_registry_transfer(["docker", "pull", registry_ref], directory / "pull-test-runner.log")
    identity = image_identity(registry_ref)
    require_image(identity, source, isa, ImageRole.TEST_RUNNER,
                  test_inventory=pr_test_inventory(isa))
    return {ImageRole.TEST_RUNNER.value: identity}


def aggregate_pr_shards(
    shards_root: Path,
    source: dict,
    isa: str,
    gpu_coverage: PRGPUCoverage,
    expected_host_shards: int,
    output: Path,
) -> dict:
    """Verify exact disjoint completeness across fanned-out host shards and optional GPU preflight."""
    if expected_host_shards <= 0:
        raise ValueError("expected_host_shards must be positive")
    unit_tests: list[str] = []
    host_tests: list[str] = []
    expected_image_id: str | None = None
    expected_staged_ref: str | None = None
    expected_totals: dict | None = None
    shard_digests: dict[str, str] = {}

    for idx in range(expected_host_shards):
        gate_path = shards_root / f"host-shard-{idx}" / "image-gate.json"
        if not gate_path.is_file():
            raise ValueError(f"missing PR host shard receipt: {gate_path}")
        gate_doc = json.loads(gate_path.read_text(encoding="utf-8"))
        variant = (gate_doc.get("variants") or {}).get(isa)
        if (gate_doc.get("schema") != 1 or gate_doc.get("source") != source
                or gate_doc.get("complete") is not True or not isinstance(variant, dict)):
            raise ValueError(f"invalid or mismatched PR host shard {idx} gate receipt")
        img_id = variant.get("test_runner_image")
        if not isinstance(img_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", img_id):
            raise ValueError(f"host shard {idx} missing immutable test-runner image ID")
        staged_ref = variant.get("staged_ref")
        if staged_ref is not None and (
            not isinstance(staged_ref, str)
            or not re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", staged_ref)
        ):
            raise ValueError(f"host shard {idx} invalid staged_ref: {staged_ref!r}")
        if idx == 0:
            expected_image_id = img_id
            expected_staged_ref = staged_ref
        elif expected_staged_ref is not None:
            if staged_ref != expected_staged_ref:
                raise ValueError(f"host shard {idx} used a different staged_ref")
        else:
            if staged_ref is not None or expected_image_id != img_id:
                raise ValueError(f"host shard {idx} used a different test-runner image ID")
        pr_path = shards_root / f"host-shard-{idx}" / isa.lower() / "pr-tests" / "pr-tests.json"
        pr_doc = json.loads(pr_path.read_text(encoding="utf-8"))
        if (pr_doc.get("scope") != pr_host_report_scope(isa) or pr_doc.get("complete") is not True
                or pr_doc.get("return_code") != 0):
            raise ValueError(f"host shard {idx} did not complete cleanly")
        if expected_host_shards > 1:
            if pr_doc.get("shard") != {"index": idx, "count": expected_host_shards}:
                raise ValueError(f"host shard {idx} metadata mismatch: {pr_doc.get('shard')!r}")
            totals = pr_doc.get("total_inventory")
            if expected_totals is None:
                expected_totals = totals
            elif expected_totals != totals:
                raise ValueError(f"host shard {idx} total_inventory disagreed with shard 0")
        for lane_name, acc in (("unit", unit_tests), ("host", host_tests)):
            lane = (pr_doc.get("lanes") or {}).get(lane_name)
            if (not isinstance(lane, dict) or lane.get("complete") is not True
                    or lane.get("return_code") != 0):
                raise ValueError(f"host shard {idx} {lane_name} lane failed or incomplete")
            tests = lane.get("tests") or []
            if lane.get("test_count") != len(tests):
                raise ValueError(f"host shard {idx} {lane_name} count mismatch")
            acc.extend(tests)
        shard_digests[f"host-shard-{idx}"] = digest(pr_doc)

    if len(set(unit_tests)) != len(unit_tests) or len(set(host_tests)) != len(host_tests):
        raise ValueError("PR host shards contain duplicate test executions")
    if not unit_tests or not host_tests:
        raise ValueError("aggregated PR host shards have empty Unit or host inventory")
    if expected_totals is not None:
        if len(unit_tests) != expected_totals.get("unit") or len(host_tests) != expected_totals.get("host"):
            raise ValueError("aggregated PR host shards do not match complete CTest inventory totals")

    lanes: dict[str, dict] = {
        "unit": {"complete": True, "return_code": 0, "tests": sorted(unit_tests), "test_count": len(unit_tests)},
        "host": {"complete": True, "return_code": 0, "tests": sorted(host_tests), "test_count": len(host_tests)},
    }
    qualification = None
    if gpu_coverage is PRGPUCoverage.CUDA_ROCM:
        gpu_gate_path = shards_root / "gpu" / "image-gate.json"
        if not gpu_gate_path.is_file():
            raise ValueError(f"missing PR GPU preflight gate receipt: {gpu_gate_path}")
        gpu_gate = json.loads(gpu_gate_path.read_text(encoding="utf-8"))
        gpu_variant = (gpu_gate.get("variants") or {}).get(isa)
        gpu_img_id = gpu_variant.get("test_runner_image") if isinstance(gpu_variant, dict) else None
        gpu_img_valid = isinstance(gpu_img_id, str) and bool(re.fullmatch(r"sha256:[0-9a-f]{64}", gpu_img_id))
        # Match on digest-pinned staged_ref when present: Docker's local image.Id is
        # the OCI config digest on classic graphdriver runners (GitHub ubuntu-latest)
        # and the OCI manifest/index digest on containerd-store runners (self-hosted
        # GPU), whereas staged_ref is the exact immutable manifest digest pulled and
        # label-authenticated by every shard.
        gpu_image_matches = (
            gpu_variant.get("staged_ref") == expected_staged_ref
            if expected_staged_ref is not None
            else gpu_img_id == expected_image_id
        ) if isinstance(gpu_variant, dict) else False
        if (gpu_gate.get("schema") != 1 or gpu_gate.get("source") != source
                or gpu_gate.get("complete") is not True or not isinstance(gpu_variant, dict)
                or not gpu_img_valid or not gpu_image_matches):
            raise ValueError("PR GPU preflight receipt source or image ID disagrees with host shards")
        gpu_pr = json.loads((shards_root / "gpu" / isa.lower() / "pr-tests/gpu/pr-tests.json").read_text(encoding="utf-8"))
        if (gpu_pr.get("scope") != PRTestScope.GPU.value or gpu_pr.get("complete") is not True
                or gpu_pr.get("return_code") != 0
                or set(gpu_pr.get("lanes", {})) != set(PRTestScope.GPU.lanes)):
            raise ValueError("PR GPU preflight lanes are incomplete or unsuccessful")
        qualification = gpu_pr.get("qualification")
        if not isinstance(qualification, dict):
            raise ValueError("PR GPU preflight missing hardware qualification")
        validate_preflight_qualification(qualification.get("registered"), qualification)
        gpu_executed: list[str] = []
        for gpu_lane in PRTestScope.GPU.lanes:
            entry = gpu_pr["lanes"][gpu_lane]
            if entry.get("complete") is not True or entry.get("return_code") != 0:
                raise ValueError(f"PR GPU lane {gpu_lane} failed")
            lanes[gpu_lane] = entry
            gpu_executed.extend(entry.get("tests") or [])
        if sorted(host_tests + gpu_executed) != sorted(qualification["selected"]):
            raise ValueError("aggregated PR host + GPU receipts do not cover exact hardware-qualified preflight")
        shard_digests["hardware-preflight"] = digest(gpu_pr)

    validation = {
        "schema": 1,
        "scope": gpu_coverage.validation,
        "complete": True,
        "return_code": 0,
        "test_runner_image": expected_image_id,
        "expected_host_shards": expected_host_shards,
        "lanes": lanes,
        "scope_digests": shard_digests,
    }
    if expected_staged_ref is not None:
        validation["staged_ref"] = expected_staged_ref
    if qualification is not None:
        validation["qualification"] = qualification
    write_json(output / "pr-validation.json", validation)
    return validation


def run_pr_tests(images: dict, directory: Path,
                 gpu_coverage: PRGPUCoverage = PRGPUCoverage.NONE) -> dict:
    """Finish CPU gates before opening either GPU, retaining separate receipts."""
    try:
        host = _run_pr_scope(images, directory, PRTestScope.HOST)
    except subprocess.CalledProcessError as error:
        # When CTest finished with failures the CPU container has retired. The
        # independent GPU scope can still produce its hardware evidence.
        if error.returncode == 8 and gpu_coverage is PRGPUCoverage.CUDA_ROCM:
            _run_pr_scope(images, directory, PRTestScope.GPU)
        raise
    if gpu_coverage is PRGPUCoverage.NONE:
        return host
    gpu = _run_pr_scope(images, directory, PRTestScope.GPU)
    qualification = gpu.get("qualification")
    if not isinstance(qualification, dict):
        raise ValueError("PR hardware preflight is missing its complete qualification")
    validate_preflight_qualification(qualification.get("registered"), qualification)
    executed = [*host["lanes"]["host"]["tests"],
                *(name for lane in gpu["lanes"].values() for name in lane["tests"])]
    if sorted(executed) != sorted(qualification["selected"]):
        raise ValueError("PR receipts do not cover the exact hardware-qualified production preflight")
    report = {"schema": 1, "scope": gpu_coverage.validation, "complete": True,
              "return_code": 0, "lanes": {**host["lanes"], **gpu["lanes"]},
              "qualification": qualification,
              "scope_digests": {host["scope"]: digest(host), gpu["scope"]: digest(gpu)}}
    write_json(directory / "pr-tests/pr-validation.json", report)
    return report


REGISTRY_TRANSFER_RETRY_DELAYS: tuple[float, ...] = (5.0, 15.0, 30.0)
_TRANSIENT_REGISTRY_ERROR_MARKERS: tuple[str, ...] = (
    "unknown blob",
    "blob unknown",
    "unexpected eof",
    "connection reset",
    "broken pipe",
    "i/o timeout",
    "tls handshake timeout",
    "too many requests",
    "toomanyrequests",
    "internal_error",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "500 internal server error",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "http 429",
)
_PERMANENT_REGISTRY_ERROR_MARKERS: tuple[str, ...] = (
    "unauthorized",
    "denied",
    "authentication required",
    "manifest invalid",
    "name invalid",
    "repository does not exist",
)


def is_transient_registry_transfer_error(output: str) -> bool:
    """Return True only when a failed attempt log shows a transient registry error."""
    lowered = output.lower()
    if any(marker in lowered for marker in _PERMANENT_REGISTRY_ERROR_MARKERS):
        return False
    return any(marker in lowered for marker in _TRANSIENT_REGISTRY_ERROR_MARKERS)


def run_registry_transfer(
    command: list[str],
    log: Path,
    *,
    retry_delays: tuple[float, ...] = REGISTRY_TRANSFER_RETRY_DELAYS,
    sleep=None,
) -> None:
    """Run one registry transfer with bounded retries on transient GHCR/transport failures.

    Permanent errors (authentication, authorization, invalid tags/manifests) fail
    immediately on the first attempt. Only newly appended log output from the
    failing attempt is inspected so stale error lines from an earlier attempt can
    never misclassify a subsequent failure.
    """
    sleep_fn = time.sleep if sleep is None else sleep
    max_attempts = 1 + len(retry_delays)
    for attempt in range(max_attempts):
        log_offset = log.stat().st_size if log.exists() else 0
        try:
            run(command, log)
            return
        except subprocess.CalledProcessError:
            attempt_output = ""
            if log.exists():
                raw = log.read_bytes()
                attempt_output = raw[log_offset:].decode("utf-8", errors="replace")
            if attempt >= len(retry_delays) or not is_transient_registry_transfer_error(attempt_output):
                raise
            delay = retry_delays[attempt]
            notice = (
                f"[image-gate] transient registry transfer failure "
                f"(attempt {attempt + 1}/{max_attempts}); retrying in {delay:g}s: {command}\n"
            )
            print(notice, end="", file=sys.stderr, flush=True)
            with log.open("ab") as stream:
                stream.write(notice.encode("utf-8"))
            sleep_fn(delay)


def publish_runtime(images: dict, isa: str, base: str, revision: str,
                    directory: Path, extra_tags: list[str] | None = None) -> dict:
    """Publish an authenticated source-ref alias before moving its branch alias."""
    runtime = images[ImageRole.RUNTIME.value]
    tag = runtime_tag(base, isa)
    pinned = revision_tag(base, isa, revision)
    existing = remote_image_id(pinned)
    if existing is not None and existing != runtime["id"]:
        raise ValueError("source-pinned master tag already names different image bytes")
    extras = admit_extra_aliases(extra_tags or [], isa, runtime["id"])
    # Source pins first, then movable aliases, mirroring the staged publisher.
    pins = [(pinned, existing)] + [(alias, present) for alias, immutable, present in extras if immutable]
    movable = [tag] + [alias for alias, immutable, _ in extras if not immutable]
    for alias, present in pins:
        if present is None:
            run(["docker", "tag", runtime["id"], alias], directory / "publish.log")
            if image_identity(alias)["id"] != runtime["id"]:
                raise ValueError("master publication tag no longer names its admitted runtime image")
            run_registry_transfer(["docker", "push", alias], directory / "publish.log")
    for alias in movable:
        run(["docker", "tag", runtime["id"], alias], directory / "publish.log")
        if image_identity(alias)["id"] != runtime["id"]:
            raise ValueError("master publication tag no longer names its admitted runtime image")
        run_registry_transfer(["docker", "push", alias], directory / "publish.log")
    return {"tag": tag, "ref_tag": pinned, "image": runtime["id"]}


def stage_runtime(runtime: str, isa: str, base: str, directory: Path) -> str:
    """Upload one admitted image to a rolling scratch tag and capture its manifest digest."""
    tag = runtime_tag(f"{base}-staging", isa)
    run(["docker", "tag", runtime, tag], directory / "stage.log")
    run_registry_transfer(["docker", "push", tag], directory / "stage.log")
    manifest = json.loads(subprocess.check_output(
        ["docker", "buildx", "imagetools", "inspect", "--format", "{{json .Manifest.Digest}}", tag],
        text=True))
    if not isinstance(manifest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", manifest):
        raise ValueError("master staging tag has no immutable manifest digest")
    if remote_image_id(f"{base.rsplit(':', 1)[0]}@{manifest}") != runtime:
        raise ValueError("staged manifest does not contain the admitted runtime")
    return manifest


def publish_staged_pair(staging: Path, source: dict, base: str, directory: Path,
                        extra_tags: list[str] | None = None,
                        isas: tuple[str, ...] = SHIPPING_ISAS) -> dict:
    """Admit every staged immutable registry image before writing any public master alias."""
    images = {}
    repository = base.rsplit(":", 1)[0]
    log = directory / "publish.log"
    for isa in isas:
        lane = json.loads((staging / f"master-stage-{isa}" / "image-gate.json").read_text())
        variants = lane.get("variants", {})
        if (lane.get("schema") != 1 or lane.get("source") != source or lane.get("image") != base
                or lane.get("validation") != "build-only" or lane.get("complete") is not True
                or lane.get("published") is not False or set(variants) != {isa}):
            raise ValueError(f"invalid master staging receipt for {isa}")
        variant = variants[isa]
        runtime, manifest = (variant.get(key) for key in ("runtime_image", "staged_manifest"))
        if not all(isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value)
                   for value in (runtime, manifest)):
            raise ValueError(f"invalid master staging digest for {isa}")
        ref = f"{repository}@{manifest}"
        if remote_image_id(ref) != runtime:
            raise ValueError(f"staged manifest does not contain the admitted {isa} runtime")
        image = json.loads(subprocess.check_output(
            ["docker", "buildx", "imagetools", "inspect", "--format", "{{json .Image}}", ref],
            text=True))
        require_image({"labels": image.get("config", {}).get("Labels")}, source, isa, ImageRole.RUNTIME)
        pinned = revision_tag(base, isa, source["revision"])
        present = remote_image_id(pinned)
        if present is not None and present != runtime:
            raise ValueError("source-pinned master tag already names different image bytes")
        # Every conflict is rejected here, before the first registry write.
        extras = admit_extra_aliases(extra_tags or [], isa, runtime)
        images[isa] = (ref, runtime, pinned, present, extras)
    if source_identity() != source:
        raise ValueError("source changed before master image publication")

    # Keep the original single-platform manifest when copying a registry tag.
    def copy(ref: str, alias: str, runtime: str) -> None:
        run_registry_transfer(
            ["docker", "buildx", "imagetools", "create", "--prefer-index=false", "-t", alias, ref], log)
        if remote_image_id(alias) != runtime:
            raise ValueError(f"master publication tag {alias} names unexpected image bytes")

    # Immutable source pins (master-<sha>, sha-<sha>) precede every movable alias.
    for ref, runtime, pinned, present, extras in images.values():
        if present is None:
            copy(ref, pinned, runtime)
        for alias, immutable, existing in extras:
            if immutable and existing is None:
                copy(ref, alias, runtime)
    result = {}
    for isa, (ref, runtime, pinned, _, extras) in images.items():
        tag = runtime_tag(base, isa)
        copy(ref, tag, runtime)
        published_aliases = [alias for alias, _, _ in extras]
        for alias, immutable, _ in extras:
            if not immutable:
                copy(ref, alias, runtime)
        if isa == AMX_ISA:
            amx_alias = f"{repository}:amx"
            copy(ref, amx_alias, runtime)
            if amx_alias not in published_aliases:
                published_aliases.append(amx_alias)
        result[isa] = {"runtime_image": runtime,
                       "publication": {"tag": tag, "ref_tag": pinned, "image": runtime,
                                       "aliases": published_aliases}}
    return result


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Parse only the small explicit surface supported by the image gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="new ignored directory for build or required PR scope evidence")
    parser.add_argument("--image", help="AVX512 master runtime tag; AVX2 appends -avx2; AMX appends -amx and aliases :amx")
    parser.add_argument("--build-only", action="store_true",
                        help="build runtime images without compiling or executing Unit/preflight tests")
    publication = parser.add_mutually_exclusive_group()
    publication.add_argument("--publish", action="store_true",
                             help="push both runtime images after both local builds succeed")
    publication.add_argument("--stage", action="store_true",
                             help="push one runtime image to its staging tag for CI publication")
    publication.add_argument("--stage-test-runner", action="store_true",
                             help="build and push one model-free PR test-runner image to its staging tag")
    publication.add_argument("--publish-staged", type=Path,
                             help="publish staged CI runtime receipts (AVX512+AVX2 pair or explicit AMX)")
    publication.add_argument("--test-staged-image",
                             help="pull and execute PR tests from a digest-pinned staged test-runner")
    publication.add_argument("--aggregate-pr-shards", type=Path,
                             help="verify disjoint union across fanned-out PR host shard and GPU receipts")
    parser.add_argument("--cpu-isa", choices=IMAGE_ISAS, action="append", dest="cpu_isas",
                        help="explicit local diagnostic ISA subset; publication requires both x86 ISAs or AMX; "
                             "NEON only stages, tests and aggregates the ARM64 PR test-runner")
    parser.add_argument("--extra-tags", action="append", dest="extra_tags", default=[],
                        help="with --publish or --publish-staged: docker/metadata-action reference "
                             "to alias beside the master tags (repeatable); merged with LLAMINAR_OCI_TAGS")
    parser.add_argument("--pr-gpus", type=PRGPUCoverage,
                        choices=[coverage.value for coverage in PRGPUCoverage],
                        default=None,
                        help="PR accelerator coverage (AVX2-only test jobs default to CUDA+ROCm)")
    parser.add_argument("--pr-scope", choices=("host", "gpu", "all"), default="all",
                        help="with --test-staged-image: run host shard, GPU preflight, or both")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="with --test-staged-image --pr-scope host: zero-based shard index")
    parser.add_argument("--shard-count", type=int, default=1,
                        help="with --test-staged-image --pr-scope host: total shard count")
    parser.add_argument("--parallel-gpu-vendors", action="store_true",
                        help="run CUDA and ROCm hardware preflight containers concurrently before exclusive")
    parser.add_argument("--expected-host-shards", type=int, default=1,
                        help="with --aggregate-pr-shards: required host shard count")
    args = parser.parse_args(argv)
    requested = args.cpu_isas or list(SHIPPING_ISAS)
    if len(set(requested)) != len(requested):
        parser.error("duplicate CPU ISA selection")
    args.cpu_isas = [isa for isa in IMAGE_ISAS if isa in requested]
    if ARM64_PR_ISA in args.cpu_isas and not (
            args.stage_test_runner or args.test_staged_image or args.aggregate_pr_shards):
        parser.error("NEON requires --stage-test-runner, --test-staged-image or --aggregate-pr-shards")
    if args.pr_gpus is None:
        # The protected reusable workflow selects one ISA per runner.
        args.pr_gpus = (PRGPUCoverage.CUDA_ROCM if args.cpu_isas == ["AVX2"] and not args.build_only
                        and not args.stage_test_runner and args.pr_scope != "host"
                        else PRGPUCoverage.NONE)
    if args.publish and (not args.image or set(args.cpu_isas) != set(SHIPPING_ISAS)):
        parser.error("--publish requires --image and both AVX512 and AVX2 gates")
    if args.publish and not args.build_only:
        parser.error("--publish requires --build-only; PR validation never publishes")
    if args.stage and (not args.build_only or not args.image or len(args.cpu_isas) != 1):
        parser.error("--stage requires --build-only, --image and one explicit --cpu-isa")
    if args.stage_test_runner and (args.build_only or not args.image or len(args.cpu_isas) != 1):
        parser.error("--stage-test-runner requires --image, one --cpu-isa, and omits --build-only")
    if args.test_staged_image and (args.build_only or len(args.cpu_isas) != 1):
        parser.error("--test-staged-image requires one explicit --cpu-isa without --build-only")
    if args.aggregate_pr_shards and (args.build_only or len(args.cpu_isas) != 1):
        parser.error("--aggregate-pr-shards requires one explicit --cpu-isa without --build-only")
    if args.publish_staged and (
            args.build_only or not args.image or (
                set(args.cpu_isas) != set(SHIPPING_ISAS) and args.cpu_isas != [AMX_ISA])):
        parser.error("--publish-staged requires --image and both shipping ISA receipts (or explicit AMX) without a build")
    if (args.build_only or args.publish_staged or args.stage_test_runner) and args.pr_gpus is not PRGPUCoverage.NONE:
        parser.error("--pr-gpus requires a PR validation run")
    if ((args.extra_tags or os.environ.get(OCI_TAGS_ENV, "").strip())
            and not (args.publish or args.publish_staged)):
        parser.error(f"--extra-tags and {OCI_TAGS_ENV} require --publish or --publish-staged; "
                     "staging never writes public aliases")
    if args.shard_count <= 0 or not (0 <= args.shard_index < args.shard_count):
        parser.error("invalid --shard-index / --shard-count")
    args.output = args.output.resolve()
    return args


def main(argv: list[str] | None = None) -> int:
    """Finish both admitted ISA transactions before publishing either runtime."""
    args = parse_arguments(argv)
    needs_native_cpu = (
        not args.build_only
        and not args.publish_staged
        and not args.stage_test_runner
        and not args.aggregate_pr_shards
    )
    if needs_native_cpu:
        for isa in args.cpu_isas:
            require_host_cpu_isa(isa)
    if args.output.exists():
        raise ValueError("image gate output already exists; preserve prior evidence and choose a new directory")
    args.output.mkdir(parents=True)
    source = source_identity()
    # Public aliases are admitted only by the publishing modes; staging,
    # PR testing and aggregation never write a public tag.
    extra_tags = (extra_runtime_tags(args.extra_tags, args.image, source["revision"])
                  if args.publish or args.publish_staged else [])
    validation_label = (
        "build-only" if args.build_only or args.publish_staged
        else "pr-stage-test-runner" if args.stage_test_runner
        else args.pr_gpus.validation
    )
    receipt = {"schema": 1, "source": source, "complete": False, "published": False,
               "variants": {}, "image": args.image,
               "validation": validation_label}
    write_json(args.output / "image-gate.json", receipt)
    if args.publish_staged:
        receipt["variants"] = publish_staged_pair(args.publish_staged, source, args.image, args.output,
                                                  extra_tags, isas=tuple(args.cpu_isas))
        receipt["complete"] = receipt["published"] = True
        write_json(args.output / "image-gate.json", receipt)
        return 0
    if args.aggregate_pr_shards:
        isa = args.cpu_isas[0]
        agg = aggregate_pr_shards(
            args.aggregate_pr_shards,
            source,
            isa,
            args.pr_gpus,
            args.expected_host_shards,
            args.output,
        )
        variant = {
            "test_runner_image": agg["test_runner_image"],
            "test_runner_inventory": pr_test_inventory(isa).value,
            "pr_tests_digest": digest(agg),
            "unit_test_count": agg["lanes"]["unit"]["test_count"],
            "host_test_count": agg["lanes"]["host"]["test_count"],
        }
        if "staged_ref" in agg:
            variant["staged_ref"] = agg["staged_ref"]
        if args.pr_gpus is PRGPUCoverage.CUDA_ROCM:
            variant["gpu_test_counts"] = {
                lane: agg["lanes"][lane]["test_count"] for lane in PRTestScope.GPU.lanes
            }
        receipt["variants"][isa] = variant
        receipt["complete"] = True
        write_json(args.output / "image-gate.json", receipt)
        return 0
    for isa in args.cpu_isas:
        if source_identity() != source:
            raise ValueError("source changed after image gate admission")
        directory = args.output / isa.lower()
        directory.mkdir()
        build_args = argparse.Namespace(cpu_isa=isa)
        if args.build_only:
            images = build(build_args, source, directory,
                           roles=(ImageRole.RUNTIME,),
                           test_inventory=TestRunnerInventory.UNIT_ONLY)
            require_image(images[ImageRole.RUNTIME.value], source, isa, ImageRole.RUNTIME)
            variant = {"runtime_image": images[ImageRole.RUNTIME.value]["id"]}
            if args.stage:
                variant["staged_manifest"] = stage_runtime(variant["runtime_image"], isa, args.image, directory)
        elif args.stage_test_runner:
            images = build(build_args, source, directory,
                           roles=(ImageRole.TEST_RUNNER,),
                           test_inventory=pr_test_inventory(isa))
            require_image(images[ImageRole.TEST_RUNNER.value], source, isa, ImageRole.TEST_RUNNER,
                          test_inventory=pr_test_inventory(isa))
            test_id = images[ImageRole.TEST_RUNNER.value]["id"]
            manifest = stage_runtime(test_id, isa, args.image, directory)
            repo_base = args.image.rsplit(":", 1)[0]
            variant = {
                "test_runner_image": test_id,
                "test_runner_inventory": pr_test_inventory(isa).value,
                "staged_manifest": manifest,
                "staged_ref": f"{repo_base}@{manifest}",
            }
        elif args.test_staged_image:
            images = pull_and_authenticate_staged_test_runner(args.test_staged_image, source, isa, directory)
            test_id = images[ImageRole.TEST_RUNNER.value]["id"]
            variant = {
                "test_runner_image": test_id,
                "test_runner_inventory": pr_test_inventory(isa).value,
                "staged_ref": args.test_staged_image,
            }
            if args.pr_scope == "host":
                host_rep = _run_pr_scope(
                    images, directory, PRTestScope.HOST,
                    shard_index=args.shard_index, shard_count=args.shard_count,
                )
                variant.update(
                    pr_tests_digest=digest(host_rep),
                    unit_test_count=host_rep["lanes"]["unit"]["test_count"],
                    host_test_count=host_rep["lanes"]["host"]["test_count"],
                )
                if args.shard_count > 1:
                    variant["shard"] = {"index": args.shard_index, "count": args.shard_count}
            elif args.pr_scope == "gpu":
                gpu_rep = (run_parallel_gpu_preflight(images, directory) if args.parallel_gpu_vendors
                           else _run_pr_scope(images, directory, PRTestScope.GPU))
                variant.update(
                    pr_tests_digest=digest(gpu_rep),
                    gpu_test_counts={lane: gpu_rep["lanes"][lane]["test_count"] for lane in PRTestScope.GPU.lanes},
                )
            else:
                pr_tests = run_pr_tests(images, directory, args.pr_gpus)
                variant.update(
                    pr_tests_digest=digest(pr_tests),
                    unit_test_count=pr_tests["lanes"]["unit"]["test_count"],
                    host_test_count=pr_tests["lanes"]["host"]["test_count"],
                )
                if args.pr_gpus is PRGPUCoverage.CUDA_ROCM:
                    variant["gpu_test_counts"] = {
                        lane: pr_tests["lanes"][lane]["test_count"] for lane in PRTestScope.GPU.lanes
                    }
        else:
            images = build(build_args, source, directory,
                           roles=(ImageRole.TEST_RUNNER,),
                           test_inventory=TestRunnerInventory.MODEL_FREE)
            require_image(images[ImageRole.TEST_RUNNER.value], source, isa, ImageRole.TEST_RUNNER,
                          test_inventory=TestRunnerInventory.MODEL_FREE)
            pr_tests = run_pr_tests(images, directory, args.pr_gpus)
            variant = {
                "test_runner_image": images[ImageRole.TEST_RUNNER.value]["id"],
                "test_runner_inventory": TestRunnerInventory.MODEL_FREE.value,
                "pr_tests_digest": digest(pr_tests),
                "unit_test_count": pr_tests["lanes"]["unit"]["test_count"],
                "host_test_count": pr_tests["lanes"]["host"]["test_count"],
            }
            if args.pr_gpus is PRGPUCoverage.CUDA_ROCM:
                variant["gpu_test_counts"] = {
                    lane: pr_tests["lanes"][lane]["test_count"] for lane in PRTestScope.GPU.lanes}
        receipt["variants"][isa] = variant
        write_json(args.output / "image-gate.json", receipt)
    if source_identity() != source:
        raise ValueError("source changed before image gate completion")
    receipt["complete"] = True
    if args.publish:
        # Both builds and any explicitly selected tests must finish before
        # moving a public tag. A network failure can still interrupt pushes.
        for isa in args.cpu_isas:
            images = {ImageRole.RUNTIME.value: {"id": receipt["variants"][isa]["runtime_image"]}}
            receipt["variants"][isa]["publication"] = publish_runtime(
                images, isa, args.image, source["revision"], args.output / isa.lower(), extra_tags)
            write_json(args.output / "image-gate.json", receipt)
        receipt["published"] = True
    write_json(args.output / "image-gate.json", receipt)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f"[image-gate] ERROR {error}", file=sys.stderr)
        raise SystemExit(1)
