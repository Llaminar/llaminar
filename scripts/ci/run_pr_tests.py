#!/usr/bin/env python3
## @file run_pr_tests.py
#  @brief Validate and execute a sealed PR test inventory in its device-scoped container.
"""Run one explicitly isolated PR test scope in its native test container.

CTest owns test selection, resource weights and timeouts. The canonical
production scheduler supplies all lanes and hardware qualification. A separate
GPU container executes every eligible non-host production preflight test,
including exclusive, mixed-backend and multi-rank work.
Installed-image admission proves executable presence,
while separate JUnit evidence proves every selected test ran without skips.
The ARM64 check uses the CMake-owned ARM64PR subset of Unit and host preflight.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from enum import Enum
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from prebuilt_test_image import InstalledTestScope, validate
from production_artifacts import write_json
from mpi_session_retirement import owned_session_bases, retirement_scope
from run_production_parity_campaigns import (
    PreflightExecutionLane, PreflightRegistration, discover_production_parity_unit_tests,
    discover_production_test_preflight_registrations, preflight_execution_plan,
    preflight_optional_hardware_requirements, preflight_hardware_qualification,
    observe_preflight_hardware, source_hardware_devices, _preflight_index_selection,
)


## Report scope of the ARM64 PR inventory (Unit + host only, ARM64PR label).
ARM64_REPORT_SCOPE = "arm64-unit-and-host"
## Report scope of the AMX PR inventory (Unit + host only, AMX label).
AMX_REPORT_SCOPE = "amx-unit-and-host"


class PRTestScope(str, Enum):
    """Disjoint container ownership: device-free checks or required GPU checks."""

    HOST = "unit-and-host"
    GPU = "hardware-preflight"

    @property
    def lanes(self) -> tuple[str, ...]:
        """Return the exact receipt lanes required for this container scope."""
        return ("unit", "host") if self is PRTestScope.HOST else ("cuda", "rocm", "exclusive")

    @property
    def backends(self) -> str:
        """Expose accelerators only in the explicitly selected GPU container."""
        return "CPU" if self is PRTestScope.HOST else "CUDA+ROCm"


def partition_tests(tests: tuple[str, ...], shard_index: int, shard_count: int) -> tuple[str, ...]:
    """Deterministically partition sorted test names into disjoint balanced slices."""
    if shard_count <= 0 or not (0 <= shard_index < shard_count):
        raise ValueError(f"invalid PR test shard {shard_index}/{shard_count}")
    ordered = sorted(tests)
    if len(ordered) != len(set(ordered)):
        raise ValueError("duplicate test names in PR test inventory")
    return tuple(ordered[shard_index::shard_count])


@contextmanager
def _inventory_index_selection(inventory: dict, names: tuple[str, ...]):
    """Emit a portable CTest -I selection file using 1-based inventory positions."""
    if not names or len(set(names)) != len(names):
        raise ValueError("CTest index selector requires nonempty unique test names")
    by_name = {row["name"]: idx for idx, row in enumerate(inventory.get("tests", ()), start=1)}
    try:
        indices = sorted(by_name[name] for name in names)
    except KeyError as error:
        raise ValueError(f"test name absent from CTest inventory: {error}") from error
    with tempfile.TemporaryDirectory(prefix="llaminar-pr-indices-") as directory:
        selector = Path(directory) / "selection.txt"
        selector.write_text("1,0,1," + ",".join(str(i) for i in indices) + "\n", encoding="utf-8")
        yield selector


def hardware_preflight_plan(registrations: tuple[PreflightRegistration, ...],
                            hardware: dict) -> tuple[dict[str, tuple[str, ...]], dict]:
    """Run the complete hardware-qualified complement of the CPU host lane.

    CMake and the production qualifier own eligibility. MPI width, exclusive
    scheduling and mixed vendors never exclude a supported test. Only a declared
    absent hardware geometry may remain unqualified, with its evidence retained.
    """
    observed = source_hardware_devices(hardware)
    if not {"cuda", "rocm"} <= {address[0] for address in observed}:
        raise ValueError("PR hardware preflight requires both CUDA and ROCm devices")
    requirements = preflight_optional_hardware_requirements(registrations, shared_capacity=True)
    qualification = preflight_hardware_qualification(
        tuple(row.name for row in registrations), requirements, hardware if requirements else None)
    selected = set(qualification["selected"])
    plan = preflight_execution_plan(row for row in registrations if row.name in selected)
    return {"cuda": plan[PreflightExecutionLane.CUDA_SOCKET],
            "rocm": plan[PreflightExecutionLane.ROCM_SOCKET],
            "exclusive": plan[PreflightExecutionLane.EXCLUSIVE]}, qualification


def validate_results(path: Path, expected: tuple[str, ...]) -> None:
    """Reject omitted, duplicate, skipped or unsuccessful PR observations."""
    cases = list(ET.parse(path).getroot().iter("testcase"))
    if sorted(case.get("name") for case in cases) != sorted(expected):
        raise ValueError("PR JUnit evidence does not cover the exact CTest inventory")
    for case in cases:
        if (case.get("status") != "run"
                or any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))):
            raise ValueError(f"PR test did not pass without skipping: {case.get('name')}")


def write_hardware_skips(output: Path, qualification: dict) -> None:
    """Report pre-launch hardware skips separately from CTest execution results."""
    skipped = qualification["unqualified"]
    suite = ET.Element("testsuite", name="Preflight hardware qualification",
                       tests=str(len(skipped)), skipped=str(len(skipped)),
                       failures="0", errors="0", time="0")
    devices = (qualification["hardware"] or {}).get("devices", [])
    for name, absence in skipped.items():
        requirement = absence["requirement"]
        degrees = (requirement["backend_degrees"] if "backend_degrees" in requirement
                   else {requirement["backend"]: requirement["degree"]})
        shortages = []
        for backend, required in degrees.items():
            count = sum(device["backend"] == backend for device in devices)
            if count < required:
                vendor = {"cuda": "CUDA", "rocm": "ROCm"}[backend]
                shortages.append(f"requires {required} {vendor} GPUs, runner has {count}")
        message = (", ".join(shortages) if shortages else
                   "Runner does not satisfy " + json.dumps(requirement, sort_keys=True))
        case = ET.SubElement(suite, "testcase", name=name, classname="ProductionTestPreflight",
                             status="notrun", time="0")
        ET.SubElement(case, "skipped", message=message).text = json.dumps(absence, sort_keys=True)
    ET.indent(suite)
    ET.ElementTree(suite).write(output, encoding="utf-8", xml_declaration=True)
    print(f"[production-preflight] {len(skipped)} hardware skips ({output.name})", flush=True)


def main(argv: list[str] | None = None) -> int:
    """Admit the build and retain the exact results of the requested PR scope."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--installed-build-receipt", type=Path, required=True)
    parser.add_argument("--arm64", action="store_true")
    parser.add_argument("--amx", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", type=PRTestScope, choices=[scope.value for scope in PRTestScope],
                        default=PRTestScope.HOST)
    parser.add_argument("--shard-index", type=int, default=0,
                        help="zero-based host/unit shard index (unit-and-host scope only)")
    parser.add_argument("--shard-count", type=int, default=1,
                        help="total host/unit shard count (unit-and-host scope only)")
    parser.add_argument("--observe-only", action="store_true",
                        help="hardware-preflight only: observe CUDA+ROCm qualification, emit qualification.json, exit")
    parser.add_argument("--qualification-file", type=Path, default=None,
                        help="hardware-preflight only: reuse frozen qualification.json emitted by --observe-only")
    parser.add_argument("--gpu-lanes", default="",
                        help="hardware-preflight only: comma-separated subset of cuda,rocm,exclusive")
    args = parser.parse_args(argv)
    if args.arm64 and args.amx:
        parser.error("--arm64 and --amx are mutually exclusive")
    if args.shard_count <= 0 or not (0 <= args.shard_index < args.shard_count):
        parser.error("invalid --shard-index / --shard-count")
    if args.scope is PRTestScope.GPU and args.shard_count != 1:
        parser.error("--shard-count is supported only with --scope unit-and-host")
    if args.scope is PRTestScope.HOST and (args.observe_only or args.qualification_file or args.gpu_lanes):
        parser.error("--observe-only, --qualification-file, and --gpu-lanes require --scope hardware-preflight")
    selected_gpu_lanes: tuple[str, ...] = PRTestScope.GPU.lanes
    if args.gpu_lanes:
        parts = tuple(p.strip() for p in args.gpu_lanes.split(",") if p.strip())
        if not parts or len(set(parts)) != len(parts) or any(p not in PRTestScope.GPU.lanes for p in parts):
            parser.error(f"invalid --gpu-lanes {args.gpu_lanes!r}; expected subset of cuda,rocm,exclusive")
        selected_gpu_lanes = parts
    build = args.build_dir.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Admission authenticates the installed executable selection before CTest
    # applies the requested host or accelerator execution policy.
    installed_scope = InstalledTestScope.PRODUCTION
    if args.arm64:
        if platform.system() != "Linux" or platform.machine() != "aarch64":
            raise ValueError("the ARM64 PR scope requires a native Linux AArch64 host")
        if args.scope is not PRTestScope.HOST:
            raise ValueError("the ARM64 PR scope only admits Unit and host preflight")
        installed_scope = InstalledTestScope.ARM64_PR
    elif args.amx:
        if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
            raise ValueError("the AMX PR scope requires a native Linux x86_64 host")
        if args.scope is not PRTestScope.HOST:
            raise ValueError("the AMX PR scope only admits Unit and host preflight")
        installed_scope = InstalledTestScope.AMX_PR
    validate(args.installed_build_receipt, build, installed_scope)
    scope_label = installed_scope.ctest_label
    registrations = discover_production_test_preflight_registrations(build, scope_label=scope_label)
    inventory = json.loads(subprocess.run(
        ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
        check=True, capture_output=True, text=True).stdout)
    # When a sealed test-runner container mounts a fresh mode-1777 tmpfs over
    # <build>/tests/v2/mpi-sessions so arbitrary runner UIDs can own private
    # session roots, materialize all declared subdirectories under that root
    # (including nested `parity/<digest>` bases) before owned_session_bases()
    # validates them.
    mpi_sessions_root = (build / "tests" / "v2" / "mpi-sessions").resolve()
    if mpi_sessions_root.is_dir():
        for test in inventory.get("tests", []):
            command = test.get("command", [])
            if (len(command) >= 5 and Path(command[0]).name == "llaminar_mpi_session"
                    and command[1] == "--session-base" and command[3] == "--"):
                declared = Path(command[2])
                if declared.is_absolute() and declared.is_relative_to(mpi_sessions_root):
                    declared.mkdir(parents=True, exist_ok=True)
        (mpi_sessions_root / "parity").mkdir(exist_ok=True)
    session_bases = owned_session_bases(inventory)
    qualification = None
    total_inventory = None
    if args.scope is PRTestScope.HOST:
        all_units = discover_production_parity_unit_tests(build, scope_label=scope_label)
        all_hosts = preflight_execution_plan(registrations)[PreflightExecutionLane.HOST]
        if not all_units or not all_hosts:
            raise ValueError("PR gate requires nonempty Unit and host preflight inventories")
        total_inventory = {"unit": len(all_units), "host": len(all_hosts)}
        units = partition_tests(all_units, args.shard_index, args.shard_count) if args.shard_count > 1 else all_units
        hosts = partition_tests(all_hosts, args.shard_index, args.shard_count) if args.shard_count > 1 else all_hosts
        lanes = (("unit", units, len(os.sched_getaffinity(0))), ("host", hosts, 1))
    else:
        if args.qualification_file is not None:
            frozen = json.loads(args.qualification_file.resolve(strict=True).read_text(encoding="utf-8"))
            qualification = frozen["qualification"]
            selected = set(qualification["selected"])
            plan_raw = preflight_execution_plan(row for row in registrations if row.name in selected)
            plan = {
                "cuda": plan_raw[PreflightExecutionLane.CUDA_SOCKET],
                "rocm": plan_raw[PreflightExecutionLane.ROCM_SOCKET],
                "exclusive": plan_raw[PreflightExecutionLane.EXCLUSIVE],
            }
        else:
            plan, qualification = hardware_preflight_plan(
                registrations, observe_preflight_hardware(build, None, shared_capacity=True))
        if args.observe_only:
            write_hardware_skips(output / "hardware-skips.xml", qualification)
            write_json(output / "qualification.json", {
                "schema": 1,
                "qualification": qualification,
                "plan": {k: list(v) for k, v in plan.items()},
            })
            return 0
        lanes = tuple((lane, plan[lane], 1) for lane in selected_gpu_lanes)
    report_scope = (ARM64_REPORT_SCOPE if args.arm64
                    else AMX_REPORT_SCOPE if args.amx
                    else args.scope.value)
    report = {"schema": 1, "scope": report_scope, "complete": False,
              "return_code": None, "lanes": {}}
    if args.scope is PRTestScope.HOST and args.shard_count > 1:
        report["shard"] = {"index": args.shard_index, "count": args.shard_count}
        report["total_inventory"] = total_inventory
    if qualification is not None:
        report["qualification"] = qualification
        if args.qualification_file is None:
            write_hardware_skips(output / "hardware-skips.xml", qualification)
    path = output / "pr-tests.json"
    write_json(path, report)
    # Unit keeps unrestricted parallelism. Host follows the production lane's
    # serial resource ownership; each test retains its own CMake worker budget.
    # The AVX2 runner has one CPU package and one GPU of each vendor. Keep GPU
    # lanes sequential within one invocation; parallel CUDA || ROCm uses separate
    # single-vendor containers bound to the same frozen qualification.json.
    unit_selection = ["-L", "^Unit$"]
    if scope_label is not None:
        unit_selection.extend(("-L", f"^{scope_label}$"))
    overall = 0
    for lane, tests, parallel in lanes:
        print(f"[production-preflight] {lane}: selected {len(tests)} tests", flush=True)
        if not tests:
            report["lanes"][lane] = {"complete": True, "return_code": 0,
                                      "tests": [], "test_count": 0}
            continue
        with ExitStack() as selectors:
            selectors.enter_context(retirement_scope(
                session_bases[name] for name in tests if name in session_bases))
            if lane == "unit" and args.shard_count == 1:
                selection = unit_selection
            elif lane == "unit":
                selection = ["-I", str(selectors.enter_context(
                    _inventory_index_selection(inventory, tests)))]
            else:
                selection = ["-I", str(selectors.enter_context(
                    _preflight_index_selection(build, registrations, tests)))]
            result = subprocess.run([
                "ctest", "--test-dir", str(build), "--output-on-failure", "--parallel",
                str(parallel), "--no-tests=error", *selection,
                "--output-log", str(output / f"{lane}.log"),
                "--output-junit", str(output / f"{lane}.xml"),
            ], check=False)
        evidence = {"complete": False, "return_code": result.returncode,
                    "tests": tests, "test_count": len(tests)}
        report["lanes"][lane] = evidence
        overall = overall or result.returncode
        report["return_code"] = overall
        write_json(path, report)
        if result.returncode not in (0, 8):
            # Infrastructure/termination errors cannot admit another native lane.
            return result.returncode
        if not result.returncode:
            try:
                validate_results(output / f"{lane}.xml", tests)
            except ValueError as error:
                evidence["validation_error"] = str(error)
                print(f"[production-preflight] {lane}: {error}", flush=True)
                overall = overall or 8
            else:
                evidence["complete"] = True
        # CTest exit 8 means completed tests failed. After native retirement,
        # retain their red result and still exercise the independent next lane.
        print(f"[production-preflight] {lane}: {len(tests)} selected, "
              f"result={'passed' if evidence['complete'] else 'failed'}", flush=True)
        report["return_code"] = overall
        write_json(path, report)
    report["complete"] = overall == 0
    report["return_code"] = overall
    write_json(path, report)
    return overall


if __name__ == "__main__":
    raise SystemExit(main())
