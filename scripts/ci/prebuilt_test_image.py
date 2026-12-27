#!/usr/bin/env python3
## @file prebuilt_test_image.py
#  @brief Seal the exact installed test executables and native runtime modules.
"""Seal the build inventory before stripping a Docker test runner's duplicates.

An installed test-runner image cannot incrementally rebuild: compiler-only
objects are deliberately absent. This receipt changes only build preparation,
not test execution. Production, Unit-only and ARM64 PR companions carry
distinct receipt scopes.
The outer CI driver pins the immutable image ID and never overlays build/source
files, while this receipt checks its installed CTest and executable inventory.
"""
from __future__ import annotations

import argparse
from enum import Enum
import json
import os
from pathlib import Path
import re
import subprocess

from production_artifacts import digest, file_digest, write_json
from run_production_parity_campaigns import (
    PRODUCTION_CAMPAIGN_NAME, PRODUCTION_TEST_PREFLIGHT_LABEL,
    PRODUCTION_PARITY_UNIT_LABEL, PRODUCTION_PARITY_UNIT_PREFIX, PreflightExecutionLane,
    discover_production_test_preflight_tests,
    discover_production_parity_unit_tests, discover_production_test_preflight_registrations,
    _as_string_list, _property_map,
)

# Native MPI discovers this project-owned module through the helper's sibling
# component directory. It is part of the installed runtime even though its
# vendor-mandated filename does not start with the ordinary executable prefix.
RUNTIME_FILE_PREFIXES = ("v2_", "llaminar_", "libllaminar", "mca_schizo_llaminar")


def _configured_mpi_library(build: Path) -> dict:
    """Seal the builder's exact configured MPI library selection and bytes.

    The native MPI ABI proof replays the CTest-recorded ``--mpi-library``
    operand, so an installed test image must carry exactly the library path
    CMake recorded from its toolchain. The slim runtime closure replaces the
    unversioned MPI dev link with the distro SONAME library, so the receipt
    seals the configured path, its link identity, the resolved artifact path
    and a streaming SHA256 of the resolved bytes; validation fails closed
    when a runner image omits that library, retargets the link or replaces
    the bytes (including a same-length replacement) instead of letting the
    ABI proof load a substitute.
    """
    cache = (build / "CMakeCache.txt").read_text()
    match = re.search(r"^MPI_mpi_LIBRARY:FILEPATH=(.+?)\s*$", cache, re.MULTILINE)
    if match is None or match.group(1).endswith("-NOTFOUND"):
        raise ValueError("sealed CMake cache does not record the configured MPI library")
    library = Path(match.group(1))
    if not library.is_file():
        raise ValueError(
            f"configured MPI library is missing from the installed test image: {library}")
    resolved = library.resolve(strict=True)
    entry = {"path": str(library), "resolved_path": str(resolved),
             "bytes": resolved.stat().st_size, "sha256": file_digest(resolved)}
    if library.is_symlink():
        entry["link_target"] = os.readlink(library)
    return entry


class InstalledTestScope(str, Enum):
    """The caller, never the receipt, owns the required executable inventory."""

    PRODUCTION = "production"
    UNIT = "unit"
    ARM64_PR = "arm64-pr"
    AMX_PR = "amx-pr"

    @property
    def ctest_label(self) -> str | None:
        """Return the additional CMake scope label, when this scope has one."""
        if self is InstalledTestScope.ARM64_PR:
            return "ARM64PR"
        if self is InstalledTestScope.AMX_PR:
            return "AMX"
        return None


def inventory(build: Path, scope: InstalledTestScope = InstalledTestScope.PRODUCTION) -> dict:
    """Describe exact registrations and installed executables/shared libraries."""
    if not isinstance(scope, InstalledTestScope):
        raise TypeError("installed test inventory requires a typed scope")
    build = build.resolve(strict=True)
    registrations = subprocess.check_output(
        ["ctest", "--test-dir", str(build), "--show-only=json-v1"], text=True)
    tests = json.loads(registrations)["tests"]
    files = [build / "CMakeCache.txt", build / "compile_commands.json",
             build / "build.ninja", build / "CMakeFiles/rules.ninja",
             *build.rglob("CTestTestfile.cmake")]
    # The builder installs the canonical gates, not unrelated integration/perf
    # targets. Still seal the complete registration inventory, but require
    # executable materialization only for tests that the pipeline will execute.
    for test in tests:
        name = test["name"]
        labels = _as_string_list(_property_map(test).get("LABELS", []))
        required = (name.startswith(PRODUCTION_PARITY_UNIT_PREFIX)
                    or PRODUCTION_PARITY_UNIT_LABEL in labels
                    or (scope is InstalledTestScope.PRODUCTION and (
                        PRODUCTION_TEST_PREFLIGHT_LABEL in labels
                        or PRODUCTION_CAMPAIGN_NAME.search(name))))
        if scope in (InstalledTestScope.ARM64_PR, InstalledTestScope.AMX_PR):
            required = scope.ctest_label in labels
            if required and set(labels) & {"CUDA", "ROCm", "Vulkan", "FullDeviceInventory",
                                           "HardwareOptional"}:
                raise ValueError(f"{scope.value} receipt requires host-only tests: {name}")
        if not required:
            continue
        # CTest can omit the command entirely when it cannot resolve the test
        # binary. Checking only paths in an existing command misses that case.
        if not test.get("command"):
            raise ValueError(f"installed test executable is missing: {name}: CTest omitted command")
        for argument in test.get("command", []):
            path = Path(argument)
            if path.is_relative_to(build) and path.name.startswith(RUNTIME_FILE_PREFIXES) and not path.is_file():
                raise ValueError(f"installed test executable is missing: {name}: {path}")
    for path in build.rglob("*"):
        if path.is_file() and path.name.startswith(RUNTIME_FILE_PREFIXES):
            files.append(path)
    return {"build_dir": str(build), "tests": tests,
            "files": {str(path.relative_to(build)): {"bytes": path.stat().st_size,
                       "mtime_seconds": int(path.stat().st_mtime)} for path in sorted(set(files))},
            "registration_digest": digest([path.read_text() for path in sorted(build.rglob("CTestTestfile.cmake"))]),
            "mpi_library": _configured_mpi_library(build)}


def validate(path: Path, build: Path,
             scope: InstalledTestScope = InstalledTestScope.PRODUCTION) -> None:
    """Reject stale, partial or foreign installed test trees before any gate."""
    if not isinstance(scope, InstalledTestScope):
        raise TypeError("installed test validation requires a typed scope")
    receipt = json.loads(path.read_text())
    if (receipt.get("schema") != 1 or receipt.get("scope") != scope.value
            or receipt.get("inventory") != inventory(build, scope)):
        raise ValueError("installed test image receipt does not match this build/inventory")


def seal(path: Path, build: Path,
         scope: InstalledTestScope = InstalledTestScope.PRODUCTION) -> None:
    """Reject invalid gate contracts before installing a test-image receipt.

    Reuse the campaign's complete registration audit, including timeout,
    fixture and label contracts. Executable presence alone is insufficient:
    an image whose tests run manually may still be inadmissible to production.
    """
    if not isinstance(scope, InstalledTestScope):
        raise TypeError("installed test sealing requires a typed scope")
    if scope in (InstalledTestScope.ARM64_PR, InstalledTestScope.AMX_PR):
        units = discover_production_parity_unit_tests(build, scope_label=scope.ctest_label)
        registrations = discover_production_test_preflight_registrations(
            build, scope_label=scope.ctest_label)
        if not units or not registrations or any(
                item.lane is not PreflightExecutionLane.HOST for item in registrations):
            raise ValueError(f"{scope.value} receipt requires nonempty Unit and host-only preflight")
        installed = inventory(build, scope)
        expected = set(units) | {item.name for item in registrations}
        labeled = {
            test["name"] for test in installed["tests"]
            if scope.ctest_label in _as_string_list(_property_map(test).get("LABELS", []))
        }
        if labeled != expected:
            raise ValueError(f"{scope.value} receipt contains a registration outside Unit and host preflight")
    else:
        discover_production_parity_unit_tests(build)
        if scope is InstalledTestScope.PRODUCTION:
            discover_production_test_preflight_tests(build)
        installed = inventory(build, scope)
    write_json(path, {"schema": 1, "scope": scope.value, "inventory": installed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--scope", type=InstalledTestScope, choices=tuple(InstalledTestScope),
                        default=InstalledTestScope.PRODUCTION)
    args = parser.parse_args()
    if args.seal:
        seal(args.receipt, args.build_dir, args.scope)
    else:
        validate(args.receipt, args.build_dir, args.scope)
