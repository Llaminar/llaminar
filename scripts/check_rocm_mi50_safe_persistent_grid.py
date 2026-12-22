#!/usr/bin/env python3
"""Static source-policy guard for the Vega20 (gfx906 MI50) 56-CTA CWSR deadlock fix.

Vega20 (gfx906 / MI50) has 4 Shader Engines x 15 active CUs = 60 CUs. Under Linux
KFD CWSR (`amdgpu.cwsr_enable=1`), `UNMAP_QUEUES` -> `MAP_QUEUES` wave restoration
rotates restored workgroups across Shader Engines; a 1-WG/CU persistent kernel with
cross-CTA barriers launching >= 58 CTAs (`ceil((N-1)/4) >= 15`) can saturate the
pending N-th workgroup's SE to 15/15 and permanently deadlock on its grid barrier.
Reserving 1 CU/SE (4 CUs -> 56 = 4 x 14 CTAs) makes SE saturation mathematically
impossible on stock Linux/ROCm hosts.

This guard enforces four repository invariants:
  1. Canonical MI50 safety constants and helpers remain intact in
     `src/v2/backends/rocm/ROCmHardwareMetadata.h` and enforced in
     `src/v2/kernels/common/NativeCooperativeKernel.cuh`.
  2. Every ROCm persistent/cooperative kernel launcher under `src/v2/kernels/rocm/`
     that sizes a grid from occupancy + `compute_units` (outside
     `NativeCooperativeKernelBoundary`) routes 1-WG/CU grids through
     `rocmSafe1WGPerCUPersistentCUs` or `kROCmMI50Safe1WGPerCUPersistentGrid`.
  3. Every kernel file under `src/v2/kernels/` that adjusts/guards CU count via
     the MI50 safety helpers documents the Vega20 (`gfx906`) CWSR deadlock in
     comments so future edits do not silently revert the grid back to 60 CTAs.
  4. No guarded ROCm persistent/grouped-verifier/prefill/HCFFN kernel hardcodes a
     60-CTA grid equality check or `/ 60` grid divisor.
  5. Every standalone `ROCmRetainedPrefill*.hip` cooperative launcher that sizes
     a grid from `compute_units` reserves co-residency CUs (`reserved_cus` via
     `reserve_coresidency` or `mapped_route_slots_mode`) so concurrent
     ExpertOverlay Dynamic-rebalance (`cpu_to_gpu_repack`) / collective streams
     cannot be starved by a 100%-CU `prefillGridSync` launch.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SOURCE_SUFFIXES = (".hip", ".cuh", ".h", ".cpp", ".inc")

SAFE_HELPER_RE = re.compile(
    r"\b(?:rocmSafe1WGPerCUPersistentCUs|kROCmMI50Safe1WGPerCUPersistentGrid|"
    r"kROCmMI50Safe1WGPerCUReservedCUs)\b"
)

COOP_BOUNDARY_PREPARE_RE = re.compile(
    r"\bNativeCooperativeKernelBoundary\s*<\s*NativeCooperativeBackend::ROCm\s*>::prepare\b"
)

OCCUPANCY_OR_COOP_LAUNCH_RE = re.compile(
    r"\b(?:hipOccupancyMaxActiveBlocksPerMultiprocessor|hipLaunchCooperativeKernel)\b"
)

COMPUTE_UNITS_RE = re.compile(r"\b(?:compute_units|multiProcessorCount)\b")

# Identifies files that admit/launch persistent or cross-CTA barrier grids (as
# opposed to pure resource telemetry or barrier-free copy/GEMM occupancy queries).
PERSISTENT_GRID_LAUNCH_SIGNAL_RE = re.compile(
    r"(?:"
    r"\bhipLaunchCooperativeKernel\b|"
    r"\bresolveCooperativeGrid\b|"
    r"\bcooperativeGridSync\b|"
    r"\bprefillGridSync\b|"
    r"\bgridSync\b|"
    r"\bgrid_sync\b|"
    r"\badmission\.grid(?:_dim|_blocks)?\s*=|"
    r"\bprepareROCm(?:GroupedVerifier|RetainedPrefill|MappedOverlay)\w*\b"
    r")"
)

# Bug-reference comment requirements inside files that reference the MI50 safety helpers.
COMMENT_CWSR_RE = re.compile(r"\bCWSR\b", re.IGNORECASE)
COMMENT_ARCH_RE = re.compile(r"\b(?:gfx906|Vega20|MI50)\b", re.IGNORECASE)
COMMENT_BUG_RE = re.compile(r"(?:59/60|deadlock|SE[- ]saturation|UNMAP_QUEUES)", re.IGNORECASE)

# Regressions where a persistent grid variable is compared/assigned directly to 60
# or a kernel partitions work using a hardcoded `/ 60` grid divisor.
HARDCODED_GRID_60_RE = re.compile(
    r"\b(?:grid_blocks|grid_dim|resident|max_grid|admission\.grid(?:_dim|_blocks)?)\s*"
    r"(?:==|!=|<=|>=|=)\s*(?:static_cast\s*<[^>]+>\s*\(\s*)?60u?\b"
)
HARDCODED_DIV_60_RE = re.compile(
    r"\(\s*(?:bid|blockIdx\.x|\(bid\s*\+\s*1\)|\(blockIdx\.x\s*\+\s*1\))[^;\n]*\)\s*/\s*60u?\b"
)

HARDCODED_CHECK_FILENAME_RE = re.compile(
    r"(?:ROCmGroupedVerifier|ROCmRetainedPrefill|ROCmFastFullNativeHCFFN|"
    r"ROCmFullNativeHCFFN|ROCmLMHeadShadowScreen|ROCmMappedOverlayReturnFoldGate)"
)

RETAINED_PREFILL_LAUNCHER_RE = re.compile(r"^ROCmRetainedPrefill\w*\.hip$")
CORESIDENCY_RESERVATION_RE = re.compile(r"\breserved_cus\b")
CORESIDENCY_SIGNAL_RE = re.compile(r"\b(?:reserve_coresidency|mapped_route_slots_mode)\b")


def strip_comments(source: str) -> str:
    """Strip C/C++ line and block comments while preserving line numbers."""
    pattern = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
    return pattern.sub(lambda m: "\n" * m.group(0).count("\n"), source)


def extract_comments(source: str) -> str:
    """Return concatenated C/C++ comments from source."""
    pattern = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
    return "\n".join(m.group(0) for m in pattern.finditer(source))


def has_bug_reference_comment(source: str) -> bool:
    comments = extract_comments(source)
    return (
        bool(COMMENT_CWSR_RE.search(comments))
        and bool(COMMENT_ARCH_RE.search(comments))
        and bool(COMMENT_BUG_RE.search(comments))
    )


def _check_canonical_authority(repo_root: Path) -> list[str]:
    violations: list[str] = []

    hw_meta = repo_root / "src" / "v2" / "backends" / "rocm" / "ROCmHardwareMetadata.h"
    if hw_meta.is_file():
        raw = hw_meta.read_text(encoding="utf-8", errors="replace")
        code = strip_comments(raw)
        if not re.search(r"\bkROCmMI50Safe1WGPerCUPersistentGrid\s*=\s*56\b", code):
            violations.append(
                "src/v2/backends/rocm/ROCmHardwareMetadata.h: missing `kROCmMI50Safe1WGPerCUPersistentGrid = 56`"
            )
        if not re.search(r"\bkROCmMI50Safe1WGPerCUReservedCUs\s*=\s*4u?\b", code):
            violations.append(
                "src/v2/backends/rocm/ROCmHardwareMetadata.h: missing `kROCmMI50Safe1WGPerCUReservedCUs = 4u`"
            )
        if not re.search(r"\bisROCmGFX906MI50\s*\(", code) or not re.search(
            r"\brocmSafe1WGPerCUPersistentCUs\s*\(", code
        ):
            violations.append(
                "src/v2/backends/rocm/ROCmHardwareMetadata.h: missing `isROCmGFX906MI50` or `rocmSafe1WGPerCUPersistentCUs`"
            )
        if not has_bug_reference_comment(raw):
            violations.append(
                "src/v2/backends/rocm/ROCmHardwareMetadata.h: missing Vega20/gfx906 CWSR deadlock documentation comment"
            )

    coop_hdr = repo_root / "src" / "v2" / "kernels" / "common" / "NativeCooperativeKernel.cuh"
    if coop_hdr.is_file():
        raw = coop_hdr.read_text(encoding="utf-8", errors="replace")
        code = strip_comments(raw)
        if not (
            re.search(r"\bisROCmGFX906MI50\s*\(", code)
            and re.search(r"\bkROCmMI50Safe1WGPerCUReservedCUs\b", code)
        ):
            violations.append(
                "src/v2/kernels/common/NativeCooperativeKernel.cuh: missing MI50 1-WG/CU CWSR reservation guard"
            )
        if not has_bug_reference_comment(raw):
            violations.append(
                "src/v2/kernels/common/NativeCooperativeKernel.cuh: missing Vega20/gfx906 CWSR deadlock comment"
            )

    return violations


def scan_repo(repo_root: Path) -> list[str]:
    """Return a list of policy violation strings (empty means PASS)."""
    violations: list[str] = []
    violations.extend(_check_canonical_authority(repo_root))

    rocm_kernels_root = repo_root / "src" / "v2" / "kernels" / "rocm"
    if not rocm_kernels_root.is_dir():
        return violations

    for path in sorted(rocm_kernels_root.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue

        rel = path.relative_to(repo_root).as_posix()
        raw = path.read_text(encoding="utf-8", errors="replace")
        code = strip_comments(raw)

        uses_safe_helper = bool(SAFE_HELPER_RE.search(code))
        uses_coop_boundary = bool(COOP_BOUNDARY_PREPARE_RE.search(code))

        # Rule 2: Standalone ROCm persistent/cooperative grid launchers must use
        # rocmSafe1WGPerCUPersistentCUs / kROCmMI50Safe1WGPerCUPersistentGrid.
        if (
            OCCUPANCY_OR_COOP_LAUNCH_RE.search(code)
            and COMPUTE_UNITS_RE.search(code)
            and PERSISTENT_GRID_LAUNCH_SIGNAL_RE.search(code)
            and not uses_coop_boundary
            and not uses_safe_helper
        ):
            violations.append(
                f"{rel}: standalone ROCm persistent/cooperative grid launcher sizes grid from "
                f"compute_units without `rocmSafe1WGPerCUPersistentCUs` / "
                f"`kROCmMI50Safe1WGPerCUPersistentGrid` (Vega20 gfx906 59/60 CWSR deadlock risk)"
            )

        # Rule 3: Every kernel file referencing the MI50 safety helpers must carry
        # a comment referencing the Vega20/gfx906 CWSR deadlock so it isn't reverted.
        if uses_safe_helper and not has_bug_reference_comment(raw):
            violations.append(
                f"{rel}: adjusts MI50 persistent CU grid via safety helper without a comment "
                f"referencing the Vega20/gfx906 CWSR 59/60 deadlock bug"
            )

        # Rule 4: No hardcoded 60-CTA grid assertions or `/ 60` grid divisors in
        # guarded ROCm persistent/grouped-verifier/prefill/HCFFN kernels.
        if uses_safe_helper or HARDCODED_CHECK_FILENAME_RE.search(path.name):
            for m in HARDCODED_GRID_60_RE.finditer(code):
                line_no = code[: m.start()].count("\n") + 1
                violations.append(
                    f"{rel}:{line_no}: hardcoded 60-CTA persistent grid check `{m.group(0)}` "
                    f"(breaks MI50 56-CTA CWSR-safe grid; use `kROCmMI50Safe1WGPerCUPersistentGrid`)"
                )
            for m in HARDCODED_DIV_60_RE.finditer(code):
                line_no = code[: m.start()].count("\n") + 1
                violations.append(
                    f"{rel}:{line_no}: hardcoded `/ 60` CTA divisor `{m.group(0)}` "
                    f"(breaks MI50 56-CTA CWSR-safe grid; divide by `gridDim.x`)"
                )

        # Rule 5: Standalone ROCmRetainedPrefill*.hip cooperative grid launchers
        # must honor co-residency CU reservation (`reserved_cus` via
        # `reserve_coresidency` or `mapped_route_slots_mode`) so concurrent
        # ExpertOverlay Dynamic-rebalance (`cpu_to_gpu_repack`) streams cannot
        # be starved by a 100%-CU `prefillGridSync` launch.
        if (
            RETAINED_PREFILL_LAUNCHER_RE.match(path.name)
            and OCCUPANCY_OR_COOP_LAUNCH_RE.search(code)
            and COMPUTE_UNITS_RE.search(code)
            and PERSISTENT_GRID_LAUNCH_SIGNAL_RE.search(code)
            and not uses_coop_boundary
            and not (CORESIDENCY_RESERVATION_RE.search(code) and CORESIDENCY_SIGNAL_RE.search(code))
        ):
            violations.append(
                f"{rel}: standalone ROCmRetainedPrefill cooperative grid launcher does not "
                f"reserve co-residency CUs (`reserved_cus` + `reserve_coresidency` / "
                f"`mapped_route_slots_mode`), risking Dynamic-rebalance `cpu_to_gpu_repack` starvation"
            )

    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "repo_root",
        nargs="?",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root directory",
    )
    args = parser.parse_args(argv)
    violations = scan_repo(Path(args.repo_root).resolve())
    if violations:
        print("ROCm MI50 (gfx906) safe 56-CTA persistent grid policy FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("ROCm MI50 (gfx906) safe 56-CTA persistent grid policy PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
