#!/usr/bin/env python3
"""Static source-policy guard for loud GeneralCompat / ShardGen dispatch warnings.

Ensures every CUDA and ROCm host launcher that can fall through to a guarded
`GeneralCompat`, `ShardGen`, or slow compatibility-layer kernel:
  1. Calls `warnGeneralCompatDispatch(...)` from
     `src/v2/kernels/common/GeneralCompatDispatchWarning.h` (no silent holes).
  2. Never suppresses later devices/codebooks behind a process-global
     `static std::atomic<bool> ...warn...{false}` guard.
  3. Never bypasses `warnGeneralCompatDispatch(...)` with ad-hoc `LOG_WARN`
     messages for `GeneralCompat` / `ShardGen` / `Slow compatibility-layer`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

LAUNCHER_SUFFIXES = (".cu", ".hip", ".cpp", ".inc")

# Pure kernel-definition TUs (no host launcher) are excluded by filename pattern.
PURE_KERNEL_DEF_RE = re.compile(r"(ShardCompat\.cu|ShardGen\.hip)$")

# Narrow, named allowlist ONLY for files under active concurrent branch edits.
# Remove once ROCmGroupedVerifierQSA.hip is harmonized after Wave-12 QSA lands.
TEMPORARY_ALLOWLIST: frozenset[str] = frozenset({
    "src/v2/kernels/rocm/qwen4exp/ROCmGroupedVerifierQSA.hip",
})

# Signals that a file contains a host prepare/launch admission function.
HOST_LAUNCHER_RE = re.compile(
    r"\b(?:prepare[A-Z]\w*|launch[A-Z]\w*|NativeCooperativeKernelBoundary\s*<|"
    r"hipOccupancyMaxActiveBlocksPerMultiprocessor|cachedCoopGrid)\b"
)

# Signals that a host launcher can dispatch a GeneralCompat / ShardGen / slow compat kernel.
COMPAT_DISPATCH_RE = re.compile(
    r"\b(?:"
    r"lookup\w*ShardCompatEntry|"
    r"get\w*ShardGen|"
    r"get\w*Kernel(?:Fn)?Gen|"
    r"getCUDASPHCCompatKernelFn|"
    r"getSPHCGenKernelFn|"
    r"prefillHCFFNShardGenFunction|"
    r"is\w*Compat(?:Codebook)?Mode|"
    r"is\w*CompatShard|"
    r"is\w*CompatFunction|"
    r"kQSADynamicCodebook|"
    r"groupedVerifierHCHeadGenericKernel|"
    r"groupedVerifierMTPInputMixGenericKernel"
    r")\b"
)

CANONICAL_WARN_CALL_RE = re.compile(r"\bwarnGeneralCompatDispatch\s*\(")

LEGACY_ATOMIC_WARN_RE = re.compile(
    r"\bstatic\s+std::atomic\s*<\s*bool\s*>\s+\w*warn\w*\b",
    re.IGNORECASE,
)

RAW_COMPAT_LOG_WARN_RE = re.compile(
    r"LOG_WARN\s*\([^;]*(?:GeneralCompat|ShardGen|Slow compatibility-layer)",
    re.DOTALL,
)


def strip_comments(source: str) -> str:
    """Strip C/C++ line and block comments so comment text never triggers false hits."""
    # Remove /* ... */ block comments and // ... line comments while preserving newlines.
    pattern = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
    return pattern.sub(lambda m: "\n" * m.group(0).count("\n"), source)


def scan_repo(repo_root: Path) -> list[str]:
    """Return a list of policy violation strings (empty means PASS)."""
    violations: list[str] = []
    kernels_root = repo_root / "src" / "v2" / "kernels"
    if not kernels_root.is_dir():
        return [f"Missing kernels root directory: {kernels_root}"]

    for subdir in ("cuda", "rocm"):
        base = kernels_root / subdir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix not in LAUNCHER_SUFFIXES:
                continue
            if PURE_KERNEL_DEF_RE.search(path.name):
                continue

            rel = path.relative_to(repo_root).as_posix()
            if rel in TEMPORARY_ALLOWLIST:
                continue

            raw = path.read_text(encoding="utf-8", errors="replace")
            code = strip_comments(raw)

            is_host_launcher = bool(HOST_LAUNCHER_RE.search(code))
            has_compat_dispatch = bool(COMPAT_DISPATCH_RE.search(code))
            if not (is_host_launcher and has_compat_dispatch):
                continue

            if not CANONICAL_WARN_CALL_RE.search(code):
                violations.append(
                    f"{rel}: GeneralCompat/ShardGen host launcher is missing "
                    f"llaminar2::kernels::warnGeneralCompatDispatch(...)"
                )

            for m in LEGACY_ATOMIC_WARN_RE.finditer(code):
                line_no = code[: m.start()].count("\n") + 1
                violations.append(
                    f"{rel}:{line_no}: legacy process-global `{m.group(0)}` hides later "
                    f"devices/codebooks; use warnGeneralCompatDispatch(...) instead"
                )

            for m in RAW_COMPAT_LOG_WARN_RE.finditer(code):
                line_no = code[: m.start()].count("\n") + 1
                violations.append(
                    f"{rel}:{line_no}: raw LOG_WARN for GeneralCompat/ShardGen/Slow compatibility-layer "
                    f"bypasses warnGeneralCompatDispatch(...)"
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
        print("GeneralCompat / ShardGen dispatch warning policy FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("GeneralCompat / ShardGen dispatch warning policy PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
