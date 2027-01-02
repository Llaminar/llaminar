#!/usr/bin/env python3
"""
Enforce the Llaminar V2 `~/.llaminar/` default local saved-file convention.

Production C++/CUDA/HIP sources under `src/v2/` must route all default local
saved files (caches, profiles, traces, diagnostic dumps, logs) through
`llaminar2::paths` (`src/v2/utils/LlaminarPaths.h`) beneath `~/.llaminar/`
(or `$LLAMINAR_HOME` when overridden) rather than hardcoding `/tmp/...` or
`~/.cache/llaminar/...` literals.

Transient OS/IPC runtime paths (such as OpenMPI's UNIX-socket `orte_tmpdir_base`
and POSIX `/dev/shm` files in `MPISessionOwner.cpp`) are distinct from saved
files and are not matched by this rule unless hardcoded as `/tmp/...` saved
files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import tempfile

SOURCE_SUFFIXES = frozenset({".h", ".hh", ".hpp", ".hxx", ".c", ".cc", ".cpp", ".cxx", ".cu", ".hip"})

# String literals indicating hardcoded non-~/.llaminar saved-file defaults.
FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hardcoded /tmp/ saved-file path", re.compile(r'"/tmp/[^"]*"')),
    ("hardcoded .cache/llaminar path", re.compile(r'"\.cache"\s*/\s*"llaminar"|"\.cache/llaminar')),
)

# Narrow, explicitly justified allowlist (empty by default).
ALLOWED_FILES: frozenset[str] = frozenset()


def strip_comments(text: str) -> str:
    """Replace C/C++ comments with spaces while preserving line numbers and string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    in_char = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue

        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue

        if in_char:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_char = False
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "'":
            in_char = True
            out.append(ch)
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def scan_repo(repo_root: Path) -> list[tuple[str, int, str, str]]:
    """Return (rel_path, line_no, reason, snippet) violations under src/v2/."""
    src_v2 = repo_root / "src" / "v2"
    if not src_v2.is_dir():
        raise FileNotFoundError(f"Expected src/v2 directory under {repo_root}")

    violations: list[tuple[str, int, str, str]] = []
    for path in sorted(src_v2.rglob("*")):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        rel = path.relative_to(repo_root).as_posix()
        if rel in ALLOWED_FILES:
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        cleaned = strip_comments(raw)
        for lineno, line in enumerate(cleaned.splitlines(), start=1):
            for reason, pattern in FORBIDDEN_PATTERNS:
                match = pattern.search(line)
                if match:
                    violations.append((rel, lineno, reason, match.group(0)))
    return violations


def run_self_test() -> int:
    """Verify the policy rejects hardcoded /tmp/ and .cache/llaminar paths and accepts ~/.llaminar/ + comments."""
    with tempfile.TemporaryDirectory(prefix="llaminar_paths_policy_selftest_") as tmp:
        root = Path(tmp)
        src_dir = root / "src" / "v2" / "synthetic"
        src_dir.mkdir(parents=True, exist_ok=True)

        (src_dir / "Good.cpp").write_text(
            '// Comment mentioning "/tmp/ignored.log" and ".cache/llaminar"\n'
            '/* Block comment "/tmp/also_ignored" */\n'
            'std::string ok = paths::underHome("profiles/perf.json");\n',
            encoding="utf-8",
        )
        (src_dir / "BadTmp.cpp").write_text(
            'const char *p = "/tmp/llaminar_bad.json";\n',
            encoding="utf-8",
        )
        (src_dir / "BadCache.h").write_text(
            'auto p = std::filesystem::path(home) / ".cache" / "llaminar" / "scattered";\n',
            encoding="utf-8",
        )

        violations = scan_repo(root)
        got = {rel for rel, _, _, _ in violations}
        expected = {"src/v2/synthetic/BadTmp.cpp", "src/v2/synthetic/BadCache.h"}
        if got != expected:
            print(
                f"FAIL: self-test expected violations {sorted(expected)}, got {sorted(got)}",
                file=sys.stderr,
            )
            return 1

    print("PASS: Llaminar ~/.llaminar/ path policy self-test verified")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Llaminar V2 ~/.llaminar/ saved-file path policy.")
    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root containing src/v2.")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic positive/negative checks.")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo_root = args.repo_root
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[4]

    violations = scan_repo(repo_root)
    if violations:
        print(
            f"FAIL: {len(violations)} hardcoded non-~/.llaminar saved-file path(s) found under src/v2/:",
            file=sys.stderr,
        )
        for rel, lineno, reason, snippet in violations:
            print(f"  {rel}:{lineno}: {reason}: {snippet}", file=sys.stderr)
        print(
            "Use llaminar2::paths (src/v2/utils/LlaminarPaths.h) so default saved files live under ~/.llaminar/.",
            file=sys.stderr,
        )
        return 1

    print("PASS: all src/v2 default local saved-file paths comply with ~/.llaminar/ convention")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
