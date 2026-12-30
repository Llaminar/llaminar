#!/usr/bin/env python3
"""
Enforce the ProductionTestPreflight CTest timeout ceiling (0 < timeout <= 120s).

Installed preflight image sealing (`scripts/ci/run_production_parity_campaigns.py`
via `scripts/ci/prebuilt_test_image.py --seal`) rejects any test labeled
`ProductionTestPreflight` whose TIMEOUT is not in (0, 120] seconds. Checking
`tests/v2/CMakeLists.txt` (and any `tests/v2/cmake/*.cmake` helpers) statically
in the fast Unit gate catches regressions across all backends (CPU, CUDA, ROCm)
in milliseconds instead of failing after building a Docker test-runner image.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import tempfile

MAX_PREFLIGHT_TIMEOUT_SECONDS = 120.0
PREFLIGHT_LABEL = "ProductionTestPreflight"
PREFLIGHT_LIST_VAR = "V2_PRODUCTION_TEST_PREFLIGHT_TESTS"

_ADD_V2_TEST_KEYWORDS = frozenset({
    "NO_MODELS", "NO_MPI",
    "MPI_PROCS", "TIMEOUT", "SKIP_REGULAR_EXPRESSION",
    "GPU_DEVICES", "CUDA_DEVICES", "ROCM_DEVICES",
    "COMMAND", "LABELS", "RESOURCE_LOCK", "ENVIRONMENT",
    "REQUIRED_FILES", "REQUIRES_BACKEND",
})
_DISCOVER_PARITY_KEYWORDS = frozenset({
    "MODEL_FREE_NATIVE",
    "MPI_PROCS", "TEST_PREFIX", "TIMEOUT", "PRODUCTION_PERF_STATS_FILTER",
    "SOURCE_ADMISSION_MTP_SOURCE_KIND", "SOURCE_ADMISSION_TIMEOUT",
    "DISCOVERY_EXECUTABLE",
    "NATIVE_BACKENDS", "LABELS", "MODEL_FILES", "CPU_MODEL_FILES",
    "CUDA_MODEL_FILES", "ROCM_MODEL_FILES", "PRODUCTION_ISOLATED_TESTS",
    "SOURCE_ADMISSION_MTP_MODEL_FILES", "ENVIRONMENT",
})
_VAR_REF_RE = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BRACKET_COMMENT_RE = re.compile(r"#\[(=*)\[")
_BRACKET_ARG_RE = re.compile(r"\[(=*)\[")
_UNQUOTED_END_RE = re.compile(r"[ \t\r\n()#\\]")
_QUOTED_END_RE = re.compile(r'["\\\n]')


@dataclass(frozen=True)
class CMakeCall:
    name: str
    args: tuple[str, ...]
    line: int


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    test_name: str
    detail: str


def _parse_cmake_calls(text: str) -> list[CMakeCall]:
    """Extract top-level CMake command invocations with 1-based line numbers."""
    calls: list[CMakeCall] = []
    n = len(text)
    i = 0
    line = 1

    def skip_ws_and_comments(pos: int, cur_line: int) -> tuple[int, int]:
        while pos < n:
            ch = text[pos]
            if ch in " \t\r":
                pos += 1
            elif ch == "\n":
                pos += 1
                cur_line += 1
            elif ch == "#":
                # Bracket comment #[[...]] or #=[=[...]=]
                m = _BRACKET_COMMENT_RE.match(text, pos)
                if m:
                    close = "]" + m.group(1) + "]"
                    end = text.find(close, m.end())
                    if end == -1:
                        cur_line += text.count("\n", pos)
                        return n, cur_line
                    cur_line += text.count("\n", pos, end + len(close))
                    pos = end + len(close)
                else:
                    nl = text.find("\n", pos)
                    if nl == -1:
                        return n, cur_line
                    pos = nl + 1
                    cur_line += 1
            else:
                break
        return pos, cur_line

    while i < n:
        i, line = skip_ws_and_comments(i, line)
        if i >= n:
            break
        start_line = line
        m = _IDENT_RE.match(text, i)
        if not m:
            if text[i] == "\n":
                line += 1
            i += 1
            continue
        cmd_name = m.group(0)
        i = m.end()
        i, line = skip_ws_and_comments(i, line)
        if i >= n or text[i] != "(":
            continue
        i += 1  # consume '('
        depth = 1
        args: list[str] = []
        while i < n and depth > 0:
            i, line = skip_ws_and_comments(i, line)
            if i >= n:
                break
            ch = text[i]
            if ch == ")":
                depth -= 1
                i += 1
                if depth > 0:
                    args.append(")")
                continue
            if ch == "(":
                depth += 1
                i += 1
                args.append("(")
                continue
            if ch == '"':
                i += 1
                buf: list[str] = []
                while i < n:
                    qm = _QUOTED_END_RE.search(text, i)
                    if not qm:
                        buf.append(text[i:])
                        i = n
                        break
                    if qm.start() > i:
                        buf.append(text[i:qm.start()])
                    c = text[qm.start()]
                    i = qm.start()
                    if c == "\\" and i + 1 < n:
                        nxt = text[i + 1]
                        if nxt == "\n":
                            line += 1
                        else:
                            buf.append(nxt)
                        i += 2
                    elif c == '"':
                        i += 1
                        break
                    else:
                        line += 1
                        buf.append("\n")
                        i += 1
                args.append("".join(buf))
                continue
            # Bracket argument [[...]]
            bm = _BRACKET_ARG_RE.match(text, i)
            if bm:
                close = "]" + bm.group(1) + "]"
                start = bm.end()
                end = text.find(close, start)
                if end == -1:
                    line += text.count("\n", i)
                    args.append(text[start:])
                    i = n
                else:
                    line += text.count("\n", i, end + len(close))
                    args.append(text[start:end])
                    i = end + len(close)
                continue
            # Unquoted argument
            buf = []
            while i < n:
                um = _UNQUOTED_END_RE.search(text, i)
                if not um:
                    buf.append(text[i:])
                    i = n
                    break
                if um.start() > i:
                    buf.append(text[i:um.start()])
                c = text[um.start()]
                i = um.start()
                if c == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    if nxt == "\n":
                        line += 1
                    else:
                        buf.append(nxt)
                    i += 2
                else:
                    break
            if buf:
                args.append("".join(buf))
        calls.append(CMakeCall(cmd_name.lower(), tuple(args), start_line))
    return calls


def _tokens_have_preflight(tokens: list[str], preflight_vars: set[str]) -> bool:
    for tok in tokens:
        for part in tok.split(";"):
            if part == PREFLIGHT_LABEL:
                return True
        for var in _VAR_REF_RE.findall(tok):
            if var in preflight_vars:
                return True
    return False


def _parse_timeout_value(raw: str, const_vars: dict[str, str]) -> tuple[float | None, str]:
    """Resolve literal or constant-variable TIMEOUT token to float, or None if unresolved."""
    val = raw.strip()
    seen: set[str] = set()
    while True:
        m = re.fullmatch(r"\$\{([A-Za-z0-9_]+)\}", val)
        if not m:
            break
        var = m.group(1)
        if var in seen or var not in const_vars:
            return None, val
        seen.add(var)
        val = const_vars[var].strip()
    try:
        return float(val), val
    except ValueError:
        return None, val


def _check_timeout(
    rel_path: str,
    line: int,
    test_name: str,
    raw_timeout: str,
    const_vars: dict[str, str],
    max_timeout: float,
) -> Violation | None:
    parsed, resolved = _parse_timeout_value(raw_timeout, const_vars)
    if parsed is None:
        # Ignore function parameter references inside generic helper definitions
        # (e.g. TIMEOUT ${ARG_TIMEOUT} inside add_v2_test).
        if raw_timeout.startswith("${ARG_") or raw_timeout.startswith("${_"):
            return None
        return Violation(
            rel_path,
            line,
            test_name,
            f"non-numeric or unresolved ProductionTestPreflight TIMEOUT '{raw_timeout}'",
        )
    if parsed <= 0.0 or parsed > max_timeout:
        return Violation(
            rel_path,
            line,
            test_name,
            f"ProductionTestPreflight TIMEOUT {resolved} violates (0, {int(max_timeout)}]s cap",
        )
    return None


def scan_cmake_text(
    text: str,
    rel_path: str,
    max_timeout: float = MAX_PREFLIGHT_TIMEOUT_SECONDS,
) -> list[Violation]:
    """Scan one CMake file's text for ProductionTestPreflight timeout violations."""
    calls = _parse_cmake_calls(text)
    violations: list[Violation] = []

    preflight_vars: set[str] = set()
    const_vars: dict[str, str] = {}
    preflight_tests: set[str] = set()
    # Track explicit timeouts by test name so a test later added to
    # V2_PRODUCTION_TEST_PREFLIGHT_TESTS (or labeled via set_property) is still checked.
    test_timeouts: dict[str, list[tuple[int, str]]] = {}

    # Pass 1: discover variables carrying ProductionTestPreflight and all members of
    # V2_PRODUCTION_TEST_PREFLIGHT_TESTS, plus simple scalar variable definitions.
    for call in calls:
        args = call.args
        if call.name == "set" and len(args) >= 2:
            var = args[0]
            vals = list(args[1:])
            if vals and vals[-1] == "PARENT_SCOPE":
                vals = vals[:-1]
            if var == PREFLIGHT_LIST_VAR:
                for tok in vals:
                    if not tok.startswith("${"):
                        preflight_tests.add(tok)
            if _tokens_have_preflight(vals, preflight_vars):
                preflight_vars.add(var)
            elif len(vals) == 1 and re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", vals[0].strip()):
                const_vars[var] = vals[0].strip()
        elif call.name == "list" and len(args) >= 3 and args[0].upper() == "APPEND":
            var = args[1]
            vals = list(args[2:])
            if var == PREFLIGHT_LIST_VAR:
                for tok in vals:
                    if not tok.startswith("${"):
                        preflight_tests.add(tok)
            if _tokens_have_preflight(vals, preflight_vars):
                preflight_vars.add(var)
        elif call.name == "set_property" and len(args) >= 4 and args[0].upper() == "TEST":
            try:
                prop_idx = [a.upper() for a in args].index("PROPERTY")
            except ValueError:
                continue
            if prop_idx + 2 < len(args):
                prop_name = args[prop_idx + 1].upper()
                prop_vals = list(args[prop_idx + 2 :])
                target_tests = [
                    a for a in args[1:prop_idx]
                    if a.upper() not in {"APPEND", "APPEND_STRING"}
                ]
                if prop_name == "LABELS" and _tokens_have_preflight(prop_vals, preflight_vars):
                    preflight_tests.update(target_tests)
                elif prop_name == "TIMEOUT" and prop_vals:
                    for t in target_tests:
                        test_timeouts.setdefault(t, []).append((call.line, prop_vals[0]))

    # Pass 2: inspect add_v2_test, set_tests_properties, discover_v2_parity_tests,
    # and embedded set_tests_properties strings.
    for call in calls:
        args = call.args
        if call.name == "add_v2_test" and len(args) >= 2:
            test_name = args[0]
            labels: list[str] = []
            timeout_raw: str | None = None
            idx = 1
            while idx < len(args):
                tok = args[idx]
                if tok == "LABELS":
                    idx += 1
                    while idx < len(args) and args[idx] not in _ADD_V2_TEST_KEYWORDS:
                        labels.append(args[idx])
                        idx += 1
                elif tok == "TIMEOUT" and idx + 1 < len(args):
                    timeout_raw = args[idx + 1]
                    idx += 2
                else:
                    idx += 1
            is_preflight = (
                test_name in preflight_tests
                or _tokens_have_preflight(labels, preflight_vars)
            )
            if is_preflight:
                preflight_tests.add(test_name)
            if timeout_raw is not None:
                test_timeouts.setdefault(test_name, []).append((call.line, timeout_raw))

        elif call.name == "set_tests_properties" and "PROPERTIES" in args:
            prop_idx = args.index("PROPERTIES")
            target_tests = list(args[:prop_idx])
            props = args[prop_idx + 1 :]
            labels_here: list[str] = []
            timeout_here: str | None = None
            p = 0
            while p + 1 < len(props):
                key = props[p].upper()
                val = props[p + 1]
                if key == "LABELS":
                    labels_here.append(val)
                elif key == "TIMEOUT":
                    timeout_here = val
                p += 2
            is_preflight = _tokens_have_preflight(labels_here, preflight_vars) or any(
                t in preflight_tests for t in target_tests
            )
            if is_preflight:
                preflight_tests.update(target_tests)
            if timeout_here is not None:
                for t in target_tests:
                    test_timeouts.setdefault(t, []).append((call.line, timeout_here))

        elif call.name == "discover_v2_parity_tests" and len(args) >= 2:
            test_name = args[0]
            labels = []
            timeout_raw = None
            idx = 1
            while idx < len(args):
                tok = args[idx]
                if tok == "TEST_PREFIX" and idx + 1 < len(args):
                    test_name = args[idx + 1]
                    idx += 2
                elif tok == "LABELS":
                    idx += 1
                    while idx < len(args) and args[idx] not in _DISCOVER_PARITY_KEYWORDS:
                        labels.append(args[idx])
                        idx += 1
                elif tok == "TIMEOUT" and idx + 1 < len(args):
                    timeout_raw = args[idx + 1]
                    idx += 2
                else:
                    idx += 1
            if timeout_raw is not None and _tokens_have_preflight(labels, preflight_vars):
                v = _check_timeout(rel_path, call.line, test_name, timeout_raw, const_vars, max_timeout)
                if v:
                    violations.append(v)

        # Also catch generated CTest snippet strings containing ProductionTestPreflight + TIMEOUT.
        for tok in args:
            if PREFLIGHT_LABEL in tok and "TIMEOUT" in tok and "set_tests_properties" in tok:
                for m in re.finditer(r"TIMEOUT\s+([^\s\)\"']+)", tok):
                    v = _check_timeout(
                        rel_path, call.line, f"<generated:{call.name}>", m.group(1), const_vars, max_timeout
                    )
                    if v:
                        violations.append(v)

    # Validate every recorded TIMEOUT for every ProductionTestPreflight test.
    for test_name in sorted(preflight_tests):
        for line, raw_timeout in test_timeouts.get(test_name, ()):
            v = _check_timeout(rel_path, line, test_name, raw_timeout, const_vars, max_timeout)
            if v:
                violations.append(v)

    violations.sort(key=lambda item: (item.path, item.line, item.test_name))
    return violations


def scan_repo(
    repo_root: Path,
    max_timeout: float = MAX_PREFLIGHT_TIMEOUT_SECONDS,
) -> list[Violation]:
    """Scan tests/v2/CMakeLists.txt and tests/v2/cmake/*.cmake for preflight timeout violations."""
    tests_v2 = repo_root / "tests" / "v2"
    main_cmake = tests_v2 / "CMakeLists.txt"
    if not main_cmake.is_file():
        raise FileNotFoundError(f"Expected {main_cmake}")

    candidates = [main_cmake]
    cmake_dir = tests_v2 / "cmake"
    if cmake_dir.is_dir():
        candidates.extend(sorted(cmake_dir.rglob("*.cmake")))

    violations: list[Violation] = []
    for path in candidates:
        rel = path.relative_to(repo_root).as_posix()
        text = path.read_text(encoding="utf-8")
        violations.extend(scan_cmake_text(text, rel, max_timeout=max_timeout))
    return violations


def run_self_test() -> int:
    """Verify the policy accepts valid preflight timeouts (<= 120s) and rejects >120s / <=0s."""
    synthetic = """\
# Synthetic CMake fixture for ProductionTestPreflight timeout policy
set(V2_PRODUCTION_TEST_PREFLIGHT_TESTS "")
set(BAD_TIMEOUT 180)
set(GOOD_TIMEOUT 120)

add_v2_test(V2_Integration_GoodInline
    COMMAND foo
    LABELS "V2;Integration;ProductionTestPreflight;CUDA"
    MPI_PROCS 1 NO_MODELS TIMEOUT 120)

add_v2_test(V2_Integration_GoodViaVar
    COMMAND foo
    LABELS "V2;Integration;ProductionTestPreflight;CPU"
    MPI_PROCS 1 NO_MODELS TIMEOUT ${GOOD_TIMEOUT})

add_v2_test(V2_Integration_NonPreflightLong
    COMMAND foo
    LABELS "V2;Integration;CUDA;Parity"
    MPI_PROCS 1 NO_MODELS TIMEOUT 600)

add_v2_test(V2_Integration_Bad180
    COMMAND foo
    LABELS "V2;Integration;ProductionTestPreflight;CUDA"
    MPI_PROCS 1 NO_MODELS TIMEOUT 180)

add_v2_test(V2_Integration_BadZero
    COMMAND foo
    LABELS "V2;Integration;ProductionTestPreflight;CPU"
    MPI_PROCS 1 NO_MODELS TIMEOUT 0)

add_v2_test(V2_Integration_BadViaList
    COMMAND foo
    LABELS "V2;Integration;CUDA"
    MPI_PROCS 1 NO_MODELS TIMEOUT 180)
list(APPEND V2_PRODUCTION_TEST_PREFLIGHT_TESTS V2_Integration_BadViaList)

add_test(NAME V2_Integration_BadSetProps COMMAND foo)
set(preflight_labels "V2;Integration")
list(APPEND preflight_labels "ProductionTestPreflight")
set_tests_properties(V2_Integration_BadSetProps PROPERTIES
    LABELS "${preflight_labels}"
    TIMEOUT ${BAD_TIMEOUT})

# Commented out violation must be ignored:
# add_v2_test(V2_Integration_Commented LABELS "ProductionTestPreflight" TIMEOUT 999)
"""
    with tempfile.TemporaryDirectory(prefix="llaminar_preflight_timeout_selftest_") as tmp:
        root = Path(tmp)
        cmake_file = root / "tests" / "v2" / "CMakeLists.txt"
        cmake_file.parent.mkdir(parents=True, exist_ok=True)
        cmake_file.write_text(synthetic, encoding="utf-8")

        violations = scan_repo(root)
        got = {v.test_name for v in violations}
        expected = {
            "V2_Integration_Bad180",
            "V2_Integration_BadZero",
            "V2_Integration_BadViaList",
            "V2_Integration_BadSetProps",
        }
        if got != expected:
            print(
                f"FAIL: self-test expected violations {sorted(expected)}, got {sorted(got)}",
                file=sys.stderr,
            )
            for v in violations:
                print(f"  {v.path}:{v.line} {v.test_name}: {v.detail}", file=sys.stderr)
            return 1
    print(
        f"PASS: ProductionTestPreflight timeout policy self-test verified "
        f"(limit={int(MAX_PREFLIGHT_TIMEOUT_SECONDS)}s)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check that every ProductionTestPreflight CTest timeout is in (0, 120] seconds."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root containing tests/v2/CMakeLists.txt.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run synthetic positive/negative checks.",
    )
    parser.add_argument(
        "--max-timeout",
        type=float,
        default=MAX_PREFLIGHT_TIMEOUT_SECONDS,
        help="Maximum permitted ProductionTestPreflight timeout in seconds.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    repo_root = args.repo_root
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[4]

    violations = scan_repo(repo_root, max_timeout=args.max_timeout)
    if violations:
        print(
            f"FAIL: {len(violations)} ProductionTestPreflight timeout violation(s) "
            f"(must be in (0, {int(args.max_timeout)}] seconds):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  {v.path}:{v.line}  {v.test_name}: {v.detail}", file=sys.stderr)
        return 1

    print(
        f"PASS: all ProductionTestPreflight test timeouts are within "
        f"(0, {int(args.max_timeout)}] seconds"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
