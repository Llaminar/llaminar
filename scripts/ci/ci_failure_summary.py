#!/usr/bin/env python3
## @file ci_failure_summary.py
## @brief Render CI failures where reviewers look first: the run summary and annotations.
##
## Report-only: every command exits 0 on readable input and never changes a verdict.
## The evidence files stay authoritative; this script only surfaces their contents.
##
## Commands:
##   arm64 EVIDENCE_DIR  Summarize a PR — ARM64 evidence tree (canonical Integration
##                       attempt and optional ISA envelopes): tile proof stages,
##                       stack-gate failures and the first error of each failed stage.
##   classify LOG        Name a failed build log's cause when it is CI infrastructure
##                       (container registry auth/rate limits, network), not code.
##
## Markdown goes to $GITHUB_STEP_SUMMARY when set (appended), else stdout.
## GitHub workflow commands (::error/::notice) go to stdout.
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

STAGE = re.compile(r"^tile proof stage (?P<name>\w+): (?P<verdict>passed|failed) \((?P<seconds>[\d.]+) s\)(?:: (?P<reason>.*))?$")
NINJA_FAILURE = re.compile(r"^FAILED: (?:\[code=\d+\] )?(?P<outputs>\S+)")
COMPILER_ERROR = re.compile(r"^(?P<location>[^\s:]+:\d+(?::\d+)?): (?:fatal )?error: (?P<message>.*)$")
## GitHub caps error annotations per step at 10; the summary table carries the rest.
MAX_ANNOTATIONS = 10
PROOF_STAGES = ("proof", "stack_gate", "fused")
MAX_PROGRAMS = 30
MAX_REASON = 300

## Infrastructure signatures, first match wins. Each names an external cause that no
## source change can fix, so a reviewer can re-run instead of debugging the diff.
INFRASTRUCTURE = (
    ("Docker Hub login/rate limit",
     re.compile(r"toomanyrequests|429 Too Many Requests|too many failed login attempts", re.I)),
    ("Container registry authentication",
     re.compile(r"401 Unauthorized|incorrect username or password|failed to authorize|failed to fetch oauth token", re.I)),
    ("Registry or network unavailable",
     re.compile(r"(?:dial tcp|i/o timeout|connection reset by peer|TLS handshake timeout|503 Service Unavailable)", re.I)),
    ("Download failed",
     re.compile(r"error: downloading '[^']+' failed", re.I)),
    ("Runner out of disk",
     re.compile(r"No space left on device", re.I)),
)


@dataclass
class StageResult:
    """One `tile proof stage` verdict line of an attempt."""
    name: str
    passed: bool
    seconds: float
    reason: str = ""


@dataclass
class Attempt:
    """One proof build: the canonical Integration attempt or one envelope configuration."""
    label: str
    returncode: int | None
    stages: list[StageResult] = field(default_factory=list)
    gate_failures: dict[str, str] = field(default_factory=dict)
    gate_programs: int = 0
    admission: list[str] = field(default_factory=list)
    first_error: str = ""


def clip(text: str, limit: int = MAX_REASON) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def escape_annotation(text: str) -> str:
    """Workflow-command data escaping (%, CR, LF), per GitHub's runner contract."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def annotation(level: str, title: str, message: str) -> str:
    return f"::{level} title={escape_annotation(title).replace(',', '%2C').replace(':', '%3A')}::{escape_annotation(message)}"


def read_text(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def read_json(path: Path) -> dict | list | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def first_error(log: str) -> str:
    """The first compiler error, else the first ninja FAILED target, else the last exception line."""
    lines = log.splitlines()
    for line in lines:
        match = COMPILER_ERROR.match(line.strip())
        if match:
            return f"{match['location']}: {match['message']}"
    for line in lines:
        match = NINJA_FAILURE.match(line.strip())
        if match:
            return f"FAILED: {match['outputs']}"
    exceptions = [line.strip() for line in lines if re.match(r"^\s*\w+(Error|Exception): ", line)]
    return exceptions[-1] if exceptions else ""


def classify(log: str) -> tuple[str, str] | None:
    """(cause, evidence line) when the log fails for an infrastructure reason, else None."""
    for cause, pattern in INFRASTRUCTURE:
        for line in log.splitlines():
            if pattern.search(line):
                return cause, clip(line.strip())
    return None


def read_attempt(label: str, directory: Path, log: str, returncode: int | None) -> Attempt:
    """Stage verdicts from the attempt log; gate and admission detail from its evidence files."""
    attempt = Attempt(label, returncode)
    for line in log.splitlines():
        match = STAGE.match(line.strip())
        if match:
            attempt.stages.append(StageResult(match["name"], match["verdict"] == "passed", float(match["seconds"]),
                                              clip(match["reason"] or "")))
    gate = read_json(directory / "stack-gate.json")
    if isinstance(gate, dict):
        results = gate.get("results") or {}
        attempt.gate_programs = len(results)
        for name in gate.get("failing") or []:
            failures = (results.get(name) or {}).get("failures") or []
            attempt.gate_failures[name] = clip("; ".join(failures[:2]))
    analysis = read_json(directory / "proof.analysis.json")
    if isinstance(analysis, dict) and isinstance(analysis.get("admission"), list):
        for failure in analysis["admission"]:
            if isinstance(failure, dict):
                attempt.admission.append(clip(str(failure.get("detail") or failure.get("reason") or failure)))
    failed_stage = next((stage for stage in attempt.stages if not stage.passed and stage.reason), None)
    attempt.first_error = failed_stage.reason if failed_stage else clip(first_error(log))
    return attempt


def arm64_attempts(root: Path) -> list[Attempt]:
    attempts = []
    canonical = root / "canonical-integration"
    if canonical.is_dir():
        status = read_json(canonical / "status.json")
        returncode = status.get("returncode") if isinstance(status, dict) else None
        attempts.append(read_attempt("NEON Integration (canonical)", canonical,
                                     read_text(canonical / "operation.log"), returncode))
    for stages_path in sorted(root.glob("envelopes/attempt-*/stages.json")):
        stages = read_json(stages_path)
        if not isinstance(stages, list):
            continue
        for entry in stages:
            if not isinstance(entry, dict) or entry.get("stage") != "build":
                continue
            prefix = f"{entry.get('isa')}-{entry.get('configuration')}-build"
            evidence = stages_path.parent / f"{prefix}-evidence" / "cpu_native_tile_registers"
            attempts.append(read_attempt(f"{entry.get('isa')} {entry.get('configuration')}", evidence,
                                         read_text(stages_path.parent / f"{prefix}.log"), entry.get("returncode")))
    return attempts


def verdict(attempt: Attempt) -> str:
    if attempt.returncode == 0:
        return "✅ passed"
    if attempt.returncode is None and not attempt.stages:
        return "— not run"
    return "❌ failed"


def render_arm64(attempts: list[Attempt]) -> tuple[str, list[str]]:
    lines = ["## ARM64 native tile proof", ""]
    annotations: list[str] = []
    if not attempts:
        lines.append("No proof evidence was exported (the build stopped before the tile proof).")
        return "\n".join(lines) + "\n", annotations
    # The proof driver's stage order; a stage the attempt never reached shows as "·".
    names = list(PROOF_STAGES) + sorted({stage.name for attempt in attempts for stage in attempt.stages}
                                        - set(PROOF_STAGES))
    lines.append("| Attempt | Result | " + " | ".join(names) + " | Stack-gate failures |")
    lines.append("|---|---|" + "---|" * len(names) + "---|")
    for attempt in attempts:
        cells = []
        for name in names:
            stage = next((stage for stage in attempt.stages if stage.name == name), None)
            cells.append("·" if stage is None else ("✅" if stage.passed else "❌"))
        gate = f"{len(attempt.gate_failures)} of {attempt.gate_programs}" if attempt.gate_programs else "—"
        lines.append(f"| {attempt.label} | {verdict(attempt)} | " + " | ".join(cells) + f" | {gate} |")
    for attempt in attempts:
        if attempt.returncode == 0 and not attempt.gate_failures:
            continue
        lines += ["", f"### {attempt.label}"]
        if attempt.first_error:
            lines += ["", f"First error: `{attempt.first_error}`"]
            annotations.append(annotation("error", f"ARM64 {attempt.label}", attempt.first_error))
        for detail in attempt.admission[:MAX_PROGRAMS]:
            lines.append(f"- admission: {detail}")
        if attempt.gate_failures:
            lines += ["", "| Program | First stack-traffic regressions |", "|---|---|"]
            for name, failures in list(sorted(attempt.gate_failures.items()))[:MAX_PROGRAMS]:
                lines.append(f"| `{name}` | {failures} |")
            if len(attempt.gate_failures) > MAX_PROGRAMS:
                lines.append(f"| … | {len(attempt.gate_failures) - MAX_PROGRAMS} more in stack-gate.json |")
            first = sorted(attempt.gate_failures)[:3]
            annotations.append(annotation("error", f"ARM64 stack gate {attempt.label}",
                                          f"{len(attempt.gate_failures)} programs with new stack traffic: "
                                          + ", ".join(first) + (" …" if len(attempt.gate_failures) > 3 else "")))
    lines += ["", "Full evidence: the `pr-arm64-<run>-<attempt>` artifact of this run."]
    return "\n".join(lines) + "\n", annotations[:MAX_ANNOTATIONS]


def emit(markdown: str, annotations: list[str]) -> None:
    for line in annotations:
        print(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(markdown)
    else:
        sys.stdout.write(markdown)


def classify_markdown(label: str, log: str) -> tuple[str, list[str]]:
    found = classify(log)
    if found is None:
        error = first_error(log)
        if not error:
            return "", []
        return (f"## {label}\n\nFirst error: `{clip(error)}`\n",
                [annotation("error", label, clip(error))])
    cause, evidence = found
    return (f"## {label}: CI infrastructure failure\n\n**{cause}** - not caused by the change; re-run the job.\n\n"
            f"`{evidence}`\n", [annotation("error", f"{label}: infrastructure ({cause})", f"Re-run the job. {evidence}")])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    arm64 = commands.add_parser("arm64", help="summarize a PR — ARM64 evidence tree")
    arm64.add_argument("evidence", type=Path)
    log = commands.add_parser("classify", help="name an infrastructure cause in a failed build log")
    log.add_argument("log", type=Path)
    log.add_argument("--label", default="Build")
    args = parser.parse_args(argv)
    if args.command == "arm64":
        emit(*render_arm64(arm64_attempts(args.evidence)))
    else:
        emit(*classify_markdown(args.label, read_text(args.log)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
