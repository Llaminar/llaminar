#!/usr/bin/env python3
## @file test_ci_failure_summary.py
## @brief CI failure summaries: ARM64 tile-proof evidence rendering and infrastructure classification.
##
## Fixtures copy the shapes of real `PR — ARM64` artifacts (canonical Integration attempt plus
## optional ISA envelopes) and of real compile-shard logs that failed on Docker Hub.
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/ci"))

import ci_failure_summary as summary  # noqa: E402
import run_compile_shard as driver  # noqa: E402

INVENTORY = ("tile proof stage proof: failed (85.322 s): ValueError: no sealed proof and no unqualified analysis "
             "record of this attempt (tile program outside the NEON inventory: _ZNK9llaminar...NibbleMapE4ELb0ELi0EEEvv)")
GATE_LOG = "\n".join((
    "[123/456] Building CXX object x.o",
    "FAILED: [code=1] tests/v2/cpu_native_tile_registers/proof.json tests/v2/cpu_native_tile_registers/proof.o",
    "tile proof stage proof: passed (59.384 s)",
    "tile proof stage stack_gate: failed (0.514 s)",
    "tile proof stage fused: passed (0.466 s)",
    "ninja: build stopped: subcommand failed.",
))
PASS_LOG = "\n".join(f"tile proof stage {name}: passed (1.0 s)" for name in ("proof", "stack_gate", "fused"))
DOCKER_HUB = ("#2 ERROR: failed to authorize: failed to fetch oauth token: unexpected status from POST request to "
              "https://auth.docker.io/token: 429 Too Many Requests: too many failed login attempts for username or IP")


def gate(mode: str, failing: dict[str, list[str]], programs: int) -> dict:
    results = {f"{mode}/{index}:0:0:0:0:0": {"failures": []} for index in range(programs - len(failing))}
    results.update({name: {"failures": failures} for name, failures in failing.items()})
    return {"status": "failed" if failing else "passed", "results": results, "failing": sorted(failing)}


def write_evidence(root: Path, canonical_log: str, canonical_rc: int, canonical_gate: dict | None,
                   envelopes: list[tuple[str, str, str, int, dict | None]]) -> Path:
    evidence = root / "llaminar-arm64-evidence"
    canonical = evidence / "canonical-integration"
    canonical.mkdir(parents=True)
    (canonical / "operation.log").write_text(canonical_log)
    (canonical / "status.json").write_text(json.dumps({"schema": 1, "returncode": canonical_rc}))
    if canonical_gate is not None:
        (canonical / "stack-gate.json").write_text(json.dumps(canonical_gate))
    attempt = evidence / "envelopes" / "attempt-fixture"
    attempt.mkdir(parents=True)
    stages = []
    for isa, configuration, log, returncode, envelope_gate in envelopes:
        prefix = f"{isa}-{configuration}-build"
        (attempt / f"{prefix}.log").write_text(log)
        stages.append({"isa": isa, "configuration": configuration, "stage": "build", "returncode": returncode})
        stages.append({"isa": isa, "configuration": configuration, "stage": "verify", "returncode": returncode})
        if envelope_gate is not None:
            directory = attempt / f"{prefix}-evidence" / "cpu_native_tile_registers"
            directory.mkdir(parents=True)
            (directory / "stack-gate.json").write_text(json.dumps(envelope_gate))
    (attempt / "stages.json").write_text(json.dumps(stages))
    return evidence


def render(evidence: Path) -> tuple[str, list[str]]:
    return summary.render_arm64(summary.arm64_attempts(evidence))


class ARM64SummaryTest(unittest.TestCase):
    def test_inventory_failure_names_the_rejected_program_per_attempt(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = write_evidence(Path(directory), INVENTORY, 1, None,
                                      [("NEON_I8MM", "Release", INVENTORY.replace("NEON inventory", "NEON_I8MM inventory"),
                                        1, None)])
            markdown, annotations = render(evidence)
        self.assertIn("| NEON Integration (canonical) | ❌ failed | ❌ | · | · | — |", markdown)
        self.assertIn("tile program outside the NEON inventory", markdown)
        self.assertEqual(len(annotations), 2)
        self.assertTrue(all(line.startswith("::error title=ARM64 ") for line in annotations))

    def test_stack_gate_failures_list_each_program_and_its_first_regression(self):
        failing = {"NEON/4:0:0:0:4:0": ["[4:0:0:0:0:0] alias_load c64-k1-p1 576 > develop 544", "second", "third"]}
        envelope = {"NEON_I8MM/3:2:0:0:4:0": ["[3:2:0:0:0:0] scalar subtree partition#0 2 > develop 0"]}
        with tempfile.TemporaryDirectory() as directory:
            evidence = write_evidence(Path(directory), GATE_LOG, 1, gate("NEON", failing, 99),
                                      [("NEON_I8MM", "Integration", GATE_LOG, 1, gate("NEON_I8MM", envelope, 262))])
            markdown, annotations = render(evidence)
        self.assertIn("| NEON Integration (canonical) | ❌ failed | ✅ | ❌ | ✅ | 1 of 99 |", markdown)
        self.assertIn("| NEON_I8MM Integration | ❌ failed | ✅ | ❌ | ✅ | 1 of 262 |", markdown)
        self.assertIn("| `NEON/4:0:0:0:4:0` | [4:0:0:0:0:0] alias_load c64-k1-p1 576 > develop 544; second |", markdown)
        self.assertNotIn("third", markdown)
        self.assertIn("First error: `FAILED: tests/v2/cpu_native_tile_registers/proof.json`", markdown)
        self.assertIn("::error title=ARM64 stack gate NEON_I8MM Integration::1 programs with new stack traffic: "
                      "NEON_I8MM/3:2:0:0:4:0", annotations)

    def test_passing_attempts_get_no_detail_section_or_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence = write_evidence(Path(directory), PASS_LOG, 0, gate("NEON", {}, 99),
                                      [("NEON_DOTPROD", "Release", PASS_LOG, 0, gate("NEON_DOTPROD", {}, 188))])
            markdown, annotations = render(evidence)
        self.assertIn("| NEON_DOTPROD Release | ✅ passed | ✅ | ✅ | ✅ | 0 of 188 |", markdown)
        self.assertNotIn("###", markdown)
        self.assertEqual(annotations, [])

    def test_missing_evidence_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as directory:
            markdown, annotations = render(Path(directory) / "absent")
        self.assertIn("No proof evidence was exported", markdown)
        self.assertEqual(annotations, [])

    def test_annotation_count_stays_within_githubs_per_step_limit(self):
        envelopes = [(f"NEON_{index}", "Release", INVENTORY, 1, None) for index in range(15)]
        with tempfile.TemporaryDirectory() as directory:
            _, annotations = render(write_evidence(Path(directory), INVENTORY, 1, None, envelopes))
        self.assertEqual(len(annotations), summary.MAX_ANNOTATIONS)


class ClassificationTest(unittest.TestCase):
    def test_registry_and_download_failures_are_named_infrastructure(self):
        cases = {
            DOCKER_HUB: "Docker Hub login/rate limit",
            "Error response from daemon: Get \"https://registry-1.docker.io/v2/x\": toomanyrequests: too many failed login attempts":
                "Docker Hub login/rate limit",
            "#3 ERROR: failed to authorize: ... 401 Unauthorized: incorrect username or password":
                "Container registry authentication",
            "error: downloading 'https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.49/pcre2-10.49.tar.gz' failed":
                "Download failed",
        }
        for log, cause in cases.items():
            with self.subTest(cause=cause):
                self.assertEqual(summary.classify("noise\n" + log + "\nmore")[0], cause)

    def test_code_failures_are_not_called_infrastructure(self):
        log = "src/v2/x.cpp:12:3: error: use of undeclared identifier 'foo'\nninja: build stopped"
        self.assertIsNone(summary.classify(log))
        markdown, annotations = summary.classify_markdown("Compile shard AVX2 cpp-1", log)
        self.assertIn("First error: `src/v2/x.cpp:12:3: use of undeclared identifier 'foo'`", markdown)
        self.assertNotIn("infrastructure", markdown + "".join(annotations))

    def test_annotation_data_is_escaped(self):
        line = summary.annotation("error", "a: b, c", "50% done\nnext")
        self.assertEqual(line, "::error title=a%3A b%2C c::50%25 done%0Anext")

    def test_summary_appends_to_the_step_summary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "summary.md"
            target.write_text("earlier\n")
            output = io.StringIO()
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(target)}), redirect_stdout(output):
                summary.emit("## new\n", ["::error::x"])
            self.assertEqual(target.read_text(), "earlier\n## new\n")
            self.assertEqual(output.getvalue(), "::error::x\n")

    def test_command_line_always_exits_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "shard.log"
            log.write_text(DOCKER_HUB)
            environment = {key: value for key, value in os.environ.items() if key != "GITHUB_STEP_SUMMARY"}
            for command in (["classify", str(log)], ["arm64", str(Path(directory) / "missing")]):
                result = subprocess.run([sys.executable, str(ROOT / "scripts/ci/ci_failure_summary.py"), *command],
                                        capture_output=True, text=True, env=environment)
                self.assertEqual(result.returncode, 0, result.stderr)


class CompileShardStreamingTest(unittest.TestCase):
    def test_failed_build_streams_output_names_the_cause_and_still_raises(self):
        producer = f"import sys; print('step 1'); print({DOCKER_HUB!r}); sys.exit(3)"
        output = io.StringIO()
        environment = {key: value for key, value in os.environ.items() if key != "GITHUB_STEP_SUMMARY"}
        with mock.patch.dict(os.environ, environment, clear=True), redirect_stdout(output), \
                self.assertRaises(subprocess.CalledProcessError) as raised:
            driver.run_streamed([sys.executable, "-c", producer], "Compile shard AVX2 cpp-1")
        self.assertEqual(raised.exception.returncode, 3)
        text = output.getvalue()
        self.assertLess(text.index("step 1"), text.index("::error title=Compile shard AVX2 cpp-1%3A infrastructure"))
        self.assertIn("Docker Hub login/rate limit", text)

    def test_successful_build_only_streams(self):
        output = io.StringIO()
        with redirect_stdout(output):
            driver.run_streamed([sys.executable, "-c", "print('compiled')"], "Compile shard")
        self.assertEqual(output.getvalue(), "compiled\n")


if __name__ == "__main__":
    unittest.main()
