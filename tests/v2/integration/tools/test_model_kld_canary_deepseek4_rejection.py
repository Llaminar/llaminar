#!/usr/bin/env python3
"""Registered device-free regression for the DeepSeek-V4 observer's rejection paths.

`llaminar_model_kld_canary` dispatches a `llaminar.deepseek4-frozen-history.v1`
descriptor to the DeepSeek-V4 frozen-history observer. A request rejected before
runtime (trigger: the descriptor names a different source file than the engine
arguments) must exit 1 and follow the observer's receipt rule exactly:

* with an absent output directory, neither the directory nor a receipt is created;
* with an existing empty directory, the failure receipt `logits.json` is published
  there (`complete` true, `passed` false, `diagnostic_only` true, `error` equal to
  the rejection message, `cases` empty);
* with a directory already holding `logits.json`, that receipt stays byte-for-byte
  unchanged and no other file appears.

A separate saved-plan regression uses an empty history set to prove that a
one-rank identity selection reaches history validation, while a proper subset
of a larger world never does. Standard library only; temporary
directories only; no network. Run directly (the repository's CTest registration
drives the same script with `--binary`).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

EXPECTED_ERROR = (
    "DeepSeek-V4 panel requires its exact source, one local rank, MTP off and prefix disabled")
SENTINEL = b'{"sentinel":"earlier receipt"}\n'


class DeepSeekV4RejectionPathsTest(unittest.TestCase):
    """Pre-runtime rejection and full-world membership checks without loading weights."""

    binary: Path = None  # type: ignore[assignment]  # set by main() from --binary

    def _trace(self, message: str) -> None:
        """Mark every trace line with the running method (stderr keeps unittest's `... ok`)."""
        print(f"[{self.id().rsplit('.', 1)[-1]}] {message}", flush=True)

    def run_observer(self, output: Path) -> subprocess.CompletedProcess:
        """Run the binary once with task-local dummy sources and this output dir."""
        with tempfile.TemporaryDirectory(prefix="m12-kld-rejection-") as tmp:
            tmp = Path(tmp)
            descriptor_model = tmp / "descriptor-model.gguf"
            descriptor_model.write_bytes(b"dummy descriptor source file\n")
            engine_model = tmp / "engine-model.gguf"
            engine_model.write_bytes(b"dummy engine source file\n")
            workload = tmp / "workload.json"
            workload.write_text(json.dumps({
                "schema": "llaminar.deepseek4-frozen-history.v1",
                "model": str(descriptor_model),
                "vocabulary": 8,
                "cases": [],
            }))
            argv = [
                str(self.binary),
                "--workload", str(workload),
                "--output", str(output),
                "--",
                "-m", str(engine_model),
                "--device", "cpu:0",
                "--no-mtp",
                "--no-prefix-cache",
            ]
            self._trace("child argv: " + " ".join(argv))
            self._trace("output dir before: "
                        + ("absent" if not output.exists() else str(sorted(output.iterdir()))))
            result = subprocess.run(argv, capture_output=True, text=True, timeout=20)
            self._trace(f"child exit: {result.returncode}")
            self._trace("output dir after: "
                        + ("absent" if not output.exists() else str(sorted(output.iterdir()))))
            self._trace(f"child stderr: {result.stderr!r}")
            return result

    def assert_rejected(self, result: subprocess.CompletedProcess) -> None:
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(EXPECTED_ERROR, result.stderr.splitlines())

    def test_saved_local_plan_preserves_identity_membership(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kld-saved-plan-") as tmp:
            root = Path(tmp)
            model = root / "model.gguf"
            model.write_bytes(b"not opened by history validation")
            workload, document, output = root / "work.json", root / "plan.json", root / "out"
            workload.write_text(json.dumps({
                "schema": "llaminar.deepseek4-frozen-history.v1", "model": str(model),
                "vocabulary": 8, "cases": [],
            }))
            described = subprocess.check_output([
                self.binary, "--describe-config", "--", "-m", model, "--device", "cpu:0",
                "--mpi-procs", "1", "--no-mtp", "--no-prefix-cache",
            ], text=True, timeout=20)
            plan = json.loads(described)["config"]
            for world, members in ((1, None), (1, [0]), (2, [0]), (2, [1]), (2, [0, 1])):
                with self.subTest(world=world, members=members):
                    plan["configuration"].update(planning_mode="Apply", mpi_procs=world,
                                                 execution_rank_selection=members)
                    document.write_text(json.dumps(plan))
                    result = subprocess.run([
                        self.binary, "--workload", workload, "--output", output, "--", "--config", document,
                    ], capture_output=True, text=True, timeout=20)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    expected = "DeepSeek-V4 panel requires distinct frozen histories" if world == 1 else EXPECTED_ERROR
                    self.assertIn(expected, result.stderr.splitlines())
                    self.assertFalse(output.exists())

    def test_rejection_leaves_absent_output_directory_untouched(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m12-kld-absent-") as tmp:
            output = Path(tmp) / "absent-out"
            result = self.run_observer(output)
            self.assert_rejected(result)
            self.assertFalse(output.exists(), "rejected request created the output directory")

    def test_rejection_publishes_failure_receipt_into_existing_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m12-kld-empty-") as tmp:
            output = Path(tmp) / "empty-out"
            output.mkdir()
            result = self.run_observer(output)
            self.assert_rejected(result)
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["logits.json"])
            receipt = json.loads((output / "logits.json").read_text())
            self.assertIs(receipt["complete"], True)
            self.assertIs(receipt["passed"], False)
            self.assertIs(receipt["diagnostic_only"], True)
            self.assertEqual(receipt["error"], EXPECTED_ERROR)
            self.assertEqual(receipt["cases"], [])

    def test_rejection_leaves_existing_receipt_byte_identical(self) -> None:
        with tempfile.TemporaryDirectory(prefix="m12-kld-published-") as tmp:
            output = Path(tmp) / "published-out"
            output.mkdir()
            (output / "logits.json").write_bytes(SENTINEL)
            result = self.run_observer(output)
            self.assert_rejected(result)
            self.assertEqual(sorted(p.name for p in output.iterdir()), ["logits.json"])
            self.assertEqual((output / "logits.json").read_bytes(), SENTINEL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True,
                        help="path to the llaminar_model_kld_canary executable under test")
    arguments, remaining = parser.parse_known_args()
    if not arguments.binary.is_file():
        parser.error(f"--binary is not a file: {arguments.binary}")
    DeepSeekV4RejectionPathsTest.binary = arguments.binary
    unittest.main(argv=[__file__, *remaining], verbosity=2)


if __name__ == "__main__":
    main()
