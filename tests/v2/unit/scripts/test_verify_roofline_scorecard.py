#!/usr/bin/env python3
"""Device-free unit tests for scripts/ci/verify_roofline_scorecard.py."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "ci"))

import verify_roofline_scorecard as gate  # noqa: E402


def _passing_scorecard() -> dict:
    return {
        "model": "Qwen4-35B-A3B",
        "topology": "2xCPU TP=2",
        "denominator_type": "strict_hardware",
        "punted_blockers": [],
        "quants": [
            {
                "quant": "Q8_0",
                "prefill": {
                    "off": {"measured_tps": 430.0, "strict_hardware_roof_tps": 491.0},
                    "dyn": {"measured_tps": 425.0, "strict_hardware_roof_tps": 491.0},
                },
                "decode_m1": {
                    "cold": {"measured_tps": 30.0, "strict_hardware_roof_tps": 34.21},
                },
                "dynamic_mtp": {
                    "code": {"measured_tps": 41.0, "parity_diffs": 0},
                    "prose": {"measured_tps": 32.0, "parity_diffs": 0},
                },
                "scaling_64k": {"prefill_retention_pct": 95.0},
                "kld": {"passed": True, "reset_byte_equal": True},
            }
        ],
        "opencode": {
            "protocol": "PASS",
            "task": "PASS",
            "phases_passed": 10,
            "phases_total": 10,
        },
    }


class VerifyRooflineScorecardTests(unittest.TestCase):
    def test_valid_strict_scorecard_passes(self) -> None:
        ok, summary, errors = gate.validate_scorecard(_passing_scorecard())
        self.assertTrue(ok, errors)
        self.assertEqual(errors, [])
        self.assertTrue(any("PASS" in line for line in summary))

    def test_relaxed_measured_topology_denominator_fails(self) -> None:
        sc = _passing_scorecard()
        sc["denominator_type"] = "measured_ep2_topology"
        ok, _, errors = gate.validate_scorecard(sc)
        self.assertFalse(ok)
        self.assertTrue(any("strict_hardware" in e for e in errors))

    def test_old_2xcpu_numbers_would_have_been_caught_and_rejected(self) -> None:
        """Regression proof: the exact Qwen4-35B 2xCPU pre-remediation numbers MUST FAIL."""
        sc = _passing_scorecard()
        sc["quants"][0]["prefill"]["off"] = {
            "measured_tps": 386.04,
            "strict_hardware_roof_tps": 491.0,
        }
        sc["quants"][0]["decode_m1"]["cold"] = {
            "measured_tps": 26.72,
            "strict_hardware_roof_tps": 34.21,
        }
        sc["quants"][0]["dynamic_mtp"]["prose"] = {
            "measured_tps": 21.69,
            "parity_diffs": 0,
        }
        sc["punted_blockers"] = ["EP=2 overlay owned by @qwen4-overlay"]
        ok, _, errors = gate.validate_scorecard(sc)
        self.assertFalse(ok)
        joined = "\n".join(errors)
        self.assertIn("prefill.off", joined)
        self.assertIn("decode_m1.cold", joined)
        self.assertIn("dynamic_mtp.prose", joined)
        self.assertIn("punted_blockers", joined)

    def test_agent_cannot_self_approve_hardware_exception(self) -> None:
        sc = _passing_scorecard()
        sc["quants"][0]["decode_m1"]["cold"] = {
            "measured_tps": 25.0,
            "strict_hardware_roof_tps": 34.21,
            "hardware_exception": {
                "approved_by_user": False,
                "reason": "memory bound",
                "profiler_evidence": "perf stat",
            },
        }
        ok, _, errors = gate.validate_scorecard(sc)
        self.assertFalse(ok)
        self.assertTrue(any("approved_by_user=true" in e for e in errors))

    def test_user_approved_exception_with_profiler_evidence_passes(self) -> None:
        sc = _passing_scorecard()
        sc["quants"][0]["decode_m1"]["cold"] = {
            "measured_tps": 25.0,
            "strict_hardware_roof_tps": 34.21,
            "hardware_exception": {
                "approved_by_user": True,
                "reason": "0-ULP SMEM LUT instruction floor",
                "profiler_evidence": "ncu IPC=3.82 on sm_86",
            },
        }
        ok, summary, errors = gate.validate_scorecard(sc)
        self.assertTrue(ok, errors)
        self.assertTrue(any("EXEMPT" in line for line in summary))

    def test_opencode_task_fail_or_kld_fail_rejects_signoff(self) -> None:
        sc = _passing_scorecard()
        sc["opencode"]["task"] = "FAIL"
        sc["quants"][0]["kld"]["reset_byte_equal"] = False
        ok, _, errors = gate.validate_scorecard(sc)
        self.assertFalse(ok)
        joined = "\n".join(errors)
        self.assertIn("opencode", joined)
        self.assertIn("reset_byte_equal", joined)

    def test_markdown_extraction(self) -> None:
        md = "# Dashboard\n\n```json roofline-scorecard\n" + json.dumps(
            _passing_scorecard(), indent=2
        ) + "\n```\n"
        extracted = gate.extract_scorecards_from_markdown(md)
        self.assertEqual(len(extracted), 1)
        ok, _, errors = gate.validate_scorecard(extracted[0])
        self.assertTrue(ok, errors)


if __name__ == "__main__":
    unittest.main()
