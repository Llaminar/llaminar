#!/usr/bin/env python3
"""Device-free unit tests for scripts/benchmarks/batched_serving_benchmark.py.

Verifies suite selection, fail-closed OpenCode binary resolution, exact
cross-session exchange overlap calculation, multi-session OpenCode stress
orchestration (stress_policy and fallback gate parsing, CLI forwarding,
/stats deltas, and fail-closed health / seat-drain enforcement), and report
summary rendering without requiring a GPU or live model.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks"))
import batched_serving_benchmark as bsb


class _StubServer:
    """Minimal loopback HTTP server providing /health and /stats for unit tests."""

    def __init__(self, *, active_after: int = 0, healthy_after: bool = True):
        self.active_after = active_after
        self.healthy_after = healthy_after
        self.phase = "before"
        self._server = None
        self._thread = None

    def __enter__(self) -> "_StubServer":
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/health":
                    if owner.phase == "after" and not owner.healthy_after:
                        self.send_response(503)
                        self.end_headers()
                        return
                    payload = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == "/stats":
                    if owner.phase == "before":
                        body = {
                            "requests": {"active": 0, "total": 10},
                            "tokens": {"prompt": 1000, "completion": 500, "cached": 200},
                        }
                    else:
                        body = {
                            "requests": {"active": owner.active_after, "total": 42},
                            "tokens": {"prompt": 15000, "completion": 6500, "cached": 9200},
                        }
                    payload = json.dumps(body).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    @property
    def port(self) -> int:
        return int(self._server.server_port)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class _DummyTelemetry:
    def __init__(self):
        self.phases = []

    def set_phase(self, phase: str) -> None:
        self.phases.append(phase)

    def summarize(self, phase_prefix=None):
        return {"backend": "none", "samples": 0}


class BatchedServingBenchmarkTests(unittest.TestCase):
    def test_resolve_suites(self):
        self.assertEqual(
            bsb.resolve_suites("all", False),
            ["parity", "scaling", "late_admission", "early_dropout"],
        )
        self.assertEqual(
            bsb.resolve_suites("all", True),
            ["parity", "scaling", "late_admission", "early_dropout", "opencode_stress"],
        )
        self.assertEqual(
            bsb.resolve_suites("full", False),
            ["parity", "scaling", "late_admission", "early_dropout", "opencode_stress"],
        )
        self.assertEqual(
            bsb.resolve_suites("opencode_stress,parity,opencode_stress", False),
            ["opencode_stress", "parity"],
        )
        with self.assertRaises(ValueError):
            bsb.resolve_suites("parity,unknown_suite", False)

    def test_resolve_opencode_binary_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "no-such-opencode"
            with self.assertRaises(FileNotFoundError):
                bsb.resolve_opencode_binary(missing)

            present = Path(td) / "opencode"
            present.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            present.chmod(0o755)
            self.assertEqual(bsb.resolve_opencode_binary(present), present)

    def test_compute_opencode_exchange_overlap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for idx in range(3):
                (root / f"session-{idx:04d}-webapp").mkdir()
            # s0: [10, 20], s1: [12, 25], s2: [15, 18]
            # Multi-session overlap (>=2 sessions): [12, 20] = 8.0s; peak sessions = 3 on [15, 18].
            # Touching boundary s0:[25, 30] meets s1's end at 25 -> must add 0 overlap.
            (root / "session-0000-webapp" / "exchange-0000.json").write_text(
                json.dumps({"started": 10.0, "elapsed_seconds": 10.0}), encoding="utf-8"
            )
            (root / "session-0000-webapp" / "exchange-0001.json").write_text(
                json.dumps({"started": 25.0, "elapsed_seconds": 5.0}), encoding="utf-8"
            )
            (root / "session-0001-webapp" / "exchange-0000.json").write_text(
                json.dumps({"started": 12.0, "elapsed_seconds": 13.0}), encoding="utf-8"
            )
            (root / "session-0002-webapp" / "exchange-0000.json").write_text(
                json.dumps({"started": 15.0, "elapsed_seconds": 3.0}), encoding="utf-8"
            )
            ov = bsb.compute_opencode_exchange_overlap(root)
            self.assertEqual(ov["total_exchanges"], 4)
            self.assertEqual(ov["sessions_with_exchanges"], 3)
            self.assertEqual(ov["peak_concurrent_exchanges"], 3)
            self.assertEqual(ov["peak_concurrent_sessions"], 3)
            self.assertAlmostEqual(ov["multi_session_overlap_seconds"], 8.0, places=5)

    def _run_stubbed_opencode(
        self,
        *,
        gate: str = "stress",
        gate_passed: bool = True,
        rc: int = 0,
        active_after: int = 0,
        healthy_after: bool = True,
    ):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_bin = root / "opencode"
            fake_bin.write_text("#!/bin/sh\necho 1.18.34-llaminar.1\n", encoding="utf-8")
            fake_bin.chmod(0o755)
            out_dir = root / "oc_out"

            args = bsb.parse_args(
                [
                    "--base-url",
                    "http://127.0.0.1:8080",
                    "--parallel",
                    "8",
                    "--context-length",
                    "65536",
                    "--suites",
                    "opencode_stress",
                    "--opencode",
                    str(fake_bin),
                    "--opencode-sessions",
                    "4",
                    "--opencode-concurrency",
                    "4",
                    "--opencode-phases",
                    "5",
                    "--opencode-gate",
                    gate,
                    "--opencode-reply-reserve-tokens",
                    "8192",
                    "--opencode-session-timeout",
                    "600",
                    "--opencode-output-dir",
                    str(out_dir),
                ]
            )
            captured_cmds = []

            with _StubServer(active_after=active_after, healthy_after=healthy_after) as srv:
                def fake_run(cmd):
                    captured_cmds.append(list(cmd))
                    srv.phase = "after"
                    target = Path(cmd[cmd.index("--output") + 1])
                    target.mkdir(parents=True, exist_ok=True)
                    results = []
                    for i in range(4):
                        sdir = target / f"session-{i:04d}-webapp"
                        sdir.mkdir(parents=True, exist_ok=True)
                        (sdir / "exchange-0000.json").write_text(
                            json.dumps({"started": 100.0 + i * 2.0, "elapsed_seconds": 10.0}),
                            encoding="utf-8",
                        )
                        results.append(
                            {
                                "ordinal": i,
                                "case": "webapp",
                                "elapsed_seconds": 45.5,
                                "tool_attempts": 25,
                                "tool_errors": 1 if i == 0 else 0,
                                "protocol_passed": True,
                                "task_passed": True,
                                "protocol_errors": [],
                                "timed_out": False,
                                "webapp_acceptance": {"passed": True, "errors": []},
                                "phase_progress": {
                                    "expected": 5,
                                    "completed": 5,
                                    "passed": True,
                                    "phases": [{"phase": p, "exchanges": 3} for p in range(5)],
                                },
                            }
                        )
                    doc = {
                        "schema": 2,
                        "complete": True,
                        "opencode_version": "1.18.34-llaminar.1",
                        "gate": gate,
                        "gate_passed": gate_passed,
                        "protocol_passed": True,
                        "task_passed": True,
                        "coverage_passed": True,
                        "results": results,
                    }
                    if gate == "stress":
                        doc["stress_policy"] = {
                            "passed": gate_passed,
                            "protocol_passed": True,
                            "phases_complete": True,
                            "tool_attempts": 100,
                            "tool_errors": 1,
                            "tool_error_rate": 0.01,
                            "tool_error_rate_passed": True,
                        }
                    (target / "stress.json").write_text(json.dumps(doc), encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, rc)

                with mock.patch.object(bsb.subprocess, "run", side_effect=fake_run):
                    res = bsb.run_opencode_stress_test(
                        "127.0.0.1",
                        srv.port,
                        "DeepSeek-V4",
                        8,
                        65536,
                        args,
                        _DummyTelemetry(),
                        drain_timeout_s=0.1,
                    )
            return res, captured_cmds[0]

    def test_opencode_stress_reads_stress_policy_and_forwards_flags(self):
        res, cmd = self._run_stubbed_opencode(gate="stress", gate_passed=True, rc=0)
        self.assertTrue(res["passed"])
        self.assertEqual(res["opencode_version"], "1.18.34-llaminar.1")
        self.assertEqual(res["tool_attempts"], 100)
        self.assertEqual(res["tool_errors"], 1)
        self.assertAlmostEqual(res["tool_error_rate"], 0.01, places=6)
        self.assertTrue(res["phases_complete"])
        self.assertTrue(res["coverage_passed"])
        self.assertEqual(res["overlap"]["peak_concurrent_sessions"], 4)
        self.assertGreater(res["overlap"]["multi_session_overlap_seconds"], 0.0)
        self.assertEqual(res["server_stats_delta"]["requests"], 32)
        self.assertEqual(res["server_stats_delta"]["cached_tokens"], 9000)
        self.assertEqual(res["post_active_requests"], 0)
        self.assertIn("--reply-reserve-tokens", cmd)
        self.assertIn("8192", cmd)
        self.assertIn("--session-timeout", cmd)
        self.assertIn("600.0", cmd)
        self.assertIn("--iterations", cmd)
        self.assertIn("--concurrency", cmd)

        # Verify summary formatting executes cleanly
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            bsb.print_summary(
                {
                    "meta": {"model_id": "DeepSeek-V4", "parallel": 8, "suites": ["opencode_stress"]},
                    "opencode_stress": res,
                    "overall_passed": True,
                }
            )
        rendered = buf.getvalue()
        self.assertIn("[5] MULTI-SESSION OPENCODE STRESS (1.18.34-llaminar.1): PASS", rendered)
        self.assertIn("tools=100 err=1 [1.00%]", rendered)

    def test_opencode_stress_protocol_gate_fallback_aggregation(self):
        res, _ = self._run_stubbed_opencode(gate="protocol", gate_passed=True, rc=0)
        self.assertTrue(res["passed"])
        self.assertEqual(res["tool_attempts"], 100)
        self.assertEqual(res["tool_errors"], 1)
        self.assertAlmostEqual(res["tool_error_rate"], 0.01, places=6)
        self.assertTrue(res["phases_complete"])

    def test_opencode_stress_fails_closed_on_leaked_seats_or_unhealthy_server(self):
        leaked, _ = self._run_stubbed_opencode(active_after=2)
        self.assertFalse(leaked["passed"])
        self.assertEqual(leaked["post_active_requests"], 2)

        unhealthy, _ = self._run_stubbed_opencode(healthy_after=False)
        self.assertFalse(unhealthy["passed"])
        self.assertFalse(unhealthy["post_health_ok"])

        failed_gate, _ = self._run_stubbed_opencode(gate_passed=False, rc=1)
        self.assertFalse(failed_gate["passed"])


if __name__ == "__main__":
    unittest.main()
