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
                            "object": "llaminar.stats",
                            "schema_version": 1,
                            "requests": {"active": 0, "completed": 10},
                            "tokens": {"prompt": 1000, "completion": 500},
                            "prefix_cache": {"lookups": 10, "full_hits": 2, "partial_hits": 4, "misses": 4, "bypassed": 0, "requested_tokens": 1000, "matched_tokens": 200},
                            "mtp": {"draft_tokens": 400, "accepted_tokens": 250},
                        }
                    else:
                        body = {
                            "object": "llaminar.stats",
                            "schema_version": 1,
                            "requests": {"active": owner.active_after, "completed": 42},
                            "tokens": {"prompt": 15000, "completion": 6500},
                            "prefix_cache": {"lookups": 42, "full_hits": 12, "partial_hits": 24, "misses": 6, "bypassed": 0, "requested_tokens": 15000, "matched_tokens": 9200},
                            "mtp": {"draft_tokens": 6000, "accepted_tokens": 4250},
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
            ["parity", "scaling", "late_admission", "early_dropout", "tool_prefix_cache"],
        )
        self.assertEqual(
            bsb.resolve_suites("all", True),
            ["parity", "scaling", "late_admission", "early_dropout", "tool_prefix_cache", "opencode_stress"],
        )
        self.assertEqual(
            bsb.resolve_suites("full", False),
            ["parity", "scaling", "late_admission", "early_dropout", "tool_prefix_cache", "opencode_stress"],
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
        self.assertIn("[6] MULTI-SESSION OPENCODE STRESS (1.18.34-llaminar.1): PASS", rendered)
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

    def test_vllm_prometheus_metrics_and_flavor_detection(self):
        prom_sample = """
# HELP vllm:num_requests_running Number of requests currently running on GPU.
vllm:num_requests_running{model_name="Qwen4"} 2.0
vllm:request_success_total{finished_reason="stop"} 15
vllm:request_success_total{finished_reason="length"} 5
vllm:prompt_tokens_total{model_name="Qwen4"} 12000
vllm:generation_tokens_total{model_name="Qwen4"} 4000
vllm:prefix_cache_queries_total{model_name="Qwen4"} 12000
vllm:prefix_cache_hits_total{model_name="Qwen4"} 9000
vllm:spec_decode_num_draft_tokens_total{model_name="Qwen4"} 3000
vllm:spec_decode_num_accepted_tokens_total{model_name="Qwen4"} 2100
vllm:kv_cache_usage_perc{model_name="Qwen4"} 0.425
"""
        parsed = bsb.parse_prometheus_text(prom_sample)
        self.assertEqual(parsed["vllm:request_success_total"], 20.0)
        self.assertEqual(parsed["vllm:prefix_cache_hits_total"], 9000.0)

        class VllmHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/metrics":
                    data = prom_sample.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), VllmHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            flavor = bsb.detect_server_flavor("127.0.0.1", srv.server_port)
            self.assertEqual(flavor, "vllm")
            snap = bsb.fetch_server_metrics_snapshot("127.0.0.1", srv.server_port, flavor)
            self.assertEqual(snap["requests_active"], 2)
            self.assertEqual(snap["requests_completed"], 20)
            self.assertEqual(snap["prefix_cache_hits"], 9000)
            self.assertEqual(snap["spec_accepted_tokens"], 2100)
            self.assertAlmostEqual(snap["kv_cache_usage_pct"], 42.5, places=2)
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_analyze_opencode_efficiency_cross_seat_wire_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for s in range(2):
                sdir = root / f"session-{s:04d}-webapp"
                sdir.mkdir()
                # Exchange 0: cold first turn (2000 prompt, 0 cached)
                sse0 = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"write","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
                    'data: {"choices":[],"usage":{"prompt_tokens":2000,"completion_tokens":120,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
                    "data: [DONE]\n\n"
                )
                # Exchange 1: continuation turn (3000 prompt, 2400 cached -> 80% hit!)
                sse1 = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_2","function":{"name":"read","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
                    'data: {"choices":[],"usage":{"prompt_tokens":3000,"completion_tokens":80,"prompt_tokens_details":{"cached_tokens":2400}}}\n\n'
                    "data: [DONE]\n\n"
                )
                (sdir / "exchange-0000.json").write_text(
                    json.dumps({"started": 10.0, "elapsed_seconds": 2.0, "response": {"body": sse0}}), encoding="utf-8"
                )
                (sdir / "exchange-0001.json").write_text(
                    json.dumps({"started": 12.5, "elapsed_seconds": 1.0, "response": {"body": sse1}}), encoding="utf-8"
                )
            eff = bsb.analyze_opencode_efficiency(root, wall_s=10.0)
            self.assertAlmostEqual(eff["prefix_cache"]["continuation_cache_hit_rate"], 0.80, places=4)
            self.assertEqual(eff["prefix_cache"]["min_session_continuation_hit_rate"], 0.80)
            self.assertEqual(eff["tool_efficiency"]["total_tool_calls_emitted"], 4)
            self.assertAlmostEqual(eff["tool_efficiency"]["tool_calls_per_minute"], 24.0, places=2)
            self.assertAlmostEqual(eff["tool_efficiency"]["agg_output_tok_s"], 40.0, places=2)

    def _run_tool_prefix_stub(self, *, merged_cache_mode: str = "full", seat1_thrash: bool = False):
        import asyncio

        call_counter = [0]

        class ToolSseHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/stats":
                    body = {
                        "object": "llaminar.stats",
                        "schema_version": 1,
                        "requests": {"active": 0, "completed": call_counter[0]},
                        "tokens": {"prompt": call_counter[0] * 1000, "completion": call_counter[0] * 32},
                        "prefix_cache": {"lookups": call_counter[0], "requested_tokens": call_counter[0] * 1000, "matched_tokens": call_counter[0] * 600},
                        "mtp": {"draft_tokens": 0, "accepted_tokens": 0},
                    }
                    data = json.dumps(body).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                msgs = req.get("messages") or []
                call_counter[0] += 1
                n_msgs = len(msgs)
                user_text = msgs[1]["content"] if len(msgs) > 1 else ""
                is_probe = "Seat 101" in user_text
                is_seat1 = "Seat 1 " in user_text
                # Count tool result messages to track step index identically in interleaved & merged modes.
                tool_results = sum(1 for m in msgs if m.get("role") == "tool")
                has_merged = any(
                    m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) >= 2
                    for m in msgs
                )
                base_prompt = 1950
                step_delta = 700
                prompt_tok = base_prompt + tool_results * step_delta
                prev_prompt = base_prompt + max(0, tool_results - 1) * step_delta
                if is_probe:
                    cached_tok = 1500
                elif tool_results == 0:
                    cached_tok = 0
                elif has_merged and merged_cache_mode == "none":
                    cached_tok = 0
                elif has_merged and merged_cache_mode == "frozen_prefix":
                    # Realistic PR #150 failure: static system+user stays cached (>50% total),
                    # but merged tool steps add ZERO incremental cached tokens (0% step_inc!).
                    cached_tok = base_prompt
                elif seat1_thrash and is_seat1:
                    cached_tok = 0
                else:
                    cached_tok = prev_prompt

                cid = f"call_{call_counter[0]:016x}_0"
                chunks = [
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": cid,
                                            "type": "function",
                                            "function": {"name": "read_file", "arguments": '{"path":'},
                                        }
                                    ]
                                },
                                "finish_reason": None,
                            }
                        ]
                    },
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"arguments": '"src/a.py"}'},
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tok,
                            "completion_tokens": 24,
                            "prompt_tokens_details": {"cached_tokens": cached_tok},
                        },
                    },
                ]
                sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                raw = sse.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), ToolSseHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            args = bsb.parse_args(
                [
                    "--base-url",
                    f"http://127.0.0.1:{srv.server_port}",
                    "--parallel",
                    "2",
                    "--suites",
                    "tool_prefix_cache",
                    "--tool-prefix-seats",
                    "2",
                    "--tool-prefix-steps",
                    "4",
                ]
            )
            return asyncio.run(
                bsb.run_tool_prefix_cache_suite(
                    "127.0.0.1", srv.server_port, "test-model", 2, args, _DummyTelemetry(), server_flavor="llaminar"
                )
            )
        finally:
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_tool_prefix_cache_passes_and_catches_pr150_and_thrashing(self):
        ok = self._run_tool_prefix_stub(merged_cache_mode="full")
        self.assertTrue(ok["passed"], ok["failures"])
        self.assertTrue(ok["merged_prefix_cache_preserved"])
        self.assertGreaterEqual(ok["interleaved_continuation_hit_rate"], 0.70)
        self.assertGreaterEqual(ok["merged_continuation_hit_rate"], 0.70)
        self.assertEqual(ok["interleaved_incremental_step_cache_rate"], 1.0)
        self.assertEqual(ok["merged_incremental_step_cache_rate"], 1.0)
        self.assertGreaterEqual(ok["shared_prefix_hit_rate"], 0.70)
        self.assertEqual(ok["merged"]["step_scoped_id_rate"], 1.0)

        # Case 1: full miss on merged steps
        pr150_zero = self._run_tool_prefix_stub(merged_cache_mode="none")
        self.assertFalse(pr150_zero["passed"])
        self.assertFalse(pr150_zero["merged_prefix_cache_preserved"])
        self.assertEqual(pr150_zero["merged_incremental_step_cache_rate"], 0.0)
        self.assertTrue(any("PR #150 pattern" in f for f in pr150_zero["failures"]), pr150_zero["failures"])

        # Case 2: realistic Qwen4/PR #150 pattern where static system+user prefix stays cached (>50% total)
        # while merged tool turns add 0 incremental cached tokens!
        pr150_frozen = self._run_tool_prefix_stub(merged_cache_mode="frozen_prefix")
        self.assertGreater(pr150_frozen["merged_continuation_hit_rate"], 0.50)
        self.assertEqual(pr150_frozen["merged_incremental_step_cache_rate"], 0.0)
        self.assertFalse(pr150_frozen["passed"])
        self.assertFalse(pr150_frozen["merged_prefix_cache_preserved"])
        self.assertTrue(any("PR #150 pattern" in f for f in pr150_frozen["failures"]), pr150_frozen["failures"])

        thrash = self._run_tool_prefix_stub(merged_cache_mode="full", seat1_thrash=True)
        self.assertFalse(thrash["passed"])
        self.assertTrue(any("cross-seat prefix-cache thrashing" in f for f in thrash["failures"]), thrash["failures"])

    def test_parse_args_accepts_dash_prefixed_extra_args(self):
        args = bsb.parse_args(
            [
                "--binary",
                "/tmp/llaminar2",
                "--model",
                "/tmp/model.gguf",
                "--server-extra-args",
                "--kv-cache-precision q8_1 --ngram-storage mmap",
                "--mtp-extra-args",
                "--mtp",
                "--no-mtp-extra-args",
                "--prefix-cache",
                "--tool-prefix-max-tokens",
                "1024",
            ]
        )
        self.assertEqual(args.server_extra_args, "--kv-cache-precision q8_1 --ngram-storage mmap")
        self.assertEqual(args.mtp_extra_args, "--mtp")
        self.assertEqual(args.no_mtp_extra_args, "--prefix-cache")
        self.assertEqual(args.tool_prefix_max_tokens, 1024)

    def test_compare_reports_vllm_vs_llaminar(self):
        with tempfile.TemporaryDirectory() as td:
            p_base = Path(td) / "vllm.json"
            p_cand = Path(td) / "llaminar.json"
            base_doc = {
                "meta": {"backend_label": "vllm", "model_id": "Qwen4"},
                "scaling": {
                    "primary": {
                        "rows": [
                            {
                                "wave": "cold",
                                "batch_size": 4,
                                "agg_output_tok_s": 100.0,
                                "ttft_ms": {"p50": 150.0},
                                "tpot_ms": {"p50": 40.0},
                                "itl_ms": {"p99": 55.0},
                                "goodput_req_s": 0.80,
                            }
                        ]
                    }
                },
                "tool_prefix_cache": {
                    "interleaved_continuation_hit_rate": 0.72,
                    "merged_continuation_hit_rate": 0.10,
                    "shared_prefix_hit_rate": 0.75,
                },
            }
            cand_doc = {
                "meta": {"backend_label": "llaminar", "model_id": "Qwen4"},
                "scaling": {
                    "mtp": {
                        "rows": [
                            {
                                "wave": "cold",
                                "batch_size": 4,
                                "agg_output_tok_s": 160.0,
                                "ttft_ms": {"p50": 120.0},
                                "tpot_ms": {"p50": 25.0},
                                "itl_ms": {"p99": 34.0},
                                "goodput_req_s": 1.25,
                            }
                        ]
                    }
                },
                "tool_prefix_cache": {
                    "interleaved_continuation_hit_rate": 0.81,
                    "merged_continuation_hit_rate": 0.79,
                    "shared_prefix_hit_rate": 0.84,
                },
            }
            p_base.write_text(json.dumps(base_doc), encoding="utf-8")
            p_cand.write_text(json.dumps(cand_doc), encoding="utf-8")
            buf = io.StringIO()
            with mock.patch.object(sys, "stdout", buf):
                cmp_res = bsb.compare_reports(p_base, p_cand)
            self.assertEqual(cmp_res["scaling"][0]["output_speedup"], 1.6)
            self.assertIn("CROSS-ENGINE BATCHED SERVING COMPARISON: vllm (baseline) vs llaminar (candidate)", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
