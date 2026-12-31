#!/usr/bin/env python3
"""Canonical Batched Serving Performance, Parity & Lifecycle Validation Suite for Llaminar V2.

Model- and backend-agnostic harness exercising a live ``llaminar2 serve`` HTTP/SSE server
(CUDA, ROCm, CPU; single-device, TP, PP, or hybrid GPU+CPU; embedded MTP or external
``--mtp-model`` DSpark/NextN; managed server lifecycle or external ``--base-url``).

Suites (selectable via ``--suites``):
  1. parity         Exact raw token-ID parity (``return_token_ids=true``) across >=384
                    generated tokens for solo vs batched and no-MTP vs MTP, covering both
                    greedy (temperature=0) and seeded stochastic sampling.
  2. scaling        vLLM-standard continuous-batching scaling sweep across batch sizes
                    (TTFT, ITL p50/p95/p99, TPOT, aggregate/per-client decode tok/s,
                    prefill tok/s, E2E latency, goodput SLOs, MTP speedup vs no-MTP,
                    server /stats deltas, and optional GPU telemetry).
  3. late_admission Dynamic mid-batch admission while a base batch is actively decoding:
                    proves non-blocking overlap (late first token arrives before base
                    completes), measures prefill-induced ITL transition jitter on active
                    decoders, and checks exact output parity for both base and late clients.
  4. early_dropout  Mid-batch abrupt client disconnect (TCP SO_LINGER hard RST) on half
                    the seats, followed by immediate replacement admission into reclaimed
                    seats: verifies zero survivor corruption, exact replacement parity,
                    reclamation latency, and clean post-test /health + /stats idle state.
  5. opencode_stress Live multi-session coding-agent stress using the qualified OpenCode
                    CLI (via ``tests/v2/e2e/server/opencode_tool_stress.py``) with
                    concurrent multi-phase sessions against the continuous-batched server:
                    verifies end-to-end tool-calling protocol integrity, <5% model tool
                    errors, exact cross-session overlap, VRAM/health stability, and zero
                    leaked active seats.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request


# ---------------------------------------------------------------------------
# Long-form, multi-domain prompts engineered to sustain >= 384-token outputs
# without premature EOS on any instruction-tuned or reasoning LLM.
# ---------------------------------------------------------------------------
DEFAULT_PARITY_PROMPTS: Tuple[Tuple[str, str], ...] = (
    (
        "narrative",
        "Write an extraordinarily detailed, multi-chapter short story of at least 900 words "
        "about a solitary lighthouse keeper on a remote North Atlantic island who discovers a "
        "brass cylinder washed ashore after a winter storm. Describe the weather, the lighthouse "
        "mechanism, the encoded chart inside the cylinder, and every step of the keeper's "
        "investigation in rich prose without summarizing or ending early.",
    ),
    (
        "systems",
        "Write a comprehensive technical design specification of at least 900 words explaining "
        "how a paged KV-cache continuous-batching LLM inference engine handles prefix-cache "
        "sharing, copy-on-write page allocation, dynamic speculative decoding acceptance, "
        "mid-batch request admission, and abrupt client cancellation. Include numbered sections, "
        "invariants, failure modes, and data structure layouts in full detail.",
    ),
    (
        "code",
        "Implement a complete, self-contained Python 3 library (at least 180 lines of code plus "
        "detailed docstrings and unit tests) for an in-memory B+ tree index supporting insert, "
        "delete, point lookup, range scan, node split, node merge, and structural invariant "
        "verification. Provide the full implementation without placeholders or ellipses.",
    ),
    (
        "reasoning",
        "Work through five distinct combinatorics and graph theory problems step by step, "
        "proving each result rigorously in full detail (at least 900 words total): "
        "(1) Cayley's formula via Prüfer codes, (2) Hall's Marriage Theorem, "
        "(3) the inclusion-exclusion formula for derangements, (4) Turán's theorem for "
        "triangle-free graphs (Mantel's theorem), and (5) Euler's planar graph formula.",
    ),
)


def make_scaling_prompt(index: int, target_words: int = 96, shared_prefix: str = "") -> str:
    """Build a unique cold prompt (or shared-prefix prompt) sustaining long generation."""
    topics = (
        "distributed consensus protocols and Raft log replication",
        "GPU warp-level matrix multiplication and shared-memory bank conflicts",
        "lock-free ring buffers and memory ordering semantics in C++20",
        "adaptive speculative decoding and Kaplan-Meier survival estimation",
        "oceanic thermohaline circulation and deep-water formation",
        "high-precision orbital mechanics and symplectic integrators",
        "compilers, SSA form construction, and register allocation via graph coloring",
        "sparse mixture-of-experts load balancing across multi-GPU fabrics",
        "modern cryptography, lattice-based key encapsulation, and side-channel defenses",
        "storage engines, LSM-tree compaction strategies, and write amplification",
        "aerodynamics of transonic airfoils and boundary-layer separation",
        "real-time audio DSP, polyphase filter banks, and low-latency scheduling",
    )
    topic = topics[index % len(topics)]
    filler = (
        f"[Session #{index:04d} | Track {index * 17 + 3}] "
        f"Provide an exhaustive, deeply technical explanation of {topic}. "
        "Cover mathematical foundations, concrete algorithms, edge cases, performance "
        "trade-offs, and practical engineering pitfalls across at least 800 words. "
    )
    if shared_prefix:
        return shared_prefix + "\n\n" + filler
    # Pad uniquely to approximate target_words so cold prompts have realistic prefill length.
    words = filler.split()
    step = 0
    while len(words) < target_words:
        words.extend(
            f"Section {step + 1} (req-{index}-{step}): analyze quantitative bottlenecks, "
            f"memory bandwidth bounds, and invariance properties for variant {index * 31 + step}.".split()
        )
        step += 1
    return " ".join(words[:target_words])


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def summarize_dist(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 3),
        "p50": round(percentile(values, 50), 3),
        "p95": round(percentile(values, 95), 3),
        "p99": round(percentile(values, 99), 3),
        "max": round(max(values), 3),
    }


def first_token_diff(expected: Sequence[int], actual: Sequence[int]) -> Optional[Dict[str, Any]]:
    limit = min(len(expected), len(actual))
    for i in range(limit):
        if expected[i] != actual[i]:
            return {
                "index": i,
                "expected_token": expected[i],
                "actual_token": actual[i],
                "expected_len": len(expected),
                "actual_len": len(actual),
            }
    if len(expected) != len(actual):
        return {
            "index": limit,
            "expected_token": expected[limit] if limit < len(expected) else None,
            "actual_token": actual[limit] if limit < len(actual) else None,
            "expected_len": len(expected),
            "actual_len": len(actual),
        }
    return None


def first_text_diff(expected: str, actual: str) -> Optional[Dict[str, Any]]:
    if expected == actual:
        return None
    limit = min(len(expected), len(actual))
    pos = next((i for i in range(limit) if expected[i] != actual[i]), limit)
    return {
        "char_offset": pos,
        "expected_len": len(expected),
        "actual_len": len(actual),
        "expected_snippet": expected[max(0, pos - 24):pos + 40],
        "actual_snippet": actual[max(0, pos - 24):pos + 40],
    }


# ---------------------------------------------------------------------------
# Backend-agnostic Hardware Telemetry Sampler (CUDA nvidia-smi / ROCm rocm-smi)
# ---------------------------------------------------------------------------
class HardwareTelemetrySampler:
    def __init__(self, interval_s: float = 0.25):
        self.interval_s = interval_s
        self.backend = self._detect_backend()
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._phase = "init"

    @staticmethod
    def _detect_backend() -> str:
        for tool, name in (("nvidia-smi", "cuda"), ("rocm-smi", "rocm")):
            try:
                rc = subprocess.run([tool, "--help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2.0).returncode
                if rc == 0:
                    return name
            except Exception:
                pass
        return "none"

    def set_phase(self, phase: str) -> None:
        self._phase = phase

    def start(self) -> None:
        if self.backend == "none":
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)

    def _poll_cuda(self) -> Optional[Dict[str, Any]]:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,clocks.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        lines = [l for l in out.splitlines() if l.strip()]
        if not lines:
            return None
        used = total = util_g = util_m = power = sm_clk = 0.0
        for line in lines:
            p = [x.strip() for x in line.split(",")]
            if len(p) < 6:
                continue
            used += float(p[0])
            total += float(p[1])
            util_g += float(p[2])
            util_m += float(p[3])
            power += float(p[4]) if p[4] not in ("N/A", "[N/A]") else 0.0
            sm_clk += float(p[5]) if p[5] not in ("N/A", "[N/A]") else 0.0
        n = float(len(lines))
        return {
            "t": time.monotonic(),
            "phase": self._phase,
            "gpu_count": len(lines),
            "vram_used_mib": used,
            "vram_total_mib": total,
            "util_gpu_pct": util_g / n,
            "util_mem_pct": util_m / n,
            "power_w": power,
            "clock_sm_mhz": sm_clk / n,
        }

    def _poll_rocm(self) -> Optional[Dict[str, Any]]:
        out = subprocess.check_output(
            ["rocm-smi", "--showuse", "--showmeminfo", "vram", "--json"],
            text=True,
            timeout=2.0,
        )
        data = json.loads(out)
        used = total = util = 0.0
        n = 0
        for k, v in data.items():
            if not k.startswith("card") or not isinstance(v, dict):
                continue
            n += 1
            for key, val in v.items():
                kl = key.lower()
                if "vram total used" in kl:
                    used += float(val) / (1024.0 * 1024.0)
                elif "vram total memory" in kl:
                    total += float(val) / (1024.0 * 1024.0)
                elif "gpu use" in kl:
                    util += float(str(val).replace("%", "").strip())
        if not n:
            return None
        return {
            "t": time.monotonic(),
            "phase": self._phase,
            "gpu_count": n,
            "vram_used_mib": used,
            "vram_total_mib": total,
            "util_gpu_pct": util / float(n),
            "util_mem_pct": 0.0,
            "power_w": 0.0,
            "clock_sm_mhz": 0.0,
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sample = self._poll_cuda() if self.backend == "cuda" else self._poll_rocm()
                if sample:
                    self.samples.append(sample)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summarize(self, phase_prefix: Optional[str] = None) -> Dict[str, Any]:
        rows = [s for s in self.samples if phase_prefix is None or s["phase"].startswith(phase_prefix)]
        if not rows:
            return {"backend": self.backend, "samples": 0}
        return {
            "backend": self.backend,
            "samples": len(rows),
            "gpu_count": rows[0]["gpu_count"],
            "vram_min_mib": round(min(r["vram_used_mib"] for r in rows), 1),
            "vram_max_mib": round(max(r["vram_used_mib"] for r in rows), 1),
            "vram_total_mib": round(rows[0]["vram_total_mib"], 1),
            "util_gpu_mean_pct": round(statistics.mean(r["util_gpu_pct"] for r in rows), 1),
            "util_gpu_max_pct": round(max(r["util_gpu_pct"] for r in rows), 1),
            "util_mem_mean_pct": round(statistics.mean(r["util_mem_pct"] for r in rows), 1),
            "power_mean_w": round(statistics.mean(r["power_w"] for r in rows), 1),
            "clock_sm_mean_mhz": round(statistics.mean(r["clock_sm_mhz"] for r in rows), 0),
        }


# ---------------------------------------------------------------------------
# HTTP / SSE Client Primitives
# ---------------------------------------------------------------------------
@dataclass
class CompletionResult:
    req_id: str
    ok: bool = False
    aborted_intentionally: bool = False
    error: str = ""
    submit_t: float = 0.0
    first_tok_t: float = 0.0
    finish_t: float = 0.0
    ttft_s: float = 0.0
    total_s: float = 0.0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    chunk_count: int = 0
    itls_ms: List[float] = field(default_factory=list)
    token_times: List[float] = field(default_factory=list)
    text: str = ""
    finish_reason: str = ""
    prompt_token_ids: List[int] = field(default_factory=list)
    completion_token_ids: List[int] = field(default_factory=list)
    runtime_summary: Dict[str, Any] = field(default_factory=dict)


def parse_base_url(base_url: str) -> Tuple[str, int]:
    u = base_url.strip()
    if u.startswith("http://"):
        u = u[len("http://"):]
    elif u.startswith("https://"):
        raise ValueError("https:// is not supported by the raw asyncio SSE client; use http://")
    u = u.rstrip("/")
    if ":" in u:
        host, port_s = u.rsplit(":", 1)
        return host, int(port_s)
    return u, 80


def http_json(host: str, port: int, path: str, method: str = "GET", body: Optional[Dict[str, Any]] = None, timeout: float = 30.0) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"http://{host}:{port}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def discover_model_id(host: str, port: int) -> str:
    try:
        models = http_json(host, port, "/v1/models", timeout=10.0)
        items = models.get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    except Exception:
        pass
    return "default"


def reset_server_stats(host: str, port: int) -> None:
    try:
        http_json(host, port, "/stats", method="PUT", body={}, timeout=10.0)
    except Exception:
        pass


def fetch_server_stats(host: str, port: int) -> Dict[str, Any]:
    try:
        return http_json(host, port, "/stats", method="GET", timeout=10.0)
    except Exception:
        return {}


async def non_stream_chat_request(
    host: str,
    port: int,
    model_id: str,
    req_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    seed: Optional[int] = None,
    return_token_ids: bool = True,
    return_runtime_summary: bool = True,
    timeout_s: float = 600.0,
) -> CompletionResult:
    """Send a non-streaming /v1/chat/completions request returning exact token IDs and runtime summary."""
    res = CompletionResult(req_id=req_id)
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "return_token_ids": return_token_ids,
        "return_runtime_summary": return_runtime_summary,
    }
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed

    def _blocking() -> Dict[str, Any]:
        return http_json(host, port, "/v1/chat/completions", method="POST", body=body, timeout=timeout_s)

    res.submit_t = time.monotonic()
    try:
        data = await asyncio.to_thread(_blocking)
        res.finish_t = time.monotonic()
        res.total_s = res.finish_t - res.submit_t
        choices = data.get("choices") or []
        if not choices:
            res.error = "missing choices in response"
            return res
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        res.text = (reasoning + "\n" + content) if (reasoning and content) else (reasoning or content)
        res.finish_reason = str(choices[0].get("finish_reason") or "")
        usage = data.get("usage") or {}
        res.prompt_tokens = int(usage.get("prompt_tokens") or 0)
        res.completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        res.cached_tokens = int(details.get("cached_tokens") or 0)
        tids = data.get("token_ids") or {}
        res.prompt_token_ids = [int(x) for x in (tids.get("prompt") or [])]
        res.completion_token_ids = [int(x) for x in (tids.get("completion") or [])]
        res.runtime_summary = data.get("runtime_summary") or {}
        res.ok = True
        return res
    except Exception as exc:
        res.finish_t = time.monotonic()
        res.total_s = res.finish_t - res.submit_t
        res.error = str(exc)
        return res


async def stream_chat_request(
    host: str,
    port: int,
    model_id: str,
    req_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    seed: Optional[int] = None,
    abort_after_chunks: Optional[int] = None,
    hard_rst: bool = True,
    timeout_s: float = 600.0,
) -> CompletionResult:
    """Send a streaming SSE /v1/chat/completions request with exact chunk timing and optional TCP RST."""
    res = CompletionResult(req_id=req_id)
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        body["top_p"] = top_p
    if seed is not None:
        body["seed"] = seed

    payload = json.dumps(body).encode("utf-8")
    http_req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + payload

    res.submit_t = time.monotonic()
    writer: Optional[asyncio.StreamWriter] = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=30.0)
        writer.write(http_req)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line or b"200" not in status_line:
            res.error = f"HTTP status: {status_line.decode('utf-8', 'replace').strip()}"
            return res

        chunked = False
        while True:
            hdr = await asyncio.wait_for(reader.readline(), timeout=30.0)
            if not hdr or hdr in (b"\r\n", b"\n"):
                break
            if b"transfer-encoding:" in hdr.lower() and b"chunked" in hdr.lower():
                chunked = True

        async def iter_sse_lines():
            if not chunked:
                while True:
                    line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                    if not line:
                        return
                    yield line
            else:
                buf = b""
                while True:
                    sz_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                    if not sz_line:
                        return
                    sz_str = sz_line.split(b";", 1)[0].strip()
                    if not sz_str:
                        continue
                    sz = int(sz_str, 16)
                    if sz == 0:
                        if buf:
                            yield buf
                        return
                    data = await asyncio.wait_for(reader.readexactly(sz), timeout=timeout_s)
                    await asyncio.wait_for(reader.readline(), timeout=30.0)  # trailing CRLF
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        yield line + b"\n"

        text_parts: List[str] = []
        reasoning_parts: List[str] = []
        prev_tok_t: Optional[float] = None

        async for raw_line in iter_sse_lines():
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                ev = json.loads(payload_str)
            except Exception:
                continue

            now = time.monotonic()
            usage = ev.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    res.prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    res.completion_tokens = int(usage["completion_tokens"])
                details = usage.get("prompt_tokens_details") or {}
                if details.get("cached_tokens") is not None:
                    res.cached_tokens = int(details["cached_tokens"])

            choices = ev.get("choices") or []
            if choices:
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    res.finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                piece = delta.get("content") or ""
                rpiece = delta.get("reasoning_content") or ""
                if piece or rpiece:
                    if piece:
                        text_parts.append(piece)
                    if rpiece:
                        reasoning_parts.append(rpiece)
                    res.chunk_count += 1
                    res.token_times.append(now)
                    if res.first_tok_t == 0.0:
                        res.first_tok_t = now
                        res.ttft_s = now - res.submit_t
                    elif prev_tok_t is not None:
                        res.itls_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now

                    if abort_after_chunks is not None and res.chunk_count >= abort_after_chunks:
                        res.aborted_intentionally = True
                        res.ok = True
                        res.finish_t = now
                        res.total_s = now - res.submit_t
                        if hard_rst:
                            sock = writer.get_extra_info("socket")
                            if sock is not None:
                                try:
                                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                                except OSError:
                                    pass
                        writer.close()
                        return res

        res.finish_t = time.monotonic()
        res.total_s = res.finish_t - res.submit_t
        content_s = "".join(text_parts)
        reason_s = "".join(reasoning_parts)
        res.text = (reason_s + "\n" + content_s) if (reason_s and content_s) else (reason_s or content_s)
        if res.completion_tokens == 0:
            res.completion_tokens = res.chunk_count
        res.ok = res.chunk_count > 0 or res.completion_tokens > 0
        if not res.ok and not res.error:
            res.error = "empty completion stream"
        return res
    except Exception as exc:
        res.finish_t = time.monotonic()
        res.total_s = res.finish_t - res.submit_t
        res.error = str(exc)
        return res
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Managed Server Lifecycle
# ---------------------------------------------------------------------------
class ManagedServer:
    def __init__(
        self,
        binary: Path,
        model: Path,
        host: str,
        port: int,
        parallel: int,
        context_length: int,
        extra_args: Sequence[str],
        log_path: Path,
        startup_timeout_s: float = 300.0,
    ):
        self.binary = binary
        self.model = model
        self.host = host
        self.port = port
        self.parallel = parallel
        self.context_length = context_length
        self.extra_args = list(extra_args)
        self.log_path = log_path
        self.startup_timeout_s = startup_timeout_s
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self._log_file = None
        self.startup_s: float = 0.0
        self.calibration_lines: List[str] = []

    def __enter__(self) -> "ManagedServer":
        cmd = [
            str(self.binary),
            "serve",
            "-m",
            str(self.model),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--parallel",
            str(self.parallel),
            "-c",
            str(self.context_length),
        ] + self.extra_args
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = open(self.log_path, "wb")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = t0 + self.startup_timeout_s
        last_err = "not ready"
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                tail = self.log_path.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"server exited early (rc={self.proc.returncode}):\n{tail}")
            try:
                health = http_json(self.host, self.port, "/health", timeout=2.0)
                if health.get("status") in ("ok", "healthy", "ready") or health.get("healthy") is True or health:
                    self.startup_s = time.monotonic() - t0
                    self._log_file.flush()
                    log_text = self.log_path.read_text(errors="replace")
                    self.calibration_lines = [
                        line.strip()
                        for line in log_text.splitlines()
                        if "Calibrated runtime step cost ledger" in line or "[Serving]" in line
                    ]
                    return self
            except Exception as exc:
                last_err = str(exc)
            time.sleep(0.5)
        self._stop()
        tail = self.log_path.read_text(errors="replace")[-2000:]
        raise RuntimeError(f"server failed to become healthy within {self.startup_timeout_s:.0f}s ({last_err}):\n{tail}")

    def _stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except OSError:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except OSError:
                    self.proc.kill()
                self.proc.wait(timeout=5.0)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop()


# ---------------------------------------------------------------------------
# Suite 1: >= 384-Token MTP vs No-MTP & Solo vs Batched Token-ID Parity
# ---------------------------------------------------------------------------
async def collect_parity_lane(
    host: str,
    port: int,
    model_id: str,
    prompts: Sequence[Tuple[str, str]],
    batch_sizes: Sequence[int],
    max_tokens: int,
    modes: Sequence[str],
    seed_base: int,
) -> Dict[str, Any]:
    """Run solo and batched non-streaming requests returning exact completion token IDs."""
    lane_out: Dict[str, Any] = {"modes": {}}
    for mode in modes:
        is_stoch = mode == "stochastic"
        temp = 0.7 if is_stoch else 0.0
        top_p = 0.95 if is_stoch else None
        mode_data: Dict[str, Any] = {"solo": {}, "batches": {}}

        # Solo (B=1) for every prompt
        for idx, (name, prompt) in enumerate(prompts):
            seed = (seed_base + idx) if is_stoch else None
            r = await non_stream_chat_request(
                host, port, model_id, f"solo_{mode}_{name}", prompt, max_tokens,
                temperature=temp, top_p=top_p, seed=seed,
                return_token_ids=True, return_runtime_summary=True,
            )
            mode_data["solo"][name] = r

        # Batched waves (B in batch_sizes, cycling across prompts with matching per-prompt seeds!)
        for b in batch_sizes:
            if b <= 1:
                continue
            tasks = []
            prompt_names = []
            for slot in range(b):
                pidx = slot % len(prompts)
                name, prompt = prompts[pidx]
                prompt_names.append(name)
                seed = (seed_base + pidx) if is_stoch else None
                tasks.append(
                    non_stream_chat_request(
                        host, port, model_id, f"b{b}_{mode}_s{slot}_{name}", prompt, max_tokens,
                        temperature=temp, top_p=top_p, seed=seed,
                        return_token_ids=True, return_runtime_summary=True,
                    )
                )
            results = await asyncio.gather(*tasks)
            mode_data["batches"][str(b)] = list(zip(prompt_names, results))

        lane_out["modes"][mode] = mode_data
    return lane_out


def evaluate_parity(
    baseline: Optional[Dict[str, Any]],
    candidate: Dict[str, Any],
    min_tokens: int,
) -> Dict[str, Any]:
    """Compare exact completion token IDs across solo/batched and baseline(no-MTP)/candidate(MTP)."""
    checks: List[Dict[str, Any]] = []
    all_passed = True

    for mode, cand_mode in candidate["modes"].items():
        base_mode = baseline["modes"][mode] if baseline is not None else None
        # Reference per prompt: solo no-MTP when available, else solo candidate.
        refs: Dict[str, CompletionResult] = {}
        for name, cand_r in cand_mode["solo"].items():
            ref_r = base_mode["solo"][name] if base_mode is not None else cand_r
            refs[name] = ref_r

            # Check request success and minimum token coverage.
            ref_len = len(ref_r.completion_token_ids)
            cand_len = len(cand_r.completion_token_ids)
            enough = ref_r.ok and cand_r.ok and ref_len >= min_tokens and cand_len >= min_tokens
            diff = first_token_diff(ref_r.completion_token_ids, cand_r.completion_token_ids) if (ref_r.ok and cand_r.ok) else {"error": ref_r.error or cand_r.error}
            passed = ref_r.ok and cand_r.ok and diff is None and enough
            if not passed:
                all_passed = False
            checks.append({
                "check": f"solo_{mode}_{name}" + ("_mtp_vs_nomtp" if base_mode else "_solo_coverage"),
                "mode": mode,
                "batch_size": 1,
                "prompt": name,
                "ref_tokens": ref_len,
                "cand_tokens": cand_len,
                "min_required_tokens": min_tokens,
                "finish_reason": cand_r.finish_reason,
                "exact_token_ids": diff is None and ref_r.ok and cand_r.ok,
                "met_min_tokens": enough,
                "passed": passed,
                "diff": diff,
                "mtp_summary": cand_r.runtime_summary.get("mtp"),
            })

        # Check batched baseline vs solo baseline (batch invariance without MTP)
        if base_mode is not None:
            for b_str, pairs in base_mode["batches"].items():
                for slot, (name, br) in enumerate(pairs):
                    ref_r = refs[name]
                    diff = first_token_diff(ref_r.completion_token_ids, br.completion_token_ids) if (ref_r.ok and br.ok) else {"error": br.error or ref_r.error}
                    enough = br.ok and len(br.completion_token_ids) >= min_tokens
                    passed = ref_r.ok and br.ok and diff is None and enough
                    if not passed:
                        all_passed = False
                    checks.append({
                        "check": f"batch{b_str}_{mode}_nomtp_slot{slot}_{name}",
                        "mode": mode,
                        "batch_size": int(b_str),
                        "prompt": name,
                        "ref_tokens": len(ref_r.completion_token_ids),
                        "cand_tokens": len(br.completion_token_ids),
                        "min_required_tokens": min_tokens,
                        "finish_reason": br.finish_reason,
                        "exact_token_ids": diff is None and ref_r.ok and br.ok,
                        "met_min_tokens": enough,
                        "passed": passed,
                        "diff": diff,
                    })

        # Check batched candidate (MTP) vs solo reference
        for b_str, pairs in cand_mode["batches"].items():
            for slot, (name, cr) in enumerate(pairs):
                ref_r = refs[name]
                diff = first_token_diff(ref_r.completion_token_ids, cr.completion_token_ids) if (ref_r.ok and cr.ok) else {"error": cr.error or ref_r.error}
                enough = cr.ok and len(cr.completion_token_ids) >= min_tokens
                passed = ref_r.ok and cr.ok and diff is None and enough
                if not passed:
                    all_passed = False
                checks.append({
                    "check": f"batch{b_str}_{mode}_mtp_slot{slot}_{name}",
                    "mode": mode,
                    "batch_size": int(b_str),
                    "prompt": name,
                    "ref_tokens": len(ref_r.completion_token_ids),
                    "cand_tokens": len(cr.completion_token_ids),
                    "min_required_tokens": min_tokens,
                    "finish_reason": cr.finish_reason,
                    "exact_token_ids": diff is None and ref_r.ok and cr.ok,
                    "met_min_tokens": enough,
                    "passed": passed,
                    "diff": diff,
                    "mtp_summary": cr.runtime_summary.get("mtp"),
                })

    return {
        "passed": all_passed,
        "total_checks": len(checks),
        "failed_checks": sum(1 for c in checks if not c["passed"]),
        "min_required_tokens": min_tokens,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Suite 2: vLLM-Standard Batch Scaling Sweep
# ---------------------------------------------------------------------------
async def run_scaling_sweep(
    host: str,
    port: int,
    model_id: str,
    lane_name: str,
    batch_sizes: Sequence[int],
    max_tokens: int,
    prompt_words: int,
    slo_ttft_ms: float,
    slo_tpot_ms: float,
    telemetry: HardwareTelemetrySampler,
    include_prefix_cache: bool = False,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    # Quick warmup request so JIT/allocator/clocks are settled.
    await stream_chat_request(host, port, model_id, f"warmup_{lane_name}", "Count from 1 to 10.", max_tokens=16, temperature=0.0)

    b1_decode_tps: Optional[float] = None
    prompt_cursor = 100
    waves: List[Tuple[str, int, str]] = [("cold", b, "") for b in batch_sizes]
    if include_prefix_cache and len(batch_sizes) >= 2:
        shared_ctx = " ".join(
            f"Shared system context paragraph {i}: continuous batching paged KV prefix reuse benchmark reference document."
            for i in range(40)
        )
        waves.append(("prefix_warm", max(batch_sizes), shared_ctx))

    for wave_kind, b, shared_prefix in waves:
        phase = f"scaling_{lane_name}_{wave_kind}_b{b}"
        telemetry.set_phase(phase)
        reset_server_stats(host, port)

        prompts = [make_scaling_prompt(prompt_cursor + i, target_words=prompt_words, shared_prefix=shared_prefix) for i in range(b)]
        prompt_cursor += b

        # For prefix_warm, prime the shared prefix once first.
        if wave_kind == "prefix_warm":
            await stream_chat_request(host, port, model_id, f"prime_{phase}", prompts[0], max_tokens=8, temperature=0.0)
            reset_server_stats(host, port)

        t0 = time.monotonic()
        results = await asyncio.gather(
            *[
                stream_chat_request(host, port, model_id, f"{phase}_r{i}", p, max_tokens=max_tokens, temperature=0.0)
                for i, p in enumerate(prompts)
            ]
        )
        wall_s = time.monotonic() - t0
        stats_after = fetch_server_stats(host, port)

        ok_res = [r for r in results if r.ok]
        total_prompt_tok = sum(r.prompt_tokens for r in ok_res)
        total_cached_tok = sum(r.cached_tokens for r in ok_res)
        total_comp_tok = sum(r.completion_tokens for r in ok_res)
        ttfts_ms = [r.ttft_s * 1000.0 for r in ok_res if r.first_tok_t > 0.0]
        all_itls_ms = [x for r in ok_res for x in r.itls_ms]
        tpots_ms = [
            ((r.finish_t - r.first_tok_t) / max(1, r.completion_tokens - 1)) * 1000.0
            for r in ok_res
            if r.first_tok_t > 0.0 and r.completion_tokens > 1
        ]
        e2e_s = [r.total_s for r in ok_res]
        per_client_tps = [
            (r.completion_tokens - 1) / max(1e-6, r.finish_t - r.first_tok_t)
            for r in ok_res
            if r.first_tok_t > 0.0 and r.completion_tokens > 1
        ]

        # Decode window spans from earliest first-token to latest finish.
        if ok_res and any(r.first_tok_t > 0.0 for r in ok_res):
            dec_span_s = max(1e-6, max(r.finish_t for r in ok_res) - min(r.first_tok_t for r in ok_res if r.first_tok_t > 0.0))
        else:
            dec_span_s = max(1e-6, wall_s)

        agg_output_tps = total_comp_tok / max(1e-6, wall_s)
        agg_decode_tps = total_comp_tok / dec_span_s
        agg_prefill_tps = total_prompt_tok / max(1e-6, max(r.ttft_s for r in ok_res)) if ok_res else 0.0
        good_count = sum(
            1
            for r in ok_res
            if r.first_tok_t > 0.0
            and (r.ttft_s * 1000.0) <= slo_ttft_ms
            and (((r.finish_t - r.first_tok_t) / max(1, r.completion_tokens - 1)) * 1000.0) <= slo_tpot_ms
        )

        if wave_kind == "cold" and b == min(batch_sizes):
            b1_decode_tps = agg_decode_tps

        rows.append({
            "lane": lane_name,
            "wave": wave_kind,
            "batch_size": b,
            "ok_requests": len(ok_res),
            "total_requests": b,
            "wall_s": round(wall_s, 3),
            "prompt_tokens": total_prompt_tok,
            "cached_tokens": total_cached_tok,
            "completion_tokens": total_comp_tok,
            "agg_output_tok_s": round(agg_output_tps, 2),
            "agg_decode_tok_s": round(agg_decode_tps, 2),
            "agg_prefill_tok_s": round(agg_prefill_tps, 2),
            "scaling_vs_b1": round(agg_decode_tps / b1_decode_tps, 2) if (b1_decode_tps and b1_decode_tps > 0.0) else 1.0,
            "per_client_tok_s_mean": round(statistics.mean(per_client_tps), 2) if per_client_tps else 0.0,
            "ttft_ms": summarize_dist(ttfts_ms),
            "itl_ms": summarize_dist(all_itls_ms),
            "tpot_ms": summarize_dist(tpots_ms),
            "e2e_s": summarize_dist(e2e_s),
            "goodput_ratio": round(good_count / max(1, b), 3),
            "telemetry": telemetry.summarize(phase),
            "server_stats": stats_after,
            "errors": [r.error for r in results if not r.ok],
        })

    passed = all(r["ok_requests"] == r["total_requests"] for r in rows)
    return {"passed": passed, "rows": rows}


# ---------------------------------------------------------------------------
# Suite 3: Dynamic Late Admission Mid-Batch
# ---------------------------------------------------------------------------
async def run_late_admission_test(
    host: str,
    port: int,
    model_id: str,
    parallel: int,
    max_tokens: int,
    telemetry: HardwareTelemetrySampler,
) -> Dict[str, Any]:
    telemetry.set_phase("late_admission")
    b_base = max(2, min(parallel // 2, 4))
    b_late = max(2, min(parallel - b_base, 4)) if parallel >= 4 else 1

    base_prompts = [DEFAULT_PARITY_PROMPTS[i % len(DEFAULT_PARITY_PROMPTS)][1] for i in range(b_base)]
    late_prompts = [make_scaling_prompt(900 + i, target_words=80) for i in range(b_late)]

    # Solo reference outputs for exact parity check (greedy temperature=0).
    solo_base: List[CompletionResult] = []
    for i, p in enumerate(base_prompts):
        solo_base.append(await stream_chat_request(host, port, model_id, f"late_ref_base_{i}", p, max_tokens=max_tokens, temperature=0.0))
    solo_late: List[CompletionResult] = []
    for i, p in enumerate(late_prompts):
        solo_late.append(await stream_chat_request(host, port, model_id, f"late_ref_late_{i}", p, max_tokens=max(96, max_tokens // 2), temperature=0.0))

    # Launch base batch, wait until decoding is steadily underway, then inject late arrivals!
    base_tasks = [
        asyncio.create_task(stream_chat_request(host, port, model_id, f"late_base_{i}", p, max_tokens=max_tokens, temperature=0.0))
        for i, p in enumerate(base_prompts)
    ]

    # Wait ~1.5s (or until base is actively decoding) before injecting late arrivals.
    await asyncio.sleep(1.5)
    late_inject_t = time.monotonic()
    late_tasks = [
        asyncio.create_task(stream_chat_request(host, port, model_id, f"late_arr_{i}", p, max_tokens=max(96, max_tokens // 2), temperature=0.0))
        for i, p in enumerate(late_prompts)
    ]

    base_res = await asyncio.gather(*base_tasks)
    late_res = await asyncio.gather(*late_tasks)

    all_ok = all(r.ok for r in base_res) and all(r.ok for r in late_res)
    base_max_finish = max((r.finish_t for r in base_res if r.ok), default=0.0)
    admitted_during_decode = sum(1 for r in late_res if r.ok and r.first_tok_t > 0.0 and r.first_tok_t < base_max_finish)

    # Measure base ITL steady-state vs transition jitter around late_inject_t..max(late.first_tok_t).
    late_first_max = max((r.first_tok_t for r in late_res if r.ok), default=late_inject_t)
    steady_itls: List[float] = []
    transition_itls: List[float] = []
    for r in base_res:
        for idx in range(1, len(r.token_times)):
            dt_ms = (r.token_times[idx] - r.token_times[idx - 1]) * 1000.0
            t_tok = r.token_times[idx]
            if late_inject_t <= t_tok <= late_first_max + 0.15:
                transition_itls.append(dt_ms)
            else:
                steady_itls.append(dt_ms)

    # Exact output parity for both base and late clients!
    parity_diffs: List[Dict[str, Any]] = []
    for i, (ref, got) in enumerate(zip(solo_base, base_res)):
        d = first_text_diff(ref.text, got.text)
        if d is not None:
            parity_diffs.append({"role": f"base_{i}", "diff": d})
    for i, (ref, got) in enumerate(zip(solo_late, late_res)):
        d = first_text_diff(ref.text, got.text)
        if d is not None:
            parity_diffs.append({"role": f"late_{i}", "diff": d})

    overlap_ok = admitted_during_decode == b_late
    passed = all_ok and overlap_ok and not parity_diffs
    return {
        "passed": passed,
        "base_count": b_base,
        "late_count": b_late,
        "all_ok": all_ok,
        "admitted_during_active_decode": admitted_during_decode,
        "overlap_verified": overlap_ok,
        "late_ttft_ms": summarize_dist([r.ttft_s * 1000.0 for r in late_res if r.ok]),
        "base_steady_itl_ms": summarize_dist(steady_itls),
        "base_transition_itl_ms": summarize_dist(transition_itls),
        "parity_exact": not parity_diffs,
        "parity_diffs": parity_diffs,
    }


# ---------------------------------------------------------------------------
# Suite 4: Mid-Batch Abrupt Client Dropout (TCP RST) + Seat Reclamation
# ---------------------------------------------------------------------------
async def run_early_dropout_test(
    host: str,
    port: int,
    model_id: str,
    parallel: int,
    max_tokens: int,
    telemetry: HardwareTelemetrySampler,
) -> Dict[str, Any]:
    telemetry.set_phase("early_dropout")
    total_seats = max(2, min(parallel, 8))
    n_drop = max(1, total_seats // 2)
    n_surv = max(1, total_seats - n_drop)

    surv_prompts = [DEFAULT_PARITY_PROMPTS[i % len(DEFAULT_PARITY_PROMPTS)][1] for i in range(n_surv)]
    drop_prompts = [make_scaling_prompt(1200 + i, target_words=72) for i in range(n_drop)]
    repl_prompts = [make_scaling_prompt(1400 + i, target_words=72) for i in range(n_drop)]

    # Solo references for survivors and replacements
    solo_surv = [
        await stream_chat_request(host, port, model_id, f"drop_ref_surv_{i}", p, max_tokens=max_tokens, temperature=0.0)
        for i, p in enumerate(surv_prompts)
    ]
    solo_repl = [
        await stream_chat_request(host, port, model_id, f"drop_ref_repl_{i}", p, max_tokens=max(96, max_tokens // 2), temperature=0.0)
        for i, p in enumerate(repl_prompts)
    ]

    # Launch full batch: survivors + staggered TCP-RST dropouts
    surv_tasks = [
        asyncio.create_task(stream_chat_request(host, port, model_id, f"drop_surv_{i}", p, max_tokens=max_tokens, temperature=0.0))
        for i, p in enumerate(surv_prompts)
    ]
    drop_tasks = [
        asyncio.create_task(
            stream_chat_request(
                host, port, model_id, f"drop_rst_{i}", p, max_tokens=max_tokens, temperature=0.0,
                abort_after_chunks=8 + 6 * i, hard_rst=True,
            )
        )
        for i, p in enumerate(drop_prompts)
    ]

    drop_res = await asyncio.gather(*drop_tasks)
    drop_done_t = time.monotonic()

    # Immediately launch replacement clients into the reclaimed seats while survivors are still decoding!
    repl_tasks = [
        asyncio.create_task(stream_chat_request(host, port, model_id, f"drop_repl_{i}", p, max_tokens=max(96, max_tokens // 2), temperature=0.0))
        for i, p in enumerate(repl_prompts)
    ]

    surv_res = await asyncio.gather(*surv_tasks)
    repl_res = await asyncio.gather(*repl_tasks)

    # Verify post-dropout server health
    health_ok = False
    try:
        h = http_json(host, port, "/health", timeout=5.0)
        health_ok = bool(h)
    except Exception:
        health_ok = False

    surv_ok = all(r.ok for r in surv_res)
    repl_ok = all(r.ok for r in repl_res)
    drop_aborted = sum(1 for r in drop_res if r.aborted_intentionally)
    surv_max_finish = max((r.finish_t for r in surv_res if r.ok), default=0.0)
    repl_overlap = sum(1 for r in repl_res if r.ok and r.first_tok_t > 0.0 and r.first_tok_t < surv_max_finish)
    reclaim_ms = [(r.first_tok_t - drop_done_t) * 1000.0 for r in repl_res if r.ok and r.first_tok_t > 0.0]

    parity_diffs: List[Dict[str, Any]] = []
    for i, (ref, got) in enumerate(zip(solo_surv, surv_res)):
        d = first_text_diff(ref.text, got.text)
        if d is not None:
            parity_diffs.append({"role": f"survivor_{i}", "diff": d})
    for i, (ref, got) in enumerate(zip(solo_repl, repl_res)):
        d = first_text_diff(ref.text, got.text)
        if d is not None:
            parity_diffs.append({"role": f"replacement_{i}", "diff": d})

    passed = surv_ok and repl_ok and drop_aborted == n_drop and health_ok and not parity_diffs
    return {
        "passed": passed,
        "survivor_count": n_surv,
        "dropout_count": n_drop,
        "dropouts_aborted_rst": drop_aborted,
        "survivors_ok": surv_ok,
        "replacements_ok": repl_ok,
        "replacements_admitted_before_survivors_finished": repl_overlap,
        "reclamation_to_first_token_ms": summarize_dist(reclaim_ms),
        "survivor_itl_ms": summarize_dist([x for r in surv_res for x in r.itls_ms]),
        "post_health_ok": health_ok,
        "parity_exact": not parity_diffs,
        "parity_diffs": parity_diffs,
    }


# ---------------------------------------------------------------------------
# Suite 5: Multi-Session OpenCode Coding-Agent Stress
# ---------------------------------------------------------------------------
def resolve_opencode_binary(explicit: Optional[Path]) -> Path:
    candidates: List[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    else:
        found = shutil.which("opencode")
        if found:
            candidates.append(Path(found))
        candidates.append(Path("/usr/local/bin/opencode"))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Qualified OpenCode binary not found. Install it with "
        "`python3 scripts/ci/install_opencode_client.py --destination /usr/local/bin/opencode` "
        "or pass `--opencode /path/to/opencode`."
    )


def compute_opencode_exchange_overlap(output_dir: Path) -> Dict[str, Any]:
    """Compute exact simultaneous in-flight request overlap across distinct OpenCode sessions."""
    events: List[Tuple[float, int, str]] = []
    total_exchanges = 0
    sessions_seen = set()
    for sess_dir in sorted(output_dir.glob("session-*")):
        if not sess_dir.is_dir():
            continue
        sess_name = sess_dir.name
        for ex_path in sorted(sess_dir.glob("exchange-*.json")):
            try:
                ex = json.loads(ex_path.read_text(encoding="utf-8"))
                start = float(ex.get("started") or 0.0)
                dur = float(ex.get("elapsed_seconds") or 0.0)
                if start > 0.0 and dur > 0.0:
                    total_exchanges += 1
                    sessions_seen.add(sess_name)
                    events.append((start, 1, sess_name))
                    events.append((start + dur, -1, sess_name))
            except Exception:
                continue
    # Process ends before starts at identical timestamps to avoid spurious zero-width overlap.
    events.sort(key=lambda e: (e[0], e[1]))
    active_by_session: Dict[str, int] = {}
    peak_inflight = 0
    peak_distinct_sessions = 0
    overlap_seconds = 0.0
    prev_t: Optional[float] = None
    for t, delta, sess in events:
        if prev_t is not None and len(active_by_session) >= 2 and t > prev_t:
            overlap_seconds += (t - prev_t)
        cnt = active_by_session.get(sess, 0) + delta
        if cnt <= 0:
            active_by_session.pop(sess, None)
        else:
            active_by_session[sess] = cnt
        cur_inflight = sum(active_by_session.values())
        cur_distinct = len(active_by_session)
        if cur_inflight > peak_inflight:
            peak_inflight = cur_inflight
        if cur_distinct > peak_distinct_sessions:
            peak_distinct_sessions = cur_distinct
        prev_t = t
    return {
        "total_exchanges": total_exchanges,
        "sessions_with_exchanges": len(sessions_seen),
        "peak_concurrent_exchanges": peak_inflight,
        "peak_concurrent_sessions": peak_distinct_sessions,
        "multi_session_overlap_seconds": round(overlap_seconds, 2),
    }


def _extract_stats_counts(stats: Dict[str, Any]) -> Dict[str, Any]:
    reqs = stats.get("requests") if isinstance(stats.get("requests"), dict) else {}
    toks = stats.get("tokens") if isinstance(stats.get("tokens"), dict) else {}
    return {
        "active": int(reqs.get("active", 0) or 0),
        "total_requests": int(reqs.get("total", reqs.get("completed", 0)) or 0),
        "prompt_tokens": int(toks.get("prompt", toks.get("prompt_tokens", 0)) or 0),
        "completion_tokens": int(toks.get("completion", toks.get("completion_tokens", 0)) or 0),
        "cached_tokens": int(toks.get("cached", toks.get("cached_tokens", 0)) or 0),
    }


def run_opencode_stress_test(
    host: str,
    port: int,
    model_id: str,
    parallel: int,
    context_length: int,
    args: argparse.Namespace,
    telemetry: HardwareTelemetrySampler,
    *,
    drain_timeout_s: float = 5.0,
) -> Dict[str, Any]:
    telemetry.set_phase("opencode_stress")
    repo_root = Path(__file__).resolve().parents[2]
    stress_script = repo_root / "tests" / "v2" / "e2e" / "server" / "opencode_tool_stress.py"
    if not stress_script.is_file():
        raise FileNotFoundError(f"Canonical OpenCode stress harness not found at {stress_script}")

    opencode_bin = resolve_opencode_binary(args.opencode)
    sessions = args.opencode_sessions if args.opencode_sessions > 0 else (max(2, min(parallel, 4)) if parallel >= 2 else 1)
    concurrency = args.opencode_concurrency if args.opencode_concurrency > 0 else min(parallel, sessions)
    concurrency = max(1, min(concurrency, sessions))
    max_tokens = args.opencode_max_tokens if args.opencode_max_tokens > 0 else min(32768, max(4096, context_length // 2))

    if args.opencode_output_dir is not None:
        out_dir = args.opencode_output_dir
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        out_dir = args.log_dir / f"opencode_stress_{stamp}"
    if out_dir.exists():
        out_dir = out_dir.with_name(f"{out_dir.name}_{int(time.time())}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    stats_before = fetch_server_stats(host, port)
    counts_before = _extract_stats_counts(stats_before)

    peak_stats_active = 0
    poll_stop = threading.Event()

    def _poll_stats() -> None:
        nonlocal peak_stats_active
        while not poll_stop.is_set():
            st = fetch_server_stats(host, port)
            act = _extract_stats_counts(st)["active"]
            if act > peak_stats_active:
                peak_stats_active = act
            poll_stop.wait(1.0)

    poll_thread = threading.Thread(target=_poll_stats, daemon=True)
    poll_thread.start()

    cmd = [
        sys.executable,
        str(stress_script),
        "--base-url",
        f"http://{host}:{port}",
        "--model",
        model_id,
        "--opencode",
        str(opencode_bin),
        "--output",
        str(out_dir),
        "--iterations",
        str(sessions),
        "--concurrency",
        str(concurrency),
        "--context-length",
        str(context_length),
        "--max-tokens",
        str(max_tokens),
        "--webapp-phases",
        str(args.opencode_phases),
        "--gate",
        args.opencode_gate,
    ]
    if args.opencode_reply_reserve_tokens is not None:
        cmd += ["--reply-reserve-tokens", str(args.opencode_reply_reserve_tokens)]
    if args.opencode_session_timeout is not None:
        cmd += ["--session-timeout", str(args.opencode_session_timeout)]

    print(
        f"\n[opencode_stress] Launching {sessions} sessions (concurrency={concurrency}, "
        f"phases={args.opencode_phases}, gate={args.opencode_gate}, ctx={context_length}, "
        f"max_tokens={max_tokens}) -> {out_dir}",
        flush=True,
    )
    t0 = time.monotonic()
    rc = 1
    try:
        proc = subprocess.run(cmd)
        rc = proc.returncode
    finally:
        poll_stop.set()
        poll_thread.join(timeout=3.0)
    elapsed_s = time.monotonic() - t0

    # Wait briefly for any active request destructor to publish idle state
    post_active = -1
    stats_after: Dict[str, Any] = {}
    drain_deadline = time.monotonic() + max(0.0, drain_timeout_s)
    while True:
        stats_after = fetch_server_stats(host, port)
        if stats_after:
            post_active = _extract_stats_counts(stats_after)["active"]
            if post_active == 0:
                break
        if time.monotonic() >= drain_deadline:
            break
        time.sleep(0.2)

    health_ok = False
    try:
        h = http_json(host, port, "/health", timeout=5.0)
        health_ok = bool(h)
    except Exception:
        health_ok = False

    stress_path = out_dir / "stress.json"
    stress_doc: Dict[str, Any] = {}
    if stress_path.is_file():
        try:
            stress_doc = json.loads(stress_path.read_text(encoding="utf-8"))
        except Exception:
            stress_doc = {}

    overlap = compute_opencode_exchange_overlap(out_dir)
    counts_after = _extract_stats_counts(stats_after)
    stress_eval = stress_doc.get("stress_policy") if isinstance(stress_doc.get("stress_policy"), dict) else {}

    session_rows: List[Dict[str, Any]] = []
    for row in sorted(stress_doc.get("results") or [], key=lambda r: int(r.get("ordinal", 0))):
        pp = row.get("phase_progress") or {}
        wa = row.get("webapp_acceptance") or {}
        session_rows.append(
            {
                "ordinal": int(row.get("ordinal", 0)),
                "elapsed_s": round(float(row.get("elapsed_seconds", 0.0)), 1),
                "completed_phases": int(pp.get("completed", 0)),
                "expected_phases": int(pp.get("expected", args.opencode_phases)),
                "exchanges": sum(int(p.get("exchanges", 0)) for p in (pp.get("phases") or [])),
                "tool_attempts": int(row.get("tool_attempts", 0)),
                "tool_errors": int(row.get("tool_errors", 0)),
                "protocol_passed": bool(row.get("protocol_passed")),
                "task_passed": bool(row.get("task_passed")),
                "webapp_passed": bool(wa.get("passed")) if wa else False,
                "webapp_errors": list(wa.get("errors") or [])[:5],
                "protocol_errors": list(row.get("protocol_errors") or [])[:5],
                "timed_out": bool(row.get("timed_out")),
            }
        )

    total_tool_attempts = (
        int(stress_eval["tool_attempts"])
        if "tool_attempts" in stress_eval
        else sum(s["tool_attempts"] for s in session_rows)
    )
    total_tool_errors = (
        int(stress_eval["tool_errors"])
        if "tool_errors" in stress_eval
        else sum(s["tool_errors"] for s in session_rows)
    )
    tool_error_rate = (
        stress_eval["tool_error_rate"]
        if "tool_error_rate" in stress_eval
        else (total_tool_errors / total_tool_attempts if total_tool_attempts > 0 else None)
    )
    phases_complete = (
        bool(stress_eval["phases_complete"])
        if "phases_complete" in stress_eval
        else (bool(session_rows) and all(s["completed_phases"] == s["expected_phases"] for s in session_rows))
    )
    tool_error_rate_passed = (
        bool(stress_eval["tool_error_rate_passed"])
        if "tool_error_rate_passed" in stress_eval
        else (total_tool_attempts > 0 and total_tool_errors * 20 < total_tool_attempts)
    )

    gate_passed = bool(stress_doc.get("gate_passed"))
    complete = bool(stress_doc.get("complete"))
    passed = (rc == 0) and complete and gate_passed and health_ok and (post_active == 0)
    return {
        "passed": passed,
        "returncode": rc,
        "complete": complete,
        "gate": args.opencode_gate,
        "gate_passed": gate_passed,
        "protocol_passed": bool(stress_doc.get("protocol_passed")),
        "task_passed": bool(stress_doc.get("task_passed")),
        "coverage_passed": bool(stress_doc.get("coverage_passed")),
        "phases_complete": phases_complete,
        "opencode_version": str(stress_doc.get("opencode_version") or ""),
        "opencode_binary": str(opencode_bin),
        "sessions_requested": sessions,
        "concurrency": concurrency,
        "webapp_phases": args.opencode_phases,
        "context_length": context_length,
        "max_tokens": max_tokens,
        "elapsed_s": round(elapsed_s, 1),
        "tool_attempts": total_tool_attempts,
        "tool_errors": total_tool_errors,
        "tool_error_rate": tool_error_rate,
        "tool_error_rate_passed": tool_error_rate_passed,
        "overlap": overlap,
        "peak_stats_active_requests": peak_stats_active,
        "post_active_requests": post_active,
        "post_health_ok": health_ok,
        "server_stats_delta": {
            "requests": max(0, counts_after["total_requests"] - counts_before["total_requests"]),
            "prompt_tokens": max(0, counts_after["prompt_tokens"] - counts_before["prompt_tokens"]),
            "completion_tokens": max(0, counts_after["completion_tokens"] - counts_before["completion_tokens"]),
            "cached_tokens": max(0, counts_after["cached_tokens"] - counts_before["cached_tokens"]),
        },
        "telemetry": telemetry.summarize("opencode_stress"),
        "sessions": session_rows,
        "artifacts_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Summary Printer
# ---------------------------------------------------------------------------
def print_summary(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 96)
    print("LLAMINAR BATCHED SERVING BENCHMARK & VALIDATION REPORT")
    print("=" * 96)
    meta = report["meta"]
    print(f"Model: {meta.get('model_id')} | Parallel: {meta.get('parallel')} | Suites: {', '.join(meta.get('suites', []))}")
    for lane, lines in report.get("calibration_logs", {}).items():
        cal = [l for l in lines if "Calibrated runtime step cost ledger" in l]
        if cal:
            print(f"  [{lane}] {cal[0]}")

    if "parity" in report:
        p = report["parity"]
        status = "PASS" if p["passed"] else "FAIL"
        print(f"\n[1] PARITY (>= {p['min_required_tokens']} tokens, exact token_ids): {status} "
              f"({p['total_checks'] - p['failed_checks']}/{p['total_checks']} passed)")
        for c in p["checks"]:
            mark = "OK" if c["passed"] else "FAIL"
            mtp_info = ""
            if isinstance(c.get("mtp_summary"), dict) and c["mtp_summary"].get("enabled"):
                ms = c["mtp_summary"]
                mtp_info = f" acc={ms.get('acceptance_rate', 0.0)*100:.1f}% ({ms.get('accepted_tokens', 0)}/{ms.get('draft_steps', 0)})"
            print(f"  [{mark:4s}] {c['check']:42s} ref={c['ref_tokens']:4d} cand={c['cand_tokens']:4d} "
                  f"exact={str(c['exact_token_ids']):5s}{mtp_info}")
            if not c["passed"] and c.get("diff"):
                print(f"         diff={c['diff']}")

    if "scaling" in report:
        print("\n[2] BATCH SCALING (vLLM-Standard Serving Metrics)")
        hdr = (f"  {'Lane':10s} {'Wave':11s} {'B':>3s} | {'Dec tok/s':>9s} {'xB1':>5s} {'Out tok/s':>9s} "
               f"{'Req tok/s':>9s} | {'TTFT p50':>8s} {'ITL p50':>8s} {'ITL p99':>8s} {'TPOT p50':>8s} | {'Good':>5s}")
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        by_lane_b: Dict[Tuple[str, int], float] = {}
        for lane_name, sdata in report["scaling"].items():
            for r in sdata["rows"]:
                if r["wave"] == "cold":
                    by_lane_b[(lane_name, r["batch_size"])] = r["agg_decode_tok_s"]
                print(
                    f"  {lane_name:10s} {r['wave']:11s} {r['batch_size']:3d} | "
                    f"{r['agg_decode_tok_s']:9.2f} {r['scaling_vs_b1']:4.2f}x {r['agg_output_tok_s']:9.2f} "
                    f"{r['per_client_tok_s_mean']:9.2f} | "
                    f"{r['ttft_ms']['p50']:7.1f}m {r['itl_ms']['p50']:7.1f}m {r['itl_ms']['p99']:7.1f}m "
                    f"{r['tpot_ms']['p50']:7.1f}m | {r['goodput_ratio']*100:4.0f}%"
                )
        if "no_mtp" in report["scaling"] and "mtp" in report["scaling"]:
            print("  MTP vs No-MTP Decode Speedup:")
            for b in sorted({b for (ln, b) in by_lane_b if ln == "mtp"}):
                base_v = by_lane_b.get(("no_mtp", b), 0.0)
                mtp_v = by_lane_b.get(("mtp", b), 0.0)
                if base_v > 0.0:
                    print(f"    B={b:2d}: {mtp_v:7.2f} vs {base_v:7.2f} tok/s ({mtp_v / base_v:.2f}x)")

    if "late_admission" in report:
        la = report["late_admission"]
        print(f"\n[3] LATE ADMISSION: {'PASS' if la['passed'] else 'FAIL'} "
              f"(overlap={la['admitted_during_active_decode']}/{la['late_count']}, "
              f"late TTFT p50={la['late_ttft_ms']['p50']:.1f}ms, "
              f"base steady ITL p50={la['base_steady_itl_ms']['p50']:.1f}ms vs "
              f"transition p95={la['base_transition_itl_ms']['p95']:.1f}ms, parity_exact={la['parity_exact']})")

    if "early_dropout" in report:
        ed = report["early_dropout"]
        print(f"\n[4] EARLY DROPOUT (TCP RST) & RECLAMATION: {'PASS' if ed['passed'] else 'FAIL'} "
              f"(aborted={ed['dropouts_aborted_rst']}/{ed['dropout_count']}, "
              f"survivors_ok={ed['survivors_ok']}, repl_ok={ed['replacements_ok']}, "
              f"reclaim_ttft_p50={ed['reclamation_to_first_token_ms']['p50']:.1f}ms, "
              f"parity_exact={ed['parity_exact']}, health_ok={ed['post_health_ok']})")

    if "opencode_stress" in report:
        oc = report["opencode_stress"]
        ov = oc.get("overlap") or {}
        err_rate = oc.get("tool_error_rate")
        err_pct = f"{err_rate * 100:.2f}%" if isinstance(err_rate, (int, float)) else "n/a"
        print(
            f"\n[5] MULTI-SESSION OPENCODE STRESS ({oc['opencode_version'] or 'opencode'}): "
            f"{'PASS' if oc['passed'] else 'FAIL'} "
            f"(sessions={oc['sessions_requested']}, conc={oc['concurrency']}, phases={oc['webapp_phases']}, "
            f"gate={oc['gate']}, proto={oc['protocol_passed']}, task={oc['task_passed']}, "
            f"tools={oc['tool_attempts']} err={oc['tool_errors']} [{err_pct}], "
            f"peak_conc_sess={ov.get('peak_concurrent_sessions', 0)}, "
            f"overlap={ov.get('multi_session_overlap_seconds', 0.0):.1f}s, "
            f"elapsed={oc['elapsed_s']:.1f}s, post_active={oc['post_active_requests']}, health={oc['post_health_ok']})"
        )
        for s in oc.get("sessions") or []:
            mark = "OK" if (s["protocol_passed"] and s["completed_phases"] == s["expected_phases"]) else "FAIL"
            print(
                f"  [{mark:4s}] session-{s['ordinal']:04d}: phases={s['completed_phases']}/{s['expected_phases']} "
                f"exchanges={s['exchanges']:3d} tools={s['tool_attempts']:3d} (err={s['tool_errors']}) "
                f"proto={str(s['protocol_passed']):5s} task={str(s['task_passed']):5s} "
                f"webapp={str(s['webapp_passed']):5s} elapsed={s['elapsed_s']:.1f}s"
            )
            if s.get("protocol_errors"):
                print(f"         protocol_errors={s['protocol_errors']}")
        print(f"  Artifacts: {oc['artifacts_dir']}")

    print(f"\nOVERALL VERDICT: {'PASS' if report['overall_passed'] else 'FAIL'}")
    print("=" * 96)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Server target (either managed binary+model OR external base-url)
    p.add_argument("--binary", type=Path, help="Path to llaminar2 Release binary (managed server mode).")
    p.add_argument("--model", type=Path, help="Path to target GGUF model (managed server mode).")
    p.add_argument("--device", default="", help="Optional --device flag for managed server (omit for --auto).")
    p.add_argument("--mtp-model", type=Path, help="Optional external drafter GGUF (--mtp-model) for MTP lane.")
    p.add_argument("--mtp-depth-policy", default="dynamic", choices=["dynamic", "fixed", "observe"],
                   help="MTP depth policy for the MTP lane (default: dynamic).")
    p.add_argument("--mtp-draft-tokens", type=int, default=0,
                   help="Optional --mtp-draft-tokens value for MTP lane (0 = model default).")
    p.add_argument("--server-extra-args", default="", help="Additional flags passed to every managed server.")
    p.add_argument("--mtp-extra-args", default="", help="Additional flags passed only to the MTP managed server.")
    p.add_argument("--no-mtp-extra-args", default="", help="Additional flags passed only to the --no-mtp managed server.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--parallel", type=int, default=8, help="Server --parallel seat capacity (default: 8).")
    p.add_argument("--context-length", type=int, default=4096, help="Server -c context length (default: 4096).")
    p.add_argument("--startup-timeout", type=float, default=300.0)
    p.add_argument("--log-dir", type=Path, default=Path("/tmp/llaminar_batched_serving_logs"))

    # External server mode
    p.add_argument("--base-url", help="Attach to an already-running primary (MTP) server, e.g. http://127.0.0.1:8080.")
    p.add_argument("--baseline-url", help="Optional already-running --no-mtp baseline server for MTP vs no-MTP parity & speedup.")
    p.add_argument("--skip-no-mtp", action="store_true", help="Managed mode: run only the primary/MTP server (skip --no-mtp baseline).")

    # Suite configuration
    p.add_argument("--suites", default="all",
                   help="Comma-separated suites: all,full,parity,scaling,late_admission,early_dropout,opencode_stress "
                        "(default: all = parity,scaling,late_admission,early_dropout; full adds opencode_stress).")
    p.add_argument("--include-opencode", action="store_true",
                   help="Append the multi-session opencode_stress suite to the selected --suites.")
    p.add_argument("--batch-sizes", default="1,2,4,8", help="Batch sizes for scaling sweep (default: 1,2,4,8).")
    p.add_argument("--parity-batch-sizes", default="1,2,4,8", help="Batch sizes for >=384-token parity (default: 1,2,4,8).")
    p.add_argument("--parity-tokens", type=int, default=384, help="Tokens per request for parity checks (default: 384, must be >=384).")
    p.add_argument("--allow-short-parity", action="store_true", help="Allow --parity-tokens < 384 for quick smoke tests.")
    p.add_argument("--parity-modes", default="greedy,stochastic", help="Comma-separated parity sampling modes: greedy,stochastic.")
    p.add_argument("--parity-prompts", type=int, default=2, help="Number of distinct long prompts to test in parity (1..4, default: 2).")
    p.add_argument("--scaling-tokens", type=int, default=128, help="Output tokens per request in scaling sweep (default: 128).")
    p.add_argument("--scaling-prompt-words", type=int, default=96, help="Approximate prompt words per request in scaling sweep.")
    p.add_argument("--include-prefix-cache", action="store_true", help="Include a warm shared-prefix wave in scaling sweep.")
    p.add_argument("--lifecycle-tokens", type=int, default=256, help="Output tokens for base/survivor requests in lifecycle suites.")
    p.add_argument("--slo-ttft-ms", type=float, default=2000.0, help="Goodput TTFT SLO in ms (default: 2000).")
    p.add_argument("--slo-tpot-ms", type=float, default=50.0, help="Goodput TPOT SLO in ms (default: 50).")
    p.add_argument("--seed", type=int, default=4201, help="Base seed for stochastic parity requests.")
    p.add_argument("--output-json", type=Path, help="Optional path to write full JSON report.")

    # Multi-session OpenCode stress configuration
    p.add_argument("--opencode", type=Path, default=None,
                   help="Path to qualified OpenCode CLI binary (default: auto-resolve opencode / /usr/local/bin/opencode).")
    p.add_argument("--opencode-sessions", type=int, default=0,
                   help="Number of OpenCode coding sessions (default: max(2, min(parallel, 4)) when parallel>=2).")
    p.add_argument("--opencode-concurrency", type=int, default=0,
                   help="Concurrent OpenCode sessions (default: min(parallel, opencode-sessions)).")
    p.add_argument("--opencode-phases", type=int, choices=[5, 10], default=5,
                   help="OpenCode webapp turns per session: 5 (release gate) or 10 (extended) (default: 5).")
    p.add_argument("--opencode-gate", choices=["stress", "protocol", "strict"], default="stress",
                   help="OpenCode grading gate (default: stress = phases + protocol + <5%% tool errors).")
    p.add_argument("--opencode-context-length", type=int, default=0,
                   help="Optional dedicated server/client context length for opencode_stress (0 = reuse --context-length).")
    p.add_argument("--opencode-max-tokens", type=int, default=0,
                   help="Output token budget per OpenCode turn (0 = min(32768, max(4096, ctx//2))).")
    p.add_argument("--opencode-reply-reserve-tokens", type=int, default=None,
                   help="Optional client compaction reply-space reserve override.")
    p.add_argument("--opencode-session-timeout", type=float, default=None,
                   help="Optional operator elapsed-seconds limit per OpenCode turn (unset = no deadline).")
    p.add_argument("--opencode-output-dir", type=Path, default=None,
                   help="Output directory for raw OpenCode artifacts (default: <log-dir>/opencode_stress_<ts>).")

    args = p.parse_args(argv)
    if not args.base_url and not (args.binary and args.model):
        p.error("Provide either --base-url or both --binary and --model.")
    if args.parity_tokens < 384 and not args.allow_short_parity:
        p.error("--parity-tokens must be >= 384 for canonical parity validation (pass --allow-short-parity for smoke runs).")
    return args


def resolve_suites(raw: str, include_opencode: bool) -> List[str]:
    base_all = ["parity", "scaling", "late_admission", "early_dropout"]
    valid = set(base_all) | {"opencode_stress"}
    selected: List[str] = []
    for tok in [s.strip() for s in raw.split(",") if s.strip()]:
        if tok == "all":
            items = base_all
        elif tok == "full":
            items = base_all + ["opencode_stress"]
        elif tok in valid:
            items = [tok]
        else:
            raise ValueError(f"Unknown suite '{tok}'. Expected one of: all, full, {', '.join(sorted(valid))}")
        for it in items:
            if it not in selected:
                selected.append(it)
    if include_opencode and "opencode_stress" not in selected:
        selected.append("opencode_stress")
    return selected


async def execute_against_endpoints(
    args: argparse.Namespace,
    primary_hp: Tuple[str, int],
    baseline_hp: Optional[Tuple[str, int]],
    calibration_logs: Dict[str, List[str]],
) -> Dict[str, Any]:
    suites = resolve_suites(args.suites, args.include_opencode)
    batch_sizes = [b for b in parse_int_list(args.batch_sizes) if b <= args.parallel]
    parity_batch_sizes = [b for b in parse_int_list(args.parity_batch_sizes) if b <= args.parallel]
    parity_modes = [m.strip() for m in args.parity_modes.split(",") if m.strip()]
    prompts = DEFAULT_PARITY_PROMPTS[: max(1, min(len(DEFAULT_PARITY_PROMPTS), args.parity_prompts))]

    primary_model = discover_model_id(*primary_hp)
    baseline_model = discover_model_id(*baseline_hp) if baseline_hp else None

    telemetry = HardwareTelemetrySampler()
    telemetry.start()
    report: Dict[str, Any] = {
        "schema": 1,
        "meta": {
            "model_id": primary_model,
            "parallel": args.parallel,
            "context_length": args.context_length,
            "suites": suites,
            "batch_sizes": batch_sizes,
            "parity_batch_sizes": parity_batch_sizes,
            "parity_tokens": args.parity_tokens,
            "parity_modes": parity_modes,
            "mtp_depth_policy": args.mtp_depth_policy,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "calibration_logs": calibration_logs,
        "overall_passed": True,
    }
    try:
        if "parity" in suites:
            telemetry.set_phase("parity")
            base_parity = None
            if baseline_hp and baseline_model:
                base_parity = await collect_parity_lane(
                    baseline_hp[0], baseline_hp[1], baseline_model,
                    prompts, parity_batch_sizes, args.parity_tokens, parity_modes, args.seed,
                )
            cand_parity = await collect_parity_lane(
                primary_hp[0], primary_hp[1], primary_model,
                prompts, parity_batch_sizes, args.parity_tokens, parity_modes, args.seed,
            )
            parity_res = evaluate_parity(base_parity, cand_parity, min_tokens=args.parity_tokens)
            report["parity"] = parity_res
            report["overall_passed"] = report["overall_passed"] and parity_res["passed"]

        if "scaling" in suites:
            report["scaling"] = {}
            if baseline_hp and baseline_model:
                sc_base = await run_scaling_sweep(
                    baseline_hp[0], baseline_hp[1], baseline_model, "no_mtp",
                    batch_sizes, args.scaling_tokens, args.scaling_prompt_words,
                    args.slo_ttft_ms, args.slo_tpot_ms, telemetry, args.include_prefix_cache,
                )
                report["scaling"]["no_mtp"] = sc_base
                report["overall_passed"] = report["overall_passed"] and sc_base["passed"]
            sc_primary = await run_scaling_sweep(
                primary_hp[0], primary_hp[1], primary_model, "mtp" if baseline_hp else "primary",
                batch_sizes, args.scaling_tokens, args.scaling_prompt_words,
                args.slo_ttft_ms, args.slo_tpot_ms, telemetry, args.include_prefix_cache,
            )
            report["scaling"]["mtp" if baseline_hp else "primary"] = sc_primary
            report["overall_passed"] = report["overall_passed"] and sc_primary["passed"]

        if "late_admission" in suites:
            la = await run_late_admission_test(
                primary_hp[0], primary_hp[1], primary_model,
                args.parallel, args.lifecycle_tokens, telemetry,
            )
            report["late_admission"] = la
            report["overall_passed"] = report["overall_passed"] and la["passed"]

        if "early_dropout" in suites:
            ed = await run_early_dropout_test(
                primary_hp[0], primary_hp[1], primary_model,
                args.parallel, args.lifecycle_tokens, telemetry,
            )
            report["early_dropout"] = ed
            report["overall_passed"] = report["overall_passed"] and ed["passed"]

        if "opencode_stress" in suites:
            oc_ctx = args.opencode_context_length if args.opencode_context_length > 0 else args.context_length
            oc = await asyncio.to_thread(
                run_opencode_stress_test,
                primary_hp[0], primary_hp[1], primary_model,
                args.parallel, oc_ctx, args, telemetry,
            )
            report["opencode_stress"] = oc
            report["overall_passed"] = report["overall_passed"] and oc["passed"]
    finally:
        telemetry.stop()
        report["hardware_telemetry"] = telemetry.summarize()

    return report


def run_managed(args: argparse.Namespace) -> Dict[str, Any]:
    common_extra = shlex.split(args.server_extra_args)
    if args.device:
        common_extra = ["-d", args.device] + common_extra

    mtp_extra = list(common_extra) + shlex.split(args.mtp_extra_args)
    if args.mtp_model:
        mtp_extra += ["--mtp-model", str(args.mtp_model)]
    mtp_extra += ["--mtp-depth-policy", args.mtp_depth_policy]
    if args.mtp_draft_tokens > 0:
        mtp_extra += ["--mtp-draft-tokens", str(args.mtp_draft_tokens)]

    no_mtp_extra = list(common_extra) + ["--no-mtp"] + shlex.split(args.no_mtp_extra_args)

    # Run servers sequentially on the same GPU/host so they never contend for VRAM or compute!
    calibration_logs: Dict[str, List[str]] = {}
    suites = resolve_suites(args.suites, args.include_opencode)
    batch_sizes = [b for b in parse_int_list(args.batch_sizes) if b <= args.parallel]
    parity_batch_sizes = [b for b in parse_int_list(args.parity_batch_sizes) if b <= args.parallel]
    parity_modes = [m.strip() for m in args.parity_modes.split(",") if m.strip()]
    prompts = DEFAULT_PARITY_PROMPTS[: max(1, min(len(DEFAULT_PARITY_PROMPTS), args.parity_prompts))]

    core_primary_suites = [s for s in suites if s in ("parity", "scaling", "late_admission", "early_dropout")]
    want_opencode = "opencode_stress" in suites
    oc_ctx = args.opencode_context_length if args.opencode_context_length > 0 else args.context_length
    separate_oc_server = want_opencode and bool(core_primary_suites) and (oc_ctx != args.context_length)
    primary_ctx = args.context_length if core_primary_suites else oc_ctx

    base_parity = None
    sc_base = None
    telemetry = HardwareTelemetrySampler()
    telemetry.start()
    report: Dict[str, Any] = {
        "schema": 1,
        "meta": {
            "binary": str(args.binary),
            "model": str(args.model),
            "device": args.device or "auto",
            "mtp_model": str(args.mtp_model) if args.mtp_model else "embedded",
            "mtp_depth_policy": args.mtp_depth_policy,
            "parallel": args.parallel,
            "context_length": primary_ctx,
            "suites": suites,
            "batch_sizes": batch_sizes,
            "parity_batch_sizes": parity_batch_sizes,
            "parity_tokens": args.parity_tokens,
            "parity_modes": parity_modes,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "calibration_logs": calibration_logs,
        "overall_passed": True,
    }
    try:
        if not args.skip_no_mtp and ("parity" in suites or "scaling" in suites):
            with ManagedServer(
                args.binary, args.model, args.host, args.port, args.parallel, args.context_length,
                no_mtp_extra, args.log_dir / "server_no_mtp.log", args.startup_timeout,
            ) as srv_base:
                calibration_logs["no_mtp"] = srv_base.calibration_lines
                b_model = discover_model_id(args.host, args.port)
                if "parity" in suites:
                    base_parity = asyncio.run(
                        collect_parity_lane(
                            args.host, args.port, b_model,
                            prompts, parity_batch_sizes, args.parity_tokens, parity_modes, args.seed,
                        )
                    )
                if "scaling" in suites:
                    sc_base = asyncio.run(
                        run_scaling_sweep(
                            args.host, args.port, b_model, "no_mtp",
                            batch_sizes, args.scaling_tokens, args.scaling_prompt_words,
                            args.slo_ttft_ms, args.slo_tpot_ms, telemetry, args.include_prefix_cache,
                        )
                    )

        with ManagedServer(
            args.binary, args.model, args.host, args.port, args.parallel, primary_ctx,
            mtp_extra, args.log_dir / "server_mtp.log", args.startup_timeout,
        ) as srv_mtp:
            calibration_logs["mtp"] = srv_mtp.calibration_lines
            p_model = discover_model_id(args.host, args.port)
            report["meta"]["model_id"] = p_model
            report["meta"]["mtp_startup_s"] = round(srv_mtp.startup_s, 2)

            if "parity" in suites:
                cand_parity = asyncio.run(
                    collect_parity_lane(
                        args.host, args.port, p_model,
                        prompts, parity_batch_sizes, args.parity_tokens, parity_modes, args.seed,
                    )
                )
                parity_res = evaluate_parity(base_parity, cand_parity, min_tokens=args.parity_tokens)
                report["parity"] = parity_res
                report["overall_passed"] = report["overall_passed"] and parity_res["passed"]

            if "scaling" in suites:
                report["scaling"] = {}
                if sc_base is not None:
                    report["scaling"]["no_mtp"] = sc_base
                    report["overall_passed"] = report["overall_passed"] and sc_base["passed"]
                sc_mtp = asyncio.run(
                    run_scaling_sweep(
                        args.host, args.port, p_model, "mtp",
                        batch_sizes, args.scaling_tokens, args.scaling_prompt_words,
                        args.slo_ttft_ms, args.slo_tpot_ms, telemetry, args.include_prefix_cache,
                    )
                )
                report["scaling"]["mtp"] = sc_mtp
                report["overall_passed"] = report["overall_passed"] and sc_mtp["passed"]

            if "late_admission" in suites:
                la = asyncio.run(
                    run_late_admission_test(
                        args.host, args.port, p_model,
                        args.parallel, args.lifecycle_tokens, telemetry,
                    )
                )
                report["late_admission"] = la
                report["overall_passed"] = report["overall_passed"] and la["passed"]

            if "early_dropout" in suites:
                ed = asyncio.run(
                    run_early_dropout_test(
                        args.host, args.port, p_model,
                        args.parallel, args.lifecycle_tokens, telemetry,
                    )
                )
                report["early_dropout"] = ed
                report["overall_passed"] = report["overall_passed"] and ed["passed"]

            if want_opencode and not separate_oc_server:
                oc = run_opencode_stress_test(
                    args.host, args.port, p_model,
                    args.parallel, oc_ctx, args, telemetry,
                )
                report["opencode_stress"] = oc
                report["overall_passed"] = report["overall_passed"] and oc["passed"]

        if want_opencode and separate_oc_server:
            with ManagedServer(
                args.binary, args.model, args.host, args.port, args.parallel, oc_ctx,
                mtp_extra, args.log_dir / "server_opencode.log", args.startup_timeout,
            ) as srv_oc:
                calibration_logs["opencode_mtp"] = srv_oc.calibration_lines
                oc_model = discover_model_id(args.host, args.port)
                oc = run_opencode_stress_test(
                    args.host, args.port, oc_model,
                    args.parallel, oc_ctx, args, telemetry,
                )
                report["opencode_stress"] = oc
                report["overall_passed"] = report["overall_passed"] and oc["passed"]
    finally:
        telemetry.stop()
        report["hardware_telemetry"] = telemetry.summarize()

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.base_url:
        primary_hp = parse_base_url(args.base_url)
        baseline_hp = parse_base_url(args.baseline_url) if args.baseline_url else None
        report = asyncio.run(execute_against_endpoints(args, primary_hp, baseline_hp, {}))
    else:
        report = run_managed(args)

    print_summary(report)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"Wrote JSON report to {args.output_json}")
    return 0 if report["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
