#!/usr/bin/env python3
"""Canonical Batched Serving Performance, Parity & Lifecycle Validation Suite for Llaminar V2.

Model- and backend-agnostic harness exercising a live ``llaminar2 serve`` HTTP/SSE server
(CUDA, ROCm, CPU; single-device, TP, PP, or hybrid GPU+CPU; embedded MTP or external
``--mtp-model`` DSpark/NextN; managed server lifecycle or external ``--base-url``).

Suites (selectable via ``--suites``):
  1. parity            Exact raw token-ID parity (``return_token_ids=true``) across >=384
                       generated tokens for solo vs batched and no-MTP vs MTP, covering both
                       greedy (temperature=0) and seeded stochastic sampling.
  2. scaling           vLLM-equivalent continuous-batching scaling sweep across batch sizes
                       (request/input/output/total/decode throughput, TTFT/ITL/TPOT/E2EL
                       mean/median/p90/p95/p99/std, goodput req/s & ratio, prefix-cache hit
                       rate, MTP speedup vs no-MTP, normalized Llaminar /stats or vLLM
                       /metrics deltas, and optional GPU telemetry).
  3. late_admission    Dynamic mid-batch admission while a base batch is actively decoding:
                       proves non-blocking overlap (late first token arrives before base
                       completes), measures prefill-induced ITL transition jitter on active
                       decoders, and checks exact output parity for both base and late clients.
  4. early_dropout     Mid-batch abrupt client disconnect (TCP SO_LINGER hard RST) on half
                       the seats, followed by immediate replacement admission into reclaimed
                       seats: verifies zero survivor corruption, exact replacement parity,
                       reclamation latency, and clean post-test /health + idle state.
  5. tool_prefix_cache Multi-seat OpenAI tool-calling & prefix-cache efficiency suite
                       testing concurrent seats across 4 sequential tool-call steps in BOTH
                       interleaved and merged-step histories (catching PR #150-style prefix
                       cache breaks across collapsed tool steps, cross-seat shared-prefix
                       reuse, cross-seat cache thrashing, TTFT growth, and tool emission
                       efficiency). Works identically against Llaminar and vLLM.
  6. opencode_stress   Live multi-session coding-agent stress using the qualified OpenCode
                       CLI (via ``tests/v2/e2e/server/opencode_tool_stress.py``) with
                       concurrent multi-phase sessions: verifies tool-calling protocol
                       integrity, <5% model tool errors, cross-seat overlap, per-seat wire
                       prefix-cache reuse, tool-call efficiency, VRAM/health stability, and
                       zero leaked active seats.

Cross-engine comparison:
  Run identically against vLLM (``--base-url http://...:8000 --backend-label vllm``) and
  Llaminar (``--base-url http://...:8080 --backend-label llaminar``), then compare with
  ``--compare-json vllm.json llaminar.json``.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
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
        return {"count": 0, "mean": 0.0, "median": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "std": 0.0}
    p50 = round(percentile(values, 50), 3)
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 3),
        "median": p50,
        "p50": p50,
        "p90": round(percentile(values, 90), 3),
        "p95": round(percentile(values, 95), 3),
        "p99": round(percentile(values, 99), 3),
        "max": round(max(values), 3),
        "std": round(statistics.pstdev(values), 3) if len(values) > 1 else 0.0,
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
    content_text: str = ""
    finish_reason: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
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


def http_text(host: str, port: int, path: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(f"http://{host}:{port}{path}", method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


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


_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")


def parse_prometheus_text(text: str) -> Dict[str, float]:
    """Sum Prometheus counter/gauge values by metric name (vLLM /metrics compatibility)."""
    totals: Dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        try:
            val = float(m.group(2))
        except ValueError:
            continue
        if math.isfinite(val):
            totals[name] = totals.get(name, 0.0) + val
    return totals


def detect_server_flavor(host: str, port: int, explicit: str = "auto") -> str:
    if explicit and explicit != "auto":
        return explicit
    st = fetch_server_stats(host, port)
    if isinstance(st, dict) and (st.get("object") == "llaminar.stats" or "prefix_cache" in st or "requests" in st):
        return "llaminar"
    try:
        prom = http_text(host, port, "/metrics", timeout=5.0)
        if "vllm:" in prom:
            return "vllm"
    except Exception:
        pass
    return "openai"


def fetch_server_metrics_snapshot(host: str, port: int, flavor: str) -> Dict[str, Any]:
    """Return a backend-normalized server metrics snapshot (Llaminar /stats or vLLM /metrics)."""
    if flavor == "llaminar":
        st = fetch_server_stats(host, port)
        if not st:
            return {}
        reqs = st.get("requests") if isinstance(st.get("requests"), dict) else {}
        toks = st.get("tokens") if isinstance(st.get("tokens"), dict) else {}
        pc = st.get("prefix_cache") if isinstance(st.get("prefix_cache"), dict) else {}
        mtp = st.get("mtp") if isinstance(st.get("mtp"), dict) else {}
        tp = st.get("throughput") if isinstance(st.get("throughput"), dict) else {}
        return {
            "flavor": "llaminar",
            "requests_active": int(reqs.get("active", 0) or 0),
            "requests_completed": int(reqs.get("completed", reqs.get("total", 0)) or 0),
            "requests_failed": int(reqs.get("failed", 0) or 0),
            "prompt_tokens": int(toks.get("prompt", toks.get("prompt_tokens", 0)) or 0),
            "completion_tokens": int(toks.get("completion", toks.get("completion_tokens", 0)) or 0),
            "prefill_uncached_tokens": int(tp.get("prefill_uncached_tokens", 0) or 0),
            "prefix_cache_lookups": int(pc.get("lookups", 0) or 0),
            "prefix_cache_full_hits": int(pc.get("full_hits", 0) or 0),
            "prefix_cache_partial_hits": int(pc.get("partial_hits", 0) or 0),
            "prefix_cache_misses": int(pc.get("misses", 0) or 0),
            "prefix_cache_bypassed": int(pc.get("bypassed", 0) or 0),
            "prefix_cache_queries": int(pc.get("requested_tokens", 0) or 0),
            "prefix_cache_hits": int(pc.get("matched_tokens", 0) or 0),
            "spec_draft_tokens": int(mtp.get("draft_tokens", 0) or 0),
            "spec_accepted_tokens": int(mtp.get("accepted_tokens", 0) or 0),
            "kv_cache_usage_pct": None,
        }
    if flavor == "vllm":
        try:
            prom = parse_prometheus_text(http_text(host, port, "/metrics", timeout=5.0))
        except Exception:
            return {}
        if not prom:
            return {}
        # Support both vLLM V0 and V1 metric naming conventions.
        queries = prom.get("vllm:prefix_cache_queries_total", prom.get("vllm:gpu_prefix_cache_queries_total", 0.0))
        hits = prom.get("vllm:prefix_cache_hits_total", prom.get("vllm:gpu_prefix_cache_hits_total", 0.0))
        kv_frac = prom.get("vllm:kv_cache_usage_perc", prom.get("vllm:gpu_cache_usage_perc", None))
        return {
            "flavor": "vllm",
            "requests_active": int(round(prom.get("vllm:num_requests_running", 0.0))),
            "requests_completed": int(round(prom.get("vllm:request_success_total", 0.0))),
            "requests_failed": 0,
            "prompt_tokens": int(round(prom.get("vllm:prompt_tokens_total", 0.0))),
            "completion_tokens": int(round(prom.get("vllm:generation_tokens_total", 0.0))),
            "prefill_uncached_tokens": max(0, int(round(prom.get("vllm:prompt_tokens_total", 0.0) - hits))),
            "prefix_cache_lookups": 0,
            "prefix_cache_full_hits": 0,
            "prefix_cache_partial_hits": 0,
            "prefix_cache_misses": 0,
            "prefix_cache_bypassed": 0,
            "prefix_cache_queries": int(round(queries)),
            "prefix_cache_hits": int(round(hits)),
            "spec_draft_tokens": int(round(prom.get("vllm:spec_decode_num_draft_tokens_total", 0.0))),
            "spec_accepted_tokens": int(round(prom.get("vllm:spec_decode_num_accepted_tokens_total", 0.0))),
            "kv_cache_usage_pct": round(float(kv_frac) * 100.0, 2) if kv_frac is not None else None,
        }
    return {}


def diff_server_metrics(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    if not before or not after:
        return {}
    counter_keys = (
        "requests_completed",
        "requests_failed",
        "prompt_tokens",
        "completion_tokens",
        "prefill_uncached_tokens",
        "prefix_cache_lookups",
        "prefix_cache_full_hits",
        "prefix_cache_partial_hits",
        "prefix_cache_misses",
        "prefix_cache_bypassed",
        "prefix_cache_queries",
        "prefix_cache_hits",
        "spec_draft_tokens",
        "spec_accepted_tokens",
    )
    out: Dict[str, Any] = {"flavor": after.get("flavor", before.get("flavor", "unknown"))}
    for k in counter_keys:
        out[k] = max(0, int(after.get(k, 0) or 0) - int(before.get(k, 0) or 0))
    q = out["prefix_cache_queries"]
    h = out["prefix_cache_hits"]
    out["prefix_cache_token_reuse_rate"] = round(h / q, 4) if q > 0 else None
    d = out["spec_draft_tokens"]
    a = out["spec_accepted_tokens"]
    out["spec_acceptance_rate"] = round(a / d, 4) if d > 0 else None
    if after.get("kv_cache_usage_pct") is not None:
        out["kv_cache_usage_pct"] = after["kv_cache_usage_pct"]
    return out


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
    server_flavor: str = "llaminar",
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
    }
    if return_token_ids and server_flavor in ("llaminar", "vllm"):
        body["return_token_ids"] = True
    if return_runtime_summary and server_flavor == "llaminar":
        body["return_runtime_summary"] = True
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
        res.content_text = content
        res.text = (reasoning + "\n" + content) if (reasoning and content) else (reasoning or content)
        res.finish_reason = str(choices[0].get("finish_reason") or "")
        if isinstance(msg.get("tool_calls"), list):
            res.tool_calls = list(msg["tool_calls"])
        usage = data.get("usage") or {}
        res.prompt_tokens = int(usage.get("prompt_tokens") or 0)
        res.completion_tokens = int(usage.get("completion_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        res.cached_tokens = int(details.get("cached_tokens") or 0)
        tids = data.get("token_ids") or {}
        if isinstance(tids, dict):
            res.prompt_token_ids = [int(x) for x in (tids.get("prompt") or [])]
            res.completion_token_ids = [int(x) for x in (tids.get("completion") or [])]
        elif isinstance(choices[0].get("token_ids"), list):
            res.completion_token_ids = [int(x) for x in choices[0]["token_ids"]]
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
    prompt: str = "",
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_p: Optional[float] = None,
    seed: Optional[int] = None,
    abort_after_chunks: Optional[int] = None,
    hard_rst: bool = True,
    timeout_s: float = 600.0,
    messages: Optional[List[Dict[str, Any]]] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
) -> CompletionResult:
    """Send a streaming SSE /v1/chat/completions request with exact chunk timing, tool-call assembly, and optional TCP RST."""
    res = CompletionResult(req_id=req_id)
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools is not None:
        body["tools"] = tools
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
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
        tool_accum: Dict[int, Dict[str, Any]] = {}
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
                tc_deltas = delta.get("tool_calls") or []
                has_tc_payload = False
                if isinstance(tc_deltas, list):
                    for tcd in tc_deltas:
                        if not isinstance(tcd, dict):
                            continue
                        idx = int(tcd.get("index", 0) or 0)
                        entry = tool_accum.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tcd.get("id"):
                            entry["id"] = str(tcd["id"])
                            has_tc_payload = True
                        if tcd.get("type"):
                            entry["type"] = str(tcd["type"])
                        fn = tcd.get("function") or {}
                        if isinstance(fn, dict):
                            if fn.get("name"):
                                entry["function"]["name"] += str(fn["name"])
                                has_tc_payload = True
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += str(fn["arguments"])
                                has_tc_payload = True
                if piece or rpiece or has_tc_payload:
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
        res.content_text = content_s
        res.text = (reason_s + "\n" + content_s) if (reason_s and content_s) else (reason_s or content_s)
        res.tool_calls = [tool_accum[k] for k in sorted(tool_accum)]
        if res.completion_tokens == 0:
            res.completion_tokens = res.chunk_count
        res.ok = res.chunk_count > 0 or res.completion_tokens > 0 or bool(res.tool_calls)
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
    server_flavor: str = "llaminar",
) -> Dict[str, Any]:
    """Run solo and batched non-streaming requests returning exact completion token IDs."""
    lane_out: Dict[str, Any] = {"modes": {}, "server_flavor": server_flavor}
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
                server_flavor=server_flavor,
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
                        server_flavor=server_flavor,
                    )
                )
            results = await asyncio.gather(*tasks)
            mode_data["batches"][str(b)] = list(zip(prompt_names, results))

        lane_out["modes"][mode] = mode_data
    return lane_out


def _compare_parity_pair(
    ref_r: CompletionResult,
    cand_r: CompletionResult,
    min_tokens: int,
    require_token_ids: bool,
) -> Tuple[int, int, bool, bool, Optional[Dict[str, Any]], bool]:
    """Compare token IDs (mandatory on Llaminar) or exact text on external servers without token_ids."""
    have_ids = bool(ref_r.completion_token_ids) and bool(cand_r.completion_token_ids)
    if require_token_ids or have_ids:
        ref_len = len(ref_r.completion_token_ids)
        cand_len = len(cand_r.completion_token_ids)
        diff = (
            first_token_diff(ref_r.completion_token_ids, cand_r.completion_token_ids)
            if (ref_r.ok and cand_r.ok)
            else {"error": cand_r.error or ref_r.error}
        )
        enough = ref_r.ok and cand_r.ok and ref_len >= min_tokens and cand_len >= min_tokens
        exact_ids = diff is None and ref_r.ok and cand_r.ok and have_ids
        passed = ref_r.ok and cand_r.ok and diff is None and enough and (have_ids or not require_token_ids)
        return ref_len, cand_len, exact_ids, enough, diff, passed
    # Non-Llaminar external server (e.g. vanilla OpenAI/vLLM without return_token_ids): compare exact text & usage count.
    ref_len = ref_r.completion_tokens
    cand_len = cand_r.completion_tokens
    diff = first_text_diff(ref_r.text, cand_r.text) if (ref_r.ok and cand_r.ok) else {"error": cand_r.error or ref_r.error}
    enough = ref_r.ok and cand_r.ok and ref_len >= min_tokens and cand_len >= min_tokens
    passed = ref_r.ok and cand_r.ok and diff is None and enough
    return ref_len, cand_len, False, enough, diff, passed


def evaluate_parity(
    baseline: Optional[Dict[str, Any]],
    candidate: Dict[str, Any],
    min_tokens: int,
) -> Dict[str, Any]:
    """Compare exact completion token IDs across solo/batched and baseline(no-MTP)/candidate(MTP)."""
    checks: List[Dict[str, Any]] = []
    all_passed = True
    require_token_ids = candidate.get("server_flavor", "llaminar") == "llaminar"

    for mode, cand_mode in candidate["modes"].items():
        base_mode = baseline["modes"][mode] if baseline is not None else None
        # Reference per prompt: solo no-MTP when available, else solo candidate.
        refs: Dict[str, CompletionResult] = {}
        for name, cand_r in cand_mode["solo"].items():
            ref_r = base_mode["solo"][name] if base_mode is not None else cand_r
            refs[name] = ref_r

            ref_len, cand_len, exact_ids, enough, diff, passed = _compare_parity_pair(
                ref_r, cand_r, min_tokens, require_token_ids
            )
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
                "exact_token_ids": exact_ids,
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
                    ref_len, cand_len, exact_ids, enough, diff, passed = _compare_parity_pair(
                        ref_r, br, min_tokens, require_token_ids
                    )
                    if not passed:
                        all_passed = False
                    checks.append({
                        "check": f"batch{b_str}_{mode}_nomtp_slot{slot}_{name}",
                        "mode": mode,
                        "batch_size": int(b_str),
                        "prompt": name,
                        "ref_tokens": ref_len,
                        "cand_tokens": cand_len,
                        "min_required_tokens": min_tokens,
                        "finish_reason": br.finish_reason,
                        "exact_token_ids": exact_ids,
                        "met_min_tokens": enough,
                        "passed": passed,
                        "diff": diff,
                    })

        # Check batched candidate (MTP) vs solo reference
        for b_str, pairs in cand_mode["batches"].items():
            for slot, (name, cr) in enumerate(pairs):
                ref_r = refs[name]
                ref_len, cand_len, exact_ids, enough, diff, passed = _compare_parity_pair(
                    ref_r, cr, min_tokens, require_token_ids
                )
                if not passed:
                    all_passed = False
                checks.append({
                    "check": f"batch{b_str}_{mode}_mtp_slot{slot}_{name}",
                    "mode": mode,
                    "batch_size": int(b_str),
                    "prompt": name,
                    "ref_tokens": ref_len,
                    "cand_tokens": cand_len,
                    "min_required_tokens": min_tokens,
                    "finish_reason": cr.finish_reason,
                    "exact_token_ids": exact_ids,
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
        "require_token_ids": require_token_ids,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Suite 2: vLLM-Equivalent Batch Scaling Sweep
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
    slo_e2el_ms: Optional[float] = None,
    server_flavor: str = "llaminar",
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
        if server_flavor == "llaminar":
            reset_server_stats(host, port)

        prompts = [make_scaling_prompt(prompt_cursor + i, target_words=prompt_words, shared_prefix=shared_prefix) for i in range(b)]
        prompt_cursor += b

        # For prefix_warm, prime the shared prefix once first.
        if wave_kind == "prefix_warm":
            await stream_chat_request(host, port, model_id, f"prime_{phase}", prompts[0], max_tokens=8, temperature=0.0)
            if server_flavor == "llaminar":
                reset_server_stats(host, port)

        metrics_before = fetch_server_metrics_snapshot(host, port, server_flavor)
        t0 = time.monotonic()
        results = await asyncio.gather(
            *[
                stream_chat_request(host, port, model_id, f"{phase}_r{i}", p, max_tokens=max_tokens, temperature=0.0)
                for i, p in enumerate(prompts)
            ]
        )
        wall_s = time.monotonic() - t0
        stats_after = fetch_server_stats(host, port) if server_flavor == "llaminar" else {}
        metrics_after = fetch_server_metrics_snapshot(host, port, server_flavor)
        metrics_delta = diff_server_metrics(metrics_before, metrics_after)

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
        e2el_ms = [r.total_s * 1000.0 for r in ok_res]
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

        req_throughput = len(ok_res) / max(1e-6, wall_s)
        input_tps = total_prompt_tok / max(1e-6, wall_s)
        agg_output_tps = total_comp_tok / max(1e-6, wall_s)
        total_tok_tps = (total_prompt_tok + total_comp_tok) / max(1e-6, wall_s)
        agg_decode_tps = total_comp_tok / dec_span_s
        agg_prefill_tps = total_prompt_tok / max(1e-6, max(r.ttft_s for r in ok_res)) if ok_res else 0.0
        good_count = sum(
            1
            for r in ok_res
            if r.first_tok_t > 0.0
            and (r.ttft_s * 1000.0) <= slo_ttft_ms
            and (((r.finish_t - r.first_tok_t) / max(1, r.completion_tokens - 1)) * 1000.0) <= slo_tpot_ms
            and (slo_e2el_ms is None or (r.total_s * 1000.0) <= slo_e2el_ms)
        )

        if wave_kind == "cold" and b == min(batch_sizes):
            b1_decode_tps = agg_decode_tps

        rows.append({
            "lane": lane_name,
            "wave": wave_kind,
            "batch_size": b,
            "ok_requests": len(ok_res),
            "completed": len(ok_res),
            "failed": b - len(ok_res),
            "total_requests": b,
            "wall_s": round(wall_s, 3),
            "benchmark_duration_s": round(wall_s, 3),
            "request_throughput_req_s": round(req_throughput, 3),
            "prompt_tokens": total_prompt_tok,
            "total_input_tokens": total_prompt_tok,
            "cached_tokens": total_cached_tok,
            "total_cached_tokens": total_cached_tok,
            "prefix_cache_hit_rate": round(total_cached_tok / total_prompt_tok, 4) if total_prompt_tok > 0 else 0.0,
            "completion_tokens": total_comp_tok,
            "total_output_tokens": total_comp_tok,
            "input_throughput_tok_s": round(input_tps, 2),
            "output_throughput_tok_s": round(agg_output_tps, 2),
            "total_token_throughput_tok_s": round(total_tok_tps, 2),
            "agg_output_tok_s": round(agg_output_tps, 2),
            "agg_decode_tok_s": round(agg_decode_tps, 2),
            "agg_prefill_tok_s": round(agg_prefill_tps, 2),
            "scaling_vs_b1": round(agg_decode_tps / b1_decode_tps, 2) if (b1_decode_tps and b1_decode_tps > 0.0) else 1.0,
            "per_client_tok_s_mean": round(statistics.mean(per_client_tps), 2) if per_client_tps else 0.0,
            "ttft_ms": summarize_dist(ttfts_ms),
            "itl_ms": summarize_dist(all_itls_ms),
            "tpot_ms": summarize_dist(tpots_ms),
            "e2e_s": summarize_dist(e2e_s),
            "e2el_ms": summarize_dist(e2el_ms),
            "goodput_ratio": round(good_count / max(1, b), 3),
            "goodput_req_s": round(good_count / max(1e-6, wall_s), 3),
            "telemetry": telemetry.summarize(phase),
            "server_stats": stats_after,
            "server_metrics_delta": metrics_delta,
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
# Suite 5: Multi-Seat Tool-Calling & Prefix-Cache Efficiency (Llaminar & vLLM)
# ---------------------------------------------------------------------------
_STEP_SCOPED_CALL_ID_RE = re.compile(r"^call_[0-9a-fA-F]{16}_[0-9]+$")


def build_tool_prefix_tools() -> List[Dict[str, Any]]:
    """Canonical OpenAI function-calling schemas shared across all seats."""
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read the complete contents of a workspace source file at the given relative path.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path to inspect."},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_code",
                "description": "Search workspace source files matching a literal pattern.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Exact symbol or text pattern to locate."},
                        "path": {"type": "string", "description": "Relative file or directory path to search."},
                    },
                    "required": ["pattern", "path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_note",
                "description": "Write a concise verification note file once all inspection steps finish.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "Output filename to create."},
                        "content": {"type": "string", "description": "Exact note content to store."},
                    },
                    "required": ["filename", "content"],
                },
            },
        },
    ]


def build_tool_prefix_system_prompt(mode_salt: str) -> str:
    """Build a realistic ~700-token shared system prompt well above 64-token KV page alignment."""
    sections = [
        f"[Workspace Audit Protocol :: {mode_salt}]",
        "You are an automated systems-engineering code auditor operating inside a continuous-batched "
        "inference verification harness. You have access to three tools: read_file, grep_code, and write_note. "
        "Always execute exactly ONE tool call per assistant turn using valid JSON arguments matching the schema. "
        "Do not emit final summary text until all requested tool steps have completed.",
    ]
    for idx in range(18):
        sections.append(
            f"Rule {idx + 1:02d} ({mode_salt}): Verify paged KV-cache block alignment, seat isolation, "
            f"prefix-hash stability across sequential tool continuations, deterministic scheduling invariants, "
            f"zero cross-seat memory aliasing, and strict JSON argument fidelity for subsystem component "
            f"module_{idx:02d} (block_size=64, alignment_bytes=16, stripe={idx * 7 + 3})."
        )
    return "\n".join(sections)


def _make_tool_step_user_prompt(seat: int, num_steps: int, mode_salt: str) -> str:
    plan = [
        f"Step 1: call read_file(path='src/seat_{seat}/config.py').",
        f"Step 2: call grep_code(pattern='dispatch_batch', path='src/seat_{seat}/router.py').",
        f"Step 3: call read_file(path='src/seat_{seat}/prefix_cache.py').",
        f"Step 4: call write_note(filename='seat_{seat}_audit.txt', content='verified_{mode_salt}_seat_{seat}').",
    ][:num_steps]
    return (
        f"[Seat {seat} Audit | {mode_salt}] Execute these {num_steps} tool calls strictly one per turn "
        f"in exact order without skipping any step:\n" + "\n".join(plan) + "\nBegin with Step 1 now."
    )


def _make_tool_result_payload(seat: int, step_idx: int, num_steps: int, tool_name: str) -> str:
    lines = [
        f"# Tool output for seat={seat} step={step_idx + 1}/{num_steps} tool={tool_name}",
    ]
    for ln in range(16):
        lines.append(
            f"line_{ln:02d}: seat_{seat}_step_{step_idx + 1}_metric_{ln} = "
            f"compute_paged_prefix_checksum(seat={seat}, step={step_idx + 1}, block={ln * 64})  # ok"
        )
    if step_idx + 1 < num_steps:
        lines.append(f"[Step {step_idx + 1} complete. Immediately execute Step {step_idx + 2} with exactly one tool call.]")
    else:
        lines.append("[Final step complete.]")
    return "\n".join(lines)


def _validate_tool_call_obj(tc: Dict[str, Any]) -> Tuple[bool, bool, str]:
    """Return (valid_schema_and_json, step_scoped_id, call_id)."""
    if not isinstance(tc, dict):
        return False, False, ""
    cid = str(tc.get("id") or "")
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if not cid or not name or not isinstance(raw_args, str):
        return False, False, cid
    try:
        parsed = json.loads(raw_args)
        valid_json = isinstance(parsed, dict)
    except Exception:
        valid_json = False
    return valid_json, bool(_STEP_SCOPED_CALL_ID_RE.match(cid)), cid


async def _run_tool_prefix_mode(
    host: str,
    port: int,
    model_id: str,
    mode: str,
    seats: int,
    steps: int,
    max_tokens: int,
    tools: List[Dict[str, Any]],
    mode_salt: str,
    telemetry: HardwareTelemetrySampler,
    server_flavor: str,
) -> Dict[str, Any]:
    """Execute B concurrent seats over `steps` sequential tool turns in interleaved or merged history mode."""
    phase = f"tool_prefix_{mode}"
    telemetry.set_phase(phase)
    sys_prompt = build_tool_prefix_system_prompt(mode_salt)
    metrics_before = fetch_server_metrics_snapshot(host, port, server_flavor)

    # Per-seat history state
    # Each element in seat_history[s] is (assistant_tool_call_dict, tool_result_str).
    seat_user_prompts = [_make_tool_step_user_prompt(s, steps, mode_salt) for s in range(seats)]
    seat_history: List[List[Tuple[Dict[str, Any], str]]] = [[] for _ in range(seats)]
    seat_step_rows: List[List[Dict[str, Any]]] = [[] for _ in range(seats)]
    step_summaries: List[Dict[str, Any]] = []

    total_calls_expected = 0
    total_calls_emitted = 0
    total_calls_valid_json = 0
    total_step_scoped_ids = 0
    all_ttfts_ms: List[float] = []
    all_tpots_ms: List[float] = []
    all_itls_ms: List[float] = []
    all_e2els_ms: List[float] = []

    t_mode0 = time.monotonic()
    for step_idx in range(steps):
        req_tasks = []
        for s in range(seats):
            msgs: List[Dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": seat_user_prompts[s]},
            ]
            if seat_history[s]:
                if mode == "interleaved":
                    for tc_obj, tool_out in seat_history[s]:
                        msgs.append({"role": "assistant", "content": "", "tool_calls": [tc_obj]})
                        msgs.append({"role": "tool", "tool_call_id": tc_obj["id"], "content": tool_out})
                elif mode == "merged":
                    # Exact PR #150 pattern: collapse all prior assistant tool calls into ONE
                    # assistant message followed by all corresponding tool result messages.
                    msgs.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [tc_obj for tc_obj, _ in seat_history[s]],
                        }
                    )
                    for tc_obj, tool_out in seat_history[s]:
                        msgs.append({"role": "tool", "tool_call_id": tc_obj["id"], "content": tool_out})
                else:
                    raise ValueError(f"unknown tool prefix mode: {mode}")

            req_tasks.append(
                stream_chat_request(
                    host,
                    port,
                    model_id,
                    f"{phase}_step{step_idx + 1}_s{s}",
                    max_tokens=max_tokens,
                    temperature=0.0,
                    messages=msgs,
                    tools=tools,
                    tool_choice="auto",
                )
            )

        t_step0 = time.monotonic()
        results = await asyncio.gather(*req_tasks)
        step_wall_s = time.monotonic() - t_step0

        step_prompt_tok = 0
        step_cached_tok = 0
        step_comp_tok = 0
        step_ttfts: List[float] = []
        step_tpots: List[float] = []
        step_e2els: List[float] = []
        step_emitted = 0
        step_valid_json = 0

        for s, r in enumerate(results):
            total_calls_expected += 1
            step_prompt_tok += r.prompt_tokens
            step_cached_tok += r.cached_tokens
            step_comp_tok += r.completion_tokens
            if r.ok and r.first_tok_t > 0.0:
                ttft_ms = r.ttft_s * 1000.0
                step_ttfts.append(ttft_ms)
                all_ttfts_ms.append(ttft_ms)
                if r.completion_tokens > 1:
                    tpot_ms = ((r.finish_t - r.first_tok_t) / max(1, r.completion_tokens - 1)) * 1000.0
                    step_tpots.append(tpot_ms)
                    all_tpots_ms.append(tpot_ms)
                all_itls_ms.extend(r.itls_ms)
            if r.ok:
                e2el = r.total_s * 1000.0
                step_e2els.append(e2el)
                all_e2els_ms.append(e2el)

            emitted_tc: Optional[Dict[str, Any]] = None
            valid_tc = False
            scoped_id = False
            if r.ok and r.tool_calls:
                emitted_tc = r.tool_calls[0]
                valid_tc, scoped_id, _ = _validate_tool_call_obj(emitted_tc)
                step_emitted += 1
                total_calls_emitted += 1
                if valid_tc:
                    step_valid_json += 1
                    total_calls_valid_json += 1
                if scoped_id:
                    total_step_scoped_ids += 1

            hit_rate = (r.cached_tokens / r.prompt_tokens) if r.prompt_tokens > 0 else 0.0
            seat_step_rows[s].append(
                {
                    "step": step_idx + 1,
                    "ok": r.ok,
                    "error": r.error,
                    "prompt_tokens": r.prompt_tokens,
                    "cached_tokens": r.cached_tokens,
                    "uncached_tokens": max(0, r.prompt_tokens - r.cached_tokens),
                    "cache_hit_rate": round(hit_rate, 4),
                    "completion_tokens": r.completion_tokens,
                    "ttft_ms": round(r.ttft_s * 1000.0, 2) if r.first_tok_t > 0.0 else 0.0,
                    "e2el_ms": round(r.total_s * 1000.0, 2),
                    "emitted_tool_call": emitted_tc is not None,
                    "valid_tool_json": valid_tc,
                    "step_scoped_id": scoped_id,
                    "tool_call_id": (emitted_tc or {}).get("id", ""),
                    "tool_name": ((emitted_tc or {}).get("function") or {}).get("name", ""),
                }
            )

            # Advance seat history using the exact server-emitted tool call (preserving server call_id!).
            if emitted_tc is not None:
                tname = str((emitted_tc.get("function") or {}).get("name") or "read_file")
                seat_history[s].append((emitted_tc, _make_tool_result_payload(s, step_idx, steps, tname)))

        uncached_tok = max(0, step_prompt_tok - step_cached_tok)
        step_summaries.append(
            {
                "step": step_idx + 1,
                "seats": seats,
                "ok_requests": sum(1 for r in results if r.ok),
                "wall_s": round(step_wall_s, 3),
                "prompt_tokens": step_prompt_tok,
                "cached_tokens": step_cached_tok,
                "uncached_tokens": uncached_tok,
                "cache_hit_rate": round(step_cached_tok / step_prompt_tok, 4) if step_prompt_tok > 0 else 0.0,
                "completion_tokens": step_comp_tok,
                "tool_calls_emitted": step_emitted,
                "tool_calls_valid_json": step_valid_json,
                "ttft_ms": summarize_dist(step_ttfts),
                "tpot_ms": summarize_dist(step_tpots),
                "e2el_ms": summarize_dist(step_e2els),
                "effective_prefill_tok_s": round(step_prompt_tok / max(1e-6, max(step_ttfts) / 1000.0), 1)
                if step_ttfts
                else 0.0,
            }
        )

    # Cross-seat shared-prefix probe (interleaved mode only): a brand-new seat submits the
    # exact same system prompt + tools schema to prove cross-seat shared prefix reuse.
    shared_probe: Optional[Dict[str, Any]] = None
    if mode == "interleaved":
        probe_msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": _make_tool_step_user_prompt(seats + 99, steps, mode_salt)},
        ]
        pr = await stream_chat_request(
            host,
            port,
            model_id,
            f"{phase}_shared_probe",
            max_tokens=max_tokens,
            temperature=0.0,
            messages=probe_msgs,
            tools=tools,
            tool_choice="auto",
        )
        shared_probe = {
            "ok": pr.ok,
            "prompt_tokens": pr.prompt_tokens,
            "cached_tokens": pr.cached_tokens,
            "cache_hit_rate": round(pr.cached_tokens / pr.prompt_tokens, 4) if pr.prompt_tokens > 0 else 0.0,
            "ttft_ms": round(pr.ttft_s * 1000.0, 2) if pr.first_tok_t > 0.0 else 0.0,
            "emitted_tool_call": bool(pr.tool_calls),
        }

    mode_wall_s = time.monotonic() - t_mode0
    metrics_after = fetch_server_metrics_snapshot(host, port, server_flavor)
    metrics_delta = diff_server_metrics(metrics_before, metrics_after)

    # Continuation metrics:
    # - interleaved: steps 2..N test single-step & multi-step tool continuation reuse.
    # - merged: steps 3..N are where >=2 prior steps collapse into one assistant message (PR #150!).
    cont_start = 2 if mode == "interleaved" else min(3, steps)
    cont_steps = [st for st in step_summaries if st["step"] >= cont_start]
    cont_prompt = sum(st["prompt_tokens"] for st in cont_steps)
    cont_cached = sum(st["cached_tokens"] for st in cont_steps)
    cont_hit_rate = round(cont_cached / cont_prompt, 4) if cont_prompt > 0 else 0.0

    # Step-over-step incremental caching for steps >= 3: measures what fraction of
    # prior tool-turn prompt growth was actually cached on the next turn.
    # Invariant to static system-prompt length: catches PR #150 collapsed tool-step
    # breaks (where cached_tokens freezes at system+user -> 0.0% incremental reuse)
    # even when the static system+user prefix alone exceeds 50% of total tokens.
    inc_added_prompt = 0
    inc_added_cached = 0
    for idx in range(2, len(step_summaries)):
        prev_growth = max(0, step_summaries[idx - 1]["prompt_tokens"] - step_summaries[idx - 2]["prompt_tokens"])
        cache_growth = max(0, step_summaries[idx]["cached_tokens"] - step_summaries[idx - 1]["cached_tokens"])
        inc_added_prompt += prev_growth
        inc_added_cached += min(prev_growth, cache_growth) if prev_growth > 0 else 0
    inc_step_cache_rate = round(inc_added_cached / inc_added_prompt, 4) if inc_added_prompt > 0 else 0.0

    # Per-seat continuation & incremental step hit rates detect cross-seat cache thrashing!
    per_seat_cont_rates: List[float] = []
    per_seat_inc_rates: List[float] = []
    for s in range(seats):
        s_rows = [row for row in seat_step_rows[s] if row["step"] >= cont_start]
        sp = sum(row["prompt_tokens"] for row in s_rows)
        sc = sum(row["cached_tokens"] for row in s_rows)
        per_seat_cont_rates.append(round(sc / sp, 4) if sp > 0 else 0.0)
        s_all = seat_step_rows[s]
        s_inc_p = 0
        s_inc_c = 0
        for idx in range(2, len(s_all)):
            pg = max(0, s_all[idx - 1]["prompt_tokens"] - s_all[idx - 2]["prompt_tokens"])
            cg = max(0, s_all[idx]["cached_tokens"] - s_all[idx - 1]["cached_tokens"])
            s_inc_p += pg
            s_inc_c += min(pg, cg) if pg > 0 else 0
        per_seat_inc_rates.append(round(s_inc_c / s_inc_p, 4) if s_inc_p > 0 else 0.0)

    step2_ttft = step_summaries[1]["ttft_ms"]["p50"] if len(step_summaries) >= 2 else 0.0
    last_ttft = step_summaries[-1]["ttft_ms"]["p50"] if step_summaries else 0.0
    ttft_growth_ratio = round(last_ttft / step2_ttft, 2) if step2_ttft > 0.0 else 1.0

    emission_rate = round(total_calls_emitted / max(1, total_calls_expected), 4)
    valid_json_rate = round(total_calls_valid_json / max(1, total_calls_emitted), 4) if total_calls_emitted > 0 else 0.0
    step_scoped_rate = round(total_step_scoped_ids / max(1, total_calls_emitted), 4) if total_calls_emitted > 0 else 0.0

    return {
        "mode": mode,
        "seats": seats,
        "steps": steps,
        "wall_s": round(mode_wall_s, 3),
        "continuation_start_step": cont_start,
        "continuation_prompt_tokens": cont_prompt,
        "continuation_cached_tokens": cont_cached,
        "continuation_cache_hit_rate": cont_hit_rate,
        "incremental_step_prompt_tokens": inc_added_prompt,
        "incremental_step_cached_tokens": inc_added_cached,
        "incremental_step_cache_rate": inc_step_cache_rate,
        "per_seat_continuation_hit_rates": per_seat_cont_rates,
        "min_seat_continuation_hit_rate": min(per_seat_cont_rates) if per_seat_cont_rates else 0.0,
        "max_seat_continuation_hit_rate": max(per_seat_cont_rates) if per_seat_cont_rates else 0.0,
        "per_seat_incremental_step_rates": per_seat_inc_rates,
        "min_seat_incremental_step_rate": min(per_seat_inc_rates) if per_seat_inc_rates else 0.0,
        "max_seat_incremental_step_rate": max(per_seat_inc_rates) if per_seat_inc_rates else 0.0,
        "ttft_growth_ratio_last_vs_step2": ttft_growth_ratio,
        "tool_calls_expected": total_calls_expected,
        "tool_calls_emitted": total_calls_emitted,
        "tool_calls_valid_json": total_calls_valid_json,
        "tool_call_emission_rate": emission_rate,
        "tool_call_valid_json_rate": valid_json_rate,
        "step_scoped_id_rate": step_scoped_rate,
        "ttft_ms": summarize_dist(all_ttfts_ms),
        "tpot_ms": summarize_dist(all_tpots_ms),
        "itl_ms": summarize_dist(all_itls_ms),
        "e2el_ms": summarize_dist(all_e2els_ms),
        "shared_prefix_probe": shared_probe,
        "steps_detail": step_summaries,
        "server_metrics_delta": metrics_delta,
        "telemetry": telemetry.summarize(phase),
    }


async def run_tool_prefix_cache_suite(
    host: str,
    port: int,
    model_id: str,
    parallel: int,
    args: argparse.Namespace,
    telemetry: HardwareTelemetrySampler,
    server_flavor: str = "llaminar",
) -> Dict[str, Any]:
    """Verify multi-seat tool-calling efficiency and prefix-cache continuity (interleaved + merged)."""
    seats = args.tool_prefix_seats if args.tool_prefix_seats > 0 else (max(2, min(parallel, 4)) if parallel >= 2 else 1)
    steps = max(3, int(args.tool_prefix_steps))
    max_tokens = max(64, int(getattr(args, "tool_prefix_max_tokens", 1024)))
    tools = build_tool_prefix_tools()
    run_salt = f"r{int(time.time()) % 100000}"

    interleaved = await _run_tool_prefix_mode(
        host, port, model_id, "interleaved", seats, steps, max_tokens,
        tools, f"{run_salt}_interleaved", telemetry, server_flavor,
    )
    merged = await _run_tool_prefix_mode(
        host, port, model_id, "merged", seats, steps, max_tokens,
        tools, f"{run_salt}_merged", telemetry, server_flavor,
    )

    inter_hit = interleaved["continuation_cache_hit_rate"]
    merged_hit = merged["continuation_cache_hit_rate"]
    inter_inc = interleaved["incremental_step_cache_rate"]
    merged_inc = merged["incremental_step_cache_rate"]
    merged_vs_inter = round(merged_hit / inter_hit, 3) if inter_hit > 0.0 else 0.0

    failures: List[str] = []
    if interleaved["tool_call_emission_rate"] < args.min_tool_emission_rate:
        failures.append(
            f"interleaved tool_call_emission_rate={interleaved['tool_call_emission_rate']:.2f} "
            f"< {args.min_tool_emission_rate:.2f}"
        )
    if merged["tool_call_emission_rate"] < args.min_tool_emission_rate:
        failures.append(
            f"merged tool_call_emission_rate={merged['tool_call_emission_rate']:.2f} "
            f"< {args.min_tool_emission_rate:.2f}"
        )
    if inter_hit < args.min_tool_prefix_reuse:
        failures.append(
            f"interleaved continuation_cache_hit_rate={inter_hit*100:.1f}% "
            f"< {args.min_tool_prefix_reuse*100:.1f}%"
        )
    if inter_inc < args.min_tool_prefix_reuse:
        failures.append(
            f"interleaved incremental_step_cache_rate={inter_inc*100:.1f}% "
            f"< {args.min_tool_prefix_reuse*100:.1f}% (tool steps not incrementally cached)"
        )
    if seats >= 2 and args.min_tool_prefix_reuse > 0.0:
        min_seat_floor = min(0.25, args.min_tool_prefix_reuse * 0.5)
        if interleaved["min_seat_continuation_hit_rate"] < min_seat_floor:
            failures.append(
                f"cross-seat prefix-cache thrashing detected: min_seat_hit={interleaved['min_seat_continuation_hit_rate']*100:.1f}% "
                f"< {min_seat_floor*100:.1f}% (max={interleaved['max_seat_continuation_hit_rate']*100:.1f}%)"
            )
    merged_preserved = (
        merged_hit >= args.min_merged_tool_prefix_reuse
        and merged_inc >= args.min_merged_tool_prefix_reuse
    )
    if not merged_preserved:
        failures.append(
            f"merged multi-step tool-call prefix cache miss (PR #150 pattern): "
            f"merged_hit={merged_hit*100:.1f}%, merged_step_inc={merged_inc*100:.1f}% "
            f"< {args.min_merged_tool_prefix_reuse*100:.1f}% "
            f"(interleaved_hit={inter_hit*100:.1f}%, interleaved_step_inc={inter_inc*100:.1f}%, "
            f"step_scoped_id_rate={merged['step_scoped_id_rate']*100:.1f}%, "
            f"ttft_growth={merged['ttft_growth_ratio_last_vs_step2']:.2f}x vs {interleaved['ttft_growth_ratio_last_vs_step2']:.2f}x)"
        )

    probe = interleaved.get("shared_prefix_probe") or {}
    return {
        "passed": len(failures) == 0,
        "seats": seats,
        "steps": steps,
        "min_tool_prefix_reuse": args.min_tool_prefix_reuse,
        "min_merged_tool_prefix_reuse": args.min_merged_tool_prefix_reuse,
        "min_tool_emission_rate": args.min_tool_emission_rate,
        "interleaved_continuation_hit_rate": inter_hit,
        "merged_continuation_hit_rate": merged_hit,
        "interleaved_incremental_step_cache_rate": inter_inc,
        "merged_incremental_step_cache_rate": merged_inc,
        "merged_vs_interleaved_cache_ratio": merged_vs_inter,
        "shared_prefix_hit_rate": probe.get("cache_hit_rate", 0.0),
        "merged_prefix_cache_preserved": merged_preserved,
        "failures": failures,
        "interleaved": interleaved,
        "merged": merged,
    }


# ---------------------------------------------------------------------------
# Suite 6: Multi-Session OpenCode Coding-Agent Stress (Llaminar & vLLM)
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


def _extract_sse_usage_and_tools(sse_text: str) -> Tuple[int, int, int, int]:
    """Parse (prompt_tokens, cached_tokens, completion_tokens, tool_calls_count) from raw SSE."""
    prompt_tok = cached_tok = comp_tok = 0
    tool_indices = set()
    for line in sse_text.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            ev = json.loads(payload)
        except Exception:
            continue
        usage = ev.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                prompt_tok = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                comp_tok = int(usage["completion_tokens"])
            details = usage.get("prompt_tokens_details") or {}
            if details.get("cached_tokens") is not None:
                cached_tok = int(details["cached_tokens"])
        choices = ev.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta") or {}
            tcs = delta.get("tool_calls") or []
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        tool_indices.add(int(tc.get("index", 0) or 0))
    return prompt_tok, cached_tok, comp_tok, len(tool_indices)


def analyze_opencode_efficiency(output_dir: Path, wall_s: float) -> Dict[str, Any]:
    """Extract cross-seat wire prefix-cache reuse & tool-call efficiency from recorded OpenCode exchanges."""
    first_prompt = first_cached = 0
    cont_prompt = cont_cached = 0
    total_comp = 0
    total_exchanges = 0
    exchanges_with_tools = 0
    total_tool_calls = 0
    exchange_ms: List[float] = []
    per_session_cont_rates: Dict[str, float] = {}

    for sess_dir in sorted(output_dir.glob("session-*")):
        if not sess_dir.is_dir():
            continue
        s_cont_prompt = s_cont_cached = 0
        ex_files = sorted(sess_dir.glob("exchange-*.json"))
        for idx, ex_path in enumerate(ex_files):
            try:
                ex = json.loads(ex_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            resp = ex.get("response") if isinstance(ex.get("response"), dict) else {}
            body = resp.get("body")
            if not isinstance(body, str):
                sse_path = ex_path.with_suffix(".sse")
                body = sse_path.read_text(encoding="utf-8", errors="replace") if sse_path.is_file() else ""
            if not body:
                continue
            p_tok, c_tok, out_tok, n_tools = _extract_sse_usage_and_tools(body)
            if p_tok == 0 and out_tok == 0 and n_tools == 0:
                continue
            total_exchanges += 1
            total_comp += out_tok
            dur = float(ex.get("elapsed_seconds") or 0.0)
            if dur > 0.0:
                exchange_ms.append(dur * 1000.0)
            if n_tools > 0:
                exchanges_with_tools += 1
                total_tool_calls += n_tools
            if idx == 0:
                first_prompt += p_tok
                first_cached += c_tok
            else:
                cont_prompt += p_tok
                cont_cached += c_tok
                s_cont_prompt += p_tok
                s_cont_cached += c_tok
        if s_cont_prompt > 0:
            per_session_cont_rates[sess_dir.name] = round(s_cont_cached / s_cont_prompt, 4)

    total_prompt = first_prompt + cont_prompt
    total_cached = first_cached + cont_cached
    rate_vals = list(per_session_cont_rates.values())
    return {
        "prefix_cache": {
            "first_turn_prompt_tokens": first_prompt,
            "first_turn_cached_tokens": first_cached,
            "continuation_prompt_tokens": cont_prompt,
            "continuation_cached_tokens": cont_cached,
            "continuation_cache_hit_rate": round(cont_cached / cont_prompt, 4) if cont_prompt > 0 else None,
            "total_prompt_tokens": total_prompt,
            "total_cached_tokens": total_cached,
            "overall_cache_hit_rate": round(total_cached / total_prompt, 4) if total_prompt > 0 else None,
            "per_session_continuation_hit_rate": per_session_cont_rates,
            "min_session_continuation_hit_rate": min(rate_vals) if rate_vals else None,
            "max_session_continuation_hit_rate": max(rate_vals) if rate_vals else None,
        },
        "tool_efficiency": {
            "measured_exchanges": total_exchanges,
            "exchanges_with_tool_calls": exchanges_with_tools,
            "total_tool_calls_emitted": total_tool_calls,
            "tool_calls_per_exchange": round(total_tool_calls / total_exchanges, 3) if total_exchanges > 0 else 0.0,
            "tool_calls_per_minute": round((total_tool_calls / max(1e-6, wall_s)) * 60.0, 2) if total_tool_calls > 0 else 0.0,
            "total_completion_tokens": total_comp,
            "agg_output_tok_s": round(total_comp / max(1e-6, wall_s), 2) if total_comp > 0 else 0.0,
            "exchange_e2el_ms": summarize_dist(exchange_ms),
        },
    }


def _extract_stats_counts(stats: Dict[str, Any]) -> Dict[str, Any]:
    reqs = stats.get("requests") if isinstance(stats.get("requests"), dict) else {}
    toks = stats.get("tokens") if isinstance(stats.get("tokens"), dict) else {}
    pc = stats.get("prefix_cache") if isinstance(stats.get("prefix_cache"), dict) else {}
    return {
        "active": int(reqs.get("active", 0) or 0),
        "total_requests": int(reqs.get("completed", reqs.get("total", 0)) or 0),
        "prompt_tokens": int(toks.get("prompt", toks.get("prompt_tokens", 0)) or 0),
        "completion_tokens": int(toks.get("completion", toks.get("completion_tokens", 0)) or 0),
        "cached_tokens": int(pc.get("matched_tokens", toks.get("cached", toks.get("cached_tokens", 0))) or 0),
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
    server_flavor: str = "llaminar",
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

    metrics_before = fetch_server_metrics_snapshot(host, port, server_flavor)
    stats_before = fetch_server_stats(host, port) if server_flavor == "llaminar" else {}
    counts_before = _extract_stats_counts(stats_before)

    peak_stats_active = 0
    poll_stop = threading.Event()

    def _poll_stats() -> None:
        nonlocal peak_stats_active
        while not poll_stop.is_set():
            snap = fetch_server_metrics_snapshot(host, port, server_flavor)
            act = int(snap.get("requests_active", 0) or 0) if snap else 0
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
    post_active = 0 if server_flavor == "openai" else -1
    metrics_after: Dict[str, Any] = {}
    stats_after: Dict[str, Any] = {}
    drain_deadline = time.monotonic() + max(0.0, drain_timeout_s)
    while server_flavor in ("llaminar", "vllm"):
        metrics_after = fetch_server_metrics_snapshot(host, port, server_flavor)
        if metrics_after:
            post_active = int(metrics_after.get("requests_active", -1))
            if post_active == 0:
                break
        if time.monotonic() >= drain_deadline:
            break
        time.sleep(0.2)
    if server_flavor == "llaminar":
        stats_after = fetch_server_stats(host, port)

    health_ok = False
    try:
        h = http_json(host, port, "/health", timeout=5.0)
        health_ok = bool(h)
    except Exception:
        try:
            # vLLM /health returns empty 200 OK body
            http_text(host, port, "/health", timeout=5.0)
            health_ok = True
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
    efficiency = analyze_opencode_efficiency(out_dir, elapsed_s)
    counts_after = _extract_stats_counts(stats_after)
    metrics_delta = diff_server_metrics(metrics_before, metrics_after)
    stress_eval = stress_doc.get("stress_policy") if isinstance(stress_doc.get("stress_policy"), dict) else {}

    session_rows: List[Dict[str, Any]] = []
    for row in sorted(stress_doc.get("results") or [], key=lambda r: int(r.get("ordinal", 0))):
        pp = row.get("phase_progress") or {}
        wa = row.get("webapp_acceptance") or {}
        sess_key = f"session-{int(row.get('ordinal', 0)):04d}-{row.get('case', 'webapp')}"
        session_rows.append(
            {
                "ordinal": int(row.get("ordinal", 0)),
                "elapsed_s": round(float(row.get("elapsed_seconds", 0.0)), 1),
                "completed_phases": int(pp.get("completed", 0)),
                "expected_phases": int(pp.get("expected", args.opencode_phases)),
                "exchanges": sum(int(p.get("exchanges", 0)) for p in (pp.get("phases") or [])),
                "tool_attempts": int(row.get("tool_attempts", 0)),
                "tool_errors": int(row.get("tool_errors", 0)),
                "continuation_cache_hit_rate": efficiency["prefix_cache"]["per_session_continuation_hit_rate"].get(sess_key),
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
        "prefix_cache": efficiency["prefix_cache"],
        "tool_efficiency": efficiency["tool_efficiency"],
        "peak_stats_active_requests": peak_stats_active,
        "post_active_requests": post_active,
        "post_health_ok": health_ok,
        "server_stats_delta": {
            "requests": max(0, counts_after["total_requests"] - counts_before["total_requests"]),
            "prompt_tokens": max(0, counts_after["prompt_tokens"] - counts_before["prompt_tokens"]),
            "completion_tokens": max(0, counts_after["completion_tokens"] - counts_before["completion_tokens"]),
            "cached_tokens": max(0, counts_after["cached_tokens"] - counts_before["cached_tokens"]),
        },
        "server_metrics_delta": metrics_delta,
        "telemetry": telemetry.summarize("opencode_stress"),
        "sessions": session_rows,
        "artifacts_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Summary Printer & Cross-Engine (vLLM vs Llaminar) Comparison
# ---------------------------------------------------------------------------
def print_summary(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 112)
    meta = report["meta"]
    backend = meta.get("backend_label") or meta.get("server_flavor") or "llaminar"
    print(f"BATCHED SERVING BENCHMARK & VALIDATION REPORT [{backend}]")
    print("=" * 112)
    print(
        f"Model: {meta.get('model_id')} | Flavor: {meta.get('server_flavor', 'llaminar')} | "
        f"Parallel: {meta.get('parallel')} | Suites: {', '.join(meta.get('suites', []))}"
    )
    for lane, lines in report.get("calibration_logs", {}).items():
        cal = [l for l in lines if "Calibrated runtime step cost ledger" in l]
        if cal:
            print(f"  [{lane}] {cal[0]}")

    if "parity" in report:
        p = report["parity"]
        status = "PASS" if p["passed"] else "FAIL"
        kind = "exact token_ids" if p.get("require_token_ids", True) else "exact text/ids"
        print(f"\n[1] PARITY (>= {p['min_required_tokens']} tokens, {kind}): {status} "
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
        print("\n[2] BATCH SCALING (vLLM-Equivalent Serving Metrics)")
        hdr = (
            f"  {'Lane':8s} {'Wave':11s} {'B':>3s} | {'Req/s':>6s} {'Out tok/s':>9s} {'Dec tok/s':>9s} "
            f"{'xB1':>5s} {'Tot tok/s':>9s} | {'TTFT p50':>8s} {'TPOT p50':>8s} {'ITL p99':>8s} "
            f"{'E2EL p50':>8s} | {'Cache':>5s} {'Good/s':>6s}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        by_lane_b: Dict[Tuple[str, int], float] = {}
        for lane_name, sdata in report["scaling"].items():
            for r in sdata["rows"]:
                if r["wave"] == "cold":
                    by_lane_b[(lane_name, r["batch_size"])] = r["agg_decode_tok_s"]
                e2e_p50 = r.get("e2el_ms", {}).get("p50", r.get("e2e_s", {}).get("p50", 0.0) * 1000.0)
                req_s = r.get("request_throughput_req_s", 0.0)
                tot_tps = r.get("total_token_throughput_tok_s", r["agg_output_tok_s"])
                cache_pct = r.get("prefix_cache_hit_rate", 0.0) * 100.0
                good_s = r.get("goodput_req_s", 0.0)
                print(
                    f"  {lane_name:8s} {r['wave']:11s} {r['batch_size']:3d} | "
                    f"{req_s:6.2f} {r['agg_output_tok_s']:9.2f} {r['agg_decode_tok_s']:9.2f} "
                    f"{r['scaling_vs_b1']:4.2f}x {tot_tps:9.1f} | "
                    f"{r['ttft_ms']['p50']:7.1f}m {r['tpot_ms']['p50']:7.1f}m {r['itl_ms']['p99']:7.1f}m "
                    f"{e2e_p50:7.0f}m | {cache_pct:4.0f}% {good_s:6.2f}"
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

    if "tool_prefix_cache" in report:
        tp = report["tool_prefix_cache"]
        print(
            f"\n[5] TOOL-CALLING & PREFIX-CACHE EFFICIENCY (seats={tp['seats']}, steps={tp['steps']}): "
            f"{'PASS' if tp['passed'] else 'FAIL'} "
            f"(interleaved_hit={tp['interleaved_continuation_hit_rate']*100:.1f}% "
            f"[step_inc={tp.get('interleaved_incremental_step_cache_rate', 0.0)*100:.1f}%], "
            f"merged_hit={tp['merged_continuation_hit_rate']*100:.1f}% "
            f"[step_inc={tp.get('merged_incremental_step_cache_rate', 0.0)*100:.1f}%], "
            f"shared_probe={tp['shared_prefix_hit_rate']*100:.1f}%, "
            f"merged_preserved={tp['merged_prefix_cache_preserved']})"
        )
        for mname in ("interleaved", "merged"):
            m = tp.get(mname) or {}
            print(
                f"  [{mname:11s}] cont_hit={m.get('continuation_cache_hit_rate', 0.0)*100:5.1f}% "
                f"step_inc={m.get('incremental_step_cache_rate', 0.0)*100:5.1f}% "
                f"(seats min={m.get('min_seat_continuation_hit_rate', 0.0)*100:4.1f}% / "
                f"max={m.get('max_seat_continuation_hit_rate', 0.0)*100:4.1f}%) | "
                f"tool_emit={m.get('tool_call_emission_rate', 0.0)*100:5.1f}% "
                f"valid_json={m.get('tool_call_valid_json_rate', 0.0)*100:5.1f}% "
                f"scoped_id={m.get('step_scoped_id_rate', 0.0)*100:5.1f}% | "
                f"TTFT p50={(m.get('ttft_ms') or {}).get('p50', 0.0):6.1f}ms "
                f"growth={m.get('ttft_growth_ratio_last_vs_step2', 1.0):.2f}x"
            )
        for fail in tp.get("failures") or []:
            print(f"  [FAIL] {fail}")

    if "opencode_stress" in report:
        oc = report["opencode_stress"]
        ov = oc.get("overlap") or {}
        pc = oc.get("prefix_cache") or {}
        te = oc.get("tool_efficiency") or {}
        err_rate = oc.get("tool_error_rate")
        err_pct = f"{err_rate * 100:.2f}%" if isinstance(err_rate, (int, float)) else "n/a"
        cont_hit = pc.get("continuation_cache_hit_rate")
        cont_pct = f"{cont_hit * 100:.1f}%" if isinstance(cont_hit, (int, float)) else "n/a"
        print(
            f"\n[6] MULTI-SESSION OPENCODE STRESS ({oc['opencode_version'] or 'opencode'}): "
            f"{'PASS' if oc['passed'] else 'FAIL'} "
            f"(sessions={oc['sessions_requested']}, conc={oc['concurrency']}, phases={oc['webapp_phases']}, "
            f"gate={oc['gate']}, proto={oc['protocol_passed']}, task={oc['task_passed']}, "
            f"tools={oc['tool_attempts']} err={oc['tool_errors']} [{err_pct}], "
            f"cont_cache_hit={cont_pct}, tools/min={te.get('tool_calls_per_minute', 0.0):.1f}, "
            f"peak_conc_sess={ov.get('peak_concurrent_sessions', 0)}, "
            f"overlap={ov.get('multi_session_overlap_seconds', 0.0):.1f}s, "
            f"elapsed={oc['elapsed_s']:.1f}s, post_active={oc['post_active_requests']}, health={oc['post_health_ok']})"
        )
        for s in oc.get("sessions") or []:
            mark = "OK" if (s["protocol_passed"] and s["completed_phases"] == s["expected_phases"]) else "FAIL"
            sc = s.get("continuation_cache_hit_rate")
            sc_s = f" cache={sc*100:4.1f}%" if isinstance(sc, (int, float)) else ""
            print(
                f"  [{mark:4s}] session-{s['ordinal']:04d}: phases={s['completed_phases']}/{s['expected_phases']} "
                f"exchanges={s['exchanges']:3d} tools={s['tool_attempts']:3d} (err={s['tool_errors']}){sc_s} "
                f"proto={str(s['protocol_passed']):5s} task={str(s['task_passed']):5s} "
                f"webapp={str(s['webapp_passed']):5s} elapsed={s['elapsed_s']:.1f}s"
            )
            if s.get("protocol_errors"):
                print(f"         protocol_errors={s['protocol_errors']}")
        print(f"  Artifacts: {oc['artifacts_dir']}")

    print(f"\nOVERALL VERDICT: {'PASS' if report['overall_passed'] else 'FAIL'}")
    print("=" * 112)


def _select_primary_scaling_rows(report: Dict[str, Any]) -> Dict[Tuple[str, int], Dict[str, Any]]:
    sc = report.get("scaling") or {}
    lane = sc.get("mtp") or sc.get("primary") or sc.get("no_mtp") or {}
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for row in lane.get("rows") or []:
        out[(str(row.get("wave", "cold")), int(row.get("batch_size", 0)))] = row
    return out


def compare_reports(base_path: Path, cand_path: Path) -> Dict[str, Any]:
    """Compare two benchmark JSON reports side-by-side (e.g., vLLM baseline vs Llaminar candidate)."""
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    b_lbl = (base.get("meta") or {}).get("backend_label") or (base.get("meta") or {}).get("server_flavor") or base_path.stem
    c_lbl = (cand.get("meta") or {}).get("backend_label") or (cand.get("meta") or {}).get("server_flavor") or cand_path.stem

    print("\n" + "=" * 112)
    print(f"CROSS-ENGINE BATCHED SERVING COMPARISON: {b_lbl} (baseline) vs {c_lbl} (candidate)")
    print("=" * 112)
    print(f"Baseline : {base_path} (model={(base.get('meta') or {}).get('model_id')})")
    print(f"Candidate: {cand_path} (model={(cand.get('meta') or {}).get('model_id')})")

    b_rows = _select_primary_scaling_rows(base)
    c_rows = _select_primary_scaling_rows(cand)
    common_keys = sorted(set(b_rows) & set(c_rows))
    scaling_cmp: List[Dict[str, Any]] = []
    if common_keys:
        print("\n[SCALING COMPARISON (vLLM-Equivalent Metrics)]")
        hdr = (
            f"  {'Wave':11s} {'B':>3s} | {'Out tok/s':>21s} {'Ratio':>6s} | "
            f"{'TTFT p50 ms':>17s} | {'TPOT p50 ms':>17s} | {'ITL p99 ms':>17s} | {'Good/s':>13s}"
        )
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for k in common_keys:
            br, cr = b_rows[k], c_rows[k]
            bo, co = br.get("agg_output_tok_s", 0.0), cr.get("agg_output_tok_s", 0.0)
            ratio = (co / bo) if bo > 0 else 0.0
            b_ttft, c_ttft = (br.get("ttft_ms") or {}).get("p50", 0.0), (cr.get("ttft_ms") or {}).get("p50", 0.0)
            b_tpot, c_tpot = (br.get("tpot_ms") or {}).get("p50", 0.0), (cr.get("tpot_ms") or {}).get("p50", 0.0)
            b_itl, c_itl = (br.get("itl_ms") or {}).get("p99", 0.0), (cr.get("itl_ms") or {}).get("p99", 0.0)
            bg, cg = br.get("goodput_req_s", 0.0), cr.get("goodput_req_s", 0.0)
            print(
                f"  {k[0]:11s} {k[1]:3d} | {bo:8.1f} -> {co:8.1f} {ratio:5.2f}x | "
                f"{b_ttft:7.1f} -> {c_ttft:6.1f} | {b_tpot:7.1f} -> {c_tpot:6.1f} | "
                f"{b_itl:7.1f} -> {c_itl:6.1f} | {bg:5.2f} -> {cg:5.2f}"
            )
            scaling_cmp.append(
                {
                    "wave": k[0],
                    "batch_size": k[1],
                    "baseline_output_tok_s": bo,
                    "candidate_output_tok_s": co,
                    "output_speedup": round(ratio, 3),
                    "baseline_ttft_p50_ms": b_ttft,
                    "candidate_ttft_p50_ms": c_ttft,
                    "baseline_tpot_p50_ms": b_tpot,
                    "candidate_tpot_p50_ms": c_tpot,
                    "baseline_itl_p99_ms": b_itl,
                    "candidate_itl_p99_ms": c_itl,
                    "baseline_goodput_req_s": bg,
                    "candidate_goodput_req_s": cg,
                }
            )

    if "tool_prefix_cache" in base and "tool_prefix_cache" in cand:
        bt, ct = base["tool_prefix_cache"], cand["tool_prefix_cache"]
        print("\n[TOOL-CALLING & PREFIX-CACHE COMPARISON]")
        print(
            f"  Interleaved cont hit : {bt['interleaved_continuation_hit_rate']*100:5.1f}% -> "
            f"{ct['interleaved_continuation_hit_rate']*100:5.1f}%"
        )
        print(
            f"  Merged cont hit      : {bt['merged_continuation_hit_rate']*100:5.1f}% -> "
            f"{ct['merged_continuation_hit_rate']*100:5.1f}%"
        )
        print(
            f"  Merged step inc      : {bt.get('merged_incremental_step_cache_rate', 0.0)*100:5.1f}% -> "
            f"{ct.get('merged_incremental_step_cache_rate', 0.0)*100:5.1f}%"
        )
        print(
            f"  Shared-prefix probe  : {bt['shared_prefix_hit_rate']*100:5.1f}% -> "
            f"{ct['shared_prefix_hit_rate']*100:5.1f}%"
        )

    if "opencode_stress" in base and "opencode_stress" in cand:
        bo_oc, co_oc = base["opencode_stress"], cand["opencode_stress"]
        b_ch = (bo_oc.get("prefix_cache") or {}).get("continuation_cache_hit_rate")
        c_ch = (co_oc.get("prefix_cache") or {}).get("continuation_cache_hit_rate")
        print("\n[OPENCODE MULTI-SESSION STRESS COMPARISON]")
        print(
            f"  Pass / Elapsed       : {bo_oc['passed']} ({bo_oc['elapsed_s']:.1f}s) -> "
            f"{co_oc['passed']} ({co_oc['elapsed_s']:.1f}s)"
        )
        print(
            f"  Continuation cache   : {f'{b_ch*100:.1f}%' if b_ch is not None else 'n/a'} -> "
            f"{f'{c_ch*100:.1f}%' if c_ch is not None else 'n/a'}"
        )
        print(
            f"  Tools/min            : {(bo_oc.get('tool_efficiency') or {}).get('tool_calls_per_minute', 0.0):.1f} -> "
            f"{(co_oc.get('tool_efficiency') or {}).get('tool_calls_per_minute', 0.0):.1f}"
        )

    print("=" * 112)
    return {"baseline": b_lbl, "candidate": c_lbl, "scaling": scaling_cmp}


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _normalize_dash_value_flags(argv: Sequence[str]) -> List[str]:
    """Allow `--server-extra-args "--foo"` without requiring `=` when the value starts with `-`."""
    dash_value_flags = {"--server-extra-args", "--mtp-extra-args", "--no-mtp-extra-args"}
    out: List[str] = []
    i = 0
    raw = list(argv)
    while i < len(raw):
        tok = raw[i]
        if tok in dash_value_flags and i + 1 < len(raw):
            out.append(f"{tok}={raw[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    # Comparison mode
    p.add_argument("--compare-json", nargs=2, type=Path, metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
                   help="Compare two previously generated JSON reports side-by-side (e.g., vLLM vs Llaminar) and exit.")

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

    # External server / cross-engine comparison mode
    p.add_argument("--base-url", help="Attach to an already-running primary server (Llaminar, vLLM, or OpenAI-compatible).")
    p.add_argument("--baseline-url", help="Optional already-running --no-mtp baseline server for MTP vs no-MTP parity & speedup.")
    p.add_argument("--server-flavor", default="auto", choices=["auto", "llaminar", "vllm", "openai"],
                   help="Server telemetry/API flavor (default: auto-detects Llaminar /stats vs vLLM /metrics).")
    p.add_argument("--backend-label", default="", help="Human-readable label stored in report metadata (e.g., llaminar, vllm).")
    p.add_argument("--skip-no-mtp", action="store_true", help="Managed mode: run only the primary/MTP server (skip --no-mtp baseline).")

    # Suite configuration
    p.add_argument("--suites", default="all",
                   help="Comma-separated suites: all,full,parity,scaling,late_admission,early_dropout,"
                        "tool_prefix_cache,opencode_stress (default: all = parity,scaling,late_admission,"
                        "early_dropout,tool_prefix_cache; full adds opencode_stress).")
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
    p.add_argument("--slo-e2el-ms", type=float, default=None, help="Optional goodput E2EL SLO in ms (matching vLLM --goodput e2el).")
    p.add_argument("--seed", type=int, default=4201, help="Base seed for stochastic parity requests.")
    p.add_argument("--output-json", type=Path, help="Optional path to write full JSON report.")

    # Multi-seat tool-calling & prefix-cache efficiency configuration
    p.add_argument("--tool-prefix-seats", type=int, default=0,
                   help="Concurrent seats for tool_prefix_cache suite (default: max(2, min(parallel, 4)) when parallel>=2).")
    p.add_argument("--tool-prefix-steps", type=int, default=4,
                   help="Sequential tool-call turns per seat in tool_prefix_cache (default: 4, min 3).")
    p.add_argument("--tool-prefix-max-tokens", type=int, default=1024,
                   help="Max output tokens per tool-call turn in tool_prefix_cache (default: 1024; generous for thinking models).")
    p.add_argument("--min-tool-prefix-reuse", type=float, default=0.50,
                   help="Minimum continuation prefix-cache hit rate required for interleaved tool steps (default: 0.50).")
    p.add_argument("--min-merged-tool-prefix-reuse", type=float, default=0.50,
                   help="Minimum continuation prefix-cache hit rate required for merged tool steps (default: 0.50; catches PR #150 regressions).")
    p.add_argument("--min-tool-emission-rate", type=float, default=0.75,
                   help="Minimum valid tool-call emission rate across seats/steps (default: 0.75).")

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

    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    args = p.parse_args(_normalize_dash_value_flags(raw_argv))
    if args.compare_json:
        return args
    if not args.base_url and not (args.binary and args.model):
        p.error("Provide --compare-json, --base-url, or both --binary and --model.")
    if args.parity_tokens < 384 and not args.allow_short_parity:
        p.error("--parity-tokens must be >= 384 for canonical parity validation (pass --allow-short-parity for smoke runs).")
    return args


def resolve_suites(raw: str, include_opencode: bool) -> List[str]:
    base_all = ["parity", "scaling", "late_admission", "early_dropout", "tool_prefix_cache"]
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
    primary_flavor = detect_server_flavor(*primary_hp, args.server_flavor)
    baseline_flavor = detect_server_flavor(*baseline_hp, args.server_flavor) if baseline_hp else primary_flavor

    telemetry = HardwareTelemetrySampler()
    telemetry.start()
    report: Dict[str, Any] = {
        "schema": 2,
        "meta": {
            "model_id": primary_model,
            "server_flavor": primary_flavor,
            "backend_label": args.backend_label or primary_flavor,
            "parallel": args.parallel,
            "context_length": args.context_length,
            "suites": suites,
            "batch_sizes": batch_sizes,
            "parity_batch_sizes": parity_batch_sizes,
            "parity_tokens": args.parity_tokens,
            "parity_modes": parity_modes,
            "mtp_depth_policy": args.mtp_depth_policy,
            "slo_ttft_ms": args.slo_ttft_ms,
            "slo_tpot_ms": args.slo_tpot_ms,
            "slo_e2el_ms": args.slo_e2el_ms,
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
                    server_flavor=baseline_flavor,
                )
            cand_parity = await collect_parity_lane(
                primary_hp[0], primary_hp[1], primary_model,
                prompts, parity_batch_sizes, args.parity_tokens, parity_modes, args.seed,
                server_flavor=primary_flavor,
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
                    slo_e2el_ms=args.slo_e2el_ms, server_flavor=baseline_flavor,
                )
                report["scaling"]["no_mtp"] = sc_base
                report["overall_passed"] = report["overall_passed"] and sc_base["passed"]
            sc_primary = await run_scaling_sweep(
                primary_hp[0], primary_hp[1], primary_model, "mtp" if baseline_hp else "primary",
                batch_sizes, args.scaling_tokens, args.scaling_prompt_words,
                args.slo_ttft_ms, args.slo_tpot_ms, telemetry, args.include_prefix_cache,
                slo_e2el_ms=args.slo_e2el_ms, server_flavor=primary_flavor,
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

        if "tool_prefix_cache" in suites:
            tpc = await run_tool_prefix_cache_suite(
                primary_hp[0], primary_hp[1], primary_model,
                args.parallel, args, telemetry, server_flavor=primary_flavor,
            )
            report["tool_prefix_cache"] = tpc
            report["overall_passed"] = report["overall_passed"] and tpc["passed"]

        if "opencode_stress" in suites:
            oc_ctx = args.opencode_context_length if args.opencode_context_length > 0 else args.context_length
            oc = await asyncio.to_thread(
                run_opencode_stress_test,
                primary_hp[0], primary_hp[1], primary_model,
                args.parallel, oc_ctx, args, telemetry,
                server_flavor=primary_flavor,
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

    core_primary_suites = [s for s in suites if s in ("parity", "scaling", "late_admission", "early_dropout", "tool_prefix_cache")]
    want_opencode = "opencode_stress" in suites
    oc_ctx = args.opencode_context_length if args.opencode_context_length > 0 else args.context_length
    separate_oc_server = want_opencode and bool(core_primary_suites) and (oc_ctx != args.context_length)
    primary_ctx = args.context_length if core_primary_suites else oc_ctx

    base_parity = None
    sc_base = None
    telemetry = HardwareTelemetrySampler()
    telemetry.start()
    report: Dict[str, Any] = {
        "schema": 2,
        "meta": {
            "binary": str(args.binary),
            "model": str(args.model),
            "server_flavor": "llaminar",
            "backend_label": args.backend_label or "llaminar",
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
            "slo_ttft_ms": args.slo_ttft_ms,
            "slo_tpot_ms": args.slo_tpot_ms,
            "slo_e2el_ms": args.slo_e2el_ms,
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
                            server_flavor="llaminar",
                        )
                    )
                if "scaling" in suites:
                    sc_base = asyncio.run(
                        run_scaling_sweep(
                            args.host, args.port, b_model, "no_mtp",
                            batch_sizes, args.scaling_tokens, args.scaling_prompt_words,
                            args.slo_ttft_ms, args.slo_tpot_ms, telemetry, args.include_prefix_cache,
                            slo_e2el_ms=args.slo_e2el_ms, server_flavor="llaminar",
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
                        server_flavor="llaminar",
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
                        slo_e2el_ms=args.slo_e2el_ms, server_flavor="llaminar",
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

            if "tool_prefix_cache" in suites:
                tpc = asyncio.run(
                    run_tool_prefix_cache_suite(
                        args.host, args.port, p_model,
                        args.parallel, args, telemetry, server_flavor="llaminar",
                    )
                )
                report["tool_prefix_cache"] = tpc
                report["overall_passed"] = report["overall_passed"] and tpc["passed"]

            if want_opencode and not separate_oc_server:
                oc = run_opencode_stress_test(
                    args.host, args.port, p_model,
                    args.parallel, oc_ctx, args, telemetry,
                    server_flavor="llaminar",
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
                    server_flavor="llaminar",
                )
                report["opencode_stress"] = oc
                report["overall_passed"] = report["overall_passed"] and oc["passed"]
    finally:
        telemetry.stop()
        report["hardware_telemetry"] = telemetry.summarize()

    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.compare_json:
        cmp_res = compare_reports(args.compare_json[0], args.compare_json[1])
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(cmp_res, indent=2) + "\n")
            print(f"Wrote comparison JSON to {args.output_json}")
        return 0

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
