#!/usr/bin/env python3
## @file rc_release_contract.py
# @brief Pure schema, tag grammar, lane definitions, and certificate verification for RC QFN releases.
"""Pure schema, tag grammar, lane definitions, and certificate verification for RC QFN releases.

Tagging a protected ``master`` commit with an RC tag (``YYYY-MM-DD.N-rc.M`` or
``vX.Y.Z-rc.M``) triggers QFN certification on the self-hosted Xeon runner
against the exact already-published immutable GHCR runtime image:

- NUMA 1 ROCm group (``rocm-numa1``, sequential to avoid MI50 overlap):
  ``4xmi50`` (ROCm TP=4, QFN ``UD-Q4_K_XL``), ``8xmi50`` (ROCm PP 4+4, QFN ``Q8_0``,
  256K context, ``FP16`` KV), ``qwen4-35b-4xmi50`` (ROCm TP=4, Qwen4-35B-A3B
  ``UD-Q4_K_XL``), and ``qwen4-35b-1xmi50`` (ROCm single-GPU, Qwen4-35B-A3B
  ``UD-Q4_K_XL``)
- NUMA 0 CUDA group (``cuda-numa0``, concurrent in parallel with NUMA 1):
  ``2x3090`` (CUDA TP=2, QFN ``UD-IQ1_M``), ``qwen4-35b-2x3090`` (CUDA TP=2,
  Qwen4-35B-A3B ``UD-Q4_K_XL``), and ``qwen4-35b-1x3090`` (CUDA single-GPU,
  Qwen4-35B-A3B ``UD-Q3_K_XL``)

Once all lanes pass all three gates (KLD report, benchmark, and 10-phase
OpenCode stress), the promoter tags the already-published AVX512, AVX2, and
ARM64 Docker images, tags and publishes the full GitHub release, and untags
the RC.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from html import escape
import math
from pathlib import Path
import re
import statistics
from typing import Any, Iterable, Mapping, Sequence

from production_artifacts import digest, positive

RC_CERTIFICATE_SCHEMA = "llaminar.rc-qfn-parallel-certificate.v1"
RC_IMAGE_TRIAD_SCHEMA = "llaminar.rc-image-triad.v1"
RC_KLD_REPORT_SCHEMA = "llaminar.rc-qfn-kld-report.v1"
RC_BENCHMARK_REPORT_SCHEMA = "llaminar.rc-qfn-benchmark-report.v2"
RC_BENCHMARK_REPORT_LEGACY_SCHEMA = "llaminar.rc-qfn-benchmark-report.v1"
RC_OPENCODE_REPORT_SCHEMA = "llaminar.rc-qfn-opencode-report.v1"

README_RELEASE_BEGIN = "<!-- latest-release:begin -->"
README_RELEASE_END = "<!-- latest-release:end -->"

# Canonical QFN final-logit KLD limits matching:
# - tests/v2/integration/parity/FinalLogitMeanKLContract.h (phase mean KL budgets)
# - tests/v2/integration/parity/qwen4exp/policies/cpu-mmap-hc-up-two-term-epoch-row-kl-1p2.json
#   (per-row outlier ceilings and top-1/top-5 agreement floors on qfn_accuracy_prompts.json)
QFN_KLD_PREFILL_MAX_NATS = 0.05
QFN_KLD_DECODE_MAX_NATS = 0.10
QFN_KLD_PREFILL_ROW_MAX_NATS = 1.0
QFN_KLD_DECODE_ROW_MAX_NATS = 1.2
QFN_KLD_MIN_TOP5_OVERLAP = 0.80
QFN_KLD_PREFILL_MIN_TOP1 = 0.75
QFN_KLD_DECODE_MIN_TOP1 = 0.875

# Realistic, non-repetitive benchmark prompts so speculative decoding (Dynamic MTP)
# measures genuine real-world acceptance rates instead of synthetic token-loop inflation.
RC_BENCHMARK_PROSE_PROMPT: str = (
    "Modern distributed inference engines face a fundamental tension between memory bandwidth, "
    "interconnect latency, and scheduling predictability. When serving mixture-of-experts models "
    "across multiple accelerators, each decoding step reads billions of quantized parameters while "
    "producing only a handful of new tokens. Naive kernel pipelines that launch dozens of tiny "
    "operators per transformer block lose substantial wall-clock time to host dispatch overhead, "
    "unnecessary global memory round-trips, and pipeline bubbles around cross-device collectives.\n\n"
    "Persistent cooperative megakernels address these bottlenecks by collapsing participant-local "
    "computation between mandatory collective and attention boundaries into long-lived device "
    "launches. Instead of spilling intermediate activations back to high-bandwidth memory between "
    "normalization, projection, activation, and routing stages, thread blocks exchange tiles "
    "through shared scratchpad memory and on-chip registers. This layout reduces memory traffic "
    "and stabilizes execution timing when captured inside whole-graph GPU command streams.\n\n"
    "Equally important is deterministic resource admission. Before the first prompt arrives, "
    "a memory authority must reserve every activation arena, key-value cache page, collective "
    "staging buffer, and expert overlay slot so hot-path execution never performs dynamic "
    "allocations or synchronous host fallbacks. When hardware topologies span heterogeneous "
    "PCIe switches or dual-socket NUMA hosts, binding each rank to local accelerators prevents "
    "cross-socket snooping traffic from starving tensor-parallel reductions.\n\n"
    "Quantized key-value caches further expand usable context windows without sacrificing "
    "numerical stability. Applying an orthogonal Hadamard rotation prior to symmetric eight-bit "
    "quantization spreads activation outliers evenly across channels, preserving attention logits "
    "at long sequence lengths while halving memory footprint relative to sixteen-bit floating "
    "point. Combined with prefix caching across multi-turn sessions, long coding conversations "
    "avoid recomputing unchanged system instructions and repository context.\n\n"
    "Finally, speculative decoding via multi-token prediction shifts single-request generation "
    "from strictly memory-bound matrix-vector products toward higher arithmetic intensity. "
    "A lightweight draft predictor proposes candidate continuations that the main model verifies "
    "in one batched forward pass, accepting every prefix token that matches the target distribution. "
    "Write a detailed technical analysis explaining how adaptive speculation depth controllers "
    "balance draft overhead, verification batch cost, and acceptance probability across varying "
    "workloads such as free-form prose, structured JSON, and source code:\n\n"
)

RC_BENCHMARK_CODE_PROMPT: str = (
    "// Lock-free single-producer single-consumer ring buffer and WAL segment writer in C++20.\n"
    "#pragma once\n\n"
    "#include <atomic>\n"
    "#include <bit>\n"
    "#include <cstddef>\n"
    "#include <cstdint>\n"
    "#include <cstring>\n"
    "#include <optional>\n"
    "#include <span>\n"
    "#include <stdexcept>\n"
    "#include <string>\n"
    "#include <vector>\n\n"
    "namespace storage {\n\n"
    "struct RecordHeader {\n"
    "    uint64_t lsn;\n"
    "    uint32_t payload_bytes;\n"
    "    uint32_t crc32c;\n"
    "    uint16_t record_type;\n"
    "    uint16_t flags;\n"
    "    uint32_t reserved;\n"
    "};\n\n"
    "static_assert(sizeof(RecordHeader) == 24);\n\n"
    "constexpr uint32_t kWalSegmentMagic = 0x57414C32u;\n"
    "constexpr uint16_t kWalFormatVersion = 2;\n\n"
    "struct SegmentFooter {\n"
    "    uint32_t magic;\n"
    "    uint16_t version;\n"
    "    uint16_t flags;\n"
    "    uint64_t first_lsn;\n"
    "    uint64_t last_lsn;\n"
    "    uint64_t record_count;\n"
    "    uint32_t footer_crc32c;\n"
    "    uint32_t padding;\n"
    "};\n\n"
    "class ByteRingBuffer {\n"
    "public:\n"
    "    explicit ByteRingBuffer(std::size_t capacity_pow2)\n"
    "        : mask_(capacity_pow2 - 1), storage_(capacity_pow2) {\n"
    "        if (capacity_pow2 < 64 || !std::has_single_bit(capacity_pow2)) {\n"
    '            throw std::invalid_argument("capacity must be a power of two >= 64");\n'
    "        }\n"
    "    }\n\n"
    "    std::size_t capacity() const noexcept { return storage_.size(); }\n\n"
    "    std::size_t readable_bytes() const noexcept {\n"
    "        const auto head = head_.load(std::memory_order_acquire);\n"
    "        const auto tail = tail_.load(std::memory_order_relaxed);\n"
    "        return head - tail;\n"
    "    }\n\n"
    "    std::size_t writable_bytes() const noexcept {\n"
    "        const auto head = head_.load(std::memory_order_relaxed);\n"
    "        const auto tail = tail_.load(std::memory_order_acquire);\n"
    "        return storage_.size() - (head - tail);\n"
    "    }\n\n"
    "    bool try_write(std::span<const std::byte> data) noexcept {\n"
    "        const auto tail = tail_.load(std::memory_order_acquire);\n"
    "        const auto head = head_.load(std::memory_order_relaxed);\n"
    "        const std::size_t free_space = storage_.size() - (head - tail);\n"
    "        if (data.size() > free_space) {\n"
    "            return false;\n"
    "        }\n"
    "        const std::size_t pos = head & mask_;\n"
    "        const std::size_t first = std::min(data.size(), storage_.size() - pos);\n"
    "        std::memcpy(storage_.data() + pos, data.data(), first);\n"
    "        if (first < data.size()) {\n"
    "            std::memcpy(storage_.data(), data.data() + first, data.size() - first);\n"
    "        }\n"
    "        head_.store(head + data.size(), std::memory_order_release);\n"
    "        return true;\n"
    "    }\n\n"
    "    // Complete try_read(), WalSegmentWriter::append_record(), and crash-recovery\n"
    "    // WalSegmentReader::scan_valid_records() below with CRC32C verification,\n"
    "    // wrap-around handling, and partial-tail truncation safety:\n"
)

RC_BENCHMARK_PROMPTS: dict[str, str] = {
    "prose": RC_BENCHMARK_PROSE_PROMPT,
    "code": RC_BENCHMARK_CODE_PROMPT,
}


@dataclass(frozen=True)
class RCBenchmarkModeSpec:
    """Typed declaration for one clearly labelled RC benchmark mode."""

    mode_id: str
    label: str
    mtp_enabled: bool
    prompt_kind: str


RC_BENCHMARK_MODES: tuple[RCBenchmarkModeSpec, ...] = (
    RCBenchmarkModeSpec(
        mode_id="mtp_off",
        label="MTP Off",
        mtp_enabled=False,
        prompt_kind="prose",
    ),
    RCBenchmarkModeSpec(
        mode_id="mtp_dynamic_prose",
        label="Dynamic MTP (Prose)",
        mtp_enabled=True,
        prompt_kind="prose",
    ),
    RCBenchmarkModeSpec(
        mode_id="mtp_dynamic_code",
        label="Dynamic MTP (Code)",
        mtp_enabled=True,
        prompt_kind="code",
    ),
)

RC_BENCHMARK_MODE_IDS: tuple[str, ...] = tuple(m.mode_id for m in RC_BENCHMARK_MODES)

RC_BENCHMARK_WORKLOAD: dict[str, Any] = {
    "schema": 2,
    "decode_tokens": 256,
    "warmup_iterations": 1,
    "measurement_iterations": 3,
    "seed": 42,
    "temperature": 0,
    "top_k": 1,
    "top_p": 1,
    "prompts": {
        kind: {
            "bytes": len(text.encode("utf-8")),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        }
        for kind, text in RC_BENCHMARK_PROMPTS.items()
    },
    "modes": {
        mode.mode_id: {
            "label": mode.label,
            "mtp_enabled": mode.mtp_enabled,
            "prompt_kind": mode.prompt_kind,
        }
        for mode in RC_BENCHMARK_MODES
    },
}

# Shipping GHCR image variants authenticated and promoted atomically without rebuild.
SHIPPING_IMAGE_VARIANTS: tuple[str, ...] = ("AVX512", "AVX2", "AMX", "ARM64")
IMAGE_EXPECTED_CPU_ISA: dict[str, str] = {
    "AVX512": "AVX512",
    "AVX2": "AVX2",
    "AMX": "AMX",
    "ARM64": "NEON",
}
IMAGE_EXPECTED_ROCM: dict[str, str] = {
    "AVX512": "ON",
    "AVX2": "ON",
    "AMX": "ON",
    "ARM64": "OFF",
}

FINAL_RELEASE_TAG_RE = re.compile(
    r"^(?:v[0-9]+(?:\.[0-9]+)*|\d{4}-\d{2}-\d{2}\.[1-9]\d*)$"
)
RC_TAG_RE = re.compile(
    r"^(?P<release>(?:v[0-9]+(?:\.[0-9]+)*|\d{4}-\d{2}-\d{2}\.[1-9]\d*))-rc\.[1-9]\d*$"
)
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
REGISTRY_REF_RE = re.compile(r"^ghcr\.io/[^@\s]+@sha256:[0-9a-f]{64}$")


@dataclass(frozen=True)
class RCLaneSpec:
    """Typed hardware and model declaration for one Xeon RC certification lane."""

    lane_id: str
    display_name: str
    quant_name: str
    model_relpath: str
    mtp_relpath: str
    backends: str
    device_counts: tuple[tuple[str, int], ...]
    port: int
    numa_cpus: str
    env: tuple[tuple[str, str], ...]
    serving_args: tuple[str, ...]
    benchmark_context: int
    kld_plan_args: tuple[str, ...]
    strategy: str = "tp"
    execution_group: str = ""
    pipeline_domains: tuple[tuple[str, int], ...] = ()
    pipeline_layers: int | None = None
    require_full_context: bool = False
    model_family: str = "qfn"
    kld_workload_schema: str = "llaminar.model-kld-workload.v2"

    def device_counts_dict(self) -> dict[str, int]:
        return dict(self.device_counts)

    def coding_configuration(self, model_path: Path) -> dict[str, Any]:
        """Build the canonical CodingCell configuration contract for this lane."""
        planning: dict[str, Any] = {
            "mode": "auto",
            "strategy": self.strategy,
            "device_counts": self.device_counts_dict(),
            "mpi_ranks": 1,
        }
        if self.pipeline_domains:
            planning["pipeline_domains"] = [
                {"backend": backend, "devices": devices}
                for backend, devices in self.pipeline_domains
            ]
            planning["pipeline_layers"] = self.pipeline_layers
        return {
            "id": f"rc_qfn_{self.lane_id}",
            "model": str(model_path),
            "benchmark": {
                "schema": 1,
                "policy": "production_defaults",
                "context_length": self.benchmark_context,
                "args": list(self.serving_args),
            },
            "e2e": {
                "context_length": self.benchmark_context,
                "readiness_timeout_seconds": 1800,
                "cell_timeout_seconds": {"AVX512": 7200, "AVX2": 7200},
                "planning": planning,
            },
            "runtime": {
                "generation": {
                    "mtp_policy": "dynamic",
                    "mtp_verify_mode": "speculative-sampling",
                },
            },
        }


RC_QFN_LANES: tuple[RCLaneSpec, ...] = (
    RCLaneSpec(
        lane_id="4xmi50",
        display_name="4xMI50 (ROCm TP=4) · QFN UD-Q4_K_XL",
        quant_name="UD-Q4_K_XL",
        model_relpath="Qwen3.8-Flash-Next-GGUF/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
        mtp_relpath="Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        backends="ROCm",
        device_counts=(("rocm", 4),),
        port=19080,
        numa_cpus="28-55",
        env=(("ROCR_VISIBLE_DEVICES", "1,2,3,4"),),
        serving_args=(
            "--only-backends", "rocm",
            "--only-strategies", "tp",
            "--auto-device-counts", "rocm=4",
            "--ngram-storage", "ram",
        ),
        benchmark_context=65536,
        kld_plan_args=(
            "--only-backends", "rocm",
            "--only-strategies", "tp",
            "--auto-device-counts", "rocm=4",
            "--no-mtp",
            "--no-prefix-cache",
            "--activation-precision", "fp32",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
            "--context-length", "4096",
        ),
        strategy="tp",
        execution_group="rocm-numa1",
    ),
    RCLaneSpec(
        lane_id="8xmi50",
        display_name="8xMI50 (ROCm PP 4+4) · QFN Q8_0 (256K FP16 KV)",
        quant_name="Q8_0",
        model_relpath="Qwen3.8-Flash-Next-GGUF/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf",
        mtp_relpath="Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        backends="ROCm",
        device_counts=(("rocm", 8),),
        port=19082,
        numa_cpus="28-55",
        env=(("ROCR_VISIBLE_DEVICES", "1,2,3,4,6,7,8,9"),),
        serving_args=(
            "--only-backends", "rocm",
            "--only-strategies", "pp",
            "--auto-device-counts", "rocm=8",
            "--auto-pipeline-stage-widths", "4,4",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
        ),
        benchmark_context=262144,
        kld_plan_args=(
            "--only-backends", "rocm",
            "--only-strategies", "pp",
            "--auto-device-counts", "rocm=8",
            "--auto-pipeline-stage-widths", "4,4",
            "--no-mtp",
            "--no-prefix-cache",
            "--activation-precision", "fp32",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
            "--context-length", "4096",
        ),
        strategy="pp",
        execution_group="rocm-numa1",
        pipeline_domains=(("rocm", 4), ("rocm", 4)),
        pipeline_layers=48,
        require_full_context=True,
    ),
    RCLaneSpec(
        lane_id="2x3090",
        display_name="2xRTX 3090 (CUDA TP=2) · QFN UD-IQ1_M",
        quant_name="UD-IQ1_M",
        model_relpath="Qwen3.8-Flash-Next-GGUF/UD-IQ1_M/Qwen3.8-Flash-Next-UD-IQ1_M-00001-of-00003.gguf",
        mtp_relpath="Qwen3.8-Flash-Next-GGUF/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
        backends="CUDA",
        device_counts=(("cuda", 2),),
        port=19081,
        numa_cpus="0-27",
        env=(),
        serving_args=(
            "--only-backends", "cuda",
            "--only-strategies", "tp",
            "--auto-device-counts", "cuda=2",
            "--kv-cache-precision", "q8_1",
            "--ngram-storage", "ram",
        ),
        benchmark_context=49152,
        kld_plan_args=(
            "--only-backends", "cuda",
            "--only-strategies", "tp",
            "--auto-device-counts", "cuda=2",
            "--no-mtp",
            "--no-prefix-cache",
            "--activation-precision", "fp32",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
            "--context-length", "4096",
        ),
        strategy="tp",
        execution_group="cuda-numa0",
    ),
    RCLaneSpec(
        lane_id="qwen4-35b-4xmi50",
        display_name="4xMI50 (ROCm TP=4) · Qwen4-35B-A3B UD-Q4_K_XL",
        quant_name="UD-Q4_K_XL",
        model_relpath="Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        mtp_relpath="",
        backends="ROCm",
        device_counts=(("rocm", 4),),
        port=19083,
        numa_cpus="28-55",
        env=(("ROCR_VISIBLE_DEVICES", "1,2,3,4"),),
        serving_args=(
            "--only-backends", "rocm",
            "--only-strategies", "tp",
            "--auto-device-counts", "rocm=4",
            "--ngram-storage", "ram",
        ),
        benchmark_context=65536,
        kld_plan_args=(
            "--only-backends", "rocm",
            "--only-strategies", "tp",
            "--auto-device-counts", "rocm=4",
            "--no-mtp",
            "--no-prefix-cache",
            "--activation-precision", "fp32",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
            "--context-length", "4096",
        ),
        strategy="tp",
        execution_group="rocm-numa1",
        model_family="qwen4-35b-a3b",
        kld_workload_schema="llaminar.qwen4exp-frozen-history.v1",
    ),
    RCLaneSpec(
        lane_id="qwen4-35b-1xmi50",
        display_name="1xMI50 (ROCm) · Qwen4-35B-A3B UD-Q4_K_XL",
        quant_name="UD-Q4_K_XL",
        model_relpath="Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        mtp_relpath="",
        backends="ROCm",
        device_counts=(("rocm", 1),),
        port=19084,
        numa_cpus="28-55",
        env=(("ROCR_VISIBLE_DEVICES", "1"),),
        serving_args=(
            "--only-backends", "rocm",
            "--only-strategies", "single",
            "--auto-device-counts", "rocm=1",
            "--ngram-storage", "ram",
        ),
        benchmark_context=65536,
        kld_plan_args=(
            "--only-backends", "rocm",
            "--only-strategies", "single",
            "--auto-device-counts", "rocm=1",
            "--no-mtp",
            "--no-prefix-cache",
            "--activation-precision", "fp32",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
            "--context-length", "4096",
        ),
        strategy="single",
        execution_group="rocm-numa1",
        model_family="qwen4-35b-a3b",
        kld_workload_schema="llaminar.qwen4exp-frozen-history.v1",
    ),
    RCLaneSpec(
        lane_id="qwen4-35b-2x3090",
        display_name="2xRTX 3090 (CUDA TP=2) · Qwen4-35B-A3B UD-Q4_K_XL",
        quant_name="UD-Q4_K_XL",
        model_relpath="Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        mtp_relpath="",
        backends="CUDA",
        device_counts=(("cuda", 2),),
        port=19085,
        numa_cpus="0-27",
        env=(),
        serving_args=(
            "--only-backends", "cuda",
            "--only-strategies", "tp",
            "--auto-device-counts", "cuda=2",
            "--ngram-storage", "ram",
        ),
        benchmark_context=65536,
        kld_plan_args=(
            "--only-backends", "cuda",
            "--only-strategies", "tp",
            "--auto-device-counts", "cuda=2",
            "--no-mtp",
            "--no-prefix-cache",
            "--activation-precision", "fp32",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
            "--context-length", "4096",
        ),
        strategy="tp",
        execution_group="cuda-numa0",
        model_family="qwen4-35b-a3b",
        kld_workload_schema="llaminar.qwen4exp-frozen-history.v1",
    ),
    RCLaneSpec(
        lane_id="qwen4-35b-1x3090",
        display_name="1xRTX 3090 (CUDA) · Qwen4-35B-A3B UD-Q3_K_XL",
        quant_name="UD-Q3_K_XL",
        model_relpath="Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf",
        mtp_relpath="",
        backends="CUDA",
        device_counts=(("cuda", 1),),
        port=19086,
        numa_cpus="0-27",
        env=(("CUDA_VISIBLE_DEVICES", "0"),),
        serving_args=(
            "--only-backends", "cuda",
            "--only-strategies", "single",
            "--auto-device-counts", "cuda=1",
            "--ngram-storage", "ram",
        ),
        benchmark_context=65536,
        kld_plan_args=(
            "--only-backends", "cuda",
            "--only-strategies", "single",
            "--auto-device-counts", "cuda=1",
            "--no-mtp",
            "--no-prefix-cache",
            "--activation-precision", "fp32",
            "--kv-cache-precision", "fp16",
            "--ngram-storage", "ram",
            "--context-length", "4096",
        ),
        strategy="single",
        execution_group="cuda-numa0",
        model_family="qwen4-35b-a3b",
        kld_workload_schema="llaminar.qwen4exp-frozen-history.v1",
    ),
)

RC_LANE_IDS: tuple[str, ...] = tuple(lane.lane_id for lane in RC_QFN_LANES)
RC_LANES_BY_ID: Mapping[str, RCLaneSpec] = {lane.lane_id: lane for lane in RC_QFN_LANES}
# Historical two- and three-lane RC QFN releases remain archivable by
# build_public_docs.py; current certifications strictly require all RC_LANE_IDS.
RC_LEGACY_THREE_LANE_IDS: tuple[str, ...] = ("4xmi50", "8xmi50", "2x3090")
RC_LEGACY_TWO_LANE_IDS: tuple[str, ...] = ("4xmi50", "2x3090")


def rc_execution_groups(
    lanes: Sequence[RCLaneSpec] = RC_QFN_LANES,
) -> tuple[tuple[str, tuple[RCLaneSpec, ...]], ...]:
    """Partition lanes into disjoint hardware execution groups preserving lane order.

    Distinct execution groups run concurrently across disjoint NUMA nodes and GPU
    vendors (``rocm-numa1`` in parallel with ``cuda-numa0``), while lanes sharing
    accelerators within the same group (``4xmi50`` then ``8xmi50`` on NUMA 1)
    execute strictly sequentially so MI50s 1..4 are never contended.
    """
    grouped: dict[str, list[RCLaneSpec]] = {}
    for lane in lanes:
        group = lane.execution_group or lane.lane_id
        grouped.setdefault(group, []).append(lane)
    return tuple((group, tuple(members)) for group, members in grouped.items())


def archived_rc_lane_ids(asset_names: Iterable[str]) -> tuple[str, ...]:
    """Resolve the exact sealed lane set for an archived RC release asset list."""
    names = set(asset_names)
    for candidate in (RC_LANE_IDS, RC_LEGACY_THREE_LANE_IDS, RC_LEGACY_TWO_LANE_IDS):
        if set(rc_release_asset_names(candidate)) <= names:
            return candidate
    raise ValueError("Archived RC release assets do not match a known sealed lane set")


def is_rc_tag(tag: str) -> bool:
    """Return True iff tag is a valid RC tag (YYYY-MM-DD.N-rc.M or vX.Y.Z-rc.M)."""
    return bool(isinstance(tag, str) and RC_TAG_RE.fullmatch(tag))


def is_final_release_tag(tag: str) -> bool:
    """Return True iff tag is a valid non-RC release tag (YYYY-MM-DD.N or vX.Y.Z)."""
    return bool(isinstance(tag, str) and FINAL_RELEASE_TAG_RE.fullmatch(tag))


def parse_rc_tag(tag: str) -> str:
    """Validate an RC tag and return its exact derived full release tag."""
    if not isinstance(tag, str):
        raise ValueError(f"RC tag must be a string, got {type(tag).__name__}")
    match = RC_TAG_RE.fullmatch(tag)
    if match is None:
        raise ValueError(
            f"Unsupported RC tag {tag!r}; expected YYYY-MM-DD.N-rc.M or vX.Y.Z-rc.M"
        )
    release_tag = match.group("release")
    if not is_final_release_tag(release_tag):
        raise ValueError(f"Derived final release tag is invalid: {release_tag!r}")
    return release_tag


def source_pinned_image_tags(repository: str, revision: str) -> dict[str, str]:
    """Return the CI-published immutable source-SHA tags on GHCR."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError(f"Invalid repository: {repository!r}")
    if not SHA40_RE.fullmatch(revision):
        raise ValueError(f"Expected 40-hex commit SHA, got {revision!r}")
    image = f"ghcr.io/{repository.lower()}"
    return {
        "AVX512": f"{image}:master-{revision}",
        "AVX2": f"{image}:master-{revision}-avx2",
        "AMX": f"{image}:master-{revision}-amx",
        "ARM64": f"{image}:sha-{revision}-arm64",
    }


def promoted_release_image_tags(repository: str, release_tag: str) -> dict[str, str]:
    """Return the immutable GHCR release tags for a vetted release."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError(f"Invalid repository: {repository!r}")
    if not is_final_release_tag(release_tag):
        raise ValueError(f"Unsupported final release tag: {release_tag!r}")
    image = f"ghcr.io/{repository.lower()}"
    return {
        "AVX512": f"{image}:{release_tag}",
        "AVX2": f"{image}:{release_tag}-avx2",
        "AMX": f"{image}:{release_tag}-amx",
        "ARM64": f"{image}:{release_tag}-arm64",
    }


def validate_image_triad(triad: Mapping[str, Any], repository: str, revision: str, tree: str) -> None:
    """Authenticate all shipping GHCR runtime images against the exact source commit and tree."""
    if (triad.get("schema") != RC_IMAGE_TRIAD_SCHEMA
            or triad.get("repository", "").lower() != repository.lower()
            or triad.get("source") != {"revision": revision, "tree": tree, "dirty": False}):
        raise ValueError("RC image triad source identity does not match certified master commit")
    images = triad.get("images")
    if not isinstance(images, Mapping) or set(images) != set(SHIPPING_IMAGE_VARIANTS):
        raise ValueError("RC image triad must contain AVX512, AVX2, AMX, and ARM64 images")
    expected_tags = source_pinned_image_tags(repository, revision)
    seen_ids: set[str] = set()
    for variant in SHIPPING_IMAGE_VARIANTS:
        entry = images[variant]
        if not isinstance(entry, Mapping):
            raise ValueError(f"Malformed image entry for {variant}")
        if (entry.get("tag") != expected_tags[variant]
                or not DIGEST_RE.fullmatch(str(entry.get("id", "")))
                or not REGISTRY_REF_RE.fullmatch(str(entry.get("registry_ref", "")))):
            raise ValueError(f"Incomplete or non-immutable GHCR identity for {variant}")
        labels = entry.get("labels")
        if not isinstance(labels, Mapping):
            raise ValueError(f"Missing OCI labels for {variant}")
        if (labels.get("org.opencontainers.image.revision") != revision
                or labels.get("org.llaminar.source_tree") != tree
                or labels.get("org.llaminar.image_role") != "runtime"
                or labels.get("org.llaminar.build_type") != "Release"
                or labels.get("org.llaminar.cpu_isa") != IMAGE_EXPECTED_CPU_ISA[variant]
                or labels.get("org.llaminar.cuda") != "ON"
                or labels.get("org.llaminar.rocm") != IMAGE_EXPECTED_ROCM[variant]):
            raise ValueError(f"OCI labels mismatch for {variant}: {labels!r}")
        if entry["id"] in seen_ids:
            raise ValueError("Shipping ISA variants must have distinct image IDs")
        seen_ids.add(entry["id"])


def rc_release_asset_names(lane_ids: Sequence[str] = RC_LANE_IDS) -> list[str]:
    """Return the exact compact release asset inventory attached to a promoted RC release."""
    names = [
        "rc-certificate.json",
        "release-source.json",
        "images.json",
        "benchmarks.svg",
        "test-run.json",
    ]
    for lane_id in lane_ids:
        names.extend([
            f"kld-{lane_id}.json",
            f"kld-{lane_id}-rows.csv",
            f"kld-{lane_id}-summary.csv",
            f"benchmark-{lane_id}.json",
            f"opencode-{lane_id}.json",
        ])
    return sorted(names)


def validate_kld_report(report: Mapping[str, Any], lane_id: str, revision: str, image_id: str) -> None:
    """Validate one lane's full-vocabulary KLD report and reset-replay proof."""
    if (report.get("schema") != RC_KLD_REPORT_SCHEMA
            or report.get("lane_id") != lane_id
            or report.get("source_revision") != revision
            or report.get("runtime_image") != image_id
            or report.get("complete") is not True):
        raise ValueError(f"KLD report incomplete or mismatched for {lane_id}")
    proofs = report.get("proofs")
    required_proofs = (
        "source_authenticated",
        "production_path_authenticated",
        "publication_authenticated",
        "native_retired",
        "reset_byte_equal",
    )
    if not isinstance(proofs, Mapping) or any(proofs.get(key) is not True for key in required_proofs):
        raise ValueError(f"KLD report omitted mandatory native proofs for {lane_id}: {proofs!r}")
    summary = report.get("summary")
    if not isinstance(summary, Mapping):
        raise ValueError(f"KLD report missing phase summary for {lane_id}")
    phase_limits = (
        ("prefill", QFN_KLD_PREFILL_MAX_NATS, QFN_KLD_PREFILL_ROW_MAX_NATS, QFN_KLD_PREFILL_MIN_TOP1),
        ("decode", QFN_KLD_DECODE_MAX_NATS, QFN_KLD_DECODE_ROW_MAX_NATS, QFN_KLD_DECODE_MIN_TOP1),
    )
    for phase, mean_limit, row_limit, min_top1 in phase_limits:
        row = summary.get(phase)
        if not isinstance(row, Mapping):
            raise ValueError(f"KLD summary missing {phase} phase for {lane_id}")
        count = row.get("rows")
        mean_kl = row.get("mean_kl_nats")
        max_kl = row.get("max_kl_nats")
        top1 = row.get("top1_agreement")
        top5 = row.get("mean_top5_overlap")
        if (type(count) is not int or count <= 0
                or type(mean_kl) not in (int, float) or not math.isfinite(mean_kl) or mean_kl < 0
                or type(max_kl) not in (int, float) or not math.isfinite(max_kl) or max_kl < 0
                or type(top1) not in (int, float) or not math.isfinite(top1)
                or type(top5) not in (int, float) or not math.isfinite(top5)
                or mean_kl >= mean_limit
                or max_kl > row_limit
                or top1 < min_top1
                or top5 < QFN_KLD_MIN_TOP5_OVERLAP):
            raise ValueError(f"KLD {phase} exceeded canonical QFN limit for {lane_id}: {row!r}")
    if report.get("passed") is not True:
        raise ValueError(f"KLD report failed for {lane_id}: summary={summary!r} proofs={proofs!r}")


def validate_rc_benchmark_measurement(
    data: Mapping[str, Any],
    *,
    mode: RCBenchmarkModeSpec,
    workload: Mapping[str, Any] = RC_BENCHMARK_WORKLOAD,
) -> dict[str, Any]:
    """Validate one raw llaminar2 benchmark JSON against a realistic non-repetitive prompt."""
    prompt_text = RC_BENCHMARK_PROMPTS[mode.prompt_kind]
    prompt_bytes = prompt_text.encode("utf-8")
    if (data.get("schema") != "llaminar.benchmark.v1"
            or data.get("success") is not True
            or data.get("prefill_success") is not True
            or data.get("decode_success") is not True):
        raise ValueError(f"Benchmark {mode.mode_id} did not complete production prefill and decode")
    prompt_meta = data.get("prompt") or {}
    if (prompt_meta.get("sha256") != hashlib.sha256(prompt_bytes).hexdigest()
            or prompt_meta.get("bytes") != len(prompt_bytes)):
        raise ValueError(f"Benchmark {mode.mode_id} prompt identity mismatch")
    mtp_meta = data.get("mtp") or {}
    if bool(mtp_meta.get("config_enabled")) is not mode.mtp_enabled:
        raise ValueError(
            f"Benchmark {mode.mode_id} expected mtp.config_enabled={mode.mtp_enabled}, "
            f"got {mtp_meta.get('config_enabled')!r}"
        )
    count = int(workload["measurement_iterations"])
    rows = data.get("iterations") or []
    if (data.get("measurement_iterations") != count
            or len(rows) != count
            or data.get("warmup_iterations") != int(workload["warmup_iterations"])):
        raise ValueError(f"Benchmark {mode.mode_id} omitted warmup or measured iterations")
    samples: dict[str, list[float]] = {"prefill": [], "decode": []}
    prefill_counts: set[int] = set()
    for row in rows:
        tokens = row.get("tokens") or {}
        if tokens.get("decode") != int(workload["decode_tokens"]):
            raise ValueError(f"Benchmark {mode.mode_id} decode truncated (got {tokens.get('decode')})")
        prefill_counts.add(int(positive(tokens.get("prefill"))))
        rates = row.get("throughput_tokens_per_sec") or {}
        samples["prefill"].append(positive(rates.get("prefill")))
        samples["decode"].append(positive(rates.get("decode_after_prefill")))
    if len(prefill_counts) != 1:
        raise ValueError(f"Benchmark {mode.mode_id} prefill token count varied across iterations")
    result: dict[str, Any] = {
        "mode_id": mode.mode_id,
        "label": mode.label,
        "mtp_enabled": mode.mtp_enabled,
        "prompt_kind": mode.prompt_kind,
        "prompt_sha256": prompt_meta["sha256"],
        "prefill_tokens": next(iter(prefill_counts)),
        "decode_tokens": int(workload["decode_tokens"]),
        "tokens_per_second": {
            "prefill": float(statistics.median(samples["prefill"])),
            "decode": float(statistics.median(samples["decode"])),
        },
        "samples": samples,
    }
    if mode.mtp_enabled:
        acc = mtp_meta.get("acceptance_rate")
        if isinstance(acc, (int, float)) and math.isfinite(float(acc)):
            result["mtp_acceptance_rate"] = float(acc)
    return result


def validate_benchmark_report(
    report: Mapping[str, Any],
    lane_id: str,
    revision: str,
    image_id: str,
    *,
    allow_legacy_v1: bool = False,
) -> None:
    """Validate one lane's production benchmark measurement."""
    schema = report.get("schema")
    is_legacy = allow_legacy_v1 and schema == RC_BENCHMARK_REPORT_LEGACY_SCHEMA
    if ((schema != RC_BENCHMARK_REPORT_SCHEMA and not is_legacy)
            or report.get("lane_id") != lane_id
            or report.get("source_revision") != revision
            or report.get("runtime_image") != image_id
            or report.get("complete") is not True
            or report.get("passed") is not True):
        raise ValueError(f"Benchmark report failed or mismatched for {lane_id}")
    rates = report.get("tokens_per_second")
    if not isinstance(rates, Mapping):
        raise ValueError(f"Benchmark report missing throughput rates for {lane_id}")
    if is_legacy:
        positive(rates.get("prefill"))
        positive(rates.get("decode"))
        return
    modes = report.get("modes")
    if not isinstance(modes, Mapping) or set(modes) != set(RC_BENCHMARK_MODE_IDS):
        raise ValueError(
            f"Benchmark report for {lane_id} must declare modes {RC_BENCHMARK_MODE_IDS}"
        )
    for spec in RC_BENCHMARK_MODES:
        entry = modes[spec.mode_id]
        if (not isinstance(entry, Mapping)
                or entry.get("mtp_enabled") is not spec.mtp_enabled
                or entry.get("prompt_kind") != spec.prompt_kind):
            raise ValueError(f"Benchmark mode {spec.mode_id} metadata mismatch for {lane_id}")
        positive(entry.get("prefill_tokens"))
        mode_rates = entry.get("tokens_per_second")
        if not isinstance(mode_rates, Mapping):
            raise ValueError(f"Benchmark mode {spec.mode_id} missing throughput rates for {lane_id}")
        positive(mode_rates.get("prefill"))
        positive(mode_rates.get("decode"))
    positive(rates.get("prefill"))
    positive(rates.get("decode_mtp_off"))
    positive(rates.get("decode_mtp_dynamic_prose"))
    positive(rates.get("decode_mtp_dynamic_code"))


def benchmark_summary_rates(report: Mapping[str, Any]) -> dict[str, float | None]:
    """Extract normalized throughput rates for both v2 multi-mode and legacy v1 reports."""
    if report.get("schema") == RC_BENCHMARK_REPORT_SCHEMA and isinstance(report.get("modes"), Mapping):
        modes = report["modes"]
        return {
            "prefill": float(modes["mtp_off"]["tokens_per_second"]["prefill"]),
            "decode_mtp_off": float(modes["mtp_off"]["tokens_per_second"]["decode"]),
            "decode_mtp_dynamic_prose": float(modes["mtp_dynamic_prose"]["tokens_per_second"]["decode"]),
            "decode_mtp_dynamic_code": float(modes["mtp_dynamic_code"]["tokens_per_second"]["decode"]),
        }
    rates = report["tokens_per_second"]
    return {
        "prefill": float(rates["prefill"]),
        "decode_mtp_off": None,
        "decode_mtp_dynamic_prose": float(rates["decode"]),
        "decode_mtp_dynamic_code": None,
    }


def validate_opencode_report(report: Mapping[str, Any], lane_id: str, revision: str, image_id: str) -> None:
    """Validate one lane's ten-phase OpenCode stress proof."""
    if (report.get("schema") != RC_OPENCODE_REPORT_SCHEMA
            or report.get("lane_id") != lane_id
            or report.get("source_revision") != revision
            or report.get("runtime_image") != image_id
            or report.get("complete") is not True
            or report.get("passed") is not True
            or report.get("errors") != []):
        raise ValueError(f"OpenCode stress report failed or mismatched for {lane_id}")
    controller = report.get("controller")
    if (not isinstance(controller, Mapping)
            or controller.get("complete") is not True
            or controller.get("passed") is not True
            or controller.get("normal_shutdown") is not True
            or controller.get("native_retired") is not True
            or controller.get("observer_retired") is not True
            or controller.get("workload_returncode") != 0):
        raise ValueError(f"OpenCode controller lifecycle incomplete for {lane_id}")
    lane = RC_LANES_BY_ID.get(lane_id)
    if lane is not None and lane.require_full_context:
        admission = controller.get("context_admission")
        if (not isinstance(admission, Mapping)
                or admission.get("context_tokens") != lane.benchmark_context
                or admission.get("model_maximum_admitted") is not True):
            raise ValueError(
                f"OpenCode lane {lane_id} did not admit required full context "
                f"{lane.benchmark_context}: {admission!r}"
            )


def validate_rc_certificate(
    certificate: Mapping[str, Any],
    *,
    repository: str,
    revision: str,
    tree: str,
    triad: Mapping[str, Any],
    lanes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    expected_rc_tag: str | None = None,
    expected_release_tag: str | None = None,
    allow_legacy_v1_benchmark: bool = False,
    allow_legacy_two_lane: bool = False,
) -> None:
    """Revalidate the sealed RC certificate against its image triad and all lane reports."""
    if (certificate.get("schema") != RC_CERTIFICATE_SCHEMA
            or certificate.get("complete") is not True
            or certificate.get("passed") is not True
            or certificate.get("repository", "").lower() != repository.lower()
            or certificate.get("source_revision") != revision
            or certificate.get("source_tree") != tree
            or certificate.get("tested_cpu_isa") != "AVX512"
            or certificate.get("parallel_execution") is not True):
        raise ValueError("RC certificate is incomplete, failed, or mismatched")
    rc_tag = certificate.get("rc_tag")
    release_tag = certificate.get("release_tag")
    if not isinstance(rc_tag, str) or parse_rc_tag(rc_tag) != release_tag:
        raise ValueError("RC certificate tag pair is invalid")
    if expected_rc_tag is not None and rc_tag != expected_rc_tag:
        raise ValueError(f"RC certificate tag {rc_tag!r} != expected {expected_rc_tag!r}")
    if expected_release_tag is not None and release_tag != expected_release_tag:
        raise ValueError(f"RC certificate release tag {release_tag!r} != expected {expected_release_tag!r}")
    validate_image_triad(triad, repository, revision, tree)
    if certificate.get("images_digest") != digest(triad):
        raise ValueError("RC certificate image triad digest mismatch")
    avx512_id = triad["images"]["AVX512"]["id"]
    cert_lanes = certificate.get("lanes")
    allowed_lane_sets = [RC_LANE_IDS]
    if allow_legacy_two_lane:
        allowed_lane_sets.extend((RC_LEGACY_THREE_LANE_IDS, RC_LEGACY_TWO_LANE_IDS))
    expected_lane_ids: tuple[str, ...] | None = None
    if isinstance(cert_lanes, Mapping):
        for candidate in allowed_lane_sets:
            if set(cert_lanes) == set(candidate):
                expected_lane_ids = candidate
                break
    if expected_lane_ids is None:
        raise ValueError(
            f"RC certificate must cover all required lanes {RC_LANE_IDS}; got "
            f"{sorted(cert_lanes) if isinstance(cert_lanes, Mapping) else cert_lanes!r}"
        )
    if set(lanes) != set(expected_lane_ids):
        raise ValueError(f"Provided lane reports do not cover required lanes {expected_lane_ids}")
    for lane_id in expected_lane_ids:
        lane_reports = lanes[lane_id]
        validate_kld_report(lane_reports["kld"], lane_id, revision, avx512_id)
        validate_benchmark_report(
            lane_reports["benchmark"],
            lane_id,
            revision,
            avx512_id,
            allow_legacy_v1=allow_legacy_v1_benchmark,
        )
        validate_opencode_report(lane_reports["opencode"], lane_id, revision, avx512_id)
        recorded = cert_lanes[lane_id]
        if (recorded.get("passed") is not True
                or recorded.get("kld_digest") != digest(lane_reports["kld"])
                or recorded.get("benchmark_digest") != digest(lane_reports["benchmark"])
                or recorded.get("opencode_digest") != digest(lane_reports["opencode"])):
            raise ValueError(f"RC certificate lane digests differ from attached reports for {lane_id}")


def render_rc_benchmarks_svg(
    certificate: Mapping[str, Any],
    benchmarks: Mapping[str, Mapping[str, Any]],
) -> str:
    """Render a clearly labelled deterministic SVG throughput chart across MTP Off and Dynamic MTP (Prose/Code)."""
    selected_lanes = tuple(lane for lane in RC_QFN_LANES if lane.lane_id in benchmarks)
    if not selected_lanes:
        raise ValueError("Cannot render RC benchmark chart without lane data")
    width, row_height, header = 840, 138, 76
    height = header + row_height * len(selected_lanes) + 28
    parsed = {lane.lane_id: benchmark_summary_rates(benchmarks[lane.lane_id]) for lane in selected_lanes}
    max_prefill = max(float(parsed[l.lane_id]["prefill"]) for l in selected_lanes)
    decode_vals = [
        float(val)
        for l in selected_lanes
        for key in ("decode_mtp_off", "decode_mtp_dynamic_prose", "decode_mtp_dynamic_code")
        for val in (parsed[l.lane_id][key],)
        if val is not None
    ]
    max_decode = max(decode_vals)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="24" y="32" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="18" font-weight="600">Llaminar {escape(str(certificate["release_tag"]))} — '
        'Certified Xeon Throughput (AVX512 Runtime)</text>',
        '<text x="24" y="54" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="11.5">'
        f'commit {escape(str(certificate["source_revision"])[:12])} · non-repetitive prose &amp; C++20 code prompts · '
        '256-tok decode · median of 3 runs</text>',
    ]
    bar_x, bar_max = 264, 340
    for idx, lane in enumerate(selected_lanes):
        y = header + idx * row_height
        rates = parsed[lane.lane_id]
        lines.append(
            f'<text x="24" y="{y + 18}" fill="#f1f5f9" font-family="ui-sans-serif,system-ui,sans-serif" '
            f'font-size="13.5" font-weight="600">{escape(lane.display_name)}</text>'
        )
        bars: list[tuple[str, float, float, str, str]] = [
            ("Prefill (MTP Off)", float(rates["prefill"]), max_prefill, "#38bdf8", "#bae6fd"),
        ]
        if rates["decode_mtp_off"] is not None:
            bars.append(("Decode · MTP Off", float(rates["decode_mtp_off"]), max_decode, "#fbbf24", "#fde68a"))
        if rates["decode_mtp_dynamic_prose"] is not None:
            bars.append(("Decode · Dynamic MTP (Prose)", float(rates["decode_mtp_dynamic_prose"]), max_decode, "#34d399", "#a7f3d0"))
        if rates["decode_mtp_dynamic_code"] is not None:
            bars.append(("Decode · Dynamic MTP (Code)", float(rates["decode_mtp_dynamic_code"]), max_decode, "#a78bfa", "#ddd6fe"))
        for b_idx, (label, val, scale, fill, text_fill) in enumerate(bars):
            by = y + 28 + b_idx * 24
            bw = max(4.0, bar_max * (val / scale))
            lines.append(
                f'<text x="24" y="{by + 13}" fill="#cbd5e1" font-family="ui-sans-serif,system-ui,sans-serif" '
                f'font-size="11.5">{escape(label)}</text>'
            )
            lines.append(
                f'<rect x="{bar_x}" y="{by}" width="{bw:.1f}" height="16" rx="4" fill="{fill}"/>'
            )
            lines.append(
                f'<text x="{bar_x + bw + 8:.1f}" y="{by + 13}" fill="{text_fill}" font-family="ui-monospace,monospace" '
                f'font-size="11.5">{val:,.1f} tok/s</text>'
            )
    lines.append("</svg>\n")
    return "\n".join(lines)


def _format_tps(value: float | None) -> str:
    return f"{value:,.1f}" if value is not None else "—"


def render_rc_release_notes(
    *,
    release_tag: str,
    rc_tag: str,
    previous_tag: str | None,
    changes: list[str],
    certificate: Mapping[str, Any],
    triad: Mapping[str, Any],
    lanes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    repository: str,
    run_url: str,
) -> str:
    """Render concise, verifiable GitHub Release notes for a promoted RC release."""
    base = f"https://github.com/{repository}/releases/download/{release_tag}"
    promoted_tags = promoted_release_image_tags(repository, release_tag)
    lines = [f"# Llaminar {release_tag}", "", "## Changes", ""]
    if previous_tag is None:
        lines.append("Vetted release promoted directly from protected `master` after parallel QFN certification.")
    elif changes:
        lines.extend(f"- {subject}" for subject in changes)
    else:
        lines.append("No source changes since the preceding release.")
    lines.extend([
        "",
        "## Parallel Xeon Certification (QFN + Qwen4-35B-A3B)",
        "",
        f"Promoted automatically from RC tag `{rc_tag}` after [certification run]({run_url}) "
        "passed **KLD accuracy**, **production benchmarks** (MTP Off + Dynamic MTP on realistic "
        "non-repetitive prose and C++20 code prompts), and **10-phase OpenCode stress** "
        "across NUMA 1 ROCm (`4xMI50` & `8xMI50` QFN, `4xMI50` & `1xMI50` Qwen4-35B-A3B) "
        "and NUMA 0 CUDA (`2xRTX 3090` QFN, `2xRTX 3090` & `1xRTX 3090` Qwen4-35B-A3B).",
        "",
        "| Lane | Quant | Prefill · MTP Off (tok/s) | Decode · MTP Off (tok/s) | Decode · Dynamic MTP Prose (tok/s) | Decode · Dynamic MTP Code (tok/s) | KLD Prefill (mean / max) | KLD Decode (mean / max) | Reset Replay | OpenCode 10-Phase |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|",
    ])
    for lane in RC_QFN_LANES:
        kld = lanes[lane.lane_id]["kld"]
        rates = benchmark_summary_rates(lanes[lane.lane_id]["benchmark"])
        oc = lanes[lane.lane_id]["opencode"]
        pf_kld = kld["summary"]["prefill"]
        dec_kld = kld["summary"]["decode"]
        oc_reqs = oc.get("controller", {}).get("app", {}).get("request_count", "?")
        lines.append(
            f"| {lane.display_name} | `{lane.quant_name}` "
            f"| {_format_tps(rates['prefill'])} "
            f"| {_format_tps(rates['decode_mtp_off'])} "
            f"| {_format_tps(rates['decode_mtp_dynamic_prose'])} "
            f"| {_format_tps(rates['decode_mtp_dynamic_code'])} "
            f"| `{pf_kld['mean_kl_nats']:.6f}` / `{pf_kld['max_kl_nats']:.6f}` "
            f"| `{dec_kld['mean_kl_nats']:.6f}` / `{dec_kld['max_kl_nats']:.6f}` "
            f"| Byte-identical | PASS ({oc_reqs} reqs) |"
        )
    lines.extend([
        "",
        "_Benchmarks report median tok/s of 3 measured runs (1 warmup, 256 decode tokens, greedy `temp=0`) "
        "on realistic non-repetitive prose (437 tok) and C++20 code (743 tok) prompts._",
        "",
        "### Attached Evidence",
        "",
        f"- [RC Certificate]({base}/rc-certificate.json) · [Release Source]({base}/release-source.json) · "
        f"[Image Triad]({base}/images.json) · [Test Run]({base}/test-run.json) · [Benchmark Chart]({base}/benchmarks.svg)",
    ])
    for lane in RC_QFN_LANES:
        lid = lane.lane_id
        lines.append(
            f"- **{lane.display_name}**: "
            f"[KLD JSON]({base}/kld-{lid}.json), [KLD rows CSV]({base}/kld-{lid}-rows.csv), "
            f"[KLD summary CSV]({base}/kld-{lid}-summary.csv), "
            f"[Benchmark JSON]({base}/benchmark-{lid}.json), "
            f"[OpenCode JSON]({base}/opencode-{lid}.json)"
        )
    lines.extend(["", "## Promoted Docker Images (Zero Rebuild)", ""])
    for variant in SHIPPING_IMAGE_VARIANTS:
        entry = triad["images"][variant]
        lines.append(
            f"- **{variant}**: `{promoted_tags[variant]}` ← `{entry['tag']}` (`{entry['registry_ref']}`)"
        )
    lines.extend([
        "",
        f"Master commit: `{certificate['source_revision']}` · source tree: `{certificate['source_tree']}`.",
        "",
    ])
    return "\n".join(lines)


def render_readme_latest_release(
    *,
    release_tag: str,
    revision: str,
    published_date: str,
    repository: str,
    triad: Mapping[str, Any] | None = None,
    lanes: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    run_url: str | None = None,
) -> str:
    """Render the auto-updated README block advertising the latest release and Docker images."""
    if not is_final_release_tag(release_tag):
        raise ValueError(f"Unsupported final release tag for README: {release_tag!r}")
    if not SHA40_RE.fullmatch(revision):
        raise ValueError(f"Expected 40-hex commit SHA for README, got {revision!r}")
    promoted = promoted_release_image_tags(repository, release_tag)
    image_base = f"ghcr.io/{repository.lower()}"
    repo_url = f"https://github.com/{repository}"
    docs_latest = "https://llaminar.github.io/llaminar/releases/latest/"
    chart_url = f"{docs_latest}assets/benchmarks.svg"

    lines = [
        f"**Latest vetted release:** [`{release_tag}`]({repo_url}/releases/tag/{release_tag}) "
        f"({published_date}) · commit [`{revision[:12]}`]({repo_url}/commit/{revision}) · "
        f"[Release docs & certificates]({docs_latest})",
        "",
        "| Platform / CPU | Pinned release (`" + release_tag + "`) | Latest `master` |",
        "|---|---|---|",
        f"| Linux x86-64 (`AVX512-VNNI`, CPU + CUDA + ROCm) | `{promoted['AVX512']}` | `{image_base}:master` |",
        f"| Linux x86-64 (`AVX512 + AMX`, CPU + CUDA + ROCm) | `{promoted['AMX']}` | `{image_base}:amx` (`:master-amx`) |",
        f"| Linux x86-64 (`AVX2`, CPU + CUDA + ROCm) | `{promoted['AVX2']}` | `{image_base}:master-avx2` |",
        f"| Linux ARM64 (`NEON`, CPU + CUDA `sm_121` / DGX Spark) | `{promoted['ARM64']}` | `{image_base}:master-arm64` |",
    ]

    if lanes is not None:
        cert_link = f" ([certification run]({run_url}))" if run_url else ""
        lines.extend([
            "",
            f"Certified on `llaminar-xeon`{cert_link} across NUMA 1 ROCm (`4xMI50`, `8xMI50` QFN; "
            "`4xMI50`, `1xMI50` Qwen4-35B-A3B) and NUMA 0 CUDA (`2xRTX 3090` QFN; `2xRTX 3090`, "
            "`1xRTX 3090` Qwen4-35B-A3B) for full-vocabulary PyTorch/HF KLD accuracy, production "
            "benchmarks (MTP Off + Dynamic MTP on realistic prose & C++20 code prompts), and "
            "10-phase OpenCode stress:",
            "",
            "| Lane | Quant | Prefill · MTP Off (tok/s) | Decode · MTP Off (tok/s) | Decode · Dynamic MTP Prose (tok/s) | Decode · Dynamic MTP Code (tok/s) | KLD Prefill (mean) | KLD Decode (mean) | OpenCode 10-Phase |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for lane in RC_QFN_LANES:
            kld = lanes[lane.lane_id]["kld"]
            rates = benchmark_summary_rates(lanes[lane.lane_id]["benchmark"])
            oc = lanes[lane.lane_id]["opencode"]
            pf_kl = kld["summary"]["prefill"]["mean_kl_nats"]
            dec_kl = kld["summary"]["decode"]["mean_kl_nats"]
            oc_reqs = oc.get("controller", {}).get("app", {}).get("request_count", "?")
            lines.append(
                f"| {lane.display_name} | `{lane.quant_name}` "
                f"| {_format_tps(rates['prefill'])} "
                f"| {_format_tps(rates['decode_mtp_off'])} "
                f"| {_format_tps(rates['decode_mtp_dynamic_prose'])} "
                f"| {_format_tps(rates['decode_mtp_dynamic_code'])} "
                f"| `{pf_kl:.6f}` | `{dec_kl:.6f}` | PASS ({oc_reqs} reqs) |"
            )
        lines.extend([
            "",
            "_Benchmarks report median tok/s of 3 measured runs (1 warmup, 256 decode tokens, greedy `temp=0`) "
            "on realistic non-repetitive prose (437 tok) and C++20 code (743 tok) prompts._",
        ])

    lines.extend([
        "",
        f"[![Latest release benchmark results ({release_tag})]({chart_url})]({chart_url})",
        "",
        f"[GitHub release & assets]({repo_url}/releases/tag/{release_tag}) · "
        f"[Release notes & test certificates]({docs_latest}) · "
        "[Benchmark your own hardware](#benchmarks)",
    ])
    return "\n".join(lines)


def readme_with_latest_release(readme_text: str, block_markdown: str) -> str:
    """Replace the single latest-release marker block in README.md without touching anything else."""
    if (readme_text.count(README_RELEASE_BEGIN) != 1
            or readme_text.count(README_RELEASE_END) != 1):
        raise ValueError("README.md must contain exactly one latest-release marker pair")
    start = readme_text.index(README_RELEASE_BEGIN)
    stop = readme_text.index(README_RELEASE_END)
    if start >= stop:
        raise ValueError("README.md latest-release markers are out of order")
    body = f"{README_RELEASE_BEGIN}\n\n{block_markdown.strip()}\n\n{README_RELEASE_END}"
    return readme_text[:start] + body + readme_text[stop + len(README_RELEASE_END):]
