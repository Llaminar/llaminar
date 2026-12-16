#!/usr/bin/env python3
## @file rc_release_contract.py
# @brief Pure schema, tag grammar, lane definitions, and certificate verification for RC QFN releases.
"""Pure schema, tag grammar, lane definitions, and certificate verification for RC QFN releases.

Tagging a protected ``master`` commit with an RC tag (``YYYY-MM-DD.N-rc.M`` or
``vX.Y.Z-rc.M``) triggers parallel QFN certification on the self-hosted Xeon
runner (``4xmi50`` on NUMA 1 in parallel with ``2x3090`` on NUMA 0) against the
exact already-published immutable GHCR runtime image. Once both lanes pass all
three gates (KLD report, benchmark, and 10-phase OpenCode stress), the promoter
tags the already-published AVX512, AVX2, and ARM64 Docker images, tags and
publishes the full GitHub release, and untags the RC.
"""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
import math
from pathlib import Path
import re
from typing import Any, Mapping

from production_artifacts import digest, positive

RC_CERTIFICATE_SCHEMA = "llaminar.rc-qfn-parallel-certificate.v1"
RC_IMAGE_TRIAD_SCHEMA = "llaminar.rc-image-triad.v1"
RC_KLD_REPORT_SCHEMA = "llaminar.rc-qfn-kld-report.v1"
RC_BENCHMARK_REPORT_SCHEMA = "llaminar.rc-qfn-benchmark-report.v1"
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

# Canonical production benchmark workload matching scripts/ci/run_model_parity_benchmarks.py.
RC_BENCHMARK_WORKLOAD: dict[str, Any] = {
    "schema": 1,
    "prompt_unit": " test",
    "prompt_repetitions": 512,
    "decode_tokens": 256,
    "warmup_iterations": 1,
    "measurement_iterations": 3,
    "seed": 42,
    "temperature": 0,
    "top_k": 1,
    "top_p": 1,
}

# Shipping GHCR image variants authenticated and promoted atomically without rebuild.
SHIPPING_IMAGE_VARIANTS: tuple[str, ...] = ("AVX512", "AVX2", "ARM64")
IMAGE_EXPECTED_CPU_ISA: dict[str, str] = {
    "AVX512": "AVX512",
    "AVX2": "AVX2",
    "ARM64": "NEON",
}
IMAGE_EXPECTED_ROCM: dict[str, str] = {
    "AVX512": "ON",
    "AVX2": "ON",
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
    """Typed hardware and model declaration for one parallel Xeon RC lane."""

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

    def device_counts_dict(self) -> dict[str, int]:
        return dict(self.device_counts)

    def coding_configuration(self, model_path: Path) -> dict[str, Any]:
        """Build the canonical CodingCell configuration contract for this lane."""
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
                "planning": {
                    "mode": "auto",
                    "strategy": "tp",
                    "device_counts": self.device_counts_dict(),
                    "mpi_ranks": 1,
                },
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
    ),
)

RC_LANE_IDS: tuple[str, ...] = tuple(lane.lane_id for lane in RC_QFN_LANES)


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
    """Return the three CI-published immutable source-SHA tags on GHCR."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError(f"Invalid repository: {repository!r}")
    if not SHA40_RE.fullmatch(revision):
        raise ValueError(f"Expected 40-hex commit SHA, got {revision!r}")
    image = f"ghcr.io/{repository.lower()}"
    return {
        "AVX512": f"{image}:master-{revision}",
        "AVX2": f"{image}:master-{revision}-avx2",
        "ARM64": f"{image}:sha-{revision}-arm64",
    }


def promoted_release_image_tags(repository: str, release_tag: str) -> dict[str, str]:
    """Return the three immutable GHCR release tags for a vetted release."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError(f"Invalid repository: {repository!r}")
    if not is_final_release_tag(release_tag):
        raise ValueError(f"Unsupported final release tag: {release_tag!r}")
    image = f"ghcr.io/{repository.lower()}"
    return {
        "AVX512": f"{image}:{release_tag}",
        "AVX2": f"{image}:{release_tag}-avx2",
        "ARM64": f"{image}:{release_tag}-arm64",
    }


def validate_image_triad(triad: Mapping[str, Any], repository: str, revision: str, tree: str) -> None:
    """Authenticate all three GHCR runtime images against the exact source commit and tree."""
    if (triad.get("schema") != RC_IMAGE_TRIAD_SCHEMA
            or triad.get("repository", "").lower() != repository.lower()
            or triad.get("source") != {"revision": revision, "tree": tree, "dirty": False}):
        raise ValueError("RC image triad source identity does not match certified master commit")
    images = triad.get("images")
    if not isinstance(images, Mapping) or set(images) != set(SHIPPING_IMAGE_VARIANTS):
        raise ValueError("RC image triad must contain AVX512, AVX2, and ARM64 images")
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


def rc_release_asset_names() -> list[str]:
    """Return the exact compact release asset inventory attached to a promoted RC release."""
    names = [
        "rc-certificate.json",
        "release-source.json",
        "images.json",
        "benchmarks.svg",
        "test-run.json",
    ]
    for lane_id in RC_LANE_IDS:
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


def validate_benchmark_report(report: Mapping[str, Any], lane_id: str, revision: str, image_id: str) -> None:
    """Validate one lane's production benchmark measurement."""
    if (report.get("schema") != RC_BENCHMARK_REPORT_SCHEMA
            or report.get("lane_id") != lane_id
            or report.get("source_revision") != revision
            or report.get("runtime_image") != image_id
            or report.get("complete") is not True
            or report.get("passed") is not True):
        raise ValueError(f"Benchmark report failed or mismatched for {lane_id}")
    rates = report.get("tokens_per_second")
    if not isinstance(rates, Mapping):
        raise ValueError(f"Benchmark report missing throughput rates for {lane_id}")
    positive(rates.get("prefill"))
    positive(rates.get("decode"))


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
) -> None:
    """Revalidate the sealed RC certificate against its image triad and all 6 lane reports."""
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
    if not isinstance(cert_lanes, Mapping) or set(cert_lanes) != set(RC_LANE_IDS):
        raise ValueError("RC certificate must cover both 4xmi50 and 2x3090 lanes")
    if set(lanes) != set(RC_LANE_IDS):
        raise ValueError("Provided lane reports do not cover both 4xmi50 and 2x3090")
    for lane_id in RC_LANE_IDS:
        lane_reports = lanes[lane_id]
        validate_kld_report(lane_reports["kld"], lane_id, revision, avx512_id)
        validate_benchmark_report(lane_reports["benchmark"], lane_id, revision, avx512_id)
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
    """Render a compact deterministic SVG throughput chart for the certified RC lanes."""
    width, row_height, header = 760, 84, 72
    height = header + row_height * len(RC_QFN_LANES) + 32
    max_prefill = max(float(benchmarks[l.lane_id]["tokens_per_second"]["prefill"]) for l in RC_QFN_LANES)
    max_decode = max(float(benchmarks[l.lane_id]["tokens_per_second"]["decode"]) for l in RC_QFN_LANES)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="24" y="34" fill="#f8fafc" font-family="ui-sans-serif,system-ui,sans-serif" '
        f'font-size="18" font-weight="600">Llaminar {escape(str(certificate["release_tag"]))} — '
        'Certified QFN Throughput (AVX512 Runtime)</text>',
        '<text x="24" y="54" fill="#94a3b8" font-family="ui-monospace,monospace" font-size="12">'
        f'commit {escape(str(certificate["source_revision"])[:12])} · parallel Xeon RC certification (4xMI50 || 2xRTX 3090)</text>',
    ]
    bar_x, bar_max = 260, 380
    for idx, lane in enumerate(RC_QFN_LANES):
        y = header + idx * row_height
        rates = benchmarks[lane.lane_id]["tokens_per_second"]
        pf = float(rates["prefill"])
        dec = float(rates["decode"])
        pf_w = max(4.0, bar_max * (pf / max_prefill))
        dec_w = max(4.0, bar_max * (dec / max_decode))
        lines.append(
            f'<text x="24" y="{y + 24}" fill="#e2e8f0" font-family="ui-sans-serif,system-ui,sans-serif" '
            f'font-size="13" font-weight="600">{escape(lane.display_name)}</text>'
        )
        lines.append(
            f'<rect x="{bar_x}" y="{y + 10}" width="{pf_w:.1f}" height="18" rx="4" fill="#38bdf8"/>'
        )
        lines.append(
            f'<text x="{bar_x + pf_w + 8:.1f}" y="{y + 24}" fill="#bae6fd" font-family="ui-monospace,monospace" '
            f'font-size="12">Prefill {pf:,.1f} tok/s</text>'
        )
        lines.append(
            f'<rect x="{bar_x}" y="{y + 36}" width="{dec_w:.1f}" height="18" rx="4" fill="#34d399"/>'
        )
        lines.append(
            f'<text x="{bar_x + dec_w + 8:.1f}" y="{y + 50}" fill="#a7f3d0" font-family="ui-monospace,monospace" '
            f'font-size="12">Decode {dec:,.1f} tok/s</text>'
        )
    lines.append("</svg>\n")
    return "\n".join(lines)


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
        "## Parallel Xeon QFN Certification",
        "",
        f"Promoted automatically from RC tag `{rc_tag}` after [certification run]({run_url}) "
        "passed **KLD accuracy**, **production benchmarks**, and **10-phase OpenCode stress** "
        "in parallel across `4xMI50` (NUMA 1, ROCm TP=4) and `2xRTX 3090` (NUMA 0, CUDA TP=2).",
        "",
        "| Lane | Quant | Prefill tok/s | Decode tok/s | KLD Prefill (mean / max) | KLD Decode (mean / max) | Reset Replay | OpenCode 10-Phase |",
        "|---|---|---:|---:|---|---|---:|---:|",
    ])
    for lane in RC_QFN_LANES:
        kld = lanes[lane.lane_id]["kld"]
        bench = lanes[lane.lane_id]["benchmark"]
        oc = lanes[lane.lane_id]["opencode"]
        pf_kld = kld["summary"]["prefill"]
        dec_kld = kld["summary"]["decode"]
        pf_tps = bench["tokens_per_second"]["prefill"]
        dec_tps = bench["tokens_per_second"]["decode"]
        oc_reqs = oc.get("controller", {}).get("app", {}).get("request_count", "?")
        lines.append(
            f"| {lane.display_name} | `{lane.quant_name}` | {pf_tps:,.1f} | {dec_tps:,.1f} "
            f"| `{pf_kld['mean_kl_nats']:.6f}` / `{pf_kld['max_kl_nats']:.6f}` "
            f"| `{dec_kld['mean_kl_nats']:.6f}` / `{dec_kld['max_kl_nats']:.6f}` "
            f"| Byte-identical | PASS ({oc_reqs} reqs) |"
        )
    lines.extend([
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
        f"| Linux x86-64 (`AVX2`, CPU + CUDA + ROCm) | `{promoted['AVX2']}` | `{image_base}:master-avx2` |",
        f"| Linux ARM64 (`NEON`, CPU + CUDA `sm_121` / DGX Spark) | `{promoted['ARM64']}` | `{image_base}:master-arm64` |",
    ]

    if lanes is not None:
        cert_link = f" ([certification run]({run_url}))" if run_url else ""
        lines.extend([
            "",
            f"Certified in parallel on `llaminar-xeon`{cert_link} across `4xMI50` (ROCm TP=4) "
            "and `2xRTX 3090` (CUDA TP=2) for full-vocabulary PyTorch/HF KLD accuracy, production "
            "benchmarks, and 10-phase OpenCode stress:",
            "",
            "| Lane | Quant | Prefill tok/s | Decode tok/s | KLD Prefill (mean) | KLD Decode (mean) | OpenCode 10-Phase |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for lane in RC_QFN_LANES:
            kld = lanes[lane.lane_id]["kld"]
            bench = lanes[lane.lane_id]["benchmark"]
            oc = lanes[lane.lane_id]["opencode"]
            pf_tps = bench["tokens_per_second"]["prefill"]
            dec_tps = bench["tokens_per_second"]["decode"]
            pf_kl = kld["summary"]["prefill"]["mean_kl_nats"]
            dec_kl = kld["summary"]["decode"]["mean_kl_nats"]
            oc_reqs = oc.get("controller", {}).get("app", {}).get("request_count", "?")
            lines.append(
                f"| {lane.display_name} | `{lane.quant_name}` | {pf_tps:,.1f} | {dec_tps:,.1f} "
                f"| `{pf_kl:.6f}` | `{dec_kl:.6f}` | PASS ({oc_reqs} reqs) |"
            )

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
