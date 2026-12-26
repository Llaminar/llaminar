#!/usr/bin/env python3
## @file test_rc_qfn_release.py
# @brief Device-free unit tests for RC-tag parallel Xeon QFN certification, auto-promotion, docs rendering, and IQ2/Q2_0 dequantizers.
"""Device-free unit tests for the RC-tag parallel QFN release pipeline.

All fixtures are synthetic control metadata or tiny bit-exact quantization blocks;
they verify schema, ordering, failure-safety, and arithmetic without touching
hardware, GHCR, or GitHub.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/ci"))
sys.path.insert(0, str(ROOT / "tests/v2/e2e/server"))

import numpy as np
import yaml

import build_public_docs as public_docs
from opencode_cell_runtime import CodingCell
from production_artifacts import digest, write_json
import promote_rc_release as promoter
import publish_release_readme as readme_pub
import rc_release_contract as contract
import run_rc_qfn_certification as runner
from python.reference.loaders.dequantize import (
    _load_iq2xs_grid,
    _load_iq2xxs_grid,
    _load_ksigns_iq2xs,
    dequantize,
    dequantize_iq2_xs,
    dequantize_iq2_xxs,
    dequantize_q2_0,
    get_quantization_info,
)
from python.reference.loaders.gguf_parser import GGUFTensorType


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synthetic_triad(repository: str, revision: str, tree: str) -> dict:
    tags = contract.source_pinned_image_tags(repository, revision)
    images = {}
    for idx, variant in enumerate(contract.SHIPPING_IMAGE_VARIANTS, start=1):
        hex_ch = str(idx)
        images[variant] = {
            "id": "sha256:" + hex_ch * 64,
            "tag": tags[variant],
            "registry_ref": f"ghcr.io/{repository.lower()}@sha256:" + hex_ch * 64,
            "labels": {
                "org.opencontainers.image.revision": revision,
                "org.llaminar.source_tree": tree,
                "org.llaminar.image_role": "runtime",
                "org.llaminar.build_type": "Release",
                "org.llaminar.cpu_isa": contract.IMAGE_EXPECTED_CPU_ISA[variant],
                "org.llaminar.cuda": "ON",
                "org.llaminar.rocm": contract.IMAGE_EXPECTED_ROCM[variant],
            },
        }
    return {
        "schema": contract.RC_IMAGE_TRIAD_SCHEMA,
        "repository": repository,
        "source": {"revision": revision, "tree": tree, "dirty": False},
        "images": images,
    }


def _synthetic_proof_bundle(
    proof_dir: Path,
    *,
    repository: str = "Llaminar/llaminar",
    revision: str = "a" * 40,
    tree: str = "b" * 40,
    rc_tag: str = "2026-12-15.1-rc.1",
    lane_specs: tuple[contract.RCLaneSpec, ...] = contract.RC_QFN_LANES,
) -> tuple[dict, dict, dict, dict]:
    """Write a complete, cryptographically linked synthetic RC proof directory."""
    proof_dir.mkdir(parents=True, exist_ok=True)
    release_tag = contract.parse_rc_tag(rc_tag)
    source = {
        "schema": "llaminar.release-source.v1",
        "repository": repository,
        "source_revision": revision,
        "source_tree": tree,
        "master_revision": revision,
    }
    write_json(proof_dir / "release-source.json", source)
    triad = _synthetic_triad(repository, revision, tree)
    write_json(proof_dir / "images.json", triad)
    avx512_id = triad["images"]["AVX512"]["id"]

    lanes = {}
    cert_lanes = {}
    benchmarks_by_lane = {}
    for idx, lane in enumerate(lane_specs):
        lid = lane.lane_id
        rows_csv = proof_dir / f"kld-{lid}-rows.csv"
        summary_csv = proof_dir / f"kld-{lid}-summary.csv"
        rows_csv.write_text("lane_id,phase,kl_nats\n" + f"{lid},prefill,0.001\n", encoding="utf-8")
        summary_csv.write_text("lane_id,phase,mean_kl_nats\n" + f"{lid},prefill,0.001\n", encoding="utf-8")
        kld = {
            "schema": contract.RC_KLD_REPORT_SCHEMA,
            "lane_id": lid,
            "display_name": lane.display_name,
            "quant": lane.quant_name,
            "source_revision": revision,
            "runtime_image": avx512_id,
            "reference_report_digest": "c" * 64,
            "histories": 16,
            "total_rows": 112,
            "proofs": {
                "source_authenticated": True,
                "production_path_authenticated": True,
                "publication_authenticated": True,
                "native_retired": True,
                "reset_byte_equal": True,
            },
            "summary": {
                "prefill": {
                    "rows": 16,
                    "mean_kl_nats": 0.0012,
                    "max_kl_nats": 0.0031,
                    "limit_kl_nats": contract.QFN_KLD_PREFILL_MAX_NATS,
                    "top1_agreement": 1.0,
                    "mean_top5_overlap": 0.99,
                    "mean_total_variation": 0.01,
                    "passed": True,
                },
                "decode": {
                    "rows": 96,
                    "mean_kl_nats": 0.0024,
                    "max_kl_nats": 0.0085,
                    "limit_kl_nats": contract.QFN_KLD_DECODE_MAX_NATS,
                    "top1_agreement": 0.99,
                    "mean_top5_overlap": 0.98,
                    "mean_total_variation": 0.02,
                    "passed": True,
                },
            },
            "files": {
                "rows_csv": rows_csv.name,
                "rows_csv_sha256": _sha256_file(rows_csv),
                "summary_csv": summary_csv.name,
                "summary_csv_sha256": _sha256_file(summary_csv),
            },
            "complete": True,
            "passed": True,
        }
        bench_modes = {
            "mtp_off": {
                "mode_id": "mtp_off",
                "label": "MTP Off",
                "mtp_enabled": False,
                "prompt_kind": "prose",
                "prompt_sha256": contract.RC_BENCHMARK_WORKLOAD["prompts"]["prose"]["sha256"],
                "prefill_tokens": 437,
                "decode_tokens": 256,
                "tokens_per_second": {
                    "prefill": 2400.0 + idx * 350.0,
                    "decode": 148.0 - idx * 10.0,
                },
                "samples": {"prefill": [2400.0 + idx * 350.0] * 3, "decode": [148.0 - idx * 10.0] * 3},
            },
            "mtp_dynamic_prose": {
                "mode_id": "mtp_dynamic_prose",
                "label": "Dynamic MTP (Prose)",
                "mtp_enabled": True,
                "prompt_kind": "prose",
                "prompt_sha256": contract.RC_BENCHMARK_WORKLOAD["prompts"]["prose"]["sha256"],
                "prefill_tokens": 437,
                "decode_tokens": 256,
                "tokens_per_second": {
                    "prefill": 2350.0 - idx * 180.0,
                    "decode": 201.5 + idx * 8.0,
                },
                "samples": {"prefill": [2350.0 - idx * 180.0] * 3, "decode": [201.5 + idx * 8.0] * 3},
                "mtp_acceptance_rate": 0.35 + idx * 0.03,
            },
            "mtp_dynamic_code": {
                "mode_id": "mtp_dynamic_code",
                "label": "Dynamic MTP (Code)",
                "mtp_enabled": True,
                "prompt_kind": "code",
                "prompt_sha256": contract.RC_BENCHMARK_WORKLOAD["prompts"]["code"]["sha256"],
                "prefill_tokens": 743,
                "decode_tokens": 256,
                "tokens_per_second": {
                    "prefill": 2340.0 - idx * 170.0,
                    "decode": 220.5 + idx * 30.0,
                },
                "samples": {"prefill": [2340.0 - idx * 170.0] * 3, "decode": [220.5 + idx * 30.0] * 3},
                "mtp_acceptance_rate": 0.42 + idx * 0.03,
            },
        }
        bench = {
            "schema": contract.RC_BENCHMARK_REPORT_SCHEMA,
            "lane_id": lid,
            "display_name": lane.display_name,
            "quant": lane.quant_name,
            "source_revision": revision,
            "runtime_image": avx512_id,
            "context_length": lane.benchmark_context,
            "workload": contract.RC_BENCHMARK_WORKLOAD,
            "modes": bench_modes,
            "tokens_per_second": {
                "prefill": bench_modes["mtp_off"]["tokens_per_second"]["prefill"],
                "decode_mtp_off": bench_modes["mtp_off"]["tokens_per_second"]["decode"],
                "decode_mtp_dynamic_prose": bench_modes["mtp_dynamic_prose"]["tokens_per_second"]["decode"],
                "decode_mtp_dynamic_code": bench_modes["mtp_dynamic_code"]["tokens_per_second"]["decode"],
            },
            "complete": True,
            "passed": True,
        }
        oc = {
            "schema": contract.RC_OPENCODE_REPORT_SCHEMA,
            "lane_id": lid,
            "display_name": lane.display_name,
            "quant": lane.quant_name,
            "source_revision": revision,
            "runtime_image": avx512_id,
            "port": lane.port,
            "complete": True,
            "passed": True,
            "errors": [],
            "controller": {
                "complete": True,
                "passed": True,
                "normal_shutdown": True,
                "native_retired": True,
                "observer_retired": True,
                "workload_returncode": 0,
                "context_admission": {
                    "context_tokens": lane.benchmark_context,
                    "model_maximum_admitted": lane.require_full_context,
                },
                "app": {"request_count": 42},
            },
        }
        write_json(proof_dir / f"kld-{lid}.json", kld)
        write_json(proof_dir / f"benchmark-{lid}.json", bench)
        write_json(proof_dir / f"opencode-{lid}.json", oc)
        lanes[lid] = {"kld": kld, "benchmark": bench, "opencode": oc}
        benchmarks_by_lane[lid] = bench
        cert_lanes[lid] = {
            "display_name": lane.display_name,
            "quant": lane.quant_name,
            "passed": True,
            "elapsed_seconds": 600.0,
            "kld_digest": digest(kld),
            "benchmark_digest": digest(bench),
            "opencode_digest": digest(oc),
        }

    certificate = {
        "schema": contract.RC_CERTIFICATE_SCHEMA,
        "complete": True,
        "passed": True,
        "repository": repository,
        "rc_tag": rc_tag,
        "release_tag": release_tag,
        "source_revision": revision,
        "source_tree": tree,
        "tested_cpu_isa": "AVX512",
        "parallel_execution": True,
        "recorded_at_utc": "2026-12-15T19:00:00+00:00",
        "total_wall_seconds": 900.0,
        "run_url": "https://github.com/Llaminar/llaminar/actions/runs/12345",
        "release_source_digest": digest(source),
        "images_digest": digest(triad),
        "lanes": cert_lanes,
    }
    write_json(proof_dir / "rc-certificate.json", certificate)
    (proof_dir / "benchmarks.svg").write_text(
        contract.render_rc_benchmarks_svg(certificate, benchmarks_by_lane),
        encoding="utf-8",
    )
    return source, triad, certificate, lanes


class RCQFNReleaseContractTests(unittest.TestCase):
    """Validate RC tag parsing, parallel lane isolation, and certificate checks."""

    def test_rc_and_final_tag_grammar(self):
        self.assertEqual(contract.parse_rc_tag("2026-12-15.1-rc.1"), "2026-12-15.1")
        self.assertEqual(contract.parse_rc_tag("2026-12-15.12-rc.3"), "2026-12-15.12")
        self.assertEqual(contract.parse_rc_tag("v2.0.0-rc.1"), "v2.0.0")
        self.assertEqual(contract.parse_rc_tag("v1.2-rc.9"), "v1.2")
        self.assertTrue(contract.is_rc_tag("2026-12-15.1-rc.1"))
        self.assertFalse(contract.is_final_release_tag("2026-12-15.1-rc.1"))
        self.assertTrue(contract.is_final_release_tag("2026-12-15.1"))
        self.assertTrue(contract.is_final_release_tag("v2.0.0"))
        for bad in (
            "2026-12-15.1",
            "v2.0.0",
            "2026-12-15.1-rc.0",
            "2026-12-15.0-rc.1",
            "v2.0.0-rc.0",
            "rc/2026-12-15.1",
            "develop",
            "2026-12-15.1-rc.1-dirty",
            "",
        ):
            with self.subTest(bad=bad):
                self.assertFalse(contract.is_rc_tag(bad))
                with self.assertRaises(ValueError):
                    contract.parse_rc_tag(bad)

    def test_parallel_lanes_have_disjoint_hardware_ports_and_valid_coding_cells(self):
        self.assertEqual(
            contract.RC_LANE_IDS,
            (
                "4xmi50", "8xmi50", "2x3090",
                "qwen4-35b-4xmi50", "qwen4-35b-1xmi50",
                "qwen4-35b-2x3090", "qwen4-35b-1x3090",
            ),
        )
        ports = {lane.port for lane in contract.RC_QFN_LANES}
        backends = {lane.backends for lane in contract.RC_QFN_LANES}
        cpus = {lane.numa_cpus for lane in contract.RC_QFN_LANES}
        groups = contract.rc_execution_groups()
        self.assertEqual(len(ports), len(contract.RC_QFN_LANES))
        self.assertEqual(backends, {"ROCm", "CUDA"})
        self.assertEqual(cpus, {"28-55", "0-27"})
        self.assertEqual(
            [(name, tuple(m.lane_id for m in members)) for name, members in groups],
            [
                ("rocm-numa1", ("4xmi50", "8xmi50", "qwen4-35b-4xmi50", "qwen4-35b-1xmi50")),
                ("cuda-numa0", ("2x3090", "qwen4-35b-2x3090", "qwen4-35b-1x3090")),
            ],
        )
        for lane in contract.RC_QFN_LANES:
            model = Path("/opt/llaminar-models") / lane.model_relpath
            mtp = Path("/opt/llaminar-models") / lane.mtp_relpath if lane.mtp_relpath else None
            cfg = lane.coding_configuration(model)
            cell = CodingCell(
                image="sha256:" + "a" * 64,
                configuration=cfg,
                backends=lane.backends,
                model=model,
                output=Path(f"/tmp/rc-{lane.lane_id}"),
                port=lane.port,
                mtp_model=mtp,
                env=lane.env,
            )
            args = cell.server_arguments(lane.benchmark_context)
            if mtp is not None:
                self.assertIn("--mtp-model", args)
                self.assertIn("/mtp/" + mtp.name, args)
            else:
                self.assertNotIn("--mtp-model", args)
                self.assertEqual(lane.kld_workload_schema, "llaminar.qwen4exp-frozen-history.v1")
            self.assertIn(str(lane.port), args)
            if lane.lane_id == "4xmi50":
                self.assertEqual(cfg["e2e"]["planning"]["strategy"], "tp")
                self.assertEqual(cell.env_arguments(), ["--env", "ROCR_VISIBLE_DEVICES=1,2,3,4"])
            elif lane.lane_id == "8xmi50":
                self.assertEqual(lane.quant_name, "Q8_0")
                self.assertEqual(lane.benchmark_context, 262144)
                self.assertTrue(lane.require_full_context)
                self.assertEqual(cfg["e2e"]["planning"]["strategy"], "pp")
                self.assertEqual(
                    cfg["e2e"]["planning"]["pipeline_domains"],
                    [{"backend": "rocm", "devices": 4}, {"backend": "rocm", "devices": 4}],
                )
                self.assertEqual(cfg["e2e"]["planning"]["pipeline_layers"], 48)
                self.assertEqual(cell.env_arguments(), ["--env", "ROCR_VISIBLE_DEVICES=1,2,3,4,6,7,8,9"])
                self.assertIn("--only-strategies", args)
                self.assertIn("pp", args)
                self.assertIn("--auto-pipeline-stage-widths", args)
                self.assertIn("4,4", args)
                self.assertIn("--kv-cache-precision", args)
                self.assertIn("fp16", args)
                self.assertIn("262144", args)
            elif lane.lane_id == "2x3090":
                self.assertEqual(cfg["e2e"]["planning"]["strategy"], "tp")
                self.assertIn("--kv-cache-precision", args)
                self.assertIn("q8_1", args)
                self.assertEqual(cell.env_arguments(), [])
            elif lane.lane_id in ("qwen4-35b-1xmi50", "qwen4-35b-1x3090"):
                self.assertEqual(cfg["e2e"]["planning"]["strategy"], "single")
                self.assertEqual(lane.benchmark_context, 65536)
            else:
                self.assertEqual(cfg["e2e"]["planning"]["strategy"], "tp")
                self.assertEqual(lane.benchmark_context, 65536)

    def test_execution_group_scheduler_serializes_shared_mi50_lanes_and_parallelizes_cuda(self):
        groups = contract.rc_execution_groups()
        barrier = threading.Barrier(2, timeout=5.0)
        lock = threading.Lock()
        active_rocm: set[str] = set()
        rocm_order: list[str] = []
        overlap_detected = False

        def fake_lane_runner(lane: contract.RCLaneSpec) -> dict:
            nonlocal overlap_detected
            if lane.lane_id in ("4xmi50", "2x3090"):
                # Prove rocm-numa1 and cuda-numa0 execute concurrently.
                barrier.wait()
            if lane.execution_group == "rocm-numa1":
                with lock:
                    if active_rocm:
                        overlap_detected = True
                    active_rocm.add(lane.lane_id)
                    rocm_order.append(f"start:{lane.lane_id}")
                time.sleep(0.02)
                with lock:
                    rocm_order.append(f"end:{lane.lane_id}")
                    active_rocm.remove(lane.lane_id)
            return {"lane": lane.lane_id}

        results, errors = runner.execute_lane_groups(groups, fake_lane_runner)
        self.assertEqual(errors, {})
        self.assertEqual(set(results), set(contract.RC_LANE_IDS))
        self.assertFalse(overlap_detected)
        self.assertEqual(
            rocm_order,
            [
                "start:4xmi50", "end:4xmi50",
                "start:8xmi50", "end:8xmi50",
                "start:qwen4-35b-4xmi50", "end:qwen4-35b-4xmi50",
                "start:qwen4-35b-1xmi50", "end:qwen4-35b-1xmi50",
            ],
        )

    def test_image_triad_authenticates_all_three_shipping_isas_and_rejects_mismatches(self):
        rev, tree = "a" * 40, "b" * 40
        triad = _synthetic_triad("Llaminar/llaminar", rev, tree)
        contract.validate_image_triad(triad, "Llaminar/llaminar", rev, tree)

        # Duplicate image ID across variants must reject.
        dup = deepcopy(triad)
        dup["images"]["AVX2"]["id"] = dup["images"]["AVX512"]["id"]
        with self.assertRaisesRegex(ValueError, "distinct image IDs"):
            contract.validate_image_triad(dup, "Llaminar/llaminar", rev, tree)

        # ARM64 with wrong ROCm or CPU ISA label must reject.
        bad_arm = deepcopy(triad)
        bad_arm["images"]["ARM64"]["labels"]["org.llaminar.rocm"] = "ON"
        with self.assertRaisesRegex(ValueError, "OCI labels mismatch"):
            contract.validate_image_triad(bad_arm, "Llaminar/llaminar", rev, tree)

        # Missing ARM64 variant must reject.
        missing = deepcopy(triad)
        del missing["images"]["ARM64"]
        with self.assertRaisesRegex(ValueError, "AVX512, AVX2, AMX, and ARM64"):
            contract.validate_image_triad(missing, "Llaminar/llaminar", rev, tree)

    def test_kld_validator_enforces_canonical_qfn_mean_row_and_agreement_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, triad, _, lanes = _synthetic_proof_bundle(Path(tmp))
            avx512_id = triad["images"]["AVX512"]["id"]
            base = deepcopy(lanes["2x3090"]["kld"])
            # Single routing near-tie row above 0.10 but <= 1.2 with mean < 0.10 passes canonical QFN policy.
            near_tie = deepcopy(base)
            near_tie["summary"]["decode"]["mean_kl_nats"] = 0.012
            near_tie["summary"]["decode"]["max_kl_nats"] = 0.35
            contract.validate_kld_report(near_tie, "2x3090", "a" * 40, avx512_id)
            # Exceeding mean budget, row ceiling, or top-1/top-5 floor must fail closed.
            for mutate in (
                lambda r: r["summary"]["prefill"].update(mean_kl_nats=0.05),
                lambda r: r["summary"]["decode"].update(mean_kl_nats=0.10),
                lambda r: r["summary"]["prefill"].update(max_kl_nats=1.01),
                lambda r: r["summary"]["decode"].update(max_kl_nats=1.21),
                lambda r: r["summary"]["decode"].update(top1_agreement=0.80),
                lambda r: r["summary"]["prefill"].update(mean_top5_overlap=0.79),
            ):
                bad = deepcopy(base)
                mutate(bad)
                with self.assertRaisesRegex(ValueError, "canonical QFN limit"):
                    contract.validate_kld_report(bad, "2x3090", "a" * 40, avx512_id)

    def test_certificate_and_lane_validators_reject_tampering_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, triad, cert, lanes = _synthetic_proof_bundle(root)
            contract.validate_rc_certificate(
                cert,
                repository="Llaminar/llaminar",
                revision="a" * 40,
                tree="b" * 40,
                triad=triad,
                lanes=lanes,
                expected_rc_tag="2026-12-15.1-rc.1",
                expected_release_tag="2026-12-15.1",
            )
            # Valid SVG chart and release notes must clearly label MTP Off and Dynamic MTP (Prose & Code).
            svg = (root / "benchmarks.svg").read_text(encoding="utf-8")
            svg_root = ET.fromstring(svg)
            self.assertEqual(svg_root.tag, "{http://www.w3.org/2000/svg}svg")
            for svg_label in ("Decode · MTP Off", "Decode · Dynamic MTP (Prose)", "Decode · Dynamic MTP (Code)"):
                self.assertIn(svg_label, svg)
            notes = contract.render_rc_release_notes(
                release_tag="2026-12-15.1",
                rc_tag="2026-12-15.1-rc.1",
                previous_tag="2026-09-27.1",
                changes=["abc1234 feat: parallel RC lane"],
                certificate=cert,
                triad=triad,
                lanes=lanes,
                repository="Llaminar/llaminar",
                run_url=cert["run_url"],
            )
            for expected in (
                "ghcr.io/llaminar/llaminar:2026-12-15.1",
                "ghcr.io/llaminar/llaminar:2026-12-15.1-avx2",
                "ghcr.io/llaminar/llaminar:2026-12-15.1-arm64",
                "Decode · MTP Off (tok/s)",
                "Decode · Dynamic MTP Prose (tok/s)",
                "Decode · Dynamic MTP Code (tok/s)",
                "UD-Q4_K_XL",
                "Q8_0",
                "UD-IQ1_M",
                "UD-Q3_K_XL",
                "kld-4xmi50-rows.csv",
                "kld-8xmi50-rows.csv",
                "kld-2x3090-rows.csv",
                "kld-qwen4-35b-4xmi50-rows.csv",
                "kld-qwen4-35b-1xmi50-rows.csv",
                "kld-qwen4-35b-2x3090-rows.csv",
                "kld-qwen4-35b-1x3090-rows.csv",
                "opencode-4xmi50.json",
                "opencode-8xmi50.json",
                "opencode-2x3090.json",
                "opencode-qwen4-35b-4xmi50.json",
                "opencode-qwen4-35b-1xmi50.json",
                "opencode-qwen4-35b-2x3090.json",
                "opencode-qwen4-35b-1x3090.json",
            ):
                self.assertIn(expected, notes)

            # Reject missing or mismatched benchmark modes (e.g. omitting MTP Off or Code).
            bad_bench = deepcopy(lanes)
            del bad_bench["4xmi50"]["benchmark"]["modes"]["mtp_dynamic_code"]
            with self.assertRaisesRegex(ValueError, "must declare modes"):
                contract.validate_benchmark_report(bad_bench["4xmi50"]["benchmark"], "4xmi50", "a" * 40, triad["images"]["AVX512"]["id"])

            # Verify realistic prompts are non-repetitive and validate_rc_benchmark_measurement enforces MTP flag.
            for kind, text in contract.RC_BENCHMARK_PROMPTS.items():
                self.assertNotIn(" test test test", text)
                self.assertGreater(len(text), 1500)
            mode_off = contract.RC_BENCHMARK_MODES[0]
            prompt_bytes = contract.RC_BENCHMARK_PROMPTS[mode_off.prompt_kind].encode("utf-8")
            raw_sample = {
                "schema": "llaminar.benchmark.v1",
                "success": True,
                "prefill_success": True,
                "decode_success": True,
                "warmup_iterations": 1,
                "measurement_iterations": 3,
                "prompt": {"bytes": len(prompt_bytes), "sha256": hashlib.sha256(prompt_bytes).hexdigest()},
                "mtp": {"config_enabled": False},
                "iterations": [
                    {"tokens": {"prefill": 437, "decode": 256}, "throughput_tokens_per_sec": {"prefill": 2400.0, "decode_after_prefill": 148.0}},
                    {"tokens": {"prefill": 437, "decode": 256}, "throughput_tokens_per_sec": {"prefill": 2410.0, "decode_after_prefill": 149.0}},
                    {"tokens": {"prefill": 437, "decode": 256}, "throughput_tokens_per_sec": {"prefill": 2405.0, "decode_after_prefill": 148.5}},
                ],
            }
            validated = contract.validate_rc_benchmark_measurement(raw_sample, mode=mode_off)
            self.assertEqual(validated["tokens_per_second"]["decode"], 148.5)
            wrong_mtp = deepcopy(raw_sample)
            wrong_mtp["mtp"]["config_enabled"] = True
            with self.assertRaisesRegex(ValueError, "mtp.config_enabled"):
                contract.validate_rc_benchmark_measurement(wrong_mtp, mode=mode_off)

            # Mutated KLD reset_byte_equal=False must fail.
            bad_kld = deepcopy(lanes)
            bad_kld["4xmi50"]["kld"]["proofs"]["reset_byte_equal"] = False
            with self.assertRaisesRegex(ValueError, "mandatory native proofs"):
                contract.validate_rc_certificate(
                    cert,
                    repository="Llaminar/llaminar",
                    revision="a" * 40,
                    tree="b" * 40,
                    triad=triad,
                    lanes=bad_kld,
                )

            # Exceeding KLD prefill mean threshold must fail.
            bad_kl = deepcopy(lanes)
            bad_kl["2x3090"]["kld"]["summary"]["prefill"]["mean_kl_nats"] = contract.QFN_KLD_PREFILL_MAX_NATS
            with self.assertRaisesRegex(ValueError, "exceeded canonical QFN limit"):
                contract.validate_rc_certificate(
                    cert,
                    repository="Llaminar/llaminar",
                    revision="a" * 40,
                    tree="b" * 40,
                    triad=triad,
                    lanes=bad_kl,
                )

            # OpenCode controller non-normal shutdown must fail.
            bad_oc = deepcopy(lanes)
            bad_oc["4xmi50"]["opencode"]["controller"]["normal_shutdown"] = False
            with self.assertRaisesRegex(ValueError, "lifecycle incomplete"):
                contract.validate_rc_certificate(
                    cert,
                    repository="Llaminar/llaminar",
                    revision="a" * 40,
                    tree="b" * 40,
                    triad=triad,
                    lanes=bad_oc,
                )

            # 8xmi50 OpenCode report admitting less than 256K context must fail.
            short_ctx = deepcopy(lanes)
            short_ctx["8xmi50"]["opencode"]["controller"]["context_admission"]["context_tokens"] = 131072
            with self.assertRaisesRegex(ValueError, "required full context 262144"):
                contract.validate_rc_certificate(
                    cert,
                    repository="Llaminar/llaminar",
                    revision="a" * 40,
                    tree="b" * 40,
                    triad=triad,
                    lanes=short_ctx,
                )

            # Current certificate validation must strictly reject a 2-lane bundle missing 8xmi50.
            legacy_cert = deepcopy(cert)
            del legacy_cert["lanes"]["8xmi50"]
            legacy_lanes = {k: v for k, v in lanes.items() if k != "8xmi50"}
            with self.assertRaisesRegex(ValueError, "must cover all required lanes"):
                contract.validate_rc_certificate(
                    legacy_cert,
                    repository="Llaminar/llaminar",
                    revision="a" * 40,
                    tree="b" * 40,
                    triad=triad,
                    lanes=legacy_lanes,
                )


class RCPromoterAndDocsTests(unittest.TestCase):
    """Verify atomic promotion ordering, RC-tag failure safety, and public docs rendering."""

    def test_promoter_aliases_all_three_isas_publishes_release_then_deletes_rc_tag(self):
        rev, tree = "a" * 40, "b" * 40
        rc_tag, release_tag = "2026-12-15.1-rc.1", "2026-12-15.1"
        events: list[tuple] = []

        def fake_run(cmd, **_kwargs):
            if cmd[:3] == ["gh", "api", f"repos/Llaminar/llaminar/git/ref/tags/{rc_tag}"]:
                events.append(("rc-check", rc_tag))
                return subprocess.CompletedProcess(cmd, 0)
            if cmd[:3] == ["gh", "api", "--method"]:
                events.append(("rc-delete", cmd[4]))
                return subprocess.CompletedProcess(cmd, 0)
            events.append(("gh", tuple(cmd[:3]), cmd[3] if len(cmd) > 3 else ""))
            return subprocess.CompletedProcess(cmd, 0)

        def fake_promote_tag(alias, _image, *, immutable):
            events.append(("tag", immutable, alias))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proof_dir = root / "proof"
            _synthetic_proof_bundle(proof_dir, revision=rev, tree=tree, rc_tag=rc_tag)

            with patch.object(promoter, "git", side_effect=[rev, tree]), \
                 patch.object(promoter.release_source, "validate", return_value=rev), \
                 patch.object(promoter, "github_json", return_value=[]), \
                 patch.object(promoter, "commit_changes", return_value=[]), \
                 patch.object(promoter, "promote_tag", side_effect=fake_promote_tag), \
                 patch.object(promoter.subprocess, "run", side_effect=fake_run):
                rc = promoter.main([
                    "--repository", "Llaminar/llaminar",
                    "--rc-tag", rc_tag,
                    "--revision", rev,
                    "--proof-dir", str(proof_dir),
                    "--output", str(root / "out"),
                    "--run-url", "https://github.com/Llaminar/llaminar/actions/runs/99",
                ])
            self.assertEqual(rc, 0)
            receipt = json.loads((root / "out/rc-promotion.json").read_text())
            self.assertTrue(receipt["published"])
            self.assertTrue(receipt["rc_tag_deleted"])
            self.assertEqual(
                set(receipt["promoted_images"].values()),
                {
                    f"ghcr.io/llaminar/llaminar:{release_tag}",
                    f"ghcr.io/llaminar/llaminar:{release_tag}-avx2",
                    f"ghcr.io/llaminar/llaminar:{release_tag}-amx",
                    f"ghcr.io/llaminar/llaminar:{release_tag}-arm64",
                },
            )
            # Exact order: draft create -> immutable image aliases -> upload -> publish -> delete RC tag LAST.
            self.assertEqual(events[0], ("gh", ("gh", "release", "create"), release_tag))
            upload_idx = next(i for i, e in enumerate(events) if e[:2] == ("gh", ("gh", "release", "upload")))
            publish_idx = next(i for i, e in enumerate(events) if e[:2] == ("gh", ("gh", "release", "edit")))
            delete_idx = next(i for i, e in enumerate(events) if e[0] == "rc-delete")
            tag_events = [e for e in events[1:upload_idx] if e[0] == "tag"]
            self.assertEqual(len(tag_events), 8)  # 4 release tags + 4 source-pinned re-assertions
            self.assertTrue(all(e[1] is True for e in tag_events))
            self.assertLess(upload_idx, publish_idx)
            self.assertLess(publish_idx, delete_idx)
            self.assertEqual(events[-1], ("rc-delete", f"repos/Llaminar/llaminar/git/refs/tags/{rc_tag}"))

    def test_promoter_keeps_rc_tag_intact_if_image_promotion_or_publish_fails(self):
        rev, tree = "a" * 40, "b" * 40
        rc_tag = "2026-12-15.1-rc.1"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proof_dir = root / "proof"
            _synthetic_proof_bundle(proof_dir, revision=rev, tree=tree, rc_tag=rc_tag)
            with patch.object(promoter, "git", side_effect=[rev, tree]), \
                 patch.object(promoter.release_source, "validate", return_value=rev), \
                 patch.object(promoter, "github_json", return_value=[]), \
                 patch.object(promoter, "commit_changes", return_value=[]), \
                 patch.object(promoter, "promote_tag", side_effect=ValueError("registry conflict")), \
                 patch.object(promoter, "delete_rc_tag") as delete_rc, \
                 patch.object(promoter.subprocess, "run"):
                with self.assertRaisesRegex(ValueError, "registry conflict"):
                    promoter.main([
                        "--repository", "Llaminar/llaminar",
                        "--rc-tag", rc_tag,
                        "--revision", rev,
                        "--proof-dir", str(proof_dir),
                        "--output", str(root / "out"),
                    ])
                delete_rc.assert_not_called()

    def test_promoter_rejects_corrupted_kld_csv_before_touching_github(self):
        rev, tree = "a" * 40, "b" * 40
        rc_tag = "2026-12-15.1-rc.1"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proof_dir = root / "proof"
            _synthetic_proof_bundle(proof_dir, revision=rev, tree=tree, rc_tag=rc_tag)
            (proof_dir / "kld-2x3090-rows.csv").write_text("tampered\n", encoding="utf-8")
            with patch.object(promoter, "git", side_effect=[rev, tree]), \
                 patch.object(promoter.release_source, "validate", return_value=rev):
                with self.assertRaisesRegex(ValueError, "KLD CSV integrity mismatch"):
                    promoter.main([
                        "--repository", "Llaminar/llaminar",
                        "--rc-tag", rc_tag,
                        "--revision", rev,
                        "--proof-dir", str(proof_dir),
                        "--output", str(root / "out"),
                        "--plan-only",
                    ])

    def test_public_docs_admits_and_renders_rc_qfn_release_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            _synthetic_proof_bundle(assets, rc_tag="2026-12-15.1-rc.1")
            write_json(assets / "test-run.json", {"schema": 3, "tag": "2026-12-15.1"})
            metadata = {
                "tag_name": "2026-12-15.1",
                "draft": False,
                "prerelease": False,
                "published_at": "2026-12-15T20:00:00Z",
                "body": "# Llaminar 2026-12-15.1\n\nCertified parallel QFN release.",
                "assets": [{"name": name} for name in contract.rc_release_asset_names()],
            }
            ev = public_docs.load_evidence("Llaminar/llaminar", metadata, assets)
            self.assertIsNotNone(ev.rc_qfn)
            dest = root / "rendered"
            public_docs.render_release(ev, dest)
            index_md = (dest / "index.md").read_text(encoding="utf-8")
            e2e_md = (dest / "e2e.md").read_text(encoding="utf-8")
            bench_md = (dest / "benchmarks.md").read_text(encoding="utf-8")
            self.assertIn("2026-12-15.1-arm64", index_md)
            self.assertIn("UD-Q4_K_XL", e2e_md)
            self.assertIn("Q8_0", e2e_md)
            self.assertIn("UD-IQ1_M", e2e_md)
            self.assertIn("UD-Q3_K_XL", e2e_md)
            self.assertIn("Qwen4-35B-A3B", e2e_md)
            self.assertIn("assets/benchmarks.svg", bench_md)
            self.assertIn("Decode · MTP Off (tok/s)", bench_md)
            self.assertIn("Decode · Dynamic MTP Prose (tok/s)", bench_md)
            self.assertIn("Decode · Dynamic MTP Code (tok/s)", bench_md)

    def test_public_docs_preserves_historical_two_lane_rc_qfn_release_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            legacy_specs = tuple(l for l in contract.RC_QFN_LANES if l.lane_id in contract.RC_LEGACY_TWO_LANE_IDS)
            _synthetic_proof_bundle(assets, rc_tag="2026-12-15.1-rc.1", lane_specs=legacy_specs)
            write_json(assets / "test-run.json", {"schema": 3, "tag": "2026-12-15.1"})
            metadata = {
                "tag_name": "2026-12-15.1",
                "draft": False,
                "prerelease": False,
                "published_at": "2026-12-17T01:16:20Z",
                "body": "# Llaminar 2026-12-15.1\n\nArchived 2-lane RC QFN release.",
                "assets": [{"name": name} for name in contract.rc_release_asset_names(contract.RC_LEGACY_TWO_LANE_IDS)],
            }
            ev = public_docs.load_evidence("Llaminar/llaminar", metadata, assets)
            self.assertIsNotNone(ev.rc_qfn)
            self.assertEqual(ev.rc_qfn["lane_ids"], contract.RC_LEGACY_TWO_LANE_IDS)
            dest = root / "rendered"
            public_docs.render_release(ev, dest)
            e2e_md = (dest / "e2e.md").read_text(encoding="utf-8")
            self.assertIn("UD-Q4_K_XL", e2e_md)
            self.assertIn("UD-IQ1_M", e2e_md)
            self.assertNotIn("8xmi50", e2e_md)

    def test_readme_latest_release_markers_and_fast_forward_publication(self):
        repo_readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(repo_readme.count(contract.README_RELEASE_BEGIN), 1)
        self.assertEqual(repo_readme.count(contract.README_RELEASE_END), 1)
        self.assertIn("Qwen 3.8 Flash Next", repo_readme)
        self.assertIn("Qwen 3.8 27B", repo_readme)
        self.assertIn("master-arm64", repo_readme)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote, checkout = root / "remote.git", root / "checkout"
            subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
            subprocess.run(["git", "clone", "-q", str(remote), str(checkout)], check=True)

            def git_cmd(*args):
                return subprocess.check_output(["git", *args], cwd=checkout, text=True).strip()

            git_cmd("switch", "-q", "-c", "master")
            (checkout / "README.md").write_text(repo_readme, encoding="utf-8")
            git_cmd("add", "README.md")
            git_cmd("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "base")
            rev = git_cmd("rev-parse", "HEAD")
            tree = git_cmd("rev-parse", "HEAD^{tree}")
            git_cmd("push", "-q", "origin", "master")

            proof_dir = root / "proof"
            _synthetic_proof_bundle(proof_dir, revision=rev, tree=tree, rc_tag="2026-12-15.1-rc.1")

            with patch.object(readme_pub, "ROOT", checkout), \
                 patch.object(promoter.release_source, "validate", return_value=rev):
                first = readme_pub.publish(
                    repository="Llaminar/llaminar",
                    rc_tag="2026-12-15.1-rc.1",
                    revision=rev,
                    proof_dir=proof_dir,
                    push_url=str(remote),
                    run_url="https://github.com/Llaminar/llaminar/actions/runs/77",
                )
                second = readme_pub.publish(
                    repository="Llaminar/llaminar",
                    rc_tag="2026-12-15.1-rc.1",
                    revision=rev,
                    proof_dir=proof_dir,
                    push_url=str(remote),
                    run_url="https://github.com/Llaminar/llaminar/actions/runs/77",
                )
            self.assertFalse(first["reused"])
            self.assertTrue(first["pushed"])
            self.assertTrue(second["reused"])
            self.assertFalse(second["pushed"])
            self.assertEqual(first["head_sha"], second["head_sha"])
            self.assertEqual(git_cmd("rev-parse", f"{first['head_sha']}^1"), rev)
            self.assertIn("[skip ci]", git_cmd("log", "-1", "--format=%s", first["head_sha"]))
            updated = git_cmd("show", f"{first['head_sha']}:README.md")
            for expected in (
                "2026-12-15.1",
                "ghcr.io/llaminar/llaminar:2026-12-15.1",
                "ghcr.io/llaminar/llaminar:2026-12-15.1-avx2",
                "ghcr.io/llaminar/llaminar:2026-12-15.1-arm64",
                "Decode · MTP Off (tok/s)",
                "Decode · Dynamic MTP Prose (tok/s)",
                "Decode · Dynamic MTP Code (tok/s)",
                "UD-Q4_K_XL",
                "Q8_0",
                "UD-IQ1_M",
                "UD-Q3_K_XL",
                "Qwen4-35B-A3B",
            ):
                self.assertIn(expected, updated)

        # Malformed marker counts must reject cleanly.
        for bad in ("no markers", contract.README_RELEASE_BEGIN * 2 + contract.README_RELEASE_END,
                    contract.README_RELEASE_END + contract.README_RELEASE_BEGIN):
            with self.assertRaises(ValueError):
                contract.readme_with_latest_release(bad, "body")

    def test_score_kld_inner_computes_fp64_metrics_and_validates_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir, obs_dir, lane_dir = root / "ref", root / "obs", root / "lane"
            ref_dir.mkdir()
            obs_dir.mkdir()
            lane_dir.mkdir()
            vocab = 16
            ref_logits = np.array([
                np.linspace(-2.0, 2.0, vocab, dtype=np.float32),
                np.linspace(2.0, -2.0, vocab, dtype=np.float32),
            ], dtype="<f4")
            cand_logits = (ref_logits + np.float32(0.002)).astype("<f4")
            (ref_dir / "h0.f32").write_bytes(ref_logits.tobytes())
            cand_path = obs_dir / "h0.f32"
            cand_path.write_bytes(cand_logits.tobytes())
            write_json(ref_dir / "reference-candidate.json", {
                "vocabulary": vocab,
                "histories": [{"id": "original-nine"}],
                "reference": {"report_digest": "d" * 64},
            })
            write_json(ref_dir / "reference.json", {
                "cases": [{
                    "history_id": "original-nine",
                    "logits_file": "h0.f32",
                    "rows": [
                        {"context_group": "short", "phase": "prefill", "decode_offset": None, "consumed_tokens": 9},
                        {"context_group": "short", "phase": "decode", "decode_offset": 0, "consumed_tokens": 10},
                    ],
                }],
            })
            write_json(obs_dir / "logits.json", {
                "complete": True,
                "proofs": {
                    "source_authenticated": True,
                    "production_path_authenticated": True,
                    "publication_authenticated": True,
                    "native_retired": True,
                    "reset_byte_equal": True,
                },
                "cases": [{"history_id": "original-nine", "logits_file": str(cand_path)}],
            })
            rc = runner.main([
                "score-kld",
                "--lane", "2x3090",
                "--runtime-image", "sha256:" + "1" * 64,
                "--source-revision", "a" * 40,
                "--ref-dir", str(ref_dir),
                "--obs-dir", str(obs_dir),
                "--lane-dir", str(lane_dir),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((lane_dir / "kld-2x3090.json").read_text())
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["total_rows"], 2)
            self.assertLess(rep["summary"]["prefill"]["max_kl_nats"], 1e-4)
            self.assertTrue((lane_dir / "kld-2x3090-rows.csv").is_file())
            self.assertTrue((lane_dir / "kld-2x3090-summary.csv").is_file())

    def test_score_kld_inner_supports_qwen4_35b_frozen_observation_and_enforces_reset_proof(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_dir, obs_dir, lane_dir = root / "ref", root / "obs", root / "lane"
            ref_dir.mkdir(); obs_dir.mkdir(); lane_dir.mkdir()
            vocab = 16
            ref_logits = np.array([
                np.linspace(-2.0, 2.0, vocab, dtype=np.float32),
                np.linspace(2.0, -2.0, vocab, dtype=np.float32),
            ], dtype="<f4")
            cand_logits = (ref_logits + np.float32(0.001)).astype("<f4")
            (ref_dir / "h0.f32").write_bytes(ref_logits.tobytes())
            cand_path = obs_dir / "h0.f32"
            cand_path.write_bytes(cand_logits.tobytes())
            write_json(ref_dir / "reference-candidate.json", {
                "vocabulary": vocab,
                "histories": [{"id": "original-nine"}],
                "reference": {"report_digest": "d" * 64},
            })
            write_json(ref_dir / "reference.json", {
                "cases": [{
                    "history_id": "original-nine",
                    "logits_file": "h0.f32",
                    "rows": [
                        {"context_group": "short", "phase": "prefill", "decode_offset": None, "consumed_tokens": 9},
                        {"context_group": "short", "phase": "decode", "decode_offset": 0, "consumed_tokens": 10},
                    ],
                }],
            })
            obs_doc = {
                "schema": "llaminar.qwen4exp-frozen-observation.v1",
                "complete": True,
                "native_retired": True,
                "reset_byte_equal": True,
                "actual_rank_plan": "ROCm TP4",
                "actual_config": {"model": "Qwen4-35B-A3B"},
                "cases": [{"history_id": "original-nine", "logits_file": str(cand_path)}],
                "reset_cases": [{"history_id": "original-nine", "byte_equal": True}],
            }
            write_json(obs_dir / "logits.json", obs_doc)
            rc = runner.main([
                "score-kld",
                "--lane", "qwen4-35b-4xmi50",
                "--runtime-image", "sha256:" + "1" * 64,
                "--source-revision", "a" * 40,
                "--ref-dir", str(ref_dir),
                "--obs-dir", str(obs_dir),
                "--lane-dir", str(lane_dir),
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((lane_dir / "kld-qwen4-35b-4xmi50.json").read_text())
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["proofs"]["reset_byte_equal"])
            # Reject when per-history reset_cases byte_equal is False.
            bad_obs = deepcopy(obs_doc)
            bad_obs["reset_cases"][0]["byte_equal"] = False
            write_json(obs_dir / "logits.json", bad_obs)
            with self.assertRaisesRegex(ValueError, "mandatory native proofs"):
                runner.main([
                    "score-kld",
                    "--lane", "qwen4-35b-4xmi50",
                    "--runtime-image", "sha256:" + "1" * 64,
                    "--source-revision", "a" * 40,
                    "--ref-dir", str(ref_dir),
                    "--obs-dir", str(obs_dir),
                    "--lane-dir", str(lane_dir),
                ])

    def test_public_docs_preserves_historical_three_lane_rc_qfn_release_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            legacy_specs = tuple(l for l in contract.RC_QFN_LANES if l.lane_id in contract.RC_LEGACY_THREE_LANE_IDS)
            _synthetic_proof_bundle(assets, rc_tag="2026-12-18.1-rc.1", lane_specs=legacy_specs)
            write_json(assets / "test-run.json", {"schema": 3, "tag": "2026-12-18.1"})
            metadata = {
                "tag_name": "2026-12-18.1",
                "draft": False,
                "prerelease": False,
                "published_at": "2026-12-18T23:30:00Z",
                "body": "# Llaminar 2026-12-18.1\n\nArchived 3-lane RC QFN release.",
                "assets": [{"name": name} for name in contract.rc_release_asset_names(contract.RC_LEGACY_THREE_LANE_IDS)],
            }
            ev = public_docs.load_evidence("Llaminar/llaminar", metadata, assets)
            self.assertIsNotNone(ev.rc_qfn)
            self.assertEqual(ev.rc_qfn["lane_ids"], contract.RC_LEGACY_THREE_LANE_IDS)


class QFNQuantDequantizerTests(unittest.TestCase):
    """Bit-exact scalar verification of Q2_0, IQ2_XXS, and IQ2_XS PyTorch reference decoders."""

    def test_q2_0_matches_cpp_decode_block_scalar(self):
        info = get_quantization_info(GGUFTensorType.Q2_0)
        self.assertEqual((info["block_size"], info["block_bytes"]), (64, 18))
        d_f16 = np.float16(0.375)
        qs = bytes([(i * 37 + 13) & 0xFF for i in range(16)])
        block = d_f16.tobytes() + qs
        actual = dequantize_q2_0(block, (1, 64))
        expected = np.empty((1, 64), dtype=np.float32)
        scale = float(np.float32(d_f16))
        for j, byte in enumerate(qs):
            expected[0, 4 * j + 0] = scale * float((byte & 0x03) - 1)
            expected[0, 4 * j + 1] = scale * float(((byte >> 2) & 0x03) - 1)
            expected[0, 4 * j + 2] = scale * float(((byte >> 4) & 0x03) - 1)
            expected[0, 4 * j + 3] = scale * float(((byte >> 6) & 0x03) - 1)
        np.testing.assert_array_equal(actual, expected.reshape(-1))
        np.testing.assert_array_equal(dequantize(block, GGUFTensorType.Q2_0, (1, 64)), expected)

    def test_iq2_xxs_matches_cpp_decode_block_scalar(self):
        info = get_quantization_info(GGUFTensorType.IQ2_XXS)
        self.assertEqual((info["block_size"], info["block_bytes"]), (256, 66))
        d_f16 = np.float16(0.5)
        qs = bytearray(64)
        for ib in range(8):
            aux0 = [(ib * 29 + g * 17 + 3) & 0xFF for g in range(4)]
            aux1 = ((ib + 5) << 28) | ((ib * 11 + 1) & 0x7F) | (((ib * 13 + 2) & 0x7F) << 7) | \
                   (((ib * 19 + 3) & 0x7F) << 14) | (((ib * 23 + 4) & 0x7F) << 21)
            qs[ib * 8:ib * 8 + 4] = bytes(aux0)
            qs[ib * 8 + 4:ib * 8 + 8] = struct.pack("<I", aux1)
        block = d_f16.tobytes() + bytes(qs)
        actual = dequantize_iq2_xxs(block, (1, 256))
        grid = _load_iq2xxs_grid()
        ksigns = _load_ksigns_iq2xs()
        expected = np.empty((1, 256), dtype=np.float32)
        d = np.float32(d_f16)
        for ib in range(8):
            aux0 = qs[ib * 8:ib * 8 + 4]
            (aux1,) = struct.unpack("<I", qs[ib * 8 + 4:ib * 8 + 8])
            db = np.float32(d * np.float32(0.5 + float(aux1 >> 28)) * np.float32(0.25))
            for g in range(4):
                signs = int(ksigns[(aux1 >> (7 * g)) & 127])
                gvals = grid[aux0[g]]
                for k in range(8):
                    s = np.float32(-1.0) if (signs & (1 << k)) else np.float32(1.0)
                    expected[0, ib * 32 + g * 8 + k] = db * gvals[k] * s
        np.testing.assert_allclose(actual, expected.reshape(-1), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(dequantize(block, GGUFTensorType.IQ2_XXS, (1, 256)), expected, rtol=0.0, atol=0.0)

    def test_iq2_xs_matches_cpp_decode_block_scalar(self):
        info = get_quantization_info(GGUFTensorType.IQ2_XS)
        self.assertEqual((info["block_size"], info["block_bytes"]), (256, 74))
        d_f16 = np.float16(0.25)
        qs16 = [(((i * 31 + 7) & 0x7F) << 9) | ((i * 53 + 11) & 511) for i in range(32)]
        scales = bytes([((i * 5 + 1) & 0x0F) | (((i * 3 + 2) & 0x0F) << 4) for i in range(8)])
        block = d_f16.tobytes() + struct.pack("<32H", *qs16) + scales
        actual = dequantize_iq2_xs(block, (1, 256))
        grid = _load_iq2xs_grid()
        ksigns = _load_ksigns_iq2xs()
        expected = np.empty((1, 256), dtype=np.float32)
        d = np.float32(d_f16)
        for ib in range(8):
            sb = scales[ib]
            dbs = [
                np.float32(d * np.float32(0.5 + float(sb & 0x0F)) * np.float32(0.25)),
                np.float32(d * np.float32(0.5 + float(sb >> 4)) * np.float32(0.25)),
            ]
            for g in range(4):
                q16 = qs16[ib * 4 + g]
                gvals = grid[q16 & 511]
                signs = int(ksigns[q16 >> 9])
                for k in range(8):
                    s = np.float32(-1.0) if (signs & (1 << k)) else np.float32(1.0)
                    expected[0, ib * 32 + g * 8 + k] = dbs[g // 2] * gvals[k] * s
        np.testing.assert_allclose(actual, expected.reshape(-1), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(dequantize(block, GGUFTensorType.IQ2_XS, (1, 256)), expected, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
