#!/usr/bin/env python3
## @file run_rc_qfn_certification.py
# @brief Run Xeon QFN + Qwen4-35B-A3B parallel KLD, benchmark, and OpenCode certification for an RC tag.
"""Run Xeon QFN + Qwen4-35B-A3B parallel KLD, benchmark, and OpenCode certification for an RC tag.

Executes inside a single self-hosted Xeon runner job (``llaminar-xeon``)
against the exact already-published immutable GHCR ``AVX512`` runtime image
for the tagged protected ``master`` commit, while authenticating the matching
``AVX2`` and ``ARM64`` GHCR runtime images for zero-rebuild promotion:

- Execution group ``rocm-numa1`` (NUMA 1, sequential so MI50s never contend):
  - Lane ``4xmi50`` (ROCm TP=4, ``ROCR_VISIBLE_DEVICES=1,2,3,4``, port 19080):
    ``Qwen3.8-Flash-Next-UD-Q4_K_XL`` (+ shared Q8_0 MTP predictor)
  - Lane ``8xmi50`` (ROCm PP 4+4, ``ROCR_VISIBLE_DEVICES=1,2,3,4,6,7,8,9``, port 19082):
    ``Qwen3.8-Flash-Next-Q8_0`` (+ shared Q8_0 MTP predictor, 256K context, ``--kv-cache-precision fp16``)
  - Lane ``qwen4-35b-4xmi50`` (ROCm TP=4, ``ROCR_VISIBLE_DEVICES=1,2,3,4``, port 19083):
    ``Qwen4-35B-A3B-UD-Q4_K_XL`` (built-in MTP, 64K context)
  - Lane ``qwen4-35b-1xmi50`` (ROCm single-GPU, ``ROCR_VISIBLE_DEVICES=1``, port 19084):
    ``Qwen4-35B-A3B-UD-Q4_K_XL`` (built-in MTP, 64K context)
- Execution group ``cuda-numa0`` (NUMA 0, concurrent in parallel with ``rocm-numa1``):
  - Lane ``2x3090`` (CUDA TP=2, port 19081):
    ``Qwen3.8-Flash-Next-UD-IQ1_M`` (+ shared Q8_0 MTP predictor, ``--kv-cache-precision q8_1``)
  - Lane ``qwen4-35b-2x3090`` (CUDA TP=2, port 19085):
    ``Qwen4-35B-A3B-UD-Q4_K_XL`` (built-in MTP, 64K context)
  - Lane ``qwen4-35b-1x3090`` (CUDA single-GPU, port 19086):
    ``Qwen4-35B-A3B-UD-Q3_K_XL`` (built-in MTP, 64K context)

Disjoint hardware execution groups run concurrently in separate threads using
disjoint GPU passthrough, ports, driver containers, and output directories;
lanes sharing GPUs run strictly sequentially inside their execution group. Each lane runs:
1. Full-vocabulary FP64 KLD report against independent CPU/FP32 PyTorch/HF
   frozen-history references via ``/usr/local/bin/llaminar_model_kld_canary``
   inside the immutable published runtime image (with byte-identical reset proof).
2. Production benchmark via ``/usr/local/bin/llaminar2 benchmark``.
3. Ten-phase OpenCode stress session via ``opencode_cell_runtime.run_app()``
   inside an isolated ``suite-driver`` container.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ci"))
sys.path.insert(0, str(ROOT / "tests/v2/e2e/server"))

import docker_paths
from production_artifacts import digest, image_identity, write_json
import rc_release_contract as contract
import release_source
from run_image_gate import remote_image_id
from run_published_image_suite import (
    build_driver_for_runtime,
    driver_shared_root_environment,
    restore_lane_ownership,
    retire_coding_children,
)

KLD_CSV_FIELDS = [
    "lane_id", "quant", "history", "context_group", "phase", "decode_offset",
    "consumed_tokens", "kl_nats", "top1_same", "top5_overlap",
    "total_variation", "maximum_kl",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_logged(command: list[str], log_path: Path, *, env: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n")
        log.flush()
        proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if proc.returncode != 0:
            raise subprocess.CalledProcessError(proc.returncode, command)


def inspect_and_authenticate_triad(
    repository: str,
    revision: str,
    tree: str,
    output: Path,
) -> dict:
    """Authenticate all 3 already-published GHCR runtime images and pull AVX512 locally."""
    tags = contract.source_pinned_image_tags(repository, revision)
    images: dict[str, dict] = {}
    for variant in contract.SHIPPING_IMAGE_VARIANTS:
        tag = tags[variant]
        manifest_digest = json.loads(subprocess.check_output(
            ["docker", "buildx", "imagetools", "inspect", "--format", "{{json .Manifest.Digest}}", tag],
            text=True,
        ))
        image_meta = json.loads(subprocess.check_output(
            ["docker", "buildx", "imagetools", "inspect", "--format", "{{json .Image}}", tag],
            text=True,
        ))
        image_id = remote_image_id(tag)
        if not image_id or not contract.DIGEST_RE.fullmatch(image_id):
            raise ValueError(f"Could not resolve immutable image ID for {tag}")
        if not isinstance(manifest_digest, str) or not contract.DIGEST_RE.fullmatch(manifest_digest):
            raise ValueError(f"Could not resolve manifest digest for {tag}")
        repo_base = tag.rsplit(":", 1)[0]
        labels = (image_meta.get("config") or {}).get("Labels") or {}
        images[variant] = {
            "id": image_id,
            "tag": tag,
            "registry_ref": f"{repo_base}@{manifest_digest}",
            "labels": labels,
        }
    triad = {
        "schema": contract.RC_IMAGE_TRIAD_SCHEMA,
        "repository": repository,
        "source": {"revision": revision, "tree": tree, "dirty": False},
        "images": images,
    }
    contract.validate_image_triad(triad, repository, revision, tree)
    # Pull only AVX512 locally for execution and verify its local identity + layer prefix.
    avx512 = images["AVX512"]
    _run_logged(["docker", "pull", avx512["registry_ref"]], output / "pull-avx512.log")
    local = image_identity(avx512["registry_ref"])
    if local["id"] != avx512["id"] or local["labels"] != avx512["labels"]:
        raise ValueError("Pulled AVX512 image identity disagrees with inspected GHCR manifest")
    avx512["layers"] = local["layers"]
    write_json(output / "images.json", triad)
    return triad


def ensure_pytorch_reference_image(output: Path) -> str:
    """Build or reuse the lightweight CPU-only PyTorch reference Docker image."""
    dockerfile = ROOT / "scripts/ci/Dockerfile.pytorch-reference"
    tag = "llaminar-ci:pytorch-reference-" + _sha256_file(dockerfile)[:16]
    existing = subprocess.check_output(
        ["docker", "image", "ls", "--quiet", "--no-trunc", tag], text=True,
    ).strip().splitlines()
    if existing:
        print(f"[rc-cert] REUSE pytorch-reference image={existing[0]}", flush=True)
        return tag
    print(f"[rc-cert] BUILD pytorch-reference image={tag}", flush=True)
    _run_logged(
        [
            "docker", "buildx", "build", "--builder", "default", "--load",
            "--network=host", "--progress=plain",
            "--file", str(dockerfile),
            "--tag", tag,
            str(ROOT / "scripts/ci"),
        ],
        output / "build-pytorch-reference.log",
    )
    return tag


def _split_gguf_paths(first_shard: Path) -> list[Path]:
    """Return all ordered split GGUF shard paths matching the first shard."""
    m = re.match(r"^(.*)-00001-of-(\d{5})\.gguf$", first_shard.name)
    if not m:
        return [first_shard.resolve(strict=True)]
    prefix, total = m.group(1), int(m.group(2))
    paths = [
        (first_shard.parent / f"{prefix}-{idx:05d}-of-{total:05d}.gguf").resolve(strict=True)
        for idx in range(1, total + 1)
    ]
    return paths


def _reference_cache_key(model_path: Path, panel_path: Path) -> str:
    """Compute a content-addressed cache key binding GGUF shards, panel, and reference code."""
    shards = []
    for shard in _split_gguf_paths(model_path):
        st = shard.stat()
        shards.append({"name": shard.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    code_hashes = {}
    for rel in (
        "scripts/ci/Dockerfile.pytorch-reference",
        "scripts/ci/qfn_accuracy_prompts.json",
        "src/v2/tensors/IQQuantTables.h",
    ):
        code_hashes[rel] = _sha256_file(ROOT / rel)
    for py in sorted((ROOT / "python/reference").rglob("*.py")):
        if "__pycache__" not in py.parts:
            code_hashes[str(py.relative_to(ROOT))] = _sha256_file(py)
    return digest({
        "schema": "llaminar.rc-kld-ref-key.v1",
        "shards": shards,
        "panel_sha256": _sha256_file(panel_path),
        "code": code_hashes,
    })


def ensure_frozen_kld_reference(
    lane: contract.RCLaneSpec,
    model_path: Path,
    ref_cache_root: Path,
    pytorch_image: str,
    lane_dir: Path,
) -> Path:
    """Reuse or generate the content-addressed CPU/FP32 PyTorch/HF reference pack for this quant."""
    panel_path = ROOT / "scripts/ci/qfn_accuracy_prompts.json"
    ref_key = _reference_cache_key(model_path, panel_path)
    prefix = f"{lane.quant_name}" if lane.model_family == "qfn" else f"{lane.model_family}-{lane.quant_name}"
    dest = ref_cache_root / f"{prefix}-{ref_key[:16]}"
    ref_json = dest / "reference.json"
    cand_json = dest / "reference-candidate.json"
    if ref_json.is_file() and cand_json.is_file():
        print(f"[rc-cert][{lane.lane_id}] REUSE frozen PyTorch KLD reference: {dest}", flush=True)
        return dest

    ref_cache_root.mkdir(parents=True, exist_ok=True)
    hf_home = ref_cache_root / f"hf_home-{lane.lane_id}"
    hf_home.mkdir(parents=True, exist_ok=True)
    panel_doc = json.loads(panel_path.read_text(encoding="utf-8"))
    panel_decode_steps = int(panel_doc["decode_steps"])
    staging = ref_cache_root / f".staging-{lane.quant_name}-{uuid.uuid4().hex[:10]}"
    if staging.exists():
        shutil.rmtree(staging)
    print(
        f"[rc-cert][{lane.lane_id}] GENERATE frozen CPU/FP32 PyTorch KLD reference "
        f"(cpus={lane.numa_cpus}, decode_steps={panel_decode_steps}) -> {dest}",
        flush=True,
    )
    container_name = f"llaminar-rc-kld-ref-{lane.lane_id}-{uuid.uuid4().hex[:12]}"
    cmd = [
        "docker", "run", "--rm", "--name", container_name,
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--network", "host",
        f"--cpuset-cpus={lane.numa_cpus}",
        *docker_paths.mounts([
            (ROOT, "/src", True),
            (model_path.parent, str(model_path.parent), True),
            (ref_cache_root, str(ref_cache_root), False),
        ]),
        "--workdir", "/src",
        "--env", "HOME=/tmp",
        "--env", "XDG_CACHE_HOME=/tmp",
        "--env", f"HF_HOME={hf_home}",
        "--env", "OMP_NUM_THREADS=28",
        "--env", "PYTHONPATH=/src",
        pytorch_image,
        "python3", "-m", "python.reference.generate_qwen4exp_pipeline_snapshots",
        "--model", str(model_path),
        "--accuracy-panel", "/src/scripts/ci/qfn_accuracy_prompts.json",
        "--decode-steps", str(panel_decode_steps),
        "--cache-bytes", str(128 * 1024 * 1024 * 1024),
        "--output", str(staging),
    ]
    try:
        _run_logged(cmd, lane_dir / "kld-reference-gen.log")
        if not (staging / "reference.json").is_file() or not (staging / "reference-candidate.json").is_file():
            raise ValueError(f"Reference generator completed without reference.json in {staging}")
        if dest.exists():
            shutil.rmtree(staging)
        else:
            os.replace(staging, dest)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"[rc-cert][{lane.lane_id}] SEALED frozen PyTorch KLD reference: {dest}", flush=True)
    return dest


def run_lane_kld(
    lane: contract.RCLaneSpec,
    *,
    runtime_image: str,
    driver_image: str,
    revision: str,
    model_path: Path,
    ref_cache_root: Path,
    pytorch_image: str,
    lane_dir: Path,
) -> dict:
    """Run full-vocabulary KLD report inside the immutable published runtime image."""
    kld_dir = lane_dir / "kld"
    kld_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = ensure_frozen_kld_reference(lane, model_path, ref_cache_root, pytorch_image, lane_dir)
    ref_cand = json.loads((ref_dir / "reference-candidate.json").read_text())
    ref_rep = json.loads((ref_dir / "reference.json").read_text())

    devices = docker_paths.device_args(runtime_image, lane.backends)
    env_args: list[str] = []
    for k, v in lane.env:
        env_args.extend(["--env", f"{k}={v}"])
    mounts = docker_paths.mounts([
        (model_path.parent, str(model_path.parent), True),
        (kld_dir, str(kld_dir), False),
    ])

    # 1. Derive the exact production auto-planned config for this lane on its own NUMA node.
    cpuset_args = [f"--cpuset-cpus={lane.numa_cpus}"]
    plan_file = kld_dir / "kld-plan.json"
    _run_logged(
        [
            "docker", "run", "--rm", "--name", f"llaminar-rc-kld-plan-{lane.lane_id}-{uuid.uuid4().hex[:10]}",
            *cpuset_args, *devices, *env_args, *mounts,
            runtime_image,
            "plan", "-m", str(model_path), *lane.kld_plan_args, "-o", str(plan_file),
        ],
        kld_dir / "plan.log",
    )
    if not plan_file.is_file():
        raise ValueError(f"[{lane.lane_id}] llaminar2 plan did not emit {plan_file}")

    # 2. Describe exact config + arithmetic selectors via the sealed canary binary.
    engine_argv = ["--config", str(plan_file), "--model", str(model_path), "--no-prefix-cache"]
    described_raw = subprocess.check_output(
        [
            "docker", "run", "--rm", "--name", f"llaminar-rc-kld-desc-{lane.lane_id}-{uuid.uuid4().hex[:10]}",
            *cpuset_args, *devices, *env_args, *mounts,
            "--entrypoint", "/usr/local/bin/llaminar_model_kld_canary",
            runtime_image, "--describe-config", "--", *engine_argv,
        ],
        text=True,
    )
    described = json.loads(described_raw)
    write_json(kld_dir / "described-config.json", described)

    # 3. Assemble KLD workload bound to exact source/reference metadata.
    if lane.kld_workload_schema == "llaminar.qwen4exp-frozen-history.v1":
        workload = {
            "schema": "llaminar.qwen4exp-frozen-history.v1",
            "model": str(model_path),
            "vocabulary": ref_cand["vocabulary"],
            "cases": [
                {
                    "id": hist["id"],
                    "context_group": hist["context_group"],
                    "prompt_ids": hist["prompt_ids"],
                    "continuation_ids": hist["continuation_ids"],
                    "decode_rows": hist["decode_rows"],
                }
                for hist in ref_cand["histories"]
            ],
        }
    else:
        topology = {
            "id": f"rc-{lane.lane_id}-{lane.strategy}",
            "backend": lane.backends.lower(),
            "canonical_cell": f"rc_qfn_{lane.lane_id}",
            "expected_config": described["config"],
            "runtime_config_digest": described["runtime_config_digest"],
            "engine_argv": described["engine_argv"],
            "arithmetic": described["qfn_arithmetic_intent"],
        }
        corpus = {
            "schema": "llaminar.model-kld-corpus.v2",
            "metric": "full_vocabulary_fp32_kl_reference_candidate_temperature1_v1",
            "temperature": 1,
            "vocabulary": ref_cand["vocabulary"],
            "source": ref_cand["source"],
            "histories": ref_cand["histories"],
            "reference": ref_cand["reference"],
            "reset_control": {
                "history_id": "original-nine",
                "replay_id": "original-nine-reset",
            },
            "topologies": [topology],
        }
        workload = {
            "schema": "llaminar.model-kld-workload.v2",
            "corpus": corpus,
            "topology_id": topology["id"],
        }
    workload_path = kld_dir / "workload.json"
    write_json(workload_path, workload)

    # 4. Execute llaminar_model_kld_canary inside the immutable published runtime image.
    obs_dir = kld_dir / "observer-out"
    if obs_dir.exists():
        shutil.rmtree(obs_dir)
    try:
        _run_logged(
            [
                "docker", "run", "--rm", "--name", f"llaminar-rc-kld-run-{lane.lane_id}-{uuid.uuid4().hex[:10]}",
                *cpuset_args, *devices, *env_args, *mounts,
                "--env", "OMP_NUM_THREADS=28",
                "--env", "LLAMINAR_PERF_STATS_DOMAINS=forward_graph,sampling,moe_overlay,moe_canonical_publication",
                "--env", f"LLAMINAR_PERF_STATS_JSON={obs_dir}/perf_stats.json",
                "--entrypoint", "/usr/local/bin/llaminar_model_kld_canary",
                runtime_image,
                "--workload", str(workload_path),
                "--output", str(obs_dir),
                "--", *described["engine_argv"],
            ],
            kld_dir / "observer.log",
        )
    finally:
        restore_lane_ownership(driver_image, kld_dir, os.getuid(), os.getgid())

    # 5. Score all full-vocabulary FP32 rows in FP64 inside suite-driver (which provides numpy)
    # so the bare ARC runner pod needs zero third-party Python packages.
    score_cmd = [
        "docker", "run", "--rm",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--network", "none",
        *docker_paths.mounts([
            (ROOT, str(ROOT), True),
            (ref_dir, str(ref_dir), True),
            (lane_dir, str(lane_dir), False),
        ]),
        "--workdir", str(ROOT),
        driver_image,
        "python3", str(ROOT / "scripts/ci/run_rc_qfn_certification.py"),
        "score-kld",
        "--lane", lane.lane_id,
        "--runtime-image", runtime_image,
        "--source-revision", revision,
        "--ref-dir", str(ref_dir),
        "--obs-dir", str(obs_dir),
        "--lane-dir", str(lane_dir),
    ]
    _run_logged(score_cmd, kld_dir / "score.log")

    # Remove bulky raw candidate .f32 logit dumps after scoring; keep compact metadata.
    for f32 in obs_dir.rglob("*.f32"):
        f32.unlink(missing_ok=True)

    report = json.loads((lane_dir / f"kld-{lane.lane_id}.json").read_text())
    contract.validate_kld_report(report, lane.lane_id, revision, runtime_image)
    summary = report["summary"]
    proofs = report["proofs"]
    print(
        f"[rc-cert][{lane.lane_id}] KLD PASS: "
        f"prefill mean={summary['prefill']['mean_kl_nats']:.6f} max={summary['prefill']['max_kl_nats']:.6f} | "
        f"decode mean={summary['decode']['mean_kl_nats']:.6f} max={summary['decode']['max_kl_nats']:.6f} | "
        f"reset_byte_equal={proofs.get('reset_byte_equal')}",
        flush=True,
    )
    return report


def execute_score_kld_inner(args: argparse.Namespace) -> int:
    """Inner numpy-backed FP64 KLD scorer executed inside the suite-driver container."""
    import numpy as np
    from full_vocabulary_metrics import full_vocabulary_metrics

    lane = next(item for item in contract.RC_QFN_LANES if item.lane_id == args.lane)
    ref_dir = args.ref_dir.resolve(strict=True)
    obs_dir = args.obs_dir.resolve(strict=True)
    lane_dir = args.lane_dir.resolve(strict=True)

    ref_cand = json.loads((ref_dir / "reference-candidate.json").read_text())
    ref_rep = json.loads((ref_dir / "reference.json").read_text())
    obs = json.loads((obs_dir / "logits.json").read_text())
    if obs.get("complete") is not True:
        raise ValueError(f"[{lane.lane_id}] KLD observer did not complete: {obs.get('error')}")
    vocab = int(ref_cand["vocabulary"])
    ref_cases = {c["history_id"]: c for c in ref_rep["cases"]}
    cand_cases = {c["history_id"]: c for c in obs["cases"]}

    rows: list[dict] = []
    phase_buckets: dict[str, list[dict]] = {"prefill": [], "decode": []}
    for hist in ref_cand["histories"]:
        hid = hist["id"]
        rc = ref_cases[hid]
        cc = cand_cases[hid]
        ref_arr = np.fromfile(ref_dir / rc["logits_file"], dtype="<f4").reshape(-1, vocab)
        cand_raw = Path(cc["logits_file"])
        cand_file = cand_raw if cand_raw.is_absolute() else (obs_dir / cand_raw)
        cand_arr = np.fromfile(cand_file, dtype="<f4").reshape(-1, vocab)
        if ref_arr.shape != cand_arr.shape:
            raise ValueError(f"[{lane.lane_id}] Logit shape mismatch for {hid}: {ref_arr.shape} vs {cand_arr.shape}")
        for idx, row_meta in enumerate(rc["rows"]):
            m = full_vocabulary_metrics(ref_arr[idx], cand_arr[idx], vocabulary=vocab)
            phase = row_meta["phase"]
            limit = contract.QFN_KLD_PREFILL_MAX_NATS if phase == "prefill" else contract.QFN_KLD_DECODE_MAX_NATS
            entry = {
                "lane_id": lane.lane_id,
                "quant": lane.quant_name,
                "history": hid,
                "context_group": row_meta["context_group"],
                "phase": phase,
                "decode_offset": -1 if row_meta["decode_offset"] is None else int(row_meta["decode_offset"]),
                "consumed_tokens": int(row_meta["consumed_tokens"]),
                "kl_nats": float(m["kl_nats"]),
                "top1_same": int(m["top1_same"]),
                "top5_overlap": float(m["top5_overlap"]),
                "total_variation": float(m["total_variation"]),
                "maximum_kl": float(limit),
            }
            rows.append(entry)
            phase_buckets[phase].append(entry)

    summary = {}
    summary_rows = []
    phase_limits = (
        ("prefill", contract.QFN_KLD_PREFILL_MAX_NATS, contract.QFN_KLD_PREFILL_ROW_MAX_NATS, contract.QFN_KLD_PREFILL_MIN_TOP1),
        ("decode", contract.QFN_KLD_DECODE_MAX_NATS, contract.QFN_KLD_DECODE_ROW_MAX_NATS, contract.QFN_KLD_DECODE_MIN_TOP1),
    )
    for phase, mean_limit, row_limit, min_top1 in phase_limits:
        items = phase_buckets[phase]
        mean_kl = math.fsum(r["kl_nats"] for r in items) / len(items)
        max_kl = max(r["kl_nats"] for r in items)
        top1_rate = math.fsum(r["top1_same"] for r in items) / len(items)
        mean_top5 = math.fsum(r["top5_overlap"] for r in items) / len(items)
        mean_tv = math.fsum(r["total_variation"] for r in items) / len(items)
        passed_phase = (
            mean_kl < mean_limit
            and max_kl <= row_limit
            and top1_rate >= min_top1
            and mean_top5 >= contract.QFN_KLD_MIN_TOP5_OVERLAP
        )
        summary[phase] = {
            "rows": len(items),
            "mean_kl_nats": mean_kl,
            "max_kl_nats": max_kl,
            "limit_kl_nats": mean_limit,
            "row_limit_kl_nats": row_limit,
            "top1_agreement": top1_rate,
            "mean_top5_overlap": mean_top5,
            "mean_total_variation": mean_tv,
            "passed": passed_phase,
        }
        summary_rows.append({"lane_id": lane.lane_id, "quant": lane.quant_name, "phase": phase, **summary[phase]})
        worst = sorted(items, key=lambda r: r["kl_nats"], reverse=True)[:3]
        worst_desc = ", ".join(f"{r['history']}[{r['decode_offset']}]={r['kl_nats']:.6f}" for r in worst)
        print(
            f"[rc-cert][{lane.lane_id}] KLD {phase}: rows={len(items)} mean={mean_kl:.6f} (<{mean_limit}) "
            f"max={max_kl:.6f} (<={row_limit}) top1={top1_rate:.3f} (>={min_top1}) "
            f"top5={mean_top5:.3f} (>={contract.QFN_KLD_MIN_TOP5_OVERLAP}) tv={mean_tv:.5f} "
            f"passed={passed_phase} worst=[{worst_desc}]",
            flush=True,
        )

    if obs.get("schema") == "llaminar.qwen4exp-frozen-observation.v1":
        reset_by_id = {c["history_id"]: c for c in (obs.get("reset_cases") or [])}
        all_reset_equal = (
            obs.get("reset_byte_equal") is True
            and len(reset_by_id) == len(ref_cand["histories"])
            and all(reset_by_id.get(h["id"], {}).get("byte_equal") is True for h in ref_cand["histories"])
        )
        proofs = {
            "source_authenticated": bool(obs.get("actual_rank_plan")),
            "production_path_authenticated": bool(obs.get("actual_config")),
            "publication_authenticated": len(cand_cases) == len(ref_cand["histories"]),
            "native_retired": obs.get("native_retired") is True,
            "reset_byte_equal": all_reset_equal,
        }
    else:
        proofs = obs.get("proofs") or {}
    print(f"[rc-cert][{lane.lane_id}] KLD proofs: {proofs}", flush=True)
    all_proofs_ok = all(
        proofs.get(k) is True
        for k in (
            "source_authenticated",
            "production_path_authenticated",
            "publication_authenticated",
            "native_retired",
            "reset_byte_equal",
        )
    )
    passed = all_proofs_ok and all(summary[p]["passed"] for p in ("prefill", "decode"))

    rows_csv = lane_dir / f"kld-{lane.lane_id}-rows.csv"
    with rows_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=KLD_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)

    summary_csv = lane_dir / f"kld-{lane.lane_id}-summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    report = {
        "schema": contract.RC_KLD_REPORT_SCHEMA,
        "lane_id": lane.lane_id,
        "display_name": lane.display_name,
        "quant": lane.quant_name,
        "source_revision": args.source_revision,
        "runtime_image": args.runtime_image,
        "reference_report_digest": ref_cand["reference"]["report_digest"],
        "histories": len(ref_cand["histories"]),
        "total_rows": len(rows),
        "proofs": proofs,
        "summary": summary,
        "files": {
            "rows_csv": rows_csv.name,
            "rows_csv_sha256": _sha256_file(rows_csv),
            "summary_csv": summary_csv.name,
            "summary_csv_sha256": _sha256_file(summary_csv),
        },
        "complete": True,
        "passed": passed,
    }
    write_json(lane_dir / f"kld-{lane.lane_id}.json", report)
    contract.validate_kld_report(report, lane.lane_id, args.source_revision, args.runtime_image)
    return 0


def run_lane_benchmark(
    lane: contract.RCLaneSpec,
    *,
    runtime_image: str,
    revision: str,
    model_path: Path,
    mtp_path: Path | None,
    lane_dir: Path,
) -> dict:
    """Run all three production benchmark modes (MTP Off, Dynamic MTP Prose, Dynamic MTP Code)."""
    bench_dir = lane_dir / "benchmark"
    bench_dir.mkdir(parents=True, exist_ok=True)
    workload = contract.RC_BENCHMARK_WORKLOAD
    devices = docker_paths.device_args(runtime_image, lane.backends)
    env_args: list[str] = []
    for k, v in lane.env:
        env_args.extend(["--env", f"{k}={v}"])
    modes_report: dict[str, dict] = {}
    for mode in contract.RC_BENCHMARK_MODES:
        mode_dir = bench_dir / mode.mode_id
        mode_dir.mkdir(parents=True, exist_ok=True)
        prompt = contract.RC_BENCHMARK_PROMPTS[mode.prompt_kind]
        mount_pairs = [(model_path.parent, "/model", True)]
        if mtp_path is not None:
            mount_pairs.append((mtp_path.parent, "/mtp", True))
        mount_pairs.append((mode_dir, "/benchmark-output", False))
        mounts = docker_paths.mounts(mount_pairs)
        if not mode.mtp_enabled:
            mtp_args = ["--no-mtp"]
        elif mtp_path is not None:
            mtp_args = ["--mtp-model", f"/mtp/{mtp_path.name}"]
        else:
            mtp_args = []
        cmd = [
            "docker", "run", "--rm", "--name",
            f"llaminar-rc-bench-{lane.lane_id}-{mode.mode_id}-{uuid.uuid4().hex[:8]}",
            f"--cpuset-cpus={lane.numa_cpus}", *devices, *env_args, *mounts,
            "--env", f"LLAMINAR_BENCHMARK_ITERATIONS={workload['measurement_iterations']}",
            "--env", f"LLAMINAR_BENCHMARK_WARMUP_ITERATIONS={workload['warmup_iterations']}",
            runtime_image,
            "benchmark",
            *lane.serving_args,
            *mtp_args,
            "-m", f"/model/{model_path.name}",
            "--context-length", str(lane.benchmark_context),
            "--prompt", prompt,
            "-n", str(workload["decode_tokens"]),
            "--seed", str(workload["seed"]),
            "--temperature", str(workload["temperature"]),
            "--top-k", str(workload["top_k"]),
            "--top-p", str(workload["top_p"]),
            "--benchmark-json-output", "/benchmark-output/benchmark.json",
        ]
        _run_logged(cmd, mode_dir / "benchmark.log")
        raw = json.loads((mode_dir / "benchmark.json").read_text())
        measured = contract.validate_rc_benchmark_measurement(raw, mode=mode, workload=workload)
        modes_report[mode.mode_id] = measured
        print(
            f"[rc-cert][{lane.lane_id}] BENCHMARK {mode.label}: "
            f"prefill={measured['tokens_per_second']['prefill']:.1f} tok/s ({measured['prefill_tokens']} tok), "
            f"decode={measured['tokens_per_second']['decode']:.1f} tok/s",
            flush=True,
        )
    report = {
        "schema": contract.RC_BENCHMARK_REPORT_SCHEMA,
        "lane_id": lane.lane_id,
        "display_name": lane.display_name,
        "quant": lane.quant_name,
        "source_revision": revision,
        "runtime_image": runtime_image,
        "context_length": lane.benchmark_context,
        "workload": workload,
        "modes": modes_report,
        "tokens_per_second": {
            "prefill": modes_report["mtp_off"]["tokens_per_second"]["prefill"],
            "decode_mtp_off": modes_report["mtp_off"]["tokens_per_second"]["decode"],
            "decode_mtp_dynamic_prose": modes_report["mtp_dynamic_prose"]["tokens_per_second"]["decode"],
            "decode_mtp_dynamic_code": modes_report["mtp_dynamic_code"]["tokens_per_second"]["decode"],
        },
        "complete": True,
        "passed": True,
    }
    write_json(lane_dir / f"benchmark-{lane.lane_id}.json", report)
    contract.validate_benchmark_report(report, lane.lane_id, revision, runtime_image)
    return report


def run_lane_opencode(
    lane: contract.RCLaneSpec,
    *,
    runtime_image: str,
    driver_image: str,
    revision: str,
    models_root: Path,
    model_path: Path,
    mtp_path: Path | None,
    lane_dir: Path,
) -> dict:
    """Run ten-phase OpenCode stress test inside an isolated lane suite-driver container."""
    oc_dir = lane_dir / "opencode"
    oc_dir.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock")
    docker_paths.local_docker_endpoint()
    socket = Path(endpoint.removeprefix("unix://")).resolve(strict=True)
    pairs = [
        (ROOT, str(ROOT), True),
        (models_root, str(models_root), True),
        (oc_dir, str(oc_dir), False),
        (socket, "/var/run/docker.sock", False),
    ]
    shared_roots = driver_shared_root_environment(pairs)
    driver_name = "llaminar-suite-driver-" + uuid.uuid4().hex
    launch = [
        "docker", "run", "--rm", "--init", "--name", driver_name,
        *docker_paths.device_args(driver_image, lane.backends, user="0:0"),
        "--cap-add", "SYSLOG", "--device", "/dev/kmsg:/dev/kmsg:r",
        "--env", f"LLAMINAR_E2E_KERNEL_READER_CONTAINER={driver_name}",
        "--env", f"{docker_paths.CODING_DRIVER_ENV}={driver_name}",
        "--label", f"{docker_paths.CODING_OWNER_LABEL}={driver_name}",
        "--group-add", str(socket.stat().st_gid),
        *docker_paths.mounts(pairs),
        "--workdir", str(ROOT),
        "--env", "DOCKER_HOST=unix:///var/run/docker.sock",
        *(["--env", f"{docker_paths.SHARED_DAEMON_ROOTS_ENV}={shared_roots}"] if shared_roots is not None else []),
        driver_image,
        "python3", str(ROOT / "scripts/ci/run_rc_qfn_certification.py"),
        "opencode-lane",
        "--lane", lane.lane_id,
        "--runtime-image", runtime_image,
        "--source-revision", revision,
        "--models", str(models_root),
        "--output", str(oc_dir),
    ]
    run_error: BaseException | None = None
    try:
        _run_logged(launch, oc_dir / "driver.log")
    except BaseException as exc:
        run_error = exc
    finally:
        retire_coding_children(driver_name, oc_dir / "outer-cleanup.json")
        restore_lane_ownership(driver_image, oc_dir, os.getuid(), os.getgid())

    report_path = oc_dir / f"opencode-{lane.lane_id}.json"
    if not report_path.is_file():
        raise RuntimeError(f"[{lane.lane_id}] OpenCode driver exited without report: {run_error!r}")
    report = json.loads(report_path.read_text())
    shutil.copyfile(report_path, lane_dir / report_path.name)
    if run_error is not None:
        raise run_error
    contract.validate_opencode_report(report, lane.lane_id, revision, runtime_image)
    reqs = report.get("controller", {}).get("app", {}).get("request_count", "?")
    print(f"[rc-cert][{lane.lane_id}] OPENCODE PASS ({reqs} requests)", flush=True)
    return report


def execute_opencode_lane_inner(args: argparse.Namespace) -> int:
    """Inner entry point executed inside the lane's suite-driver container."""
    from opencode_cell_runtime import CodingCell, run_app
    from run_model_parity_opencode import cell_evidence

    lane = next(item for item in contract.RC_QFN_LANES if item.lane_id == args.lane)
    model_path = (args.models / lane.model_relpath).resolve(strict=True)
    mtp_path = (args.models / lane.mtp_relpath).resolve(strict=True) if lane.mtp_relpath else None
    config = lane.coding_configuration(model_path)
    app_dir = args.output.resolve() / "app-cell"
    cell = CodingCell(
        image=args.runtime_image,
        configuration=config,
        backends=lane.backends,
        model=model_path,
        output=app_dir,
        port=lane.port,
        mtp_model=mtp_path,
        env=lane.env,
        cpuset_cpus=lane.numa_cpus,
    )
    report: dict = {
        "schema": contract.RC_OPENCODE_REPORT_SCHEMA,
        "lane_id": lane.lane_id,
        "display_name": lane.display_name,
        "quant": lane.quant_name,
        "source_revision": args.source_revision,
        "runtime_image": args.runtime_image,
        "port": lane.port,
        "complete": False,
        "passed": False,
        "errors": [],
        "started": time.time(),
    }
    out_file = args.output.resolve() / f"opencode-{lane.lane_id}.json"
    write_json(out_file, report)
    try:
        controller = run_app(cell)
        report["controller"] = controller
        report["complete"] = bool(controller.get("complete"))
        report["passed"] = bool(controller.get("passed"))
        if controller.get("errors"):
            report["errors"].extend(controller["errors"])
        if lane.require_full_context:
            admission = controller.get("context_admission") or {}
            if (admission.get("context_tokens") != lane.benchmark_context
                    or admission.get("model_maximum_admitted") is not True):
                report["errors"].append(
                    f"Required full context {lane.benchmark_context} was not admitted "
                    f"(observed={admission.get('context_tokens')!r}, "
                    f"model_maximum_admitted={admission.get('model_maximum_admitted')!r})"
                )
                report["passed"] = False
    except BaseException as exc:
        report["errors"].append(repr(exc))
        raise
    finally:
        report["finished"] = time.time()
        try:
            report["evidence"] = cell_evidence(app_dir)
        except Exception as exc:
            report["errors"].append("evidence: " + repr(exc))
            report["passed"] = False
        write_json(out_file, report)
    return 0 if report["passed"] else 1


def run_one_lane(
    lane: contract.RCLaneSpec,
    *,
    runtime_image: str,
    driver_image: str,
    pytorch_image: str,
    revision: str,
    models_root: Path,
    ref_cache_root: Path,
    output: Path,
) -> dict:
    """Execute KLD, benchmark, and OpenCode sequentially on this lane's dedicated GPUs."""
    started = time.time()
    lane_dir = output / lane.lane_id
    lane_dir.mkdir(parents=True, exist_ok=True)
    model_path = (models_root / lane.model_relpath).resolve(strict=True)
    mtp_path = (models_root / lane.mtp_relpath).resolve(strict=True) if lane.mtp_relpath else None
    print(f"[rc-cert][{lane.lane_id}] START ({lane.display_name})", flush=True)
    try:
        kld = run_lane_kld(
            lane,
            runtime_image=runtime_image,
            driver_image=driver_image,
            revision=revision,
            model_path=model_path,
            ref_cache_root=ref_cache_root,
            pytorch_image=pytorch_image,
            lane_dir=lane_dir,
        )
        bench = run_lane_benchmark(
            lane,
            runtime_image=runtime_image,
            revision=revision,
            model_path=model_path,
            mtp_path=mtp_path,
            lane_dir=lane_dir,
        )
        oc = run_lane_opencode(
            lane,
            runtime_image=runtime_image,
            driver_image=driver_image,
            revision=revision,
            models_root=models_root,
            model_path=model_path,
            mtp_path=mtp_path,
            lane_dir=lane_dir,
        )
    finally:
        try:
            restore_lane_ownership(driver_image, lane_dir, os.getuid(), os.getgid())
        except Exception:
            pass
    elapsed = time.time() - started
    print(f"[rc-cert][{lane.lane_id}] ALL 3 GATES PASSED in {elapsed:.1f}s", flush=True)
    return {"kld": kld, "benchmark": bench, "opencode": oc, "elapsed_seconds": elapsed}


def execute_lane_groups(
    groups: tuple[tuple[str, tuple[contract.RCLaneSpec, ...]], ...],
    lane_runner,
) -> tuple[dict[str, dict], dict[str, str]]:
    """Run disjoint hardware execution groups in parallel and shared-GPU lanes sequentially."""
    lane_results: dict[str, dict] = {}
    errors: dict[str, str] = {}

    def _run_group(group_name: str, group_lanes: tuple[contract.RCLaneSpec, ...]) -> tuple[dict[str, dict], dict[str, str]]:
        group_results: dict[str, dict] = {}
        group_errors: dict[str, str] = {}
        for lane in group_lanes:
            try:
                group_results[lane.lane_id] = lane_runner(lane)
            except Exception as exc:
                group_errors[lane.lane_id] = repr(exc)
                print(
                    f"[rc-cert][{group_name}][{lane.lane_id}] FAILED: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
        return group_results, group_errors

    with ThreadPoolExecutor(max_workers=len(groups)) as pool:
        futures = {
            pool.submit(_run_group, group_name, group_lanes): group_name
            for group_name, group_lanes in groups
        }
        for future in as_completed(futures):
            group_results, group_errors = future.result()
            lane_results.update(group_results)
            errors.update(group_errors)
    return lane_results, errors


def execute_certify(args: argparse.Namespace) -> int:
    """Coordinate Xeon RC certification (rocm-numa1: 4xMI50 -> 8xMI50 || cuda-numa0: 2xRTX 3090) and seal certificate."""
    release_tag = contract.parse_rc_tag(args.rc_tag)
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Certification output directory already exists: {output}")
    output.mkdir(parents=True)

    # Verify protected master ancestry before touching accelerators.
    source_receipt = release_source.admit(args.repository, args.revision, args.master_ref)
    write_json(output / "release-source.json", source_receipt)
    tree = source_receipt["source_tree"]

    # Ensure no orphaned coding containers remain from a prior cancelled run.
    docker_paths.require_no_active_coding_owners()

    # Authenticate all 3 published GHCR images and pull AVX512 locally.
    triad = inspect_and_authenticate_triad(args.repository, args.revision, tree, output)
    avx512 = triad["images"]["AVX512"]
    runtime_image = avx512["id"]

    # Prepare cached suite-driver and PyTorch reference helper images up front (once).
    driver_image = build_driver_for_runtime(avx512, output)
    pytorch_image = ensure_pytorch_reference_image(output)

    # Execute disjoint hardware groups IN PARALLEL (rocm-numa1 || cuda-numa0).
    started = time.time()
    models_root = args.models.resolve(strict=True)
    ref_cache_root = args.reference_cache.resolve()
    groups = contract.rc_execution_groups()
    lane_results, errors = execute_lane_groups(
        groups,
        lambda lane: run_one_lane(
            lane,
            runtime_image=runtime_image,
            driver_image=driver_image,
            pytorch_image=pytorch_image,
            revision=args.revision,
            models_root=models_root,
            ref_cache_root=ref_cache_root,
            output=output,
        ),
    )

    if errors:
        write_json(output / "rc-failures.json", {"rc_tag": args.rc_tag, "errors": errors})
        raise ValueError(f"RC certification failed on lane(s): {errors}")

    # Copy top-level canonical evidence files into flat proof bundle for promotion/upload.
    benchmarks_by_lane = {}
    cert_lanes = {}
    for lane in contract.RC_QFN_LANES:
        lid = lane.lane_id
        lane_dir = output / lid
        for fname in (
            f"kld-{lid}.json",
            f"kld-{lid}-rows.csv",
            f"kld-{lid}-summary.csv",
            f"benchmark-{lid}.json",
            f"opencode-{lid}.json",
        ):
            shutil.copyfile(lane_dir / fname, output / fname)
        res = lane_results[lid]
        benchmarks_by_lane[lid] = res["benchmark"]
        cert_lanes[lid] = {
            "display_name": lane.display_name,
            "quant": lane.quant_name,
            "passed": True,
            "elapsed_seconds": round(res["elapsed_seconds"], 2),
            "kld_digest": digest(res["kld"]),
            "benchmark_digest": digest(res["benchmark"]),
            "opencode_digest": digest(res["opencode"]),
        }

    certificate = {
        "schema": contract.RC_CERTIFICATE_SCHEMA,
        "complete": True,
        "passed": True,
        "repository": args.repository,
        "rc_tag": args.rc_tag,
        "release_tag": release_tag,
        "source_revision": args.revision,
        "source_tree": tree,
        "tested_cpu_isa": "AVX512",
        "parallel_execution": True,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_wall_seconds": round(time.time() - started, 2),
        "run_url": args.run_url,
        "release_source_digest": digest(source_receipt),
        "images_digest": digest(triad),
        "lanes": cert_lanes,
    }
    contract.validate_rc_certificate(
        certificate,
        repository=args.repository,
        revision=args.revision,
        tree=tree,
        triad=triad,
        lanes=lane_results,
        expected_rc_tag=args.rc_tag,
        expected_release_tag=release_tag,
    )
    write_json(output / "rc-certificate.json", certificate)
    (output / "benchmarks.svg").write_text(
        contract.render_rc_benchmarks_svg(certificate, benchmarks_by_lane),
        encoding="utf-8",
    )
    print(
        f"[rc-cert] ALL LANES PASSED in {certificate['total_wall_seconds']}s — "
        f"sealed {output / 'rc-certificate.json'} for {args.rc_tag} -> {release_tag}",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cert = sub.add_parser("certify", help="run Xeon RC certification (rocm-numa1: 4xMI50 -> 8xMI50 || cuda-numa0: 2xRTX 3090)")
    cert.add_argument("--repository", required=True)
    cert.add_argument("--revision", required=True)
    cert.add_argument("--rc-tag", required=True)
    cert.add_argument("--master-ref", default="origin/master")
    cert.add_argument("--models", type=Path, default=Path("/opt/llaminar-models"))
    cert.add_argument(
        "--reference-cache",
        type=Path,
        default=Path("/var/cache/llaminar/ccache/release-kld-references"),
    )
    cert.add_argument("--output", type=Path, required=True)
    cert.add_argument("--run-url", default="local")

    oc = sub.add_parser("opencode-lane", help="inner suite-driver OpenCode runner for one RC lane")
    oc.add_argument("--lane", choices=contract.RC_LANE_IDS, required=True)
    oc.add_argument("--runtime-image", required=True)
    oc.add_argument("--source-revision", required=True)
    oc.add_argument("--models", type=Path, default=Path("/opt/llaminar-models"))
    oc.add_argument("--output", type=Path, required=True)

    sk = sub.add_parser("score-kld", help="inner numpy-backed KLD scorer executed inside suite-driver")
    sk.add_argument("--lane", choices=contract.RC_LANE_IDS, required=True)
    sk.add_argument("--runtime-image", required=True)
    sk.add_argument("--source-revision", required=True)
    sk.add_argument("--ref-dir", type=Path, required=True)
    sk.add_argument("--obs-dir", type=Path, required=True)
    sk.add_argument("--lane-dir", type=Path, required=True)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "opencode-lane":
        return execute_opencode_lane_inner(args)
    if args.command == "score-kld":
        return execute_score_kld_inner(args)
    return execute_certify(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"[rc-cert] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
