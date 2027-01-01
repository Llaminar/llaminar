#!/usr/bin/env python3
## @file run_simulated_gpu_tests.py
#  @brief Classify and execute GPU megakernel CTest suites on CPU-only CI runners
#         using PantheonSim (CUDA sm_86/sm_90/2xsm_90) and AMD rocjitsu (ROCm gfx1100).
"""Plan and run Llaminar GPU megakernel tests under CPU GPU simulators.

This adapter integrates with Llaminar's CTest JSON inventory (`ctest --show-only=json-v1`)
so standard GitHub-hosted `ubuntu-24.04` runners can execute functional CUDA and ROCm
megakernel tests without occupying physical GPU hardware.

Design invariants:
  - CTest remains the sole authority for test commands, working directories, labels,
    environment variables, and base timeouts.
  - Every non-DeviceFree GPU test is classified deterministically into either a
    supported simulated lane or `physical-hardware-only` with an explicit typed reason;
    no test is silently dropped or skipped.
  - Physical hardware remains mandatory for `gfx906` (MI50), CUDA 13 conditional/device
    graph nodes (`cudaGraphDeviceNode_t`), live mapped-memory host-polling loops,
    mixed-vendor topologies, and release performance/KLD certification.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from dataclasses import dataclass
from enum import Enum
import functools
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET


class SimulatedLane(str, Enum):
    """Supported CPU-hosted GPU simulation lanes."""

    PANTHEONSIM_CUDA_SM86 = "pantheonsim-cuda-sm86"
    PANTHEONSIM_CUDA_SM90 = "pantheonsim-cuda-sm90"
    PANTHEONSIM_CUDA_SM90_2GPU = "pantheonsim-cuda-sm90-2gpu"
    ROCJITSU_ROCM_GFX1100 = "rocjitsu-rocm-gfx1100"

    @property
    def vendor(self) -> str:
        return "rocm" if self is SimulatedLane.ROCJITSU_ROCM_GFX1100 else "cuda"

    @property
    def pantheonsim_gpu(self) -> str | None:
        return {
            SimulatedLane.PANTHEONSIM_CUDA_SM86: "nvidia/rtx-a6000",
            SimulatedLane.PANTHEONSIM_CUDA_SM90: "nvidia/h100",
            SimulatedLane.PANTHEONSIM_CUDA_SM90_2GPU: "nvidia/h100",
            SimulatedLane.ROCJITSU_ROCM_GFX1100: None,
        }[self]

    @property
    def device_count(self) -> int:
        return 2 if self is SimulatedLane.PANTHEONSIM_CUDA_SM90_2GPU else 1


class ExclusionReason(str, Enum):
    """Explicit typed reason a GPU test remains in the physical-hardware-only tier."""

    NOT_GPU_TEST = "not_gpu_test"
    DEVICE_FREE_HOST_TEST = "device_free_host_test"
    REQUIRES_REAL_MODEL_FILES = "requires_real_model_files"
    MIXED_VENDOR_TOPOLOGY = "mixed_vendor_topology"
    MULTI_GPU_ABOVE_SIM_LIMIT = "multi_gpu_above_sim_limit"
    CUDA_CONDITIONAL_OR_DEVICE_GRAPH_NODE = "cuda_conditional_or_device_graph_node"
    CUDA_COOPERATIVE_GRAPH_NODE_REFLECTION = "cuda_cooperative_graph_node_reflection"
    CUDA_CUSTOM_NCCL_PROTOCOL = "cuda_custom_nccl_protocol"
    CUDA_CROSS_PROCESS_IPC = "cuda_cross_process_ipc"
    PHYSICAL_TOPOLOGY_NUMA_OR_NO_P2P = "physical_topology_numa_or_no_p2p"
    CONCURRENT_HOST_DEVICE_SPINWAIT = "concurrent_host_device_spinwait"
    ROCM_GFX906_UNSIMULATED = "rocm_gfx906_unsimulated"
    ROCM_MULTI_GPU_UNSIMULATED = "rocm_multi_gpu_unsimulated"
    ROCM_KERNEL_DRIVER_SYSFS_REQUIRED = "rocm_kernel_driver_sysfs_required"
    ROCM_SDMA_UNSIMULATED = "rocm_sdma_unsimulated"
    CUDA_STREAM_MEM_OP_UNSIMULATED = "cuda_stream_mem_op_unsimulated"
    HOST_KERNEL_OR_SECCOMP_REQUIRED = "host_kernel_or_seccomp_required"
    SIMULATOR_EMULATION_TIME_BUDGET = "simulator_emulation_time_budget"
    SIMULATOR_RUNTIME_OR_ISA_GAP = "simulator_runtime_or_isa_gap"
    BENCHMARK_OR_PERF_TIMING = "benchmark_or_perf_timing"


_DEFAULT_EXCLUSIONS_MANIFEST = Path(__file__).resolve().with_name("simulated_gpu_exclusions.json")


@functools.lru_cache(maxsize=4)
def load_empirical_exclusions(
    manifest_path: Path | None = None,
) -> dict[str, tuple[ExclusionReason, str]]:
    """Load version-pinned exact-name simulator exclusions with strict ExclusionReason validation."""
    path = manifest_path or _DEFAULT_EXCLUSIONS_MANIFEST
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    parsed: dict[str, tuple[ExclusionReason, str]] = {}
    for test_name, entry in (raw.get("exclusions") or {}).items():
        reason = ExclusionReason(str(entry["reason"]))
        detail = str(entry.get("detail") or reason.value)
        parsed[str(test_name)] = (reason, detail)
    return parsed


@dataclass(frozen=True)
class CTestEntry:
    """Normalized view of one test entry from `ctest --show-only=json-v1`."""

    name: str
    command: tuple[str, ...]
    labels: frozenset[str]
    environment: dict[str, str]
    working_directory: str | None
    timeout: float | None
    requires_models: bool


@dataclass(frozen=True)
class Classification:
    """Deterministic lane assignment or physical-hardware-only exclusion."""

    name: str
    lane: SimulatedLane | None
    exclusion_reason: ExclusionReason | None
    detail: str


# Explicit name prefixes/fragments for tests relying on CUDA 12.4+/13.0 device-side
# conditional/device-launch graph nodes (`cudaGraphConditionalHandleCreate`,
# `cudaGraphInstantiateFlagDeviceLaunch`, `cudaGraphDeviceNode_t`).
_CUDA_CONDITIONAL_GRAPH_NAME_MARKERS: tuple[str, ...] = (
    "CUDAServingWindow",
    "ContinuousBatchingCUDAQwen4Exp",
    "CUDADeepSeekV4Counted",
    "CUDA_DeepSeekV4Counted",
    "DeepSeekV4GroupedCompensatedHCMixer",
    "DeepSeekV4PartitionedIndexer",
    "CUDACountedM1",
    "GEMMStageCountedM1",
)

# Explicit name fragments for tests asserting `cudaGraphKernelNodeGetAttribute(...,
# cudaKernelNodeAttributeCooperative, ...) == 1` or cooperative-grid flow sweeps
# on captured CUDA graphs, which PantheonSim v0.2.3 does not yet support.
_CUDA_COOPERATIVE_REFLECTION_NAME_MARKERS: tuple[str, ...] = (
    "DeepSeekV4HopperPostReplay",
    "DeepSeekV4HopperPreSumReplay",
    "DeepSeekV4PostAttentionFlow",
    "DeepSeekV4PostAttentionRowsFlow",
    "DeepSeekV4PreAttentionFlow",
    "DeepSeekV4PreAttentionRowsFlow",
    "DeepSeekV4GeneralPreSumReplay",
    "DeepSeekV4DecodeIngressReplay",
    "DeepSeekV4DecodeOutputReplay",
    "DeepSeekV4HeadIngressReplay",
    "DeepSeekV4NativeAttentionReplay",
    "DeepSeekV4PrefillDecodedKVReplay",
    "CUDAMappedOverlayPrefillHCFFN",
)

# Explicit labels and name fragments for multi-GPU CUDA tests that initialize
# Llaminar's custom-ABI `libllaminar_nccl.so` (`llaminarNcclCompletedProtocolVersion`),
# which cannot be satisfied by PantheonSim's stock `libnccl.so.2` and triggers
# NVIDIA driver integrity error 103 under emulation.
_CUDA_CUSTOM_NCCL_LABELS: frozenset[str] = frozenset({
    "LocalTP",
    "Collective",
})
_CUDA_CUSTOM_NCCL_NAME_MARKERS: tuple[str, ...] = (
    "NCCL",
    "CUDA2VerifierCollective",
    "CUDA2_PooledNativeStorageUnion",
    "CUDANativeCompletedCollective",
    "CapturedCollective",
    "NativeLocalTPContext",
    "TPCanonicalRankOrder",
    "NativeTP2",
    "CapturedTransferChannel_CUDA_CUDA",
    "CapturedEndpointBatch_CUDA_CUDA",
    "CapturedBatch16KiBBoundaries_CUDA_CUDA",
    "CapturedChannelCancellation_CUDA_",
    "CapturedFixedRank",
    "CapturedNativePeerVisibility_CUDA2",
    "CapturedWorkspaceTransfer_CUDA_CUDA",
    "DeviceCountedTransferChannel_CUDA_CUDA",
    "DistributedStochasticSamplerGPU_CUDA2",
    "CUDANativeProgramStackReplay",
    "DeepSeekV4InlineBankSumReplay",
    "DeepSeekV4RootedPromptImagePublication",
    "CUDA_GDNLiveStateColdLayout",
    "CUDA_ImmutableFixedHeadHostDrop",
    "CUDA_PipelineGenerationCommandArrival",
    "AutomaticPlanningNativeContextHandoff",
    "PlanningNativeCollectiveCapturedClockReplay",
    "PlanningNativeGatherCapturedClockReplay",
    "PlanningNativeLocalTP",
    "MTPRequestResetGraphReuse",
    "MTPStreamingPublicationGraphReuse",
    "MoEPipelineRequestLifecycle",
    "MoEPipelineWeightPreparation",
    "PipelineForwardOnly",
    "PipelineHostedInitialWriterReset",
    "PipelineMTPConditionReverse",
    "PipelineMTPStateOwnership",
    "PlanningDirectedPairMatrixReplay",
    "PlanningPhysicalPeerOnlyReplay",
    "StaticExpertProjectionPreparationGPU",
)

# Explicit name fragments for tests requiring physical non-P2P PCIe/NUMA topology
# (virtual 2x H100 profiles expose homogeneous NVLink peer access).
_PHYSICAL_TOPOLOGY_NAME_MARKERS: tuple[str, ...] = (
    "CUDANoPeerGPUExpertBlobTransfer",
)

# Explicit name fragments and labels for tests that spin-wait concurrently between
# a host worker thread and a running GPU kernel over mapped host memory.
_CONCURRENT_HOSTCALL_LABELS: frozenset[str] = frozenset({
    "MappedHost",
    "HostCallbacks",
    "ROCmHostNativeAtomics",
})
_CONCURRENT_HOSTCALL_NAME_MARKERS: tuple[str, ...] = (
    "MappedFollowerMoE",
    "PooledImmutable",
    "TicketAckRace",
    "HostProvider",
    "CachedGraphReplayExecution",
    "OriginalRetainedExecutorTicketOwnership",
)

# Explicit name fragments for ROCm tests that require a physical MI50 (`gfx906`,
# wave64, 60 CUs) via `findQFNMI50ReplayDevice()` / `nativeMI50()` even when not
# carrying an explicit `NativeISA-gfx906` CTest label.
_ROCM_GFX906_NAME_MARKERS: tuple[str, ...] = (
    "ROCmRetainedM1Numerics",
    "ROCmGroupedVerifierWaveAddressReplay",
    "ROCmGroupedHCDownReducePublishDefault",
    "ROCmGroupedHCDownReducePublishOff",
    "ROCmGroupedHCUpQualifiedDefault",
    "ROCmGroupedHCUpShortK",
    "ROCmGroupedHCDownLongK",
    "ROCmRetainedFullGDNUnslothCodebooksReplay",
    "ROCmRetainedPreAttentionGDN",
    "ROCmRetainedQSAQ81Replay",
    "ROCmTieredOverlayMegakernelReplay",
    "MoEGroupedFixedFP16RouterReplay",
    "MoEGroupedRegisterTopKReplay",
)

# Explicit name fragments for ROCm tests that probe the physical Linux `amdgpu`
# kernel driver sysfs (`/sys/module/amdgpu/srcversion` via `AMDGPUModuleIdentity`),
# hardware KFD VRAM capacity (`ClusterInventoryGatherer`), or host NUMA mempolicy
# syscalls unavailable in unprivileged CPU containers running `rocjitsu`.
_ROCM_KERNEL_DRIVER_SYSFS_NAME_MARKERS: tuple[str, ...] = (
    "LocalHotParentFork",
    "FiniteStorage",
    "ImmutableHostLookup",
    "ImmutableLookupWorkerAffinity",
    "ImmutableLookupSubmissionOwnerLifetime",
    "EarlyHostedLookupReplay",
    "HostedLookupPrefillRetirement",
    "HostAdaptiveImmutableLookup",
    "PooledEarlyCurrentCausal",
    "PooledOriginalSource",
    "OriginalPreparedSourceLifecycle",
    "Qwen35MoESingleParticipantNative",
    "ReadAheadCaptured",
    "ClusterAcceleratorInventory",
    "MaximumContextStateAllocation",
    "PlanningMPIService",
    "PlanningMPIExpertSample",
    "PlanningHostDevice",
    "PlanningStreamingBandwidth",
    "CPUJointPaddedPrefillContract",
)

# Explicit name fragments for timing/calibration tests that loop kernel timings
# rather than checking functional correctness.
_TIMING_NAME_MARKERS: tuple[str, ...] = (
    "TimingReplay",
    "StageTiming",
)

# Explicit name fragments for parameterized full-quantization-format or full-tile
# GEMM/LM-head/WMMA/sparse-attention verifier sweeps that exceed the 300s per-test
# CPU ISA emulation budget on free-tier 4-vCPU runners.
_CUDA_SIM_TIME_BUDGET_NAME_MARKERS: tuple[str, ...] = (
    "DeepSeekV4SelectorKeyImageReplay",
)
_ROCM_SIM_TIME_BUDGET_NAME_MARKERS: tuple[str, ...] = (
    "ROCmSelectedLMHead",
    "ROCmWoVerifier",
    "ROCmFFNVerifier",
    "ROCmQKVVerifier",
    "ROCmGDNVerifier",
    "ROCmGroupedWmma",
    "ROCmGroupedPopulation",
    "ROCmDensePrefillInstalledAllFormats",
    "ROCmDensePrefillDirtyReplay",
    "ROCm_QwenSparse",
    "ROCm_Q8Residual",
    "ROCmRouterQ8",
    "ROCmQwen435BMegakernelReplay",
    "AllFormatPartitions",
    "AllFormats",
)

_DEVICES_LABEL_RE = re.compile(r"^(?:CUDA|ROCm)?Devices(\d+)$")


def _extract_properties(raw_test: dict) -> dict[str, object]:
    """Convert CTest JSON-v1 `properties` list into a lookup dictionary."""
    props: dict[str, object] = {}
    for prop in raw_test.get("properties", ()):
        name = prop.get("name")
        if name is not None:
            props[name] = prop.get("value")
    return props


def parse_ctest_inventory(inventory: dict) -> tuple[CTestEntry, ...]:
    """Parse `ctest --show-only=json-v1` JSON into normalized `CTestEntry` records."""
    entries: list[CTestEntry] = []
    for raw in inventory.get("tests", ()):
        name = str(raw["name"])
        command = tuple(str(arg) for arg in raw.get("command", ()))
        props = _extract_properties(raw)
        labels = frozenset(str(lbl) for lbl in (props.get("LABELS") or ()))
        env: dict[str, str] = {}
        for item in props.get("ENVIRONMENT") or ():
            text = str(item)
            if "=" in text:
                k, v = text.split("=", 1)
                env[k] = v
        work_dir = props.get("WORKING_DIRECTORY")
        timeout_raw = props.get("TIMEOUT")
        timeout = float(timeout_raw) if timeout_raw is not None else None
        fixtures_req = set(str(f) for f in (props.get("FIXTURES_REQUIRED") or ()))
        requires_models = (
            "V2_Models" in fixtures_req
            or "RealModel" in labels
            or "FullModel" in labels
            or "GoldenReference" in labels
        )
        entries.append(CTestEntry(
            name=name,
            command=command,
            labels=labels,
            environment=env,
            working_directory=str(work_dir) if work_dir is not None else None,
            timeout=timeout,
            requires_models=requires_models,
        ))
    return tuple(entries)


def infer_required_device_count(entry: CTestEntry) -> int:
    """Infer the required GPU count for a test from CTest labels and name."""
    counts = [1]
    for label in entry.labels:
        match = _DEVICES_LABEL_RE.match(label)
        if match:
            counts.append(int(match.group(1)))
        elif label in {"CUDA2", "ROCm2", "MultiDevice"}:
            counts.append(2)
    if "_MultiDevice" in entry.name or "2GPU" in entry.name or "TP2" in entry.name:
        counts.append(2)
    return max(counts)


def infer_mpi_rank_count(entry: CTestEntry) -> int:
    """Infer the MPI process count (`mpirun -np N` / `-n N`) from a CTest command."""
    cmd = entry.command
    for idx, token in enumerate(cmd[:-1]):
        if token in {"-np", "-n"} and cmd[idx + 1].isdigit():
            return int(cmd[idx + 1])
    return 1


def classify_test(
    entry: CTestEntry,
    *,
    preflight_only: bool = True,
    include_experimental: bool = False,
) -> Classification:
    """Deterministically classify one CTest entry for CPU-hosted GPU simulation."""
    labels = entry.labels
    has_cuda = "CUDA" in labels
    has_rocm = "ROCm" in labels

    if not has_cuda and not has_rocm:
        return Classification(entry.name, None, ExclusionReason.NOT_GPU_TEST,
                              "test has neither CUDA nor ROCm label")

    if "DeviceFree" in labels or "Unit" in labels and "GPU" not in labels and not any(
        lbl.startswith("NativeISA-") for lbl in labels
    ):
        return Classification(entry.name, None, ExclusionReason.DEVICE_FREE_HOST_TEST,
                              "device-free/host test already covered by CPU unit/host shards")

    if preflight_only and "ProductionTestPreflight" not in labels:
        if "Benchmark" in labels or "Performance" in labels or entry.name.startswith("V2_Perf_"):
            return Classification(entry.name, None, ExclusionReason.BENCHMARK_OR_PERF_TIMING,
                                  "performance/timing benchmark requires physical hardware")

    if entry.requires_models:
        return Classification(entry.name, None, ExclusionReason.REQUIRES_REAL_MODEL_FILES,
                              "real-weight parity/serving test requires staged model files")

    if (
        "Benchmark" in labels
        or "Performance" in labels
        or entry.name.startswith("V2_Perf_")
        or (not include_experimental and any(marker in entry.name for marker in _TIMING_NAME_MARKERS))
    ):
        return Classification(entry.name, None, ExclusionReason.BENCHMARK_OR_PERF_TIMING,
                              "functional GPU simulators do not model hardware timings")

    if has_cuda and has_rocm:
        return Classification(entry.name, None, ExclusionReason.MIXED_VENDOR_TOPOLOGY,
                              "mixed CUDA+ROCm topology requires heterogeneous physical runner")

    if not include_experimental:
        if labels & _CONCURRENT_HOSTCALL_LABELS or any(
            marker in entry.name for marker in _CONCURRENT_HOSTCALL_NAME_MARKERS
        ):
            return Classification(
                entry.name, None, ExclusionReason.CONCURRENT_HOST_DEVICE_SPINWAIT,
                "live host/device mapped-memory polling requires physical coherent execution",
            )

    device_count = infer_required_device_count(entry)
    mpi_ranks = infer_mpi_rank_count(entry)

    if has_cuda:
        if not include_experimental and any(
            marker in entry.name for marker in _CUDA_CONDITIONAL_GRAPH_NAME_MARKERS
        ):
            return Classification(
                entry.name, None, ExclusionReason.CUDA_CONDITIONAL_OR_DEVICE_GRAPH_NODE,
                "CUDA 12.4+/13.0 conditional/device-launch graph node is not yet simulated by PantheonSim",
            )
        if not include_experimental and any(
            marker in entry.name for marker in _CUDA_COOPERATIVE_REFLECTION_NAME_MARKERS
        ):
            return Classification(
                entry.name, None, ExclusionReason.CUDA_COOPERATIVE_GRAPH_NODE_REFLECTION,
                "PantheonSim v0.2.3 does not yet populate cudaKernelNodeAttributeCooperative reflection",
            )
        if not include_experimental and any(
            marker in entry.name for marker in _PHYSICAL_TOPOLOGY_NAME_MARKERS
        ):
            return Classification(
                entry.name, None, ExclusionReason.PHYSICAL_TOPOLOGY_NUMA_OR_NO_P2P,
                "requires physical non-P2P PCIe/NUMA topology not represented by virtual NVLink profiles",
            )
        if not include_experimental and mpi_ranks > 1:
            return Classification(
                entry.name, None, ExclusionReason.CUDA_CROSS_PROCESS_IPC,
                f"requires {mpi_ranks} MPI processes sharing CUDA IPC memory across processes (PantheonSim state is process-local)",
            )
        if not include_experimental and any(
            marker in entry.name for marker in _CUDA_SIM_TIME_BUDGET_NAME_MARKERS
        ):
            return Classification(
                entry.name, None, ExclusionReason.SIMULATOR_EMULATION_TIME_BUDGET,
                "exceeds 300s per-test CPU ISA emulation budget on free-tier 4-vCPU runners",
            )
        if device_count > 2:
            return Classification(
                entry.name, None, ExclusionReason.MULTI_GPU_ABOVE_SIM_LIMIT,
                f"requires {device_count} CUDA devices (CPU CI simulation cap is 2)",
            )
        if not include_experimental:
            empirical = load_empirical_exclusions().get(entry.name)
            if empirical is not None:
                return Classification(entry.name, None, empirical[0], empirical[1])
        if device_count == 2:
            if not include_experimental and (
                labels & _CUDA_CUSTOM_NCCL_LABELS
                or any(marker in entry.name for marker in _CUDA_CUSTOM_NCCL_NAME_MARKERS)
            ):
                return Classification(
                    entry.name, None, ExclusionReason.CUDA_CUSTOM_NCCL_PROTOCOL,
                    "requires Llaminar custom libllaminar_nccl.so driver ABI (llaminarNcclCompletedProtocolVersion)",
                )
            return Classification(
                entry.name, SimulatedLane.PANTHEONSIM_CUDA_SM90_2GPU, None,
                "2x simulated NVIDIA H100 (sm_90) via PantheonSim",
            )
        if "NativeISA-sm_90" in labels or "Hopper" in entry.name or "sm_90" in entry.name:
            return Classification(
                entry.name, SimulatedLane.PANTHEONSIM_CUDA_SM90, None,
                "simulated NVIDIA H100 (sm_90/sm_90a) via PantheonSim",
            )
        return Classification(
            entry.name, SimulatedLane.PANTHEONSIM_CUDA_SM86, None,
            "simulated NVIDIA RTX A6000 (sm_86) via PantheonSim",
        )

    # ROCm classification
    if device_count > 1:
        return Classification(
            entry.name, None, ExclusionReason.ROCM_MULTI_GPU_UNSIMULATED,
            f"requires {device_count} ROCm devices (rocjitsu CI lane simulates 1x gfx1100)",
        )
    has_gfx1100 = "NativeISA-gfx1100" in labels or "gfx1100" in labels
    has_gfx906 = (
        "NativeISA-gfx906" in labels
        or "gfx906" in labels
        or any(marker in entry.name for marker in _ROCM_GFX906_NAME_MARKERS)
    )
    if has_gfx906 and not has_gfx1100:
        return Classification(
            entry.name, None, ExclusionReason.ROCM_GFX906_UNSIMULATED,
            "Vega 20 (gfx906/MI50) ISA is not modeled by rocjitsu or PantheonSim",
        )
    if not include_experimental and any(
        marker in entry.name for marker in _ROCM_KERNEL_DRIVER_SYSFS_NAME_MARKERS
    ):
        return Classification(
            entry.name, None, ExclusionReason.ROCM_KERNEL_DRIVER_SYSFS_REQUIRED,
            "requires physical Linux amdgpu kernel sysfs (/sys/module/amdgpu), hardware KFD VRAM, or host NUMA mempolicy",
        )
    if not include_experimental and any(
        marker in entry.name for marker in _ROCM_SIM_TIME_BUDGET_NAME_MARKERS
    ):
        return Classification(
            entry.name, None, ExclusionReason.SIMULATOR_EMULATION_TIME_BUDGET,
            "parameterized full-quantization/WMMA sweep exceeds 300s per-test CPU ISA emulation budget",
        )
    if not include_experimental:
        empirical = load_empirical_exclusions().get(entry.name)
        if empirical is not None:
            return Classification(entry.name, None, empirical[0], empirical[1])
    return Classification(
        entry.name, SimulatedLane.ROCJITSU_ROCM_GFX1100, None,
        "simulated AMD RDNA3 (gfx1100) via rocjitsu",
    )


def partition_sorted(names: tuple[str, ...], shard_index: int, shard_count: int) -> tuple[str, ...]:
    """Deterministically partition unique test names into disjoint balanced slices."""
    if shard_count <= 0 or not (0 <= shard_index < shard_count):
        raise ValueError(f"invalid shard {shard_index}/{shard_count}")
    ordered = sorted(names)
    if len(ordered) != len(set(ordered)):
        raise ValueError("duplicate test names in simulation plan")
    return tuple(ordered[shard_index::shard_count])


def build_simulation_plan(
    entries: tuple[CTestEntry, ...],
    *,
    preflight_only: bool = True,
    include_experimental: bool = False,
) -> dict:
    """Classify an entire CTest inventory into simulated lanes and physical-only exclusions."""
    lanes: dict[str, list[str]] = {lane.value: [] for lane in SimulatedLane}
    exclusions: dict[str, dict[str, str]] = {}
    exclusion_counts: dict[str, int] = {}

    for entry in sorted(entries, key=lambda item: item.name):
        if preflight_only and "ProductionTestPreflight" not in entry.labels:
            continue
        result = classify_test(
            entry,
            preflight_only=preflight_only,
            include_experimental=include_experimental,
        )
        if result.lane is not None:
            lanes[result.lane.value].append(result.name)
        else:
            reason = result.exclusion_reason.value if result.exclusion_reason else "unknown"
            exclusions[result.name] = {"reason": reason, "detail": result.detail}
            exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1

    return {
        "schema": 1,
        "preflight_only": preflight_only,
        "include_experimental": include_experimental,
        "lanes": lanes,
        "lane_counts": {k: len(v) for k, v in lanes.items()},
        "excluded": exclusions,
        "excluded_counts": dict(sorted(exclusion_counts.items())),
    }


def stage_pantheonsim_nccl_overlay(shim_dir: Path, overlay_dir: Path) -> Path:
    """Stage `libllaminar_nccl.so` symlinks pointing at PantheonSim's simulated `libnccl.so`."""
    overlay_dir.mkdir(parents=True, exist_ok=True)
    nccl_candidates = [
        shim_dir / "libnccl.so",
        shim_dir / "libnccl.so.2",
        shim_dir / "lib" / "libnccl.so",
        shim_dir / "lib" / "libnccl.so.2",
    ]
    nccl_target = next((path for path in nccl_candidates if path.exists()), None)
    if nccl_target is not None:
        for alias in ("libllaminar_nccl.so", "libllaminar_nccl.so.2"):
            link = overlay_dir / alias
            if link.exists() or link.is_symlink():
                link.unlink()
            link.symlink_to(nccl_target)
    return overlay_dir


def resolve_rocjitsu_config(rocjitsu_prefix: Path, explicit_config: Path | None = None) -> Path:
    """Locate the `gfx1100` JSON machine configuration shipped in a rocjitsu install."""
    if explicit_config is not None:
        if not explicit_config.is_file():
            raise FileNotFoundError(f"explicit rocjitsu config not found: {explicit_config}")
        return explicit_config
    config_root = rocjitsu_prefix / "share" / "rocjitsu" / "configs"
    if not config_root.is_dir():
        raise FileNotFoundError(f"rocjitsu config directory not found: {config_root}")
    preferred_names = (
        "gfx1100_w7900.json",
        "gfx1100_w7900_kmd.json",
        "gfx1100_rdna3_kmd.json",
        "gfx1100_kmd.json",
        "gfx1100.json",
    )
    for name in preferred_names:
        candidate = config_root / name
        if candidate.is_file():
            return candidate
    matches = sorted(config_root.rglob("*gfx1100*.json"))
    if matches:
        return matches[0]
    available = sorted(p.name for p in config_root.glob("*.json"))
    raise FileNotFoundError(
        f"no gfx1100 rocjitsu config found under {config_root}; available: {available}"
    )


def _detect_system_rocm_lib_dir() -> Path | None:
    """Locate the container/host ROCm runtime library directory, if installed."""
    for candidate in (Path("/opt/rocm-sdk/lib"), Path("/opt/rocm/lib")):
        if (candidate / "libamdhip64.so").exists() or any(candidate.glob("libamdhip64.so.*")):
            return candidate
    return None


def build_simulated_invocation(
    entry: CTestEntry,
    lane: SimulatedLane,
    *,
    base_env: dict[str, str],
    vgpu_bin: str = "vgpu",
    pantheonsim_shim_dir: Path | None = None,
    pantheonsim_overlay_dir: Path | None = None,
    pantheonsim_preload: bool = True,
    enable_race_detector: bool = False,
    rocjitsu_prefix: Path | None = None,
    rocjitsu_config: Path | None = None,
    rocjitsu_runtime_dir: Path | None = None,
    rocjitsu_launch_mode: str = "auto",
    system_rocm_lib_dir: Path | None = None,
    default_omp_threads: int | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Construct the exact command and environment to run one CTest entry under simulation."""
    env = dict(base_env)
    env.update(entry.environment)
    if default_omp_threads is not None and "OMP_NUM_THREADS" not in entry.environment:
        env["OMP_NUM_THREADS"] = str(max(1, default_omp_threads))
    env.setdefault("OMPI_MCA_hwloc_base_binding_policy", "none")
    env.setdefault("OMPI_MCA_hwloc_base_mem_bind_failure_action", "silent")
    env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
    env["LLAMINAR_FORCE_CPU_ONLY_STARTUP"] = "0"

    if lane.vendor == "cuda":
        env["LLAMINAR_SKIP_CUDA_STARTUP"] = "0"
        env["LLAMINAR_SKIP_ROCM_STARTUP"] = "1"
        env["VGPU_GPU"] = lane.pantheonsim_gpu or "nvidia/h100"
        env["VGPU_DEVICE_COUNT"] = str(lane.device_count)
        effective_shim_dir = (
            pantheonsim_shim_dir / "shim"
            if pantheonsim_shim_dir is not None and (pantheonsim_shim_dir / "shim").is_dir()
            else pantheonsim_shim_dir
        )
        ld_parts: list[str] = []
        if pantheonsim_overlay_dir is not None:
            ld_parts.append(str(pantheonsim_overlay_dir))
        if effective_shim_dir is not None:
            env["VGPU_SHIM_DIR"] = str(effective_shim_dir)
            ld_parts.append(str(effective_shim_dir))
            if (effective_shim_dir / "lib").is_dir():
                ld_parts.append(str(effective_shim_dir / "lib"))
        existing_ld = env.get("LD_LIBRARY_PATH", "")
        if existing_ld:
            ld_parts.append(existing_ld)
        if ld_parts:
            env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

        cmd = [vgpu_bin, "run", "--gpu", env["VGPU_GPU"], "--count", str(lane.device_count)]
        if pantheonsim_preload:
            cmd.append("--preload")
        if enable_race_detector:
            env["VGPU_SASS"] = "0"
            env["VGPU_SCHEDULER"] = "adversarial"
            cmd.append("--race")
        cmd.append("--")

        # PantheonSim's `shim/` also contains `libamdhip64.so.*`, which returns
        # `hipErrorInvalidDevice` on `nvidia/*` profiles. Place the real system
        # ROCm library directory ahead of `shim/` for CUDA lanes so dual-backend
        # binaries (`FullDeviceInventory`) observe `hipErrorNoDevice` cleanly.
        rocm_lib_dir = system_rocm_lib_dir or _detect_system_rocm_lib_dir()
        if rocm_lib_dir is not None and effective_shim_dir is not None:
            isolated_ld = [str(rocm_lib_dir), str(effective_shim_dir)]
            if existing_ld:
                isolated_ld.append(existing_ld)
            cmd.extend(["env", f"LD_LIBRARY_PATH={':'.join(isolated_ld)}"])

        cmd.extend(entry.command)
        return cmd, env

    # ROCm via AMD rocjitsu
    if rocjitsu_prefix is None:
        raise ValueError("rocjitsu lane requires --rocjitsu-prefix")
    if rocjitsu_config is None:
        raise ValueError("rocjitsu lane requires a resolved gfx1100 JSON config")

    env["LLAMINAR_SKIP_CUDA_STARTUP"] = "1"
    env["LLAMINAR_SKIP_ROCM_STARTUP"] = "0"
    env["HSA_ENABLE_SDMA"] = "0"
    env["ROCJITSU_CONFIG"] = str(rocjitsu_config)

    rocjitsu_lib_dir = rocjitsu_prefix / "lib"
    ld_parts = [str(rocjitsu_lib_dir)]
    if env.get("LD_LIBRARY_PATH"):
        ld_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    cli_bin = rocjitsu_prefix / "bin" / "rocjitsu"
    use_cli = (
        rocjitsu_launch_mode == "cli"
        or (rocjitsu_launch_mode == "auto" and cli_bin.is_file())
    )
    if use_cli:
        cmd = [
            str(cli_bin),
            "--config", str(rocjitsu_config),
            "--exec-mode", "functional",
            "--gpus-per-node", "1",
        ]
        if enable_race_detector:
            cmd.extend(["--plugin", "race"])
        cmd.append("--")
        cmd.extend(entry.command)
        return cmd, env

    # Direct LD_PRELOAD interposer mode
    interposer = rocjitsu_lib_dir / "librocjitsu.so"
    if rocjitsu_runtime_dir is not None:
        rocjitsu_runtime_dir.mkdir(parents=True, exist_ok=True)
        (rocjitsu_runtime_dir / "config_path").write_text(
            f"{rocjitsu_config}\n", encoding="utf-8"
        )
        env["ROCJITSU_RUNTIME_DIR"] = str(rocjitsu_runtime_dir)
        env["ROCJITSU_INVOCATION_DIR"] = str(rocjitsu_runtime_dir)
    existing_preload = env.get("LD_PRELOAD", "")
    env["LD_PRELOAD"] = (
        f"{interposer}:{existing_preload}" if existing_preload else str(interposer)
    )
    return list(entry.command), env


def load_ctest_inventory(build_dir: Path | None, inventory_json: Path | None) -> dict:
    """Load CTest JSON-v1 either from a file or by querying `ctest --show-only=json-v1`."""
    if inventory_json is not None:
        return json.loads(inventory_json.read_text(encoding="utf-8"))
    if build_dir is None:
        raise ValueError("either --build-dir or --inventory-json is required")
    proc = subprocess.run(
        ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1"],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)


def write_junit_report(output: Path, lane: SimulatedLane, results: list[dict]) -> None:
    """Write standard JUnit XML for simulated GPU test executions."""
    failures = sum(1 for r in results if r["status"] != "passed")
    total_time = sum(float(r.get("duration_s", 0.0)) for r in results)
    suite = ET.Element(
        "testsuite",
        name=f"SimulatedGPU/{lane.value}",
        tests=str(len(results)),
        failures=str(failures),
        errors="0",
        skipped="0",
        time=f"{total_time:.3f}",
    )
    for row in results:
        case = ET.SubElement(
            suite,
            "testcase",
            name=row["name"],
            classname=lane.value,
            status="run",
            time=f"{float(row.get('duration_s', 0.0)):.3f}",
        )
        if row["status"] != "passed":
            failure = ET.SubElement(
                case,
                "failure",
                message=f"exit_code={row['return_code']} ({row['status']})",
            )
            failure.text = row.get("output_tail", "")
    ET.indent(suite)
    ET.ElementTree(suite).write(output, encoding="utf-8", xml_declaration=True)


_HARNESS_ONLY_REUSE_EXACT_PATHS: frozenset[str] = frozenset({
    ".github/workflows/pr-gpu-simulated.yml",
    "scripts/ci/run_simulated_gpu_tests.py",
    "scripts/ci/simulated_gpu_exclusions.json",
    "tests/v2/unit/scripts/test_simulated_gpu_ci.py",
    "README.md",
})
_HARNESS_ONLY_REUSE_PREFIXES: tuple[str, ...] = (
    "docs/",
)


def can_reuse_staged_image_for_changed_paths(changed_paths: list[str] | tuple[str, ...]) -> bool:
    """Return True iff every changed path is outside compiled/runtime image inputs."""
    for raw_path in changed_paths:
        path = raw_path.strip()
        while path.startswith("./"):
            path = path[2:]
        if not path:
            continue
        if path in _HARNESS_ONLY_REUSE_EXACT_PATHS:
            continue
        if any(path.startswith(prefix) for prefix in _HARNESS_ONLY_REUSE_PREFIXES):
            continue
        return False
    return True


def compute_effective_timeout(
    base_timeout: float | None,
    *,
    timeout_scale: float,
    max_test_timeout: float | None,
) -> float:
    """Compute per-test simulation timeout with optional upper bound."""
    raw = max(30.0, (base_timeout if base_timeout is not None else 120.0) * timeout_scale)
    if max_test_timeout is not None and max_test_timeout > 0:
        return min(raw, max_test_timeout)
    return raw


def summarize_latencies(durations: list[float]) -> dict[str, float | int]:
    """Compute nearest-rank latency statistics over a sequence of durations in seconds."""
    if not durations:
        return {"count": 0, "min": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0, "mean": 0.0}
    ordered = sorted(durations)
    n = len(ordered)

    def pct(p: float) -> float:
        idx = max(0, min(n - 1, int((p / 100.0) * n + 0.999999) - 1))
        return round(ordered[idx], 3)

    return {
        "count": n,
        "min": round(ordered[0], 3),
        "p50": pct(50.0),
        "p90": pct(90.0),
        "p95": pct(95.0),
        "max": round(ordered[-1], 3),
        "mean": round(sum(ordered) / n, 3),
    }


_DIAGNOSTIC_MARKERS: tuple[str, ...] = (
    "[  FAILED  ]",
    "Failure",
    "Expected:",
    "Actual:",
    "Value of:",
    "FATAL",
    "ERROR",
    "SKIPPED",
    "Assertion",
    "terminate called",
    "what():",
    "Segmentation fault",
    "Aborted",
    "hipError",
    "cudaError",
    "error 103",
    "integrity checks failed",
    "Cannot read",
    "Exception",
)
_NOISE_SKIP_SUBSTRINGS: tuple[str, ...] = (
    "Primary job  terminated normally",
    "a non-zero exit code. Per user-direction",
    "mpirun detected that one or more processes",
    "Shutdown cleared ",
)


def _build_diagnostic_tail(stdout: str, stderr: str) -> str:
    """Capture GTest/error diagnostics plus stdout/stderr tails without boilerplate drowning them out."""
    out_lines = stdout.splitlines()
    err_lines = stderr.splitlines()
    highlights: list[str] = []
    seen: set[str] = set()
    for line in out_lines + err_lines:
        stripped = line.strip()
        if not stripped or any(noise in stripped for noise in _NOISE_SKIP_SUBSTRINGS):
            continue
        if any(marker.lower() in stripped.lower() for marker in _DIAGNOSTIC_MARKERS):
            if stripped not in seen:
                highlights.append(line)
                seen.add(stripped)
            if len(highlights) >= 25:
                break
    tail_lines: list[str] = []
    for line in out_lines[-25:] + err_lines[-15:]:
        stripped = line.strip()
        if stripped and stripped not in seen:
            tail_lines.append(line)
            seen.add(stripped)
    merged = highlights + tail_lines
    return "\n".join(merged[:60])


def _extract_failure_headline(output_tail: str) -> str:
    """Pick the most informative diagnostic line from a failed test's output tail."""
    lines = [
        line.strip()
        for line in output_tail.splitlines()
        if line.strip() and not any(noise in line for noise in _NOISE_SKIP_SUBSTRINGS)
    ]
    for marker in (
        "Expected:",
        "Actual:",
        "Value of:",
        "FATAL",
        "ERROR",
        "what():",
        "terminate called",
        "error 103",
        "hipError",
        "cudaError",
        "Cannot read",
        "Assertion",
        "Segmentation fault",
        "Aborted",
        "SKIPPED",
        "FAILED",
        "Failure",
        "Exception",
    ):
        for line in lines:
            if marker.lower() in line.lower():
                return line[:200]
    return lines[-1][:200] if lines else "(no output)"


def _select_lane_tests(
    plan: dict,
    lane: SimulatedLane,
    *,
    shard_index: int,
    shard_count: int,
    max_tests: int | None,
    name_regex: str | None,
) -> tuple[str, ...]:
    names = tuple(plan["lanes"].get(lane.value, ()))
    if name_regex:
        compiled = re.compile(name_regex)
        names = tuple(n for n in names if compiled.search(n))
    if shard_count > 1:
        names = partition_sorted(names, shard_index, shard_count)
    if max_tests is not None:
        if max_tests < 0:
            raise ValueError("--max-tests must be non-negative")
        if max_tests > 0:
            names = names[:max_tests]
    return names


def cmd_plan(args: argparse.Namespace) -> int:
    inventory = load_ctest_inventory(args.build_dir, args.inventory_json)
    entries = parse_ctest_inventory(inventory)
    plan = build_simulation_plan(
        entries,
        preflight_only=not args.all_tests,
        include_experimental=args.include_experimental,
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "lane_counts": plan["lane_counts"],
        "excluded_counts": plan["excluded_counts"],
        "total_simulated": sum(plan["lane_counts"].values()),
        "total_excluded": len(plan["excluded"]),
    }, indent=2, sort_keys=True))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    if args.jobs < 1:
        raise ValueError("--jobs must be >= 1")
    lane = SimulatedLane(args.lane)
    inventory = load_ctest_inventory(args.build_dir, args.inventory_json)
    entries = parse_ctest_inventory(inventory)
    entries_by_name = {entry.name: entry for entry in entries}

    if args.plan_json is not None:
        plan = json.loads(args.plan_json.read_text(encoding="utf-8"))
    else:
        plan = build_simulation_plan(
            entries,
            preflight_only=not args.all_tests,
            include_experimental=args.include_experimental,
        )

    selected = _select_lane_tests(
        plan,
        lane,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        max_tests=args.max_tests,
        name_regex=args.name_regex,
    )

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "simulation-plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    pantheonsim_shim_dir: Path | None = None
    pantheonsim_overlay_dir: Path | None = None
    rocjitsu_config: Path | None = None

    if lane.vendor == "cuda":
        shim_env = args.pantheonsim_shim_dir or (
            Path(os.environ["VGPU_SHIM_DIR"]) if os.environ.get("VGPU_SHIM_DIR") else None
        )
        pantheonsim_shim_dir = shim_env
        if pantheonsim_shim_dir is not None and not args.dry_run:
            pantheonsim_overlay_dir = stage_pantheonsim_nccl_overlay(
                pantheonsim_shim_dir, output_dir / "pantheonsim-nccl-overlay"
            )
        if not args.dry_run and shutil.which(args.vgpu_bin) is None:
            raise FileNotFoundError(
                f"PantheonSim CLI {args.vgpu_bin!r} not found on PATH"
            )
    else:
        if args.rocjitsu_prefix is None:
            raise ValueError("--rocjitsu-prefix is required for rocjitsu-rocm-gfx1100")
        if args.dry_run and args.rocjitsu_config is not None:
            rocjitsu_config = args.rocjitsu_config
        elif args.dry_run:
            rocjitsu_config = args.rocjitsu_prefix / "share" / "rocjitsu" / "configs" / "gfx1100_w7900.json"
        else:
            rocjitsu_config = resolve_rocjitsu_config(args.rocjitsu_prefix, args.rocjitsu_config)

    default_omp_threads = (
        max(1, (os.cpu_count() or 2) // args.jobs) if args.jobs > 1 else None
    )
    state_lock = threading.Lock()
    results_by_name: dict[str, dict] = {}
    completed_counter = [0]
    total_selected = len(selected)
    wall_started = time.monotonic()

    def _build_report_payload(rows: list[dict]) -> dict:
        wall_duration_s = round(time.monotonic() - wall_started, 3)
        durations = [float(r.get("duration_s", 0.0)) for r in rows]
        status_counts: dict[str, int] = {}
        for r in rows:
            st = str(r["status"])
            status_counts[st] = status_counts.get(st, 0) + 1
        failed_n = sum(1 for r in rows if r["status"] not in ("passed", "dry_run"))
        slowest_tests = [
            {"name": r["name"], "duration_s": float(r.get("duration_s", 0.0)), "status": r["status"]}
            for r in sorted(rows, key=lambda item: float(item.get("duration_s", 0.0)), reverse=True)[:10]
        ]
        return {
            "schema": 2,
            "lane": lane.value,
            "dry_run": args.dry_run,
            "shard_index": args.shard_index,
            "shard_count": args.shard_count,
            "jobs": args.jobs,
            "selected_count": total_selected,
            "completed_count": len(rows),
            "failed_count": failed_n,
            "passed_count": status_counts.get("passed", 0),
            "status_counts": dict(sorted(status_counts.items())),
            "wall_duration_s": wall_duration_s,
            "cpu_sum_duration_s": round(sum(durations), 3),
            "latency_summary_s": summarize_latencies(durations),
            "slowest_tests": slowest_tests,
            "results": rows,
        }

    def _flush_report_unlocked() -> dict:
        ordered_rows = [results_by_name[k] for k in sorted(results_by_name)]
        payload = _build_report_payload(ordered_rows)
        tmp_path = output_dir / "simulation-report.json.tmp"
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp_path, output_dir / "simulation-report.json")
        return payload

    def _record_result(row: dict, log_line: str | None) -> dict:
        with state_lock:
            results_by_name[row["name"]] = row
            completed_counter[0] += 1
            if log_line is not None:
                print(
                    f"[sim-gpu:{lane.value} {completed_counter[0]}/{total_selected}] {log_line}",
                    flush=True,
                )
            if not args.dry_run and (completed_counter[0] % 5 == 0 or completed_counter[0] == total_selected):
                _flush_report_unlocked()
        return row

    def _run_one(name: str) -> dict:
        entry = entries_by_name[name]
        if not entry.command:
            raise RuntimeError(
                f"CTest entry {name!r} has no resolved command (test executable not built?)"
            )
        scaled_timeout = compute_effective_timeout(
            entry.timeout,
            timeout_scale=args.timeout_scale,
            max_test_timeout=args.max_test_timeout,
        )
        with tempfile.TemporaryDirectory(prefix="llaminar-simgpu-") as tmpdir:
            cmd, env = build_simulated_invocation(
                entry,
                lane,
                base_env=dict(os.environ),
                vgpu_bin=args.vgpu_bin,
                pantheonsim_shim_dir=pantheonsim_shim_dir,
                pantheonsim_overlay_dir=pantheonsim_overlay_dir,
                pantheonsim_preload=not args.no_pantheonsim_preload,
                enable_race_detector=args.race,
                rocjitsu_prefix=args.rocjitsu_prefix,
                rocjitsu_config=rocjitsu_config,
                rocjitsu_runtime_dir=Path(tmpdir) / "rocjitsu-runtime",
                rocjitsu_launch_mode=args.rocjitsu_launch_mode,
                default_omp_threads=default_omp_threads,
            )
            if args.dry_run:
                return _record_result({
                    "name": name,
                    "status": "dry_run",
                    "return_code": 0,
                    "duration_s": 0.0,
                    "timeout_s": scaled_timeout,
                    "command": cmd,
                    "cwd": entry.working_directory,
                }, None)

            started = time.monotonic()
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=entry.working_directory,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=scaled_timeout,
                )
                duration_s = time.monotonic() - started
                stdout_text = proc.stdout or ""
                stderr_text = proc.stderr or ""
                has_gtest_skip = "[  SKIPPED ]" in stdout_text
                if proc.returncode == 0 and not has_gtest_skip:
                    status = "passed"
                elif has_gtest_skip:
                    status = "skipped_disallowed"
                else:
                    status = "failed"
                row = {
                    "name": name,
                    "status": status,
                    "return_code": proc.returncode,
                    "duration_s": round(duration_s, 3),
                    "timeout_s": scaled_timeout,
                    "output_tail": _build_diagnostic_tail(stdout_text, stderr_text),
                }
                return _record_result(
                    row, f"{status.upper()} {name} ({duration_s:.2f}s, rc={proc.returncode})"
                )
            except subprocess.TimeoutExpired as exc:
                duration_s = time.monotonic() - started
                out_text = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                err_text = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                row = {
                    "name": name,
                    "status": "timeout",
                    "return_code": 124,
                    "duration_s": round(duration_s, 3),
                    "timeout_s": scaled_timeout,
                    "output_tail": _build_diagnostic_tail(out_text, err_text),
                }
                return _record_result(
                    row, f"TIMEOUT {name} ({duration_s:.2f}s > {scaled_timeout:.0f}s)"
                )

    try:
        if args.jobs == 1 or len(selected) <= 1 or args.dry_run:
            for name in selected:
                _run_one(name)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(_run_one, selected))
    finally:
        with state_lock:
            report = _flush_report_unlocked()
        if not args.dry_run:
            write_junit_report(output_dir / f"junit-{lane.value}.xml", lane, report["results"])

    return 0 if report["failed_count"] == 0 else 1


def aggregate_simulation_reports(reports: list[dict], plan: dict | None = None) -> dict:
    """Aggregate shard-level simulation reports across all lanes into a single summary."""
    by_lane: dict[str, list[dict]] = {}
    for rep in reports:
        by_lane.setdefault(str(rep["lane"]), []).append(rep)

    lane_counts_plan = (plan or {}).get("lane_counts", {})
    lanes_summary: dict[str, dict] = {}
    all_rows: list[tuple[str, dict]] = []
    failures: list[dict] = []

    for lane_name in sorted(by_lane):
        shards = sorted(by_lane[lane_name], key=lambda item: int(item.get("shard_index", 0)))
        seen_results: dict[str, dict] = {}
        wall_times = [float(s.get("wall_duration_s", 0.0)) for s in shards]
        cpu_sum = 0.0
        for shard in shards:
            for row in shard.get("results", ()):
                seen_results[str(row["name"])] = row
        rows = [seen_results[k] for k in sorted(seen_results)]
        durations = [float(r.get("duration_s", 0.0)) for r in rows]
        cpu_sum = round(sum(durations), 3)
        status_counts: dict[str, int] = {}
        for row in rows:
            st = str(row["status"])
            status_counts[st] = status_counts.get(st, 0) + 1
            all_rows.append((lane_name, row))
            if st not in ("passed", "dry_run"):
                failures.append({
                    "lane": lane_name,
                    "name": row["name"],
                    "status": st,
                    "return_code": row.get("return_code"),
                    "duration_s": float(row.get("duration_s", 0.0)),
                    "headline": _extract_failure_headline(str(row.get("output_tail", ""))),
                })

        expected_shards = max((int(s.get("shard_count", 1)) for s in shards), default=1)
        lanes_summary[lane_name] = {
            "shards_received": len(shards),
            "shards_expected": expected_shards,
            "routed_count": int(lane_counts_plan.get(lane_name, len(rows))),
            "executed_count": len(rows),
            "passed_count": status_counts.get("passed", 0),
            "failed_count": status_counts.get("failed", 0),
            "timeout_count": status_counts.get("timeout", 0),
            "skipped_disallowed_count": status_counts.get("skipped_disallowed", 0),
            "shard_wall_min_s": round(min(wall_times), 3) if wall_times else 0.0,
            "shard_wall_max_s": round(max(wall_times), 3) if wall_times else 0.0,
            "cpu_sum_duration_s": cpu_sum,
            "latency_summary_s": summarize_latencies(durations),
        }

    top_slowest = [
        {
            "lane": lane_name,
            "name": row["name"],
            "duration_s": float(row.get("duration_s", 0.0)),
            "status": row["status"],
        }
        for lane_name, row in sorted(
            all_rows,
            key=lambda item: float(item[1].get("duration_s", 0.0)),
            reverse=True,
        )[:15]
    ]
    failures.sort(key=lambda item: (item["lane"], item["status"], item["name"]))

    return {
        "schema": 1,
        "lanes": lanes_summary,
        "totals": {
            "routed_count": sum(v["routed_count"] for v in lanes_summary.values()),
            "executed_count": sum(v["executed_count"] for v in lanes_summary.values()),
            "passed_count": sum(v["passed_count"] for v in lanes_summary.values()),
            "failed_count": sum(v["failed_count"] for v in lanes_summary.values()),
            "timeout_count": sum(v["timeout_count"] for v in lanes_summary.values()),
            "skipped_disallowed_count": sum(v["skipped_disallowed_count"] for v in lanes_summary.values()),
            "cpu_sum_duration_s": round(sum(v["cpu_sum_duration_s"] for v in lanes_summary.values()), 3),
            "max_shard_wall_s": round(
                max((v["shard_wall_max_s"] for v in lanes_summary.values()), default=0.0), 3
            ),
        },
        "top_slowest": top_slowest,
        "failures": failures,
    }


def format_summary_markdown(summary: dict) -> str:
    """Format an aggregated multi-shard simulation summary as GitHub Markdown."""
    lines = [
        "## Simulated GPU Megakernel CI Summary",
        "",
        "| Lane | Shards | Executed / Routed | Passed | Failed | Timeout | Skipped | Shard Wall (min–max) | Total Test Time | p50 / p95 / max |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lane_name, data in sorted(summary.get("lanes", {}).items()):
        lat = data["latency_summary_s"]
        lines.append(
            f"| `{lane_name}` | {data['shards_received']}/{data['shards_expected']} "
            f"| {data['executed_count']} / {data['routed_count']} "
            f"| {data['passed_count']} | {data['failed_count']} "
            f"| {data['timeout_count']} | {data['skipped_disallowed_count']} "
            f"| {data['shard_wall_min_s']:.1f}s – {data['shard_wall_max_s']:.1f}s "
            f"| {data['cpu_sum_duration_s'] / 60.0:.1f}m "
            f"| {lat['p50']:.1f}s / {lat['p95']:.1f}s / {lat['max']:.1f}s |"
        )
    tot = summary.get("totals", {})
    lines.append(
        f"| **Total** | — | **{tot.get('executed_count', 0)} / {tot.get('routed_count', 0)}** "
        f"| **{tot.get('passed_count', 0)}** | **{tot.get('failed_count', 0)}** "
        f"| **{tot.get('timeout_count', 0)}** | **{tot.get('skipped_disallowed_count', 0)}** "
        f"| max **{tot.get('max_shard_wall_s', 0.0) / 60.0:.1f}m** "
        f"| **{tot.get('cpu_sum_duration_s', 0.0) / 60.0:.1f}m** | — |"
    )

    slowest = summary.get("top_slowest", [])
    if slowest:
        lines.extend(["", "### Slowest Tests", "", "| Lane | Test | Status | Duration |", "|---|---|---|---:|"])
        for row in slowest:
            lines.append(f"| `{row['lane']}` | `{row['name']}` | {row['status']} | {row['duration_s']:.2f}s |")

    failures = summary.get("failures", [])
    if failures:
        lines.extend(["", f"### Non-Passing Tests ({len(failures)})", "", "| Lane | Test | Status | rc | Duration | Diagnostic |", "|---|---|---|---:|---:|---|"])
        for row in failures[:100]:
            diag = str(row.get("headline", "")).replace("|", "\\|")
            lines.append(
                f"| `{row['lane']}` | `{row['name']}` | {row['status']} "
                f"| {row['return_code']} | {row['duration_s']:.2f}s | `{diag}` |"
            )
        if len(failures) > 100:
            lines.append(f"\n_...and {len(failures) - 100} more (see full JSON artifact)._")

    return "\n".join(lines) + "\n"


def cmd_summarize(args: argparse.Namespace) -> int:
    report_paths = sorted(args.reports_dir.rglob("simulation-report.json"))
    if not report_paths:
        raise FileNotFoundError(f"no simulation-report.json files found under {args.reports_dir}")
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in report_paths]
    plan_paths = sorted(args.reports_dir.rglob("simulation-plan.json"))
    plan = json.loads(plan_paths[0].read_text(encoding="utf-8")) if plan_paths else None
    summary = aggregate_simulation_reports(reports, plan=plan)
    md = format_summary_markdown(summary)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--build-dir", type=Path, default=None,
                        help="CMake/CTest build directory (e.g. /src/build_v2_integration)")
    common.add_argument("--inventory-json", type=Path, default=None,
                        help="Pre-captured `ctest --show-only=json-v1` JSON file")
    common.add_argument("--all-tests", action="store_true",
                        help="Classify all CTest entries instead of only ProductionTestPreflight")
    common.add_argument("--include-experimental", action="store_true",
                        help="Include conditional-graph and hostcall-polling tests for simulator bring-up")

    p_plan = sub.add_parser("plan", parents=[common],
                            help="Classify CTest GPU inventory into simulated lanes vs physical-only")
    p_plan.add_argument("--output", type=Path, default=None,
                        help="Optional path to write full simulation-plan.json")
    p_plan.set_defaults(func=cmd_plan)

    p_run = sub.add_parser("run", parents=[common],
                           help="Execute one simulated GPU lane (or shard) and emit JSON + JUnit")
    p_run.add_argument("--lane", required=True, choices=[l.value for l in SimulatedLane])
    p_run.add_argument("--output", type=Path, required=True,
                       help="Directory for simulation-plan.json, simulation-report.json, and JUnit XML")
    p_run.add_argument("--plan-json", type=Path, default=None,
                       help="Reuse a pre-generated simulation-plan.json")
    p_run.add_argument("--shard-index", type=int, default=0)
    p_run.add_argument("--shard-count", type=int, default=1)
    p_run.add_argument("--jobs", type=int, default=1,
                       help="Concurrent test worker processes inside this runner (default: 1)")
    p_run.add_argument("--max-tests", type=int, default=None,
                       help="Cap executed tests per shard (0 or omitted = unlimited)")
    p_run.add_argument("--name-regex", default=None,
                       help="Optional regex filter within the selected lane")
    p_run.add_argument("--timeout-scale", type=float, default=6.0,
                       help="Multiplier applied to CTest TIMEOUT for CPU simulation")
    p_run.add_argument("--max-test-timeout", type=float, default=300.0,
                       help="Upper cap in seconds per individual test (0 = unlimited; default: 300s)")
    p_run.add_argument("--vgpu-bin", default="vgpu",
                       help="PantheonSim CLI binary name or path")
    p_run.add_argument("--pantheonsim-shim-dir", type=Path, default=None,
                       help="Directory containing PantheonSim CUDA/NCCL shim shared libraries")
    p_run.add_argument("--no-pantheonsim-preload", action="store_true",
                       help="Omit `--preload` when invoking `vgpu run`")
    p_run.add_argument("--rocjitsu-prefix", type=Path, default=None,
                       help="Install prefix containing bin/rocjitsu, lib/librocjitsu.so, and share/rocjitsu/")
    p_run.add_argument("--rocjitsu-config", type=Path, default=None,
                       help="Explicit gfx1100 rocjitsu JSON config override")
    p_run.add_argument("--rocjitsu-launch-mode", choices=("auto", "cli", "ld-preload"), default="auto")
    p_run.add_argument("--race", action="store_true",
                       help="Enable PantheonSim adversarial race detector or rocjitsu race plugin")
    p_run.add_argument("--dry-run", action="store_true",
                       help="Resolve commands and write simulation-report.json without executing tests")
    p_run.set_defaults(func=cmd_run)

    p_sum = sub.add_parser("summarize",
                           help="Aggregate shard simulation-report.json files into Markdown and JSON")
    p_sum.add_argument("--reports-dir", type=Path, required=True,
                       help="Root directory containing downloaded shard simulation-report.json files")
    p_sum.add_argument("--json-out", type=Path, default=None,
                       help="Optional path to write full aggregated summary JSON")
    p_sum.add_argument("--markdown-out", type=Path, default=None,
                       help="Optional path to write GitHub Markdown summary table")
    p_sum.set_defaults(func=cmd_summarize)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
