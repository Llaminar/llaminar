#!/usr/bin/env python3
"""Reject unreviewed host-blocking GPU synchronization in production source.

The runtime's normal ordering primitive is an event recorded by the producer
stream and waited on by the consumer stream. A host-blocking stream or device
synchronization is legal only at an explicit ownership boundary such as final
result materialization, loader shutdown, diagnostics, or heterogeneous
collective coordination.

This sanitizer identifies the enclosing caller for every CUDA, HIP, and
Llaminar blocking synchronization call. Approved callers are listed with an
exact expected call count and an architectural category. Consequently, adding
another synchronization to an already-approved function still fails until the
new ownership boundary is reviewed and recorded deliberately.

BLAS library creation/destruction can also synchronize the entire device under
the hood. Only the persistent device context may own those operations; retiring
an expert projection must never acquire an implicit device-wide drain.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import pathlib
import re
import sys
from collections import Counter
from collections.abc import Iterable


SOURCE_SUFFIXES = {".cpp", ".cu", ".cuh", ".h", ".hip", ".hpp", ".inc"}

SYNC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "blas_lifetime",
        re.compile(r"\b(?:cublas|hipblas)(?:Lt)?(?:Create|Destroy)\s*\("),
    ),
    (
        "raw_stream",
        re.compile(r"\b(?:cuda|hip)StreamSynchronize\s*\("),
    ),
    (
        "worker_stream",
        re.compile(r"(?:->|\.)synchronizeStream(?:Checked)?\s*\("),
    ),
    (
        "raw_device",
        re.compile(r"\b(?:cuda|hip)DeviceSynchronize\s*\("),
    ),
    (
        "raw_event",
        re.compile(r"\b(?:cuda|hip)EventSynchronize\s*\("),
    ),
    (
        "worker_event",
        re.compile(r"(?:->|\.)synchronizeEvent(?:Checked)?\s*\("),
    ),
    (
        "backend_event",
        re.compile(r"(?:->|\.)waitForEvent\s*\("),
    ),
    (
        "backend_sync_copy",
        re.compile(
            r"(?:->|\.)(?:deviceToHost|hostToDevice|deviceToDevice)\s*\("
        ),
    ),
    (
        "backend_sync_compute",
        re.compile(
            r"(?:->|\.)(?:"
            r"argmaxF32|"
            r"argmaxF32BatchedRows|"
            r"sampleTopKTopPF32|"
            r"topKF32"
            r")\s*\("
        ),
    ),
    (
        "backend_device",
        re.compile(r"(?:->|\.)synchronize\s*\("),
    ),
    (
        "rank_device",
        re.compile(r"(?:->|\.)synchronizeDevices\s*\("),
    ),
)

CONTROL_NAMES = {
    "catch",
    "for",
    "if",
    "requires",
    "switch",
    "while",
}

# Dedicated diagnostic translation units do not participate in
# production inference. Keeping these path exemptions narrow avoids hundreds
# of caller entries while still preventing runtime code from acquiring a new
# blocking boundary unnoticed.
NON_PRODUCTION_PATH_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("src/v2/utils/CUDAKernelProfiler.cu", "profiler"),
    ("src/v2/utils/ROCmKernelProfiler.hip", "profiler"),
)


@dataclasses.dataclass(frozen=True, order=True)
class CallerKey:
    """Stable identity and primitive kind for one synchronization caller."""

    path: str
    caller: str
    kind: str


@dataclasses.dataclass(frozen=True)
class Allowance:
    """Reviewed synchronization budget for one production caller."""

    path: str
    caller: str
    kind: str
    count: int
    category: str
    reason: str

    @property
    def key(self) -> CallerKey:
        return CallerKey(self.path, self.caller, self.kind)


CATEGORY_REASONS = {
    "device_library_lifecycle": (
        "The persistent device context alone creates and destroys BLAS handles; "
        "projection retirement cannot synchronize unrelated inference streams."
    ),
    "backend_primitive": (
        "Low-level implementation of an explicitly synchronous backend API; "
        "production execution uses its stream/event-aware sibling."
    ),
    "collective_boundary": (
        "Explicit synchronous collective/copy API or communicator lifecycle "
        "boundary; graph-native collectives use stream dependencies."
    ),
    "diagnostic": (
        "Opt-in validation, tracing, profiling, or graph verification which "
        "must observe completed device work."
    ),
    "graph_ownership": (
        "Host ownership transfer for a captured graph resource, fenced by the "
        "exact completion event rather than a device-wide synchronization."
    ),
    "heterogeneous_staging": (
        "Deliberate CPU/GPU or cross-backend staging boundary where host memory "
        "is part of the selected heterogeneous execution policy."
    ),
    "host_archive": (
        "Explicit KV/prefix-cache export, import, or immutable host observation "
        "boundary; this is not live GPU execution state."
    ),
    "host_dispatch": (
        "HIP conditional-graph substitute returning one authenticated immutable "
        "dispatch ticket; mutable generation or controller state remains "
        "device-owned."
    ),
    "host_result": (
        "Public API whose contract is to return a completed value to the host."
    ),
    "lifecycle": (
        "Initialization, reset, loader drain, resource destruction, or final "
        "release boundary outside steady-state graph execution."
    ),
    "setup_certification": (
        "One setup-only exact event completes retained immutable graph metadata "
        "or terminal certification before inference admission."
    ),
}


def reviewed(
    category: str,
    *entries: tuple[str, str, str, int],
) -> tuple[Allowance, ...]:
    """Attach one architectural reason to exact caller/count entries."""

    reason = CATEGORY_REASONS[category]
    return tuple(
        Allowance(
            path=path,
            caller=caller,
            kind=kind,
            count=count,
            category=category,
            reason=reason,
        )
        for path, caller, kind, count in entries
    )


# Keep every group sorted by path, caller, and kind. These are exact reviewed
# ownership boundaries, never performance fallbacks. A new caller or an
# additional wait in an existing caller fails validation.
ALLOWANCES: tuple[Allowance, ...] = (
    *reviewed(
        "device_library_lifecycle",
        ("src/v2/backends/cuda/NvidiaDeviceContext.cu", "NvidiaDeviceContext::cleanupOnWorker", "blas_lifetime", 2),
        ("src/v2/backends/cuda/NvidiaDeviceContext.cu", "NvidiaDeviceContext::initializeOnWorker", "blas_lifetime", 2),
        ("src/v2/backends/rocm/AMDDeviceContext.cpp", "AMDDeviceContext::cleanupOnWorker", "blas_lifetime", 2),
        ("src/v2/backends/rocm/AMDDeviceContext.cpp", "AMDDeviceContext::initializeOnWorker", "blas_lifetime", 2),
    ),
    *reviewed(
        "backend_primitive",
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::argmaxF32", "raw_stream", 1),
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::argmaxF32BatchedRows", "raw_stream", 1),
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::sampleTopKTopPF32", "raw_stream", 1),
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::streamSynchronize", "raw_stream", 1),
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::synchronize", "raw_device", 1),
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::synchronizeStream", "raw_stream", 1),
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::topKF32", "raw_stream", 2),
        ("src/v2/backends/cuda/CUDABackend.cu", "CUDABackend::waitForEvent", "raw_event", 1),
        ("src/v2/backends/cuda/NvidiaDeviceContext.cu", "NvidiaDeviceContext::synchronizeEventChecked", "raw_event", 1),
        ("src/v2/backends/cuda/NvidiaDeviceContext.cu", "NvidiaDeviceContext::synchronizeStreamChecked", "raw_stream", 1),
        ("src/v2/backends/cuda/NvidiaDeviceContext.cu", "NvidiaDeviceContext::synchronizeChecked", "raw_device", 1),
        ("src/v2/backends/rocm/AMDDeviceContext.cpp", "AMDDeviceContext::synchronizeEventChecked", "raw_event", 1),
        ("src/v2/backends/rocm/AMDDeviceContext.cpp", "AMDDeviceContext::synchronizeChecked", "raw_device", 1),
        ("src/v2/backends/rocm/AMDDeviceContext.cpp", "AMDDeviceContext::synchronizeStreamChecked", "raw_stream", 1),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::argmaxF32", "raw_stream", 1),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::argmaxF32BatchedRows", "raw_stream", 1),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::sampleTopKTopPF32", "raw_stream", 1),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::streamSynchronize", "raw_stream", 1),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::synchronize", "raw_device", 1),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::synchronizeStream", "raw_stream", 1),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::topKF32", "raw_stream", 2),
        ("src/v2/backends/rocm/ROCmBackend.cpp", "ROCmBackend::waitForEvent", "raw_event", 1),
        ("src/v2/execution/local_execution/device/DeviceContext.cpp", "CUDADeviceContext::copyToDevice", "backend_sync_copy", 1),
        ("src/v2/execution/local_execution/device/DeviceContext.cpp", "CUDADeviceContext::copyToHost", "backend_sync_copy", 1),
        ("src/v2/execution/local_execution/device/DeviceContext.cpp", "CUDADeviceContext::synchronize", "backend_device", 1),
        ("src/v2/execution/local_execution/device/DeviceContext.cpp", "ROCmDeviceContext::copyToDevice", "backend_sync_copy", 1),
        ("src/v2/execution/local_execution/device/DeviceContext.cpp", "ROCmDeviceContext::copyToHost", "backend_sync_copy", 1),
        ("src/v2/execution/local_execution/device/DeviceContext.cpp", "ROCmDeviceContext::synchronize", "backend_device", 1),
        ("src/v2/kernels/cuda/attention/CUDAFlashAttentionShardImpl.cu.inc", "cudaFlashAttn_synchronize", "raw_device", 1),
        ("src/v2/kernels/cuda/gdn/CUDAGatedDeltaNetKernels.cu", "cudaGDN_stream_synchronize", "raw_stream", 1),
        ("src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel_CUTLASS.cu", "cudaQuantGemm_streamSync", "raw_device", 1),
        ("src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel_CUTLASS.cu", "cudaQuantGemm_streamSync", "raw_stream", 1),
        ("src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip", "rocmGDN_stream_synchronize", "raw_stream", 1),
    ),
    *reviewed(
        "collective_boundary",
        ("src/v2/collective/LocalPPContext.cpp", "HierarchicalPPContext::synchronize", "backend_device", 3),
        ("src/v2/collective/LocalPPContext.cpp", "LocalPPContext::synchronize", "backend_device", 1),
        ("src/v2/collective/LocalPPContext.cpp", "LocalPPContext::synchronizeStream", "worker_stream", 1),
        ("src/v2/collective/LocalTPContext.cpp", "LocalTPContext::synchronize", "backend_device", 1),
        ("src/v2/collective/backends/NCCLBackend.cpp", "NCCLBackend::synchronize", "backend_device", 1),
        ("src/v2/collective/backends/NCCLBackendCUDA.cu", "cudaSynchronizeStream", "raw_stream", 1),
        ("src/v2/collective/backends/RCCLBackend.cpp", "RCCLBackend::synchronize", "backend_device", 1),
        ("src/v2/collective/backends/RCCLBackendHIP.cpp", "hipSynchronizeStream", "raw_stream", 1),
        ("src/v2/collective/backends/RCCLBackendHIP.cpp", "rcclPrimeAndDestroyComm", "raw_stream", 1),
        ("src/v2/collective/backends/ShmemSpinBackend.cpp", "ShmemSpinBackend::synchronize", "backend_device", 1),
        ("src/v2/collective/coordinators/NCCLCoordinator.cu", "NCCLCoordinator::doCopy", "raw_stream", 2),
        ("src/v2/collective/coordinators/NCCLCoordinator.cu", "NCCLCoordinator::doSynchronizeAll", "raw_stream", 1),
        ("src/v2/collective/coordinators/NCCLCoordinator.cu", "NCCLCoordinator::copy", "raw_stream", 1),
        ("src/v2/collective/coordinators/RCCLCoordinator.cpp", "RCCLCoordinator::cleanupOnThread", "raw_stream", 2),
        ("src/v2/collective/coordinators/RCCLCoordinator.cpp", "RCCLCoordinator::copy", "raw_stream", 1),
        ("src/v2/collective/coordinators/RCCLCoordinator.cpp", "RCCLCoordinator::doCopy", "raw_stream", 2),
        ("src/v2/collective/coordinators/RCCLCoordinator.cpp", "RCCLCoordinator::doSynchronizeAll", "raw_stream", 1),
    ),
    *reviewed(
        "diagnostic",
        # Physical and authored-live validation share one compact diagnostic
        # result and its exact producer event. The wrapper adds no second wait.
        ("src/v2/backends/cuda/CUDATensorValidation.cu", "validateObserved", "raw_event", 1),
        ("src/v2/backends/cuda/NvidiaDeviceContext.cu", "NvidiaDeviceContext::debugSynchronize", "raw_device", 1),
        ("src/v2/backends/rocm/AMDDeviceContext.cpp", "AMDDeviceContext::debugSynchronize", "raw_device", 1),
        ("src/v2/backends/rocm/ROCmTensorValidation.cpp", "validateObserved", "raw_event", 1),
        ("src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp", "tracePrefillAssignmentRuntime", "worker_stream", 1),
        ("src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp", "tracePrefillLLEPStatus", "worker_stream", 1),
        ("src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp", "ForwardExecutionEngine::executePrefillWithGraphCache", "worker_event", 1),
        ("src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp", "DeviceGraphCaptureController::executeCapturedReplaySegmentNormal", "worker_stream", 1),
        ("src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp", "DeviceGraphCaptureController::executeCapturedReplaySegmentVerify", "worker_stream", 3),
        ("src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp", "DeviceGraphCaptureController::executeManualReplaySegment", "worker_stream", 3),
        ("src/v2/execution/local_execution/graph/DeviceGraphCaptureController.cpp", "DeviceGraphCaptureController::executeStreamOnlyReplay", "worker_stream", 1),
        ("src/v2/execution/local_execution/graph/DeviceGraphExecutor.cpp", "DeviceGraphExecutor::runStages", "backend_device", 1),
        # Explicit post-graph diagnostics first observe exact live extents,
        # then acquire only selected payload bytes. No observed value feeds
        # inference, and the one wait site belongs solely to this boundary.
        ("src/v2/execution/local_execution/graph/DeviceGraphExecutor.cpp", "DeviceGraphExecutor::acquireGraphSnapshotArenaOnHost", "backend_event", 1),
        ("src/v2/execution/local_execution/graph/StageTimeline.h", "collect", "worker_event", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorTopology.cpp", "DeviceGraphOrchestrator::exportCompletedDeviceMoERebalanceMaintenanceStats", "worker_stream", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorInternal.h", "completeMTPDiagnosticObservation", "backend_event", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorInternal.h", "logMTPGraphReuseBoundaryDiagnostics", "backend_event", 1),
        ("src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel.cpp", "CUDAQuantisedGemmKernel::multiply_fused_tensor_impl", "raw_stream", 2),
        ("src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel.cpp", "CUDAQuantisedGemmKernel::multiply_with_fused_swiglu", "raw_stream", 1),
        ("src/v2/kernels/cuda/gemm/CuBLASGemmKernel.cu", "CuBLASGemmKernel::execute_batched_same_a", "raw_stream", 1),
        ("src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip", "rocmGDN_chunk_forward_batched_kernel_route", "raw_stream", 2),
        ("src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip", "rocmGDN_chunk_forward_effective", "raw_stream", 1),
        ("src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip", "rocmGDN_deinterleave_qkv", "raw_stream", 1),
        ("src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip", "rocmGDN_recurrent_step", "raw_stream", 1),
        ("src/v2/kernels/rocm/gdn/ROCmGatedDeltaNetKernels.hip", "rocmGDN_recurrent_step_effective_row", "raw_stream", 1),
        ("src/v2/kernels/rocm/ops/ROCmEmbeddingKernelT.cpp", "ROCmEmbeddingKernelT::apply_tensor", "raw_stream", 2),
    ),
    *reviewed(
        "graph_ownership",
        ("src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp", "DeviceGraphExecutor::GraphSegmentCache::waitForCaptureStreamFence", "worker_event", 1),
        ("src/v2/execution/local_execution/graph/DeviceGraphExecutor_GraphCapture.cpp", "waitForPublishedCaptureStreamTerminal", "worker_event", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorTopology.cpp", "initializeMoEOverlayEpochExecutionBinding", "backend_event", 1),
    ),
    *reviewed(
        "heterogeneous_staging",
        ("src/v2/collective/LocalTPContext.cpp", "LocalTPContext::allreduceCpuBarrier", "backend_sync_copy", 2),
        ("src/v2/collective/backends/HeterogeneousBackend.cpp", "HeterogeneousBackend::executePartialReduceScatter", "backend_device", 3),
        ("src/v2/collective/backends/HeterogeneousBackend.cpp", "HeterogeneousBackend::executePhase1_IntraDomainReduce", "backend_device", 2),
        ("src/v2/collective/backends/HeterogeneousBackend.cpp", "HeterogeneousBackend::synchronize", "backend_device", 3),
        ("src/v2/collective/backends/HostBackendCUDA.cu", "cudaCopyFromHost", "raw_stream", 1),
        ("src/v2/collective/backends/HostBackendCUDA.cu", "cudaCopyToHost", "raw_stream", 1),
        ("src/v2/collective/backends/HostBackendROCm.cpp", "hipCopyFromHost", "raw_stream", 1),
        ("src/v2/collective/backends/HostBackendROCm.cpp", "hipCopyToHost", "raw_stream", 1),
        ("src/v2/execution/local_execution/coherence/CrossDomainTransfer.cpp", "CrossDomainTransfer::transferCpuToGpuImpl", "backend_sync_copy", 1),
        ("src/v2/execution/local_execution/coherence/CrossDomainTransfer.cpp", "CrossDomainTransfer::transferGpuToCpuImpl", "backend_sync_copy", 1),
        ("src/v2/execution/local_execution/orchestrators/RankOrchestratorForward.cpp", "RankOrchestrator::buildRankStochasticDistributionFromLocalTP", "backend_sync_compute", 1),
        ("src/v2/execution/local_execution/orchestrators/RankOrchestratorMTP.cpp", "RankOrchestrator::buildRankStochasticTargetDistributionsFromLocalTPRows", "backend_sync_compute", 1),
        # Only the explicit cross-vendor/host staging boundary blocks. Local
        # and same-vendor GPU copies acquire/publish exact stream events.
        ("src/v2/transfer/TransferEngine.cpp", "TransferEngine::copyActivation", "backend_sync_copy", 2),
        ("src/v2/transfer/TransferEngine.cpp", "TransferEngine::executeDeviceToHost", "backend_sync_copy", 1),
        ("src/v2/transfer/TransferEngine.cpp", "TransferEngine::executeHostStaged", "backend_sync_copy", 2),
        ("src/v2/transfer/TransferEngine.cpp", "TransferEngine::executeHostToDevice", "backend_sync_copy", 1),
        ("src/v2/utils/MPIStager.cpp", "MPIStager::deviceToHost", "backend_sync_copy", 1),
        ("src/v2/utils/MPIStager.cpp", "MPIStager::hostToDevice", "backend_sync_copy", 1),
    ),
    *reviewed(
        "host_archive",
        ("src/v2/execution/prefix_cache/PrefixStorageBackend.cpp", "PrefixPayloadReadiness::waitOnHost", "backend_event", 1),
        ("src/v2/kernels/cuda/kvcache/CUDAHybridRingKVCache.h", "exportHybridPrefixState", "worker_stream", 1),
        ("src/v2/kernels/cuda/kvcache/CUDAHybridRingKVCache.h", "importHybridPrefixState", "worker_stream", 1),
        ("src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu", "CUDARingKVCache<Precision>::exportLogicalBlock", "raw_stream", 1),
        ("src/v2/kernels/cuda/kvcache/CUDARingKVCacheBase.cpp", "CUDARingKVCacheBase::observeDeviceSequenceState", "raw_device", 1),
        ("src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.cu", "CUDARingKVCacheTQ::exportLogicalBlock", "raw_stream", 1),
        ("src/v2/kernels/rocm/kvcache/ROCmHybridRingKVCache.h", "exportHybridPrefixState", "worker_stream", 1),
        ("src/v2/kernels/rocm/kvcache/ROCmHybridRingKVCache.h", "importHybridPrefixState", "worker_stream", 1),
        ("src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp", "ROCmRingKVCache<Precision>::exportLogicalBlock", "raw_stream", 1),
        ("src/v2/kernels/rocm/kvcache/ROCmRingKVCacheBase.cpp", "ROCmRingKVCacheBase::observeDeviceSequenceState", "raw_device", 1),
        ("src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.hip", "ROCmRingKVCacheTQ::exportLogicalBlock", "raw_stream", 1),
    ),
    *reviewed(
        "host_dispatch",
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorSampling.cpp", "DeviceGraphOrchestrator::observeDeviceGenerationDispatchTicket", "backend_event", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorTopology.cpp", "DeviceGraphOrchestrator::observeDeviceMoERebalanceDispatchTicket", "backend_event", 1),
        # DeepSeek-V4 speculation with CPU experts: the target forward is already cut at
        # the declared CPU boundary, so the host reads the controller row and the selected
        # width once per transaction to pick the next retained graph. All-GPU targets
        # iterate in the device-controlled parent and never call this.
        ("src/v2/models/deepseek4/DeepSeekV4DSparkCUDAGeneration.cpp", "DeepSeekV4DSparkCUDAGeneration::observeTicket", "backend_event", 1),
    ),
    *reviewed(
        "host_result",
        # A window of the GPU serving session is one captured launch. The host waits once for its
        # small report (design_continuous_batching_20261201.md, 10.1), never inside the window.
        ("src/v2/execution/serving/CUDAServingWindowDevice.cpp", "finishWindow", "backend_event", 1),
        # All participant copies/events are enqueued before this terminal-only
        # observation of independent KV positions. The second lexical site is
        # the exceptional-exit RAII fence retaining accepted copy destinations;
        # completed normal observations clear its pending flag. Exact
        # companion body regressions reject either site escaping its terminal ownership.
        # No transaction or prefill dispatcher may wait on these events.
        ("src/v2/execution/local_execution/orchestrators/PipelineDeviceGeneration.cpp", "PipelineDeviceGeneration::finish", "backend_event", 2),
        # One lexical wait site, iterated only over submitted participants after
        # the complete one-shot cohort has launched. Its terminal-copy RAII
        # fence retains host result backing on every false/throw exit; failure
        # to establish this exact event completion is fatal. This is not a
        # model, command, activation, prefill or request-dispatch wait budget.
        ("src/v2/execution/local_execution/orchestrators/PipelineDeviceGeneration.cpp", "PipelineDeviceGeneration::finishForwardOnly", "backend_event", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorDiagnostics.cpp", "DeviceGraphOrchestrator::copyDeviceSpeculativeOutcomesToHostForDiagnostics", "worker_stream", 1),
        # Opt-in hash probe of the model's auxiliary state (hash_model_auxiliary_state, set by tests only). It reads a finished
        # request: the queued copies have to be complete before they are hashed. No serving path asks for it.
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorPrefixCache.cpp", "DeviceGraphOrchestrator::prefixStateProbe", "worker_stream", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorSampling.cpp", "DeviceGraphOrchestrator::finishDeviceResidentGenerationImpl", "backend_event", 1),
        # Rank's private final aggregation re-observes the query-only reader's
        # exact published terminal event after ALL participant result bridges.
        # This never authorizes ticket dispatch, transaction or PLE-stage waits.
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorGeneration.cpp", "DeviceGraphOrchestrator::awaitGroupedRetainedStorageTerminal", "backend_event", 1),
        # Explicit bounded diagnostics first authenticate the ordinary terminal
        # controller, then copy only the populated transaction trace. This one
        # additional terminal wait never belongs to generation or dispatch.
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorSampling.cpp", "DeviceGraphOrchestrator::observeMTPDepthTransactionTraceTerminal", "backend_event", 1),
        # DeepSeek-V4 CUDA DSpark: the one terminal host boundary per decode
        # window, after the device-controlled WHILE parent retired. The first
        # wait reads the fixed controller row and anchor; only an authenticated
        # retirement admits the second, which reads exactly the new response
        # interval [first, last). Nothing inside the window waits on the host.
        ("src/v2/models/deepseek4/DeepSeekV4DSparkCUDAGeneration.cpp", "DeepSeekV4DSparkCUDAGeneration::observeTerminal", "worker_stream", 2),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorMTPShifted.cpp", "DeviceGraphOrchestrator::forwardMTPBatchAndSampleGreedy", "backend_sync_compute", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorMTPShifted.cpp", "DeviceGraphOrchestrator::forwardMTPBatchFromLastDraftAndSampleGreedy", "backend_sync_compute", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorInternal.h", "sampleGreedyCandidateFromTensor", "backend_sync_compute", 2),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorPrefixCache.cpp", "DeviceGraphOrchestrator::sampleGreedyFromAllPositionLogitsOnDeviceRows", "backend_sync_compute", 2),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorSampling.cpp", "DeviceGraphOrchestrator::sampleOnDeviceAtLogicalPosition", "backend_sync_compute", 1),
        ("src/v2/execution/local_execution/orchestrators/LogitsGatherer.cpp", "LogitsGatherer::copyLocalSpanToHost", "backend_sync_copy", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceSampler.cpp", "DeviceSampler::sampleFromLocalInfos", "backend_sync_compute", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceSampler.cpp", "DeviceSampler::sampleGreedyFromLocalInfos", "backend_sync_compute", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceSampler.cpp", "DeviceSampler::sampleGreedyRowsFromLocalInfos", "backend_sync_compute", 1),
        ("src/v2/transfer/TransferEngine.cpp", "TransferEngine::waitForEventWithProxy", "backend_event", 1),
    ),
    *reviewed(
        "lifecycle",
        # One cold exact setup stream retires native frame initialization before
        # its addresses enter captured broadcasts. Replay/reset cannot enter create.
        ("src/v2/collective/DeviceCountedAllGather.cpp", "DeviceCountedAllGather::create", "worker_stream", 1),
        # Startup-only weight upload of the DeepSeek-V4 device vision tower:
        # each bounded host staging region retires before it is reused. Request
        # encoding (encodeIntoBank) orders by events and never synchronizes.
        ("src/v2/kernels/cuda/deepseek4/CUDADeepSeekV4VisionTower.cu", "DeepSeekV4DeviceVisionTower::create", "worker_stream", 1),
        # Sole cold metadata publication event, completed before raw sequence
        # pointers reach independent streams; never a reset/append/capture wait.
        ("src/v2/kernels/KVCacheMetadataInitialization.h", "completeColdKVMetadataInitialization", "backend_event", 1),
        # A graph can complete a command before its independently queued idle
        # service pass retires. Model destruction must join that exact finite
        # pass before freeing its cursor/inbox; no inference caller may join it.
        ("src/v2/transfer/MappedTransferProgressEpoch.cpp", "MappedTransferProgressEpoch::~MappedTransferProgressEpoch", "worker_event", 1),
        ("src/v2/execution/local_execution/engine/ForwardGraphTypes.h", "reset", "worker_stream", 1),
        # The separately retained one-shot PP parents borrow original DGO and
        # communicator resources. Last-owner teardown joins only each accepted
        # not-yet-retired parent's exact published generation terminal event,
        # before destroying those parents. One lexical wait site; no inference
        # dispatcher or healthy replay gains a blocking allowance. Rank calls
        # this private idempotent owner before stage destruction; its destructor
        # repeats only an already-empty retirement. The transport remains alive.
        ("src/v2/execution/local_execution/orchestrators/PipelineDeviceGeneration.cpp", "PipelineDeviceGeneration::retireForwardOnlyBeforeStageRelease", "backend_event", 1),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp", "DeviceGraphOrchestrator::retirePublishedDeviceWorkBeforeArenaRelease", "backend_event", 2),
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorLiveState.cpp", "DeviceGraphOrchestrator::retirePendingPrefixPayloadUses", "backend_event", 1),
        # A standalone hosted prefill has no generation parent to close its
        # storage interval. At request reset only, join the already-owned
        # terminal event before authenticating close and retiring the worker.
        # Native regressions prove inactive/repeated reset adds no extra wait.
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorGeneration.cpp", "DeviceGraphOrchestrator::retireRetainedStorageForRequestReset", "backend_event", 1),
        # Rank request reset and failed-source teardown first join original
        # native producers, then observe THIS reader's terminal frontier before
        # shared-channel retirement/clearing. The reset wrapper delegates here;
        # no hot replay may use this lifecycle-only original-event proof.
        ("src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorGeneration.cpp", "DeviceGraphOrchestrator::prepareGroupedRetainedStorageProducerProof", "backend_event", 1),
        # Metadata initialization/admission can enqueue before runner publication
        # fails. Only failed submission or last setup-owner teardown waits its
        # exact pre-created event. Successful admission/capture/terminal paths
        # and normal setup publication remain nonblocking.
        ("src/v2/execution/qwen4exp/ImmutableLookupExecutionBoundary.cpp", "retireImmutableLookupSubmissionOwner", "backend_event", 1),
        # The pooled root holder similarly drains only failed/last-owner setup
        # before allocation borrowers, tensors and original PMA claims retire.
        # Native phase enqueue, capture preparation and healthy replay never wait.
        ("src/v2/kernels/qwen4exp/PooledImmutableNativeStorage.cpp", "retirePooledNativeSetupOwner", "backend_event", 1),
        ("src/v2/execution/local_execution/orchestrators/RankOrchestratorOverlay.cpp", "RankOrchestrator::synchronizeDevices", "backend_device", 2),
        ("src/v2/execution/local_execution/orchestrators/RankOrchestratorOverlay.cpp", "RankOrchestrator::synchronizeDevices", "rank_device", 1),
        ("src/v2/execution/moe/DeviceMoEOverlayEpochArena.cpp", "DeviceMoEOverlayEpochArena::DeviceMoEOverlayEpochArena", "worker_stream", 1),
        ("src/v2/execution/moe/DeviceMoETransferSlotDirectory.cpp", "DeviceMoETransferSlotDirectory::createImpl", "worker_stream", 1),
        ("src/v2/execution/moe/MoEExpertWeightService.cpp", "finish", "worker_stream", 1),
        ("src/v2/execution/moe/MoEExpertWeightService.cpp", "~ScopedGpuDirectTransferStream", "worker_stream", 2),
        # Cold peer-directory publication owns host inputs until the exact
        # stream finishes. Failed publication drains its pending cold writes
        # before freeing PMA allocations. Ready per-token execution never waits.
        ("src/v2/collective/backends/ROCmPeerPushResources.cpp", "ROCmPeerPushResources::publish", "raw_stream", 1),
        ("src/v2/collective/backends/ROCmPeerPushResources.cpp", "ROCmPeerPushResources::~ROCmPeerPushResources", "raw_stream", 1),
        ("src/v2/collective/backends/CUDAPeerPushResources.cpp", "CUDAPeerPushResources::publish", "raw_stream", 1),
        # A participant tells its peer the address of its receive bank once, while the graph is bound and never during a capture.
        ("src/v2/collective/backends/CUDAPeerPushResources.cpp", "CUDAPeerPushResources::acceptBank", "raw_stream", 1),
        ("src/v2/collective/backends/CUDAPeerPushResources.cpp", "CUDAPeerPushResources::~CUDAPeerPushResources", "raw_stream", 1),
        # Untimed planning observations retain their terminal host destinations,
        # including on failure from any one of the evidence plane copies.
        ("src/v2/planning/PlanningGPUCohortServiceMeasurement.cpp", "PlanningGPUExpertMeasurement::measurePreparedCohort", "backend_sync_copy", 1),
        # Separate teardown edges for a submitted graph and a setup-only upload.
        ("src/v2/execution/moe/MoEOverlayDeviceControllerGraphService.cpp", "MoEOverlayDeviceControllerGraphService::releaseEndpoint", "worker_event", 2),
        ("src/v2/execution/moe/MoEOverlayDeviceServiceTelemetryPublisher.cpp", "MoEOverlayDeviceServiceTelemetryPublisher::releaseEndpoint", "worker_event", 1),
        ("src/v2/execution/moe/MoERuntimeTable.cpp", "retireRuntimeHistogramProducerStreamsLocked", "worker_stream", 1),
        ("src/v2/execution/moe/MoERuntimeTable.cpp", "synchronizeMirror", "worker_stream", 1),
        ("src/v2/execution/moe/MoERuntimeTable.cpp", "copyHostToMirror", "backend_sync_copy", 1),
        ("src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel_CUTLASS.cu", "cudaQuantGemm_uploadRawBytes", "backend_sync_copy", 1),
        # Setup-only primary-plane upload (exact live E8M0 extents), sibling of uploadRawBytes.
        ("src/v2/kernels/cuda/gemm/CUDAQuantisedGemmKernel_CUTLASS.cu", "cudaQuantGemm_uploadPrimaryPlane", "backend_sync_copy", 1),
        ("src/v2/kernels/cuda/gemm/CUDANativeQuantisedGemvShardImpl.cu.inc", "cudaRowMajorWeights_create", "raw_stream", 1),
        ("src/v2/kernels/cuda/kvcache/CUDARingKVCache.cu", "CUDARingKVCache<Precision>::initializeBatchedEntryPointerTables", "backend_sync_copy", 2),
        ("src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.cu", "CUDARingKVCacheTQ::CUDARingKVCacheTQ", "raw_stream", 1),
        ("src/v2/kernels/cuda/kvcache/CUDARingKVCacheTQ.cu", "CUDARingKVCacheTQ::publishBatchedEntryTables", "backend_sync_copy", 3),
        ("src/v2/kernels/rocm/gemm/ROCmQuantisedGemmKernel.cpp", "ROCmQuantisedGemmKernel::ensureWeightsConverted", "raw_stream", 1),
        ("src/v2/kernels/rocm/kvcache/ROCmRingKVCache.cpp", "ROCmRingKVCache<Precision>::initializeBatchedEntryPointerTables", "backend_sync_copy", 2),
        ("src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.hip", "ROCmRingKVCacheTQ::ROCmRingKVCacheTQ", "raw_stream", 1),
        ("src/v2/kernels/rocm/kvcache/ROCmRingKVCacheTQ.hip", "ROCmRingKVCacheTQ::publishBatchedEntryTables", "backend_sync_copy", 3),
        ("src/v2/kernels/rocm/kvcache/ROCmTurboQuantKernels.hip", "hip_tq_upload_rope_freqs", "raw_stream", 1),
        ("src/v2/kernels/rocm/gemm/ROCmWeightPacker.cpp", "MoEBatchPackedWeightsROCm::uploadToDevice", "backend_sync_copy", 1),
        ("src/v2/kernels/KernelFactory.cpp", "KernelFactory::prepareEmbeddingHandleLocal", "backend_sync_copy", 1),
        ("src/v2/loaders/gpu_pipeline/DeviceLoadPipeline.cpp", "workerLoop", "backend_event", 1),
        ("src/v2/loaders/gpu_pipeline/DeviceLoadPipeline.cpp", "DeviceLoadPipeline::processJobs", "worker_stream", 3),
        # Failed startup may have accepted H2D/repack work before its terminal
        # event could be recorded. The final pipeline owner joins exactly those
        # streams before releasing their source slots, events and PMA claims.
        # A successful processJobs already retired them; inference never enters
        # this owner. GPUWeightSourceFailureRetirement proves the exceptional
        # ordering and repeated release, without authorizing hot-path waits.
        ("src/v2/loaders/gpu_pipeline/DeviceLoadPipeline.cpp", "DeviceLoadPipeline::release", "worker_stream", 2),
        ("src/v2/loaders/gpu_pipeline/WeightTranslator.h", "packGpuWeightsForTransfer", "backend_sync_copy", 4),
        ("src/v2/loaders/gpu_pipeline/WeightTranslator.h", "uploadGpuPackedWeights", "backend_sync_copy", 4),
        ("src/v2/loaders/gpu_pipeline/PinnedRingBuffer.cpp", "PinnedRingBuffer::release", "backend_device", 1),
        ("src/v2/loaders/gpu_pipeline/WeightVRAMPool.cpp", "WeightVRAMPool::releaseStaging", "backend_device", 1),
    ),
    *reviewed(
        "setup_certification",
        # Construction must finish cursor initialization before capture; CUDA
        # rejects an uncaptured setup-event dependency inside a retained graph.
        ("src/v2/transfer/MappedTransferProgressEpoch.cpp", "MappedTransferProgressEpoch::materialize", "worker_event", 1),
        ("src/v2/execution/moe/MoEOverlayDeviceControllerGraphService.cpp", "validateAllStaticTerminals", "worker_event", 1),
        # A capture-rejecting exact setup copy must retire its temporary host
        # address vector before publishing the retained immutable table owner.
        # One site belongs to each overload: a private temporary event or the
        # original context-owned cold event held through actual completion.
        # The body regression proves capture exclusion/ownership for both;
        # this is not permission for two waits in either overload.
        ("src/v2/transfer/TransferEngine.cpp", "TransferEngine::initializeWorkspaceMetadata", "backend_event", 2),
        # Bounded counted-frame cold scalar publication has one accepted H2D
        # whose temporary source cannot retire before its exact event completes.
        # Capture rejection and source lifetime are replayed in TransferColdDeviceMetadata.
        ("src/v2/transfer/TransferEngine.cpp", "TransferEngine::initializeDeviceMetadata", "backend_event", 1),
    ),
)


@dataclasses.dataclass(frozen=True)
class Callsite:
    """One detected blocking synchronization call."""

    key: CallerKey
    line: int


_COMMENT_OR_LITERAL_PATTERN = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?(?:\*/|$)"
    r"|\"(?:\\[\s\S]?|[^\"\\])*(?:\"|$)"
    r"|'(?:\\[\s\S]?|[^'\\])*(?:'|$)"
)
_NON_NEWLINE_PATTERN = re.compile(r"[^\n]+")


def _blank_preserving_newlines(match: re.Match[str]) -> str:
    """Replace matched comment/literal characters with spaces, keeping newlines."""

    text = match.group(0)
    if "\n" not in text:
        return " " * len(text)
    return _NON_NEWLINE_PATTERN.sub(lambda span: " " * len(span.group(0)), text)


def strip_comments_and_literals(source: str) -> str:
    """Replace comments and literals with spaces while preserving newlines."""

    return _COMMENT_OR_LITERAL_PATTERN.sub(_blank_preserving_newlines, source)


def matching_braces(source: str) -> dict[int, int]:
    """Return opening-to-closing brace positions for lexically valid scopes."""

    stack: list[int] = []
    matches: dict[int, int] = {}
    for index, char in enumerate(source):
        if char == "{":
            stack.append(index)
        elif char == "}" and stack:
            matches[stack.pop()] = index
    return matches


FUNCTION_PATTERN = re.compile(
    r"""
    (?P<name>
        (?:[A-Za-z_~][A-Za-z0-9_:~<>]*::)?
        (?:operator\s*[^\s(]+|[A-Za-z_~][A-Za-z0-9_~<>]*)
    )
    \s*\(
        [^;{}]*
    \)
    \s*
    (?:
        const\s*
        |noexcept(?:\s*\([^)]*\))?\s*
        |override\s*
        |final\s*
        |->[^{;]+\s*
        |requires[^{;]+\s*
    )*
    \{
    """,
    re.VERBOSE | re.MULTILINE,
)


def function_intervals(source: str) -> list[tuple[int, int, str]]:
    """Discover C++ function bodies sufficiently for stable caller policies."""

    braces = matching_braces(source)
    intervals: list[tuple[int, int, str]] = []
    for match in FUNCTION_PATTERN.finditer(source):
        name_start = match.start("name")
        preceding = source[name_start - 1] if name_start > 0 else ""
        declaration = source[match.start() : match.end()]
        if preceding in {".", ">"} or "[" in declaration:
            # Calls which accept an inline lambda can otherwise resemble a
            # function definition because the lambda contributes the final
            # `() {`. Attribute synchronization in that lambda to the real
            # enclosing method so each allowance names the production caller.
            continue
        name = re.sub(r"\s+", "", match.group("name"))
        short_name = name.rsplit("::", 1)[-1]
        if short_name in CONTROL_NAMES:
            continue
        opening = source.rfind("{", match.start(), match.end())
        closing = braces.get(opening)
        if closing is not None:
            intervals.append((opening, closing, name))
    return intervals


def enclosing_caller(
    intervals: Iterable[tuple[int, int, str]],
    position: int,
) -> str:
    """Return the innermost discovered function containing a callsite."""

    candidates = [
        interval
        for interval in intervals
        if interval[0] < position < interval[1]
    ]
    if not candidates:
        return "<global>"
    return min(candidates, key=lambda interval: interval[1] - interval[0])[2]


def scan_file(repo_root: pathlib.Path, path: pathlib.Path) -> list[Callsite]:
    """Collect blocking synchronization calls from one source file."""

    raw_source = path.read_text(encoding="utf-8", errors="replace")
    if not any(
        token in raw_source
        for token in (
            "StreamSynchronize",
            "cublas",
            "hipblas",
            "DeviceSynchronize",
            "EventSynchronize",
            "synchronizeStream",
            "synchronizeEvent",
            "waitForEvent",
            "deviceToHost",
            "hostToDevice",
            "deviceToDevice",
            "applyLogitPenaltiesF32",
            "argmaxF32",
            "argmaxF32BatchedRows",
            "sampleTopKTopPF32",
            "topKF32",
            "->synchronize(",
            ".synchronize(",
            "->synchronizeDevices(",
            ".synchronizeDevices(",
        )
    ):
        return []
    source = strip_comments_and_literals(raw_source)
    intervals = function_intervals(source)
    line_starts = [0]
    line_starts.extend(
        index + 1 for index, char in enumerate(source) if char == "\n"
    )
    relative_path = path.relative_to(repo_root).as_posix()
    callsites: list[Callsite] = []
    for kind, pattern in SYNC_PATTERNS:
        for match in pattern.finditer(source):
            caller = enclosing_caller(intervals, match.start())
            line = bisect.bisect_right(line_starts, match.start())
            callsites.append(
                Callsite(
                    key=CallerKey(relative_path, caller, kind),
                    line=line,
                )
            )
    return callsites


def exempt_non_production_path(path: str) -> str | None:
    """Return the dedicated non-production category for a path, if any."""

    for prefix, category in NON_PRODUCTION_PATH_CATEGORIES:
        if path == prefix or path.startswith(prefix):
            return category
    return None


def source_files(repo_root: pathlib.Path) -> Iterable[pathlib.Path]:
    """Yield runtime source files in deterministic order."""

    source_root = repo_root / "src" / "v2"
    for path in sorted(source_root.rglob("*")):
        if path.is_file() and path.suffix in SOURCE_SUFFIXES:
            yield path


def validate(
    repo_root: pathlib.Path,
    allowances: tuple[Allowance, ...] | None = None,
) -> list[str]:
    """Validate actual caller budgets against the reviewed allowlist."""

    reviewed_allowances = ALLOWANCES if allowances is None else allowances
    callsites = [
        callsite
        for path in source_files(repo_root)
        for callsite in scan_file(repo_root, path)
        if exempt_non_production_path(callsite.key.path) is None
    ]
    actual = Counter(callsite.key for callsite in callsites)
    expected = {
        allowance.key: allowance for allowance in reviewed_allowances
    }
    failures: list[str] = []

    duplicate_keys = [
        key
        for key, count in Counter(
            allowance.key for allowance in reviewed_allowances
        ).items()
        if count != 1
    ]
    for key in duplicate_keys:
        failures.append(f"duplicate allowance: {key}")

    for key, count in sorted(actual.items()):
        allowance = expected.get(key)
        lines = sorted(
            callsite.line for callsite in callsites if callsite.key == key
        )
        if allowance is None:
            failures.append(
                f"unapproved {key.kind}: {key.path}:{','.join(map(str, lines))} "
                f"in {key.caller} (count={count})"
            )
        elif count != allowance.count:
            failures.append(
                f"sync budget changed for {key.path}::{key.caller} "
                f"[{key.kind}]: expected {allowance.count}, found {count} "
                f"at lines {lines}"
            )

    for key, allowance in sorted(expected.items()):
        if key not in actual:
            failures.append(
                f"stale allowance for {key.path}::{key.caller} "
                f"[{key.kind}] category={allowance.category}"
            )
    return failures


def parse_args() -> argparse.Namespace:
    """Parse the optional repository root used by CTest and local runs."""

    default_root = pathlib.Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=default_root,
        help="Repository root containing src/v2 (default: inferred)",
    )
    return parser.parse_args()


def main() -> int:
    """Run the sanitizer and print actionable caller-level diagnostics."""

    args = parse_args()
    repo_root = args.repo_root.resolve()
    failures = validate(repo_root)
    if failures:
        print("GPU blocking synchronization policy violations:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("GPU blocking synchronization policy: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
