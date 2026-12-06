/**
 * @file CUDAGroupedVerifierHCFFN.cu
 * @brief Cooperative admission, compat-guard instrumentation, and launcher for M = 1..16 CUDA Grouped Verifier HC+MoE FFN.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::grouped_verifier_hc_ffn
{
namespace detail
{
    const void *lookupVerifierHCFFNShard1Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupVerifierHCFFNShard2Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupVerifierHCFFNShard3Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupVerifierHCFFNShard4Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupVerifierHCFFNShardCompatEntry() noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;

    bool validProj(const VerifierProjection &p, int n, int k) noexcept
    {
        return p.weights.valid() && p.weights.n == n && p.weights.k == k &&
               p.k_partitions > 0 && p.blocks_per_partition > 0;
    }
} // namespace

GroupedVerifierHCFFNAdmission prepareCUDAGroupedVerifierHCFFN(
    DeviceId device,
    GroupedVerifierHCFFNInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierHCFFN requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAGroupedVerifierHCFFNScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.num_experts, inv.top_k,
        inv.routed_intermediate, inv.shared_intermediate, inv.scratch_off);

    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.num_experts <= 0 || inv.top_k <= 0 ||
        inv.routed_intermediate <= 0 || (inv.routed_intermediate % 32) != 0 ||
        (inv.shared_intermediate > 0 && (inv.shared_intermediate % 32) != 0) ||
        !inv.trunk_out || !inv.hc_norm_gain || !inv.hc_normalized_out ||
        !inv.hc_read_logits_out || !inv.hc_mixed_out ||
        !inv.routing_indices_out || !inv.routing_weights_out ||
        !inv.route_partials || !inv.combined_out ||
        !validProj(inv.hc_down, inv.low_rank, 4 * inv.hidden) || !inv.hc_down.output ||
        !inv.hc_up_weights.valid() || inv.hc_up_weights.n != 4 * inv.hidden || inv.hc_up_weights.k != inv.low_rank ||
        (!inv.router_weights_fp16 && inv.router_weights_alt.encoding == WeightEncoding::Absent) ||
        (!inv.runtime_layer && (!inv.direct_gate_descs || !inv.direct_up_descs || !inv.direct_down_descs)) ||
        inv.routed_gate_up_k_partitions <= 0 || inv.routed_down_k_partitions <= 0 ||
        !std::isfinite(inv.hc_eps) || inv.hc_eps <= 0.0f ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierHCFFN received invalid operands or scratch");
    }

    if (inv.shared_intermediate > 0 &&
        (!inv.shared_output || !inv.shared_gate_inp ||
         !validProj(inv.shared_gate, inv.shared_intermediate, inv.hidden) ||
         !validProj(inv.shared_up, inv.shared_intermediate, inv.hidden) ||
         !validProj(inv.shared_down, inv.hidden, inv.shared_intermediate)))
    {
        throw std::invalid_argument("CUDAGroupedVerifierHCFFN received invalid shared expert operands");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierHCFFN failed to initialize device IQ lookup tables");

    const int sh_g_cb = inv.shared_intermediate > 0 ? int(inv.shared_gate.weights.codebook_id) : 19;
    const int sh_u_cb = inv.shared_intermediate > 0 ? int(inv.shared_up.weights.codebook_id) : 19;
    const int sh_d_cb = inv.shared_intermediate > 0 ? int(inv.shared_down.weights.codebook_id) : 19;
    const bool inj_quant = (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
    const int inj_cb = inj_quant ? int(inv.hc_injection_quant.weights.codebook_id) : 19;
    const bool router_quant = (!inv.router_weights_fp16 && inv.router_weights_alt.encoding == WeightEncoding::NativeQuantised);
    const int router_cb = router_quant ? int(inv.router_weights_alt.quantised.codebook_id) : 19;

    const PrefillHCFFNCodebookShard shard = selectPrefillHCFFNCodebookShard(
        int(inv.hc_down.weights.codebook_id), int(inv.hc_up_weights.codebook_id),
        sh_g_cb, sh_u_cb, sh_d_cb,
        inv.routed_gate_up_codebook_mask, inv.routed_down_codebook_mask,
        inj_quant, router_quant, router_cb, inj_cb);

    const void *entry = detail::lookupVerifierHCFFNShard1Entry(shard);
    if (!entry) entry = detail::lookupVerifierHCFFNShard2Entry(shard);
    if (!entry) entry = detail::lookupVerifierHCFFNShard3Entry(shard);
    if (!entry) entry = detail::lookupVerifierHCFFNShard4Entry(shard);
    if (!entry) entry = detail::lookupVerifierHCFFNShardCompatEntry();

    if (shard == PrefillHCFFNCodebookShard::GeneralCompat)
    {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed))
        {
            LOG_WARN("[CUDAGroupedVerifierHCFFN] Dispatching guarded GeneralCompat shard for "
                     << "hc=(" << int(inv.hc_down.weights.codebook_id) << "," << int(inv.hc_up_weights.codebook_id)
                     << ") sh=(" << sh_g_cb << "," << sh_u_cb << "," << sh_d_cb
                     << ") gu_mask=0x" << std::hex << inv.routed_gate_up_codebook_mask
                     << " dn_mask=0x" << inv.routed_down_codebook_mask << std::dec);
        }
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_hcffn_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"gu_mask", std::to_string(inv.routed_gate_up_codebook_mask)},
             {"dn_mask", std::to_string(inv.routed_down_codebook_mask)}});
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 16 ? 8u : (hardware.sm_count > 4 ? 4u : (hardware.sm_count > 2 ? 2u : 0u)));
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierHCFFN requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierHCFFN requires at least 4 resident CTAs");

    return {inv, admitted, grid, shard};
}

void launchCUDAGroupedVerifierHCFFN(
    const GroupedVerifierHCFFNAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierHCFFN received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn
