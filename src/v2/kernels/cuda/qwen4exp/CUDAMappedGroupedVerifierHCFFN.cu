/**
 * @file CUDAMappedGroupedVerifierHCFFN.cu
 * @brief Cooperative admission, shard selection, and launcher for M = 1..16 CUDA
 *        TieredOverlay Continuation Grouped Verifier HC+MoE FFN (Region 1).
 */
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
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

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
{
namespace detail
{
    const void *lookupMappedVerifierHCFFNShard1Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNShard2Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNShard3Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNShard4Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNShard5Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNShard6Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNM1Shard1Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNM1Shard2Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNM1Shard3Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNM1Shard4Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNM1Shard5Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNM1Shard6Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupMappedVerifierHCFFNShardFloatEntry() noexcept;
    const void *lookupMappedVerifierHCFFNShardCompatEntry() noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;

    bool isFloatingWeight(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::FP16 ||
               op.encoding == WeightEncoding::BF16 ||
               op.encoding == WeightEncoding::FP32;
    }

    bool isFloatOrQ8Proj(const VerifierProjection &p) noexcept
    {
        return p.isFloating() ||
               (p.encoding == WeightEncoding::NativeQuantised && p.weights.codebook_id == 19u);
    }

    bool validProj(const VerifierProjection &p, int n, int k) noexcept
    {
        return p.validFor(n, k);
    }
} // namespace

MappedGroupedVerifierHCFFNAdmission prepareCUDAMappedGroupedVerifierHCFFN(
    DeviceId device,
    MappedGroupedVerifierHCFFNInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAMappedGroupedVerifierHCFFN requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAMappedGroupedVerifierHCFFNScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.num_experts, inv.top_k,
        inv.routed_intermediate, inv.shared_intermediate, inv.scratch_off);

    const bool hc_up_is_float = isFloatingWeight(inv.hc_up_float) &&
        inv.hc_up_float.n == 4 * inv.hidden && inv.hc_up_float.k == inv.low_rank &&
        inv.hc_up_float.floating_weights != nullptr;
    const bool hc_up_is_quant = !hc_up_is_float &&
        inv.hc_up_weights.valid() && inv.hc_up_weights.n == 4 * inv.hidden && inv.hc_up_weights.k == inv.low_rank;
    const bool direct_descs_ok = inv.runtime_layer != nullptr ||
        (inv.routed_has_floating
            ? (inv.direct_floating_gate_descs && inv.direct_floating_up_descs && inv.direct_floating_down_descs)
            : (inv.direct_gate_descs && inv.direct_up_descs && inv.direct_down_descs));

    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.num_experts <= 0 || inv.top_k <= 0 ||
        inv.routed_intermediate <= 0 || (inv.routed_intermediate % 32) != 0 ||
        (inv.shared_intermediate > 0 && (inv.shared_intermediate % 32) != 0) ||
        !inv.trunk_out || !inv.hc_norm_gain || !inv.hc_normalized_out ||
        !inv.hc_read_logits_out || !inv.hc_mixed_out ||
        !inv.routing_indices_out || !inv.routing_weights_out ||
        !inv.route_partials ||
        !validProj(inv.hc_down, inv.low_rank, 4 * inv.hidden) || !inv.hc_down.output ||
        (!hc_up_is_float && !hc_up_is_quant) ||
        inv.router_weights_alt.encoding == WeightEncoding::Absent ||
        !direct_descs_ok ||
        (!inv.routed_has_floating && (inv.routed_gate_up_k_partitions <= 0 || inv.routed_down_k_partitions <= 0)) ||
        !std::isfinite(inv.hc_eps) || inv.hc_eps <= 0.0f ||
        (inv.dispatch_lane_count > 0u && !inv.dispatch_lanes) ||
        (inv.has_node_local_publish && !inv.node_local_publish.valid()) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAMappedGroupedVerifierHCFFN received invalid operands or scratch");
    }

    if (inv.shared_intermediate > 0 && inv.shared_output != nullptr &&
        (!validProj(inv.shared_gate, inv.shared_intermediate, inv.hidden) ||
         !validProj(inv.shared_up, inv.shared_intermediate, inv.hidden) ||
         !validProj(inv.shared_down, inv.hidden, inv.shared_intermediate)))
    {
        throw std::invalid_argument("CUDAMappedGroupedVerifierHCFFN received invalid shared expert operands");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAMappedGroupedVerifierHCFFN failed to initialize device IQ lookup tables");

    const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
    const bool has_core_float =
        inv.hc_down.isFloating() || hc_up_is_float || inv.routed_has_floating ||
        (has_shared &&
         (inv.shared_gate.isFloating() || inv.shared_up.isFloating() || inv.shared_down.isFloating()));

    const int sh_g_cb = has_shared ? int(inv.shared_gate.weights.codebook_id) : 19;
    const int sh_u_cb = has_shared ? int(inv.shared_up.weights.codebook_id) : 19;
    const int sh_d_cb = has_shared ? int(inv.shared_down.weights.codebook_id) : 19;
    const bool inj_quant = (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
    const int inj_cb = inj_quant ? int(inv.hc_injection_quant.weights.codebook_id) : 19;
    const bool router_quant = (inv.router_weights_alt.encoding == WeightEncoding::NativeQuantised);
    const int router_cb = router_quant ? int(inv.router_weights_alt.quantised.codebook_id) : 19;

    const bool rt_bps1 = (!inv.routed_has_floating) && (inv.routed_down_k_partitions == (inv.routed_intermediate / 32));
    const bool sh_bps1_strict = (!has_shared) || (!inv.shared_down.isFloating() && inv.shared_down.k_partitions == (inv.shared_intermediate / 32));
    const bool sh_bps1 = sh_bps1_strict || (!inv.shared_down.isFloating() && inv.shared_down.weights.codebook_id == 19u);
    const unsigned hd_kb = inv.hc_down.isFloating() ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
    const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) / static_cast<unsigned>(inv.low_rank);
    const bool hc_q8_ok = (!inv.hc_down.isFloating() && inv.hc_down.weights.codebook_id == 19u) &&
        (!hc_up_is_float && inv.hc_up_weights.codebook_id == 19u);
    const bool hc_iq4_ok =
        (!inv.hc_down.isFloating() && (inv.hc_down.weights.codebook_id == 19u || inv.hc_down.weights.codebook_id == 4u)) &&
        (!hc_up_is_float && (inv.hc_up_weights.codebook_id == 19u || inv.hc_up_weights.codebook_id == 4u));
    const bool hc_allwarp_shape_ok =
        (!inj_quant || inj_cb == 19) && !router_quant && (hd_kb >= 8u) && ((inv.low_rank & 15) == 0) &&
        (hd_kb <= hd_slots0 + hd_slots1) && (hardware.sm_count >= 24);
    const bool hc_allwarp_ok = hc_q8_ok && hc_allwarp_shape_ok;
    const bool fast_fp32_gu_ok =
        (inv.routed_intermediate <= 1024) && ((inv.routed_intermediate & 31) == 0) &&
        (!has_shared || (inv.shared_intermediate <= 1024 && (inv.shared_intermediate & 31) == 0 &&
                         inv.shared_intermediate * 2 <= inv.hidden));
    const bool specialized_sched_ok = sh_bps1 && fast_fp32_gu_ok;

    PrefillHCFFNCodebookShard shard = PrefillHCFFNCodebookShard::GeneralCompat;
    const void *entry = nullptr;
    bool uses_m1_kernel = false;
    if (has_core_float)
    {
        const std::uint64_t non_q8_mask = ~(std::uint64_t{1} << 19);
        const bool float_q8_only =
            isFloatOrQ8Proj(inv.hc_down) &&
            (hc_up_is_float || inv.hc_up_weights.codebook_id == 19u) &&
            (!inj_quant || inj_cb == 19) &&
            (!router_quant) &&
            (!has_shared ||
             (isFloatOrQ8Proj(inv.shared_gate) && isFloatOrQ8Proj(inv.shared_up) &&
              isFloatOrQ8Proj(inv.shared_down))) &&
            ((inv.routed_gate_up_codebook_mask & non_q8_mask) == 0u) &&
            ((inv.routed_down_codebook_mask & non_q8_mask) == 0u);
        if (!float_q8_only)
        {
            throw std::invalid_argument(
                "CUDAMappedGroupedVerifierHCFFN FloatMixed requires all matrices to be floating or Q8_0");
        }
        shard = PrefillHCFFNCodebookShard::FloatMixed;
        entry = detail::lookupMappedVerifierHCFFNShardFloatEntry();
    }
    else
    {
        shard = specialized_sched_ok
            ? selectPrefillHCFFNCodebookShard(
                  int(inv.hc_down.weights.codebook_id), int(inv.hc_up_weights.codebook_id),
                  sh_g_cb, sh_u_cb, sh_d_cb,
                  inv.routed_gate_up_codebook_mask, inv.routed_down_codebook_mask,
                  inj_quant, router_quant, router_cb, inj_cb)
            : PrefillHCFFNCodebookShard::GeneralCompat;
        if (shard == PrefillHCFFNCodebookShard::ShardIQ2 && !sh_bps1_strict)
            shard = PrefillHCFFNCodebookShard::GeneralCompat;
        if (shard != PrefillHCFFNCodebookShard::GeneralCompat &&
            shard != PrefillHCFFNCodebookShard::ShardIQd &&
            !hc_allwarp_ok)
        {
            shard = PrefillHCFFNCodebookShard::GeneralCompat;
        }

        const bool hc_m1_ok = hc_allwarp_shape_ok &&
            (hc_q8_ok || (shard == PrefillHCFFNCodebookShard::ShardIQd && hc_iq4_ok));
        if (inv.row_capacity == 1 && shard != PrefillHCFFNCodebookShard::GeneralCompat && hc_m1_ok)
        {
            entry = detail::lookupMappedVerifierHCFFNM1Shard1Entry(shard);
            if (!entry) entry = detail::lookupMappedVerifierHCFFNM1Shard2Entry(shard);
            if (!entry) entry = detail::lookupMappedVerifierHCFFNM1Shard3Entry(shard);
            if (!entry) entry = detail::lookupMappedVerifierHCFFNM1Shard4Entry(shard);
            if (!entry) entry = detail::lookupMappedVerifierHCFFNM1Shard5Entry(shard);
            if (!entry) entry = detail::lookupMappedVerifierHCFFNM1Shard6Entry(shard);
            uses_m1_kernel = (entry != nullptr);
        }
        if (!entry) entry = detail::lookupMappedVerifierHCFFNShard1Entry(shard);
        if (!entry) entry = detail::lookupMappedVerifierHCFFNShard2Entry(shard);
        if (!entry) entry = detail::lookupMappedVerifierHCFFNShard3Entry(shard);
        if (!entry) entry = detail::lookupMappedVerifierHCFFNShard4Entry(shard);
        if (!entry) entry = detail::lookupMappedVerifierHCFFNShard5Entry(shard);
        if (!entry) entry = detail::lookupMappedVerifierHCFFNShard6Entry(shard);
        if (!entry) entry = detail::lookupMappedVerifierHCFFNShardCompatEntry();
    }

    const auto formatCodebookSig = [&]() {
        return "hc=(" + std::to_string(int(inv.hc_down.weights.codebook_id)) + "," +
            std::to_string(int(inv.hc_up_weights.codebook_id)) + ") sh=(" +
            std::to_string(sh_g_cb) + "," + std::to_string(sh_u_cb) + "," +
            std::to_string(sh_d_cb) + ") gu=" +
            llaminar2::kernels::formatCompatHexMask(inv.routed_gate_up_codebook_mask) +
            " dn=" + llaminar2::kernels::formatCompatHexMask(inv.routed_down_codebook_mask);
    };

    if (shard == PrefillHCFFNCodebookShard::GeneralCompat)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN",
            device.toString(),
            formatCodebookSig(),
            "codebook_or_shape",
            "allwarp=" + std::to_string(int(hc_allwarp_ok)) +
                " sched=" + std::to_string(int(specialized_sched_ok)) +
                " rt_bps1=" + std::to_string(int(rt_bps1)) +
                " sh_bps1=" + std::to_string(int(sh_bps1)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_mapped_verifier_hcffn_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"reason", "codebook_or_shape"},
             {"gu_mask", std::to_string(inv.routed_gate_up_codebook_mask)},
             {"dn_mask", std::to_string(inv.routed_down_codebook_mask)}});
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (shard != PrefillHCFFNCodebookShard::GeneralCompat &&
        shard != PrefillHCFFNCodebookShard::FloatMixed &&
        admitted.maximumGrid() <= 32u)
    {
        const auto original_shard = shard;
        const bool original_m1 = uses_m1_kernel;
        const unsigned original_grid = admitted.maximumGrid();
        shard = PrefillHCFFNCodebookShard::GeneralCompat;
        uses_m1_kernel = false;
        entry = detail::lookupMappedVerifierHCFFNShardCompatEntry();
        admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
            device, entry, kThreads, 0u, workspace_generation,
            NativeResidentLaunchPolicy::Cooperative, co_residency);
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDAMappedGroupedVerifierHCFFN",
            device.toString(),
            formatCodebookSig(),
            "low_occupancy_demotion",
            "original_shard=" + std::to_string(static_cast<int>(original_shard)) +
                " m1=" + std::to_string(int(original_m1)) +
                " max_grid=" + std::to_string(original_grid) +
                "<=32 compat_grid=" + std::to_string(admitted.maximumGrid()));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_mapped_verifier_hcffn_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"reason", "low_occupancy_demotion"},
             {"original_shard", std::to_string(static_cast<int>(original_shard))},
             {"original_grid", std::to_string(original_grid)},
             {"gu_mask", std::to_string(inv.routed_gate_up_codebook_mask)},
             {"dn_mask", std::to_string(inv.routed_down_codebook_mask)}});
    }
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAMappedGroupedVerifierHCFFN requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAMappedGroupedVerifierHCFFN requires at least 4 resident CTAs");

    return {inv, admitted, grid, shard, uses_m1_kernel};
}

void launchCUDAMappedGroupedVerifierHCFFN(
    const MappedGroupedVerifierHCFFNAdmission &admission,
    void *stream,
    std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAMappedGroupedVerifierHCFFN received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
