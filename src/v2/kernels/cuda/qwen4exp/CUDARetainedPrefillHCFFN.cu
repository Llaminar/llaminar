/**
 * @file CUDARetainedPrefillHCFFN.cu
 * @brief Cooperative admission, compat-guard instrumentation, and launcher for CUDA Prefill HC+MoE FFN.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCFFN.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

extern "C" bool cudaNativeEmbeddingIQTableView(int ordinal, llaminar2::NativeEmbeddingIQTables *tables);
namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::retained_prefill_hc_ffn
{
namespace detail
{
    const void *lookupPrefillHCFFNShard1Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupPrefillHCFFNShard2Entry(PrefillHCFFNCodebookShard shard, int iqd_sub_mode) noexcept;
    const void *lookupPrefillHCFFNShard3Entry(PrefillHCFFNCodebookShard shard, int iq2_sub_mode) noexcept;
    const void *lookupPrefillHCFFNShard4Entry(PrefillHCFFNCodebookShard shard) noexcept;
    const void *lookupPrefillHCFFNShard5Entry(PrefillHCFFNCodebookShard shard, int iq3s_sub_mode) noexcept;
    const void *lookupPrefillHCFFNShardFloatEntry() noexcept;
    const void *lookupPrefillHCFFNShardCompatEntry() noexcept;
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

    bool isFloatOrQ8OrAbsent(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::Absent ||
               isFloatingWeight(op) ||
               (op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19u);
    }

    bool validOperand(const PrefillMatrixOperand &op, int n, int k, bool allow_floating) noexcept
    {
        if (op.n != n || op.k != k) return false;
        if (op.encoding == WeightEncoding::NativeQuantised)
            return op.quantised.valid() && op.quantised.n == n && op.quantised.k == k;
        if (allow_floating &&
            (op.encoding == WeightEncoding::FP16 || op.encoding == WeightEncoding::BF16 ||
             op.encoding == WeightEncoding::FP32))
            return op.floating_weights != nullptr;
        return false;
    }
} // namespace

PrefillHCFFNAdmission prepareCUDARetainedPrefillHCFFN(
    DeviceId device,
    PrefillHCFFNInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDARetainedPrefillHCFFN requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAPrefillHCFFNScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.num_experts, inv.top_k,
        inv.routed_intermediate, inv.shared_intermediate, inv.scratch_off,
        &inv.overlay_routed_in_partials, inv.routed_has_floating);
    const bool fold_and_combine = (inv.overlay == nullptr);
    const bool direct_descs_ok = inv.runtime_layer != nullptr ||
        (inv.routed_has_floating
            ? (inv.direct_floating_gate_descs && inv.direct_floating_up_descs && inv.direct_floating_down_descs)
            : (inv.direct_gate_descs && inv.direct_up_descs && inv.direct_down_descs));
    if ((fold_and_combine ? (inv.row_capacity <= 1) : (inv.row_capacity <= 0)) ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.num_experts <= 0 || inv.top_k <= 0 ||
        inv.routed_intermediate <= 0 || (inv.routed_intermediate % 32) != 0 ||
        (inv.shared_intermediate > 0 && (inv.shared_intermediate % 32) != 0) ||
        !inv.trunk_out || !inv.hc_norm_gain || !inv.hc_normalized_out ||
        !inv.hc_raw_down_out || !inv.hc_read_logits_out || !inv.hc_mixed_out ||
        !inv.routing_indices_out || !inv.routing_weights_out ||
        !inv.route_partials || (fold_and_combine && !inv.combined_out) ||
        !validOperand(inv.hc_down, inv.low_rank, 4 * inv.hidden, true) ||
        !validOperand(inv.hc_up, 4 * inv.hidden, inv.low_rank, true) ||
        !validOperand(inv.router_weights, inv.num_experts, inv.hidden, true) ||
        !direct_descs_ok ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDARetainedPrefillHCFFN received invalid operands or scratch");
    }
    if (inv.shared_intermediate > 0 &&
        (!inv.shared_output || (fold_and_combine && !inv.shared_gate_inp) ||
         !validOperand(inv.shared_gate, inv.shared_intermediate, inv.hidden, true) ||
         !validOperand(inv.shared_up, inv.shared_intermediate, inv.hidden, true) ||
         !validOperand(inv.shared_down, inv.hidden, inv.shared_intermediate, true)))
    {
        throw std::invalid_argument("CUDARetainedPrefillHCFFN received invalid shared expert operands");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal) ||
        !cudaNativeEmbeddingIQTableView(device.ordinal, &inv.iq_tables))
        throw std::runtime_error("CUDARetainedPrefillHCFFN failed to initialize device IQ lookup tables");

    const bool has_core_float =
        isFloatingWeight(inv.hc_down) || isFloatingWeight(inv.hc_up) ||
        inv.routed_has_floating ||
        (inv.shared_intermediate > 0 &&
         (isFloatingWeight(inv.shared_gate) || isFloatingWeight(inv.shared_up) || isFloatingWeight(inv.shared_down)));

    const int sh_g_cb = inv.shared_intermediate > 0 ? int(inv.shared_gate.quantised.codebook_id) : 19;
    const int sh_u_cb = inv.shared_intermediate > 0 ? int(inv.shared_up.quantised.codebook_id) : 19;
    const int sh_d_cb = inv.shared_intermediate > 0 ? int(inv.shared_down.quantised.codebook_id) : 19;
    const bool inj_quant = (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
    const int inj_cb = inj_quant ? int(inv.hc_injection.quantised.codebook_id) : 19;
    const bool router_quant = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
    const int router_cb = router_quant ? int(inv.router_weights.quantised.codebook_id) : 19;

    PrefillHCFFNCodebookShard shard = PrefillHCFFNCodebookShard::GeneralCompat;
    const void *entry = nullptr;
    if (has_core_float)
    {
        const std::uint64_t non_q8_mask = ~(std::uint64_t{1} << 19);
        const bool float_q8_only =
            isFloatOrQ8OrAbsent(inv.hc_down) && isFloatOrQ8OrAbsent(inv.hc_up) &&
            isFloatOrQ8OrAbsent(inv.hc_injection) && isFloatOrQ8OrAbsent(inv.router_weights) &&
            (inv.shared_intermediate <= 0 ||
             (isFloatOrQ8OrAbsent(inv.shared_gate) && isFloatOrQ8OrAbsent(inv.shared_up) &&
              isFloatOrQ8OrAbsent(inv.shared_down))) &&
            ((inv.routed_gate_up_codebook_mask & non_q8_mask) == 0u) &&
            ((inv.routed_down_codebook_mask & non_q8_mask) == 0u);
        if (float_q8_only)
        {
            shard = PrefillHCFFNCodebookShard::FloatMixed;
            entry = detail::lookupPrefillHCFFNShardFloatEntry();
        }
        else
        {
            shard = PrefillHCFFNCodebookShard::GeneralCompat;
            entry = detail::lookupPrefillHCFFNShardCompatEntry();
        }
    }
    else
    {
        shard = selectPrefillHCFFNCodebookShard(
            int(inv.hc_down.quantised.codebook_id), int(inv.hc_up.quantised.codebook_id),
            sh_g_cb, sh_u_cb, sh_d_cb,
            inv.routed_gate_up_codebook_mask, inv.routed_down_codebook_mask,
            inj_quant, router_quant, router_cb, inj_cb);

        if (shard == PrefillHCFFNCodebookShard::ShardIQc && !inv.routed_gate_up_all_coded)
        {
            entry = detail::lookupPrefillHCFFNShard3Entry(PrefillHCFFNCodebookShard::ShardIQ2, 3);
            if (!entry)
            {
                shard = PrefillHCFFNCodebookShard::GeneralCompat;
                entry = detail::lookupPrefillHCFFNShardCompatEntry();
            }
        }
        else
        {
            int iq2_sub_mode = 3;
            if (shard == PrefillHCFFNCodebookShard::ShardIQ2 && inv.routed_gate_up_all_coded)
            {
                if (inv.routed_gate_up_codebook_mask == (std::uint64_t{1} << 15))
                    iq2_sub_mode = 0;
                else if (inv.routed_gate_up_codebook_mask == (std::uint64_t{1} << 14))
                    iq2_sub_mode = 1;
                else if (inv.routed_gate_up_codebook_mask == ((std::uint64_t{1} << 13) | (std::uint64_t{1} << 15)))
                    iq2_sub_mode = 2;
            }
            const int iqd_sub_mode =
                (shard == PrefillHCFFNCodebookShard::ShardIQd &&
                 inv.routed_gate_up_codebook_mask != (std::uint64_t{1} << 4)) ? 1 : 0;
            const int iq3s_sub_mode =
                (shard == PrefillHCFFNCodebookShard::ShardIQ3S && inv.hc_up.quantised.codebook_id == 19u) ? 1 : 0;
            entry = detail::lookupPrefillHCFFNShard1Entry(shard);
            if (!entry) entry = detail::lookupPrefillHCFFNShard2Entry(shard, iqd_sub_mode);
            if (!entry) entry = detail::lookupPrefillHCFFNShard3Entry(shard, iq2_sub_mode);
            if (!entry) entry = detail::lookupPrefillHCFFNShard4Entry(shard);
            if (!entry) entry = detail::lookupPrefillHCFFNShard5Entry(shard, iq3s_sub_mode);
            if (!entry)
            {
                shard = PrefillHCFFNCodebookShard::GeneralCompat;
                entry = detail::lookupPrefillHCFFNShardCompatEntry();
            }
        }
    }

    if (shard == PrefillHCFFNCodebookShard::GeneralCompat)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDARetainedPrefillHCFFN",
            device.toString(),
            "hc=(" + std::to_string(int(inv.hc_down.quantised.codebook_id)) + "," +
                std::to_string(int(inv.hc_up.quantised.codebook_id)) + ") sh=(" +
                std::to_string(sh_g_cb) + "," + std::to_string(sh_u_cb) + "," +
                std::to_string(sh_d_cb) + ") gu=" +
                llaminar2::kernels::formatCompatHexMask(inv.routed_gate_up_codebook_mask) +
                " dn=" + llaminar2::kernels::formatCompatHexMask(inv.routed_down_codebook_mask));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_prefill_hcffn_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"gu_mask", std::to_string(inv.routed_gate_up_codebook_mask)},
             {"dn_mask", std::to_string(inv.routed_down_codebook_mask)}});
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 16 ? 2u : (hardware.sm_count > 4 ? 2u : 0u));
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDARetainedPrefillHCFFN requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDARetainedPrefillHCFFN requires at least 4 resident CTAs");

    return {inv, admitted, grid, shard};
}

void launchCUDARetainedPrefillHCFFN(
    const PrefillHCFFNAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDARetainedPrefillHCFFN received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::retained_prefill_hc_ffn
