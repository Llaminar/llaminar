/**
 * @file CUDARetainedPrefillGDN.cu
 * @brief Cooperative admission, compat-guard instrumentation, and launcher for CUDA Prefill GDN.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillGDN.h"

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

extern "C" bool cudaNativeEmbeddingIQTableView(int ordinal, llaminar2::NativeEmbeddingIQTables *tables);
namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::retained_prefill_gdn
{
namespace detail
{
    const void *lookupPrefillGDNShard1Entry(PrefillGDNCodebookMode mode, bool skip_hc) noexcept;
    const void *lookupPrefillGDNShard2Entry(PrefillGDNCodebookMode mode, bool skip_hc) noexcept;
    const void *lookupPrefillGDNShard3Entry(PrefillGDNCodebookMode mode, bool skip_hc) noexcept;
    const void *lookupPrefillGDNShardFloatEntry(bool skip_hc) noexcept;
    const void *lookupPrefillGDNShardCompatEntry(bool skip_hc) noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;

    bool isFloatingOrAbsent(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::Absent ||
               op.encoding == WeightEncoding::FP16 ||
               op.encoding == WeightEncoding::BF16 ||
               op.encoding == WeightEncoding::FP32;
    }

    bool isFloatingWeight(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::FP16 ||
               op.encoding == WeightEncoding::BF16 ||
               op.encoding == WeightEncoding::FP32;
    }

    bool isFloatOrQ8OrAbsent(const PrefillMatrixOperand &op) noexcept
    {
        return isFloatingOrAbsent(op) ||
               (op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19u);
    }

    bool validOperand(const PrefillMatrixOperand &op, int n, int k, bool allow_floating) noexcept
    {
        if (op.n != n || op.k != k)
            return false;
        if (op.encoding == WeightEncoding::NativeQuantised)
            return op.quantised.valid() && op.quantised.n == n && op.quantised.k == k;
        if (allow_floating &&
            (op.encoding == WeightEncoding::FP16 ||
             op.encoding == WeightEncoding::BF16 ||
             op.encoding == WeightEncoding::FP32))
            return op.floating_weights != nullptr;
        return false;
    }
} // namespace

PrefillGDNAdmission prepareCUDARetainedPrefillGDN(
    DeviceId device,
    PrefillGDNInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDARetainedPrefillGDN requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const int n_qkv = 2 * inv.n_k_heads * 128 + inv.n_v_heads * 128;
    const int n_z = inv.n_v_heads * 128;
    const std::size_t req_scratch = populateCUDAPrefillGDNScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.n_k_heads, inv.n_v_heads, inv.scratch_off);

    if (inv.row_capacity <= 1 || inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.n_k_heads <= 0 || inv.n_v_heads <= 0 ||
        !inv.trunk_out || !inv.norm_gain || !inv.normalized_out ||
        !inv.raw_down_out || !inv.read_logits_out || !inv.mixed_out ||
        !inv.qkv_out || !inv.z_out || !inv.a_out || !inv.b_out ||
        !inv.conv_weight || !inv.conv_state || !inv.gdn_recurrence_in ||
        !inv.A_log || !inv.dt_bias || !inv.recurrence_state || !inv.attn_output ||
        !inv.ssm_norm_gamma || !inv.attn_proj_out ||
        !std::isfinite(inv.hc_eps) || inv.hc_eps <= 0.0f ||
        !std::isfinite(inv.ssm_norm_eps) || inv.ssm_norm_eps <= 0.0f ||
        !validOperand(inv.hc_down, inv.low_rank, 4 * inv.hidden, true) ||
        !validOperand(inv.hc_up, 4 * inv.hidden, inv.low_rank, true) ||
        !validOperand(inv.w_qkv, n_qkv, inv.hidden, true) ||
        !validOperand(inv.w_z, n_z, inv.hidden, true) ||
        !validOperand(inv.w_a, inv.n_v_heads, inv.hidden, true) ||
        !validOperand(inv.w_b, inv.n_v_heads, inv.hidden, true) ||
        !validOperand(inv.ssm_out, inv.hidden, n_z, true) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDARetainedPrefillGDN received invalid operands or scratch");
    }

    if (!inv.skip_hc_prefix && inv.has_previous_write &&
        (!inv.prev_write_residual || !inv.prev_write_block || !inv.prev_write_gates))
    {
        throw std::invalid_argument("CUDARetainedPrefillGDN missing previous write operands");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal) ||
        !cudaNativeEmbeddingIQTableView(device.ordinal, &inv.iq_tables))
        throw std::runtime_error("CUDARetainedPrefillGDN failed to initialize device IQ lookup tables");

    const bool has_core_float =
        isFloatingWeight(inv.hc_down) || isFloatingWeight(inv.hc_up) ||
        isFloatingWeight(inv.w_qkv) || isFloatingWeight(inv.w_z) || isFloatingWeight(inv.ssm_out);

    const std::uint8_t hc_down_cb = inv.hc_down.quantised.codebook_id;
    const std::uint8_t hc_up_cb = inv.hc_up.quantised.codebook_id;
    const std::uint8_t qkv_cb = inv.w_qkv.quantised.codebook_id;
    const std::uint8_t z_cb = inv.w_z.quantised.codebook_id;
    const std::uint8_t out_cb = inv.ssm_out.quantised.codebook_id;

    PrefillGDNCodebookMode mode = PrefillGDNCodebookMode::GeneralCompat;
    const void *entry = nullptr;
    if (has_core_float)
    {
        const bool float_q8_only =
            isFloatOrQ8OrAbsent(inv.hc_down) && isFloatOrQ8OrAbsent(inv.hc_up) &&
            isFloatOrQ8OrAbsent(inv.injection) && isFloatOrQ8OrAbsent(inv.w_qkv) &&
            isFloatOrQ8OrAbsent(inv.w_z) && isFloatOrQ8OrAbsent(inv.w_a) &&
            isFloatOrQ8OrAbsent(inv.w_b) && isFloatOrQ8OrAbsent(inv.ssm_out);
        if (float_q8_only)
        {
            mode = PrefillGDNCodebookMode::FloatMixed;
            entry = detail::lookupPrefillGDNShardFloatEntry(inv.skip_hc_prefix);
        }
        else
        {
            mode = PrefillGDNCodebookMode::GeneralCompat;
            entry = detail::lookupPrefillGDNShardCompatEntry(inv.skip_hc_prefix);
        }
    }
    else
    {
        const bool inj_fast = isFloatingOrAbsent(inv.injection) ||
            (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection.quantised.codebook_id == 19u);
        const bool a_fast = isFloatingOrAbsent(inv.w_a) ||
            (inv.w_a.encoding == WeightEncoding::NativeQuantised &&
             (inv.w_a.quantised.codebook_id == 19u || inv.w_a.quantised.codebook_id == qkv_cb));
        const bool b_fast = isFloatingOrAbsent(inv.w_b) ||
            (inv.w_b.encoding == WeightEncoding::NativeQuantised &&
             (inv.w_b.quantised.codebook_id == 19u || inv.w_b.quantised.codebook_id == qkv_cb));

        mode = selectPrefillGDNCodebookMode(
            hc_down_cb, hc_up_cb, qkv_cb, z_cb, out_cb, inj_fast && a_fast && b_fast);

        entry = detail::lookupPrefillGDNShard1Entry(mode, inv.skip_hc_prefix);
        if (!entry)
            entry = detail::lookupPrefillGDNShard2Entry(mode, inv.skip_hc_prefix);
        if (!entry)
            entry = detail::lookupPrefillGDNShard3Entry(mode, inv.skip_hc_prefix);
        if (!entry)
            entry = detail::lookupPrefillGDNShardCompatEntry(inv.skip_hc_prefix);
    }

    if (isPrefillGDNCompatCodebookMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDARetainedPrefillGDN",
            device.toString(),
            "hc=(" + std::to_string(int(hc_down_cb)) + "," + std::to_string(int(hc_up_cb)) +
                ") qkv=" + std::to_string(int(qkv_cb)) + " z=" + std::to_string(int(z_cb)) +
                " ssm_out=" + std::to_string(int(out_cb)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_prefill_gdn_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"qkv_cb", std::to_string(qkv_cb)}, {"z_cb", std::to_string(z_cb)},
             {"out_cb", std::to_string(out_cb)}});
    }

    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 16 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);

    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDARetainedPrefillGDN requires zero register spills");

    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDARetainedPrefillGDN requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDARetainedPrefillGDN(
    const PrefillGDNAdmission &admission,
    void *stream,
    std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
    {
        throw std::invalid_argument("CUDARetainedPrefillGDN received invalid stream, grid, or workspace generation");
    }
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::retained_prefill_gdn
