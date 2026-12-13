/**
 * @file ROCmRetainedPrefillGDN.hip
 * @brief Host admission and launch dispatcher for the persistent cooperative ROCm
 *        Pre-Attention Full GDN Prefill megakernel.
 *
 * Kernel specializations are compiled in isolated parallel shards:
 *   - ROCmRetainedPrefillGDNShardQ8.hip    : 3-CTA/CU Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardQ6.hip    : 3-CTA/CU Q6_K + Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardQ6Out.hip : 3-CTA/CU Q6_K/Q8_0 + Q6_K out fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardQ5.hip    : 3-CTA/CU Q5_K + Q8_0/Q5_K out fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardQ65.hip   : 3-CTA/CU Q6_K + Q5_K out fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardQ4.hip    : 3-CTA/CU Q4_K + Q8_0/Q4_K out fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardGen.hip   : Guarded all-19-codebook compat path (0B spills)
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNLayout.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <atomic>
#include <string>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_prefill_gdn
{
namespace
{
    bool isSupportedQuantised(const PrefillProjectionOperand &op) noexcept
    {
        if (op.encoding != WeightEncoding::NativeQuantised || !op.quantised.payload || !op.quantised.scales)
            return false;
        const int cb = op.quantised.codebook_id;
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 ||
               cb == kNativeQuantisedIQ4XSSourceScaleCodebook ||
               cb == kNativeQuantisedMXFP4Codebook ||
               cb == kNativeQuantisedQ2_0Codebook;
    }

    const void *resolveGDNKernelFn(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept
    {
        switch (mode)
        {
        case PrefillGDNCodebookMode::Q8Only: return detail::getGDNKernelFnQ8(short_chunk, skip_hc);
        case PrefillGDNCodebookMode::Q6_Q8:  return detail::getGDNKernelFnQ6(short_chunk, skip_hc);
        case PrefillGDNCodebookMode::Q6_Q6:
        case PrefillGDNCodebookMode::Q8_Q6:
        case PrefillGDNCodebookMode::Q8Q6_Q8: return detail::getGDNKernelFnQ6Out(mode, short_chunk, skip_hc);
        case PrefillGDNCodebookMode::Q5_Q8:
        case PrefillGDNCodebookMode::Q5_Q5:  return detail::getGDNKernelFnQ5(mode, short_chunk, skip_hc);
        case PrefillGDNCodebookMode::Q6_Q5:
        case PrefillGDNCodebookMode::Q5Q6_Q8:
        case PrefillGDNCodebookMode::Q5Q6_Q5: return detail::getGDNKernelFnQ65(mode, short_chunk, skip_hc);
        case PrefillGDNCodebookMode::Q4_Q8:
        case PrefillGDNCodebookMode::Q4_Q4:  return detail::getGDNKernelFnQ4(mode, short_chunk, skip_hc);
        case PrefillGDNCodebookMode::GeneralCompat:
        default:                             return detail::getGDNKernelFnGen(short_chunk, skip_hc);
        }
    }
} // namespace

std::size_t retainedROCmPrefillGDNScratchBytes(
    int row_capacity, int hidden, int low_rank, int n_k_heads, int n_v_heads) noexcept
{
    return computeScratchLayout(row_capacity, hidden, low_rank, n_k_heads, n_v_heads).total_bytes;
}

hipError_t prepareROCmRetainedPrefillGDN(
    const PrefillGDNInvocation &invocation,
    int device,
    PrefillGDNAdmission &admission,
    bool reserve_coresidency)
{
    if (device < 0 || invocation.row_capacity <= 1 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.low_rank <= 0 || (invocation.low_rank % 32) != 0 ||
        invocation.n_k_heads <= 0 || invocation.n_v_heads <= 0 ||
        (invocation.w_qkv.n != 2 * invocation.n_k_heads * 128 + invocation.n_v_heads * 128) ||
        (invocation.w_z.n != invocation.n_v_heads * 128) ||
        !invocation.trunk_out || !invocation.norm_gain || !invocation.normalized_out ||
        !invocation.read_logits_out || !invocation.mixed_out ||
        !invocation.qkv_out || !invocation.z_out || !invocation.a_out || !invocation.b_out ||
        !invocation.conv_weight || !invocation.conv_state || !invocation.gdn_recurrence_in ||
        !invocation.A_log || !invocation.dt_bias || !invocation.recurrence_state ||
        !invocation.attn_output || !invocation.ssm_norm_gamma || !invocation.attn_proj_out ||
        !invocation.scratch)
    {
        return hipErrorInvalidValue;
    }
    if (!invocation.skip_hc_prefix && invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
    {
        return hipErrorInvalidValue;
    }
    if (!isSupportedQuantised(invocation.hc_down) || !isSupportedQuantised(invocation.hc_up) ||
        !isSupportedQuantised(invocation.w_qkv) || !isSupportedQuantised(invocation.w_z) ||
        !isSupportedQuantised(invocation.ssm_out))
    {
        return hipErrorInvalidValue;
    }
    const std::size_t required = retainedROCmPrefillGDNScratchBytes(
        invocation.row_capacity, invocation.hidden, invocation.low_rank,
        invocation.n_k_heads, invocation.n_v_heads);
    if (invocation.scratch_bytes < required)
        return hipErrorInvalidValue;

    const auto fitsU32 = [](std::size_t a, std::size_t b) noexcept {
        return a <= (static_cast<std::size_t>(0xFFFFFFFFu) / (b ? b : 1u));
    };
    const std::size_t uH = static_cast<std::size_t>(invocation.hidden);
    const std::size_t uR = static_cast<std::size_t>(invocation.low_rank);
    const std::size_t uM = static_cast<std::size_t>(invocation.row_capacity);
    if (!fitsU32(uM, 4u * uH) || !fitsU32(4u * uH, uR) ||
        !fitsU32(static_cast<std::size_t>(invocation.w_qkv.n), uH) ||
        !fitsU32(static_cast<std::size_t>(invocation.w_z.n), uH))
        return hipErrorInvalidValue;

    const bool is_q8_all =
        (invocation.w_qkv.quantised.codebook_id == 19u &&
         invocation.w_z.quantised.codebook_id == 19u &&
         invocation.ssm_out.quantised.codebook_id == 19u);
    const auto isFastSmallMat = [is_q8_all](const PrefillProjectionOperand &op) noexcept {
        return op.encoding != WeightEncoding::NativeQuantised ||
               (is_q8_all && op.quantised.codebook_id == 19u);
    };
    const bool common_fast_ok =
        (invocation.hidden % 64) == 0 &&
        (invocation.skip_hc_prefix ||
         invocation.injection.encoding == WeightEncoding::Absent ||
         invocation.injection.encoding == WeightEncoding::FP32) &&
        isFastSmallMat(invocation.w_a) &&
        isFastSmallMat(invocation.w_b);
    const PrefillGDNCodebookMode cb_mode = selectPrefillGDNCodebookMode(
        invocation.hc_down.quantised.codebook_id,
        invocation.hc_up.quantised.codebook_id,
        invocation.w_qkv.quantised.codebook_id,
        invocation.w_z.quantised.codebook_id,
        invocation.ssm_out.quantised.codebook_id,
        common_fast_ok);
    const bool is_general = isPrefillGDNCompatCodebookMode(cb_mode);
    if (is_general)
    {
        static std::atomic<bool> warned_compat{false};
        if (!warned_compat.exchange(true, std::memory_order_relaxed))
        {
            LOG_WARN("[ROCmRetainedPrefillGDN] Slow compatibility-layer codebook dispatch on ROCm:"
                     << device << " (codebooks hc_down/hc_up/qkv/z/ssm_out="
                     << int(invocation.hc_down.quantised.codebook_id) << "/"
                     << int(invocation.hc_up.quantised.codebook_id) << "/"
                     << int(invocation.w_qkv.quantised.codebook_id) << "/"
                     << int(invocation.w_z.quantised.codebook_id) << "/"
                     << int(invocation.ssm_out.quantised.codebook_id)
                     << "). Add a specialized prefill GDN shard for production models.");
        }
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("codebooks",
            std::to_string(int(invocation.hc_down.quantised.codebook_id)) + "/" +
            std::to_string(int(invocation.hc_up.quantised.codebook_id)) + "/" +
            std::to_string(int(invocation.w_qkv.quantised.codebook_id)) + "/" +
            std::to_string(int(invocation.w_z.quantised.codebook_id)) + "/" +
            std::to_string(int(invocation.ssm_out.quantised.codebook_id)));
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph", "rocm_prefill_gdn_compat_codebook_dispatches", 1.0, "prepare",
            "ROCm:" + std::to_string(device), std::move(tags));
    }

    const bool short_chunk = (invocation.row_capacity <= 128);
    const void *fn = resolveGDNKernelFn(cb_mode, short_chunk, invocation.skip_hc_prefix);
    if (!fn)
        return hipErrorInvalidValue;

    int prev_device = -1;
    (void)hipGetDevice(&prev_device);
    hipError_t err = hipSetDevice(device);
    if (err != hipSuccess) return err;

    const int cu_count = llaminar2::rocmHardwareMetadata().at(device).compute_units;
    if (cu_count <= 0)
    {
        if (prev_device >= 0) (void)hipSetDevice(prev_device);
        return hipErrorInvalidDevice;
    }
    int blocks_per_cu = 0;
    err = hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, fn, kThreads, 0);
    if (prev_device >= 0) (void)hipSetDevice(prev_device);
    if (err != hipSuccess || blocks_per_cu <= 0)
        return err != hipSuccess ? err : hipErrorInvalidConfiguration;

    PrefillGDNInvocation bound = invocation;
    const ScratchLayout L = computeScratchLayout(
        bound.row_capacity, bound.hidden, bound.low_rank, bound.n_k_heads, bound.n_v_heads);
    bound.scratch_off[kOffMixedQ8] = L.mixed_q8_off;
    bound.scratch_off[kOffMixedScales] = L.mixed_scales_off;
    bound.scratch_off[kOffInjPartials] = L.inj_partials_off;
    bound.scratch_off[kOffNormQ8] = L.norm_q8_off;
    bound.scratch_off[kOffNormScales] = L.norm_scales_off;
    bound.scratch_off[kOffDownPartials] = L.down_partials_off;
    bound.scratch_off[kOffDownP] = L.down_p_off;
    bound.scratch_off[kOffDownR] = L.down_r_off;
    bound.scratch_off[kOffDownPs] = L.down_ps_off;
    bound.scratch_off[kOffDownRs] = L.down_rs_off;
    bound.scratch_off[kOffQNorm] = L.q_norm_off;
    bound.scratch_off[kOffKNorm] = L.k_norm_off;
    bound.scratch_off[kOffGdnOutQ8] = L.gdn_out_q8_off;
    bound.scratch_off[kOffGdnOutScales] = L.gdn_out_scales_off;
    bound.scratch_off[kOffOutPartials] = L.out_partials_off;
    bound.scratch_off[kOffWyW] = L.wy_w_off;
    bound.scratch_off[kOffWyU] = L.wy_u_off;
    bound.scratch_off[kOffWyQkt] = L.wy_qkt_off;
    bound.scratch_off[kOffWyTmp] = L.wy_tmp_off;
    bound.scratch_off[kOffWyG] = L.wy_g_off;
    if (is_general)
    {
        if (!rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    const int reserved_cus = (reserve_coresidency && cu_count > 8)
        ? 6
        : ((reserve_coresidency && cu_count > 4) ? 4 : 0);
    const int usable_cus = (cu_count > reserved_cus) ? (cu_count - reserved_cus) : 1;
    admission.invocation = bound;
    admission.function = fn;
    admission.device = device;
    admission.grid = static_cast<unsigned>(usable_cus * blocks_per_cu);
    admission.general_codebooks = is_general;
    return hipSuccess;
}

hipError_t prepareROCmRetainedPrefillGDN(
    const PrefillGDNInvocation &invocation,
    int device,
    PrefillGDNAdmission &admission)
{
    return prepareROCmRetainedPrefillGDN(invocation, device, admission, /*reserve_coresidency=*/false);
}

hipError_t launchROCmRetainedPrefillGDN(
    const PrefillGDNAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    void *args[] = {const_cast<PrefillGDNInvocation *>(&admission.invocation)};
    return hipLaunchKernel(
        admission.function,
        dim3(admission.grid),
        dim3(kThreads),
        args,
        0,
        stream);
}

} // namespace llaminar2::rocm::retained_prefill_gdn
