/**
 * @file ROCmRetainedPrefillGDN.hip
 * @brief Host admission and launch dispatcher for the persistent cooperative ROCm
 *        Pre-Attention Full GDN Prefill megakernel.
 *
 * Kernel specializations are compiled in isolated parallel shards:
 *   - ROCmRetainedPrefillGDNShardQ8.hip  : 3-CTA/CU Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardQ6.hip  : 3-CTA/CU Q6_K + Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillGDNShardGen.hip : All-19-codebook universal path (0B spills)
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNLayout.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "tensors/NativeQuantisedFormatInfo.h"

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_prefill_gdn
{
namespace
{
    bool isQ8Fast(const PrefillProjectionOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19;
    }

    bool isQ6Fast(const PrefillProjectionOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 8;
    }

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
} // namespace

std::size_t retainedROCmPrefillGDNScratchBytes(
    int row_capacity, int hidden, int low_rank, int n_k_heads, int n_v_heads) noexcept
{
    return computeScratchLayout(row_capacity, hidden, low_rank, n_k_heads, n_v_heads).total_bytes;
}

hipError_t prepareROCmRetainedPrefillGDN(
    const PrefillGDNInvocation &invocation,
    int device,
    PrefillGDNAdmission &admission)
{
    if (device < 0 || invocation.row_capacity <= 1 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.low_rank <= 0 || (invocation.low_rank % 32) != 0 ||
        invocation.n_k_heads <= 0 || invocation.n_v_heads <= 0 ||
        (invocation.w_qkv.n != 2 * invocation.n_k_heads * 128 + invocation.n_v_heads * 128) ||
        (invocation.w_z.n != invocation.n_v_heads * 128) ||
        !invocation.trunk_out || !invocation.norm_gain || !invocation.normalized_out ||
        !invocation.activated_down_out || !invocation.read_logits_out || !invocation.mixed_out ||
        !invocation.qkv_out || !invocation.z_out || !invocation.a_out || !invocation.b_out ||
        !invocation.conv_weight || !invocation.conv_state || !invocation.gdn_recurrence_in ||
        !invocation.A_log || !invocation.dt_bias || !invocation.recurrence_state ||
        !invocation.attn_output || !invocation.ssm_norm_gamma || !invocation.attn_proj_out ||
        !invocation.scratch)
    {
        return hipErrorInvalidValue;
    }
    if (invocation.has_previous_write &&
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

    const bool common_fast_ok =
        (invocation.hidden % 64) == 0 &&
        (invocation.injection.encoding == WeightEncoding::Absent ||
         invocation.injection.encoding == WeightEncoding::FP32) &&
        invocation.w_a.encoding != WeightEncoding::NativeQuantised &&
        invocation.w_b.encoding != WeightEncoding::NativeQuantised;
    const bool q8_only = common_fast_ok &&
        isQ8Fast(invocation.hc_down) && isQ8Fast(invocation.hc_up) &&
        isQ8Fast(invocation.w_qkv) && isQ8Fast(invocation.w_z) && isQ8Fast(invocation.ssm_out);
    const bool q6_fast = !q8_only && common_fast_ok &&
        isQ8Fast(invocation.hc_down) && isQ8Fast(invocation.hc_up) &&
        isQ6Fast(invocation.w_qkv) && isQ6Fast(invocation.w_z) && isQ8Fast(invocation.ssm_out);
    const bool is_general = (!q8_only && !q6_fast);

    const bool short_chunk = (invocation.row_capacity <= 128);
    const void *fn = q8_only
        ? detail::getGDNKernelFnQ8(short_chunk)
        : (q6_fast ? detail::getGDNKernelFnQ6(short_chunk) : detail::getGDNKernelFnGen(short_chunk));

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
    bound.scratch_off[kOffWySh] = L.wy_sh_off;
    bound.scratch_off[kOffWyG] = L.wy_g_off;
    if (is_general)
    {
        if (!rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    admission.invocation = bound;
    admission.function = fn;
    admission.device = device;
    admission.grid = static_cast<unsigned>(cu_count * blocks_per_cu);
    admission.general_codebooks = is_general;
    return hipSuccess;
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
