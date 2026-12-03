/**
 * @file ROCmRetainedPrefillQSA.hip
 * @brief Host admission and launch dispatcher for the persistent cooperative ROCm
 *        QSA Pre-Attention & Post-Attention Prefill megakernels.
 *
 * Kernel specializations are compiled in isolated parallel shards:
 *   - ROCmRetainedPrefillQSAShardQ8.hip  : 3/4-CTA/CU Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillQSAShardQ6.hip  : 3-CTA/CU Q6_K + Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillQSAShardGen.hip : All-19-codebook universal path (0B spills)
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSALayout.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "tensors/NativeQuantisedFormatInfo.h"

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_prefill_qsa
{
namespace
{
    bool isSupportedQuantised(const MatrixOperand &op, int n, int k) noexcept
    {
        if (op.encoding != WeightEncoding::NativeQuantised ||
            op.n != n || op.k != k || !op.quantised.valid() ||
            op.quantised.n != n || op.quantised.k != k)
            return false;
        const int cb = op.quantised.codebook_id;
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 ||
               cb == kNativeQuantisedIQ4XSSourceScaleCodebook ||
               cb == kNativeQuantisedMXFP4Codebook ||
               cb == kNativeQuantisedQ2_0Codebook;
    }

    bool isSupportedFlex(const MatrixOperand &op, int n, int k, bool allow_absent) noexcept
    {
        if (op.encoding == WeightEncoding::Absent) return allow_absent;
        if (op.encoding == WeightEncoding::NativeQuantised) return isSupportedQuantised(op, n, k);
        return op.n == n && op.k == k && op.floating_weights != nullptr &&
               (op.encoding == WeightEncoding::FP16 || op.encoding == WeightEncoding::BF16 ||
                op.encoding == WeightEncoding::FP32);
    }

    bool isQ8Fast(const MatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 19;
    }

    bool isQ6Fast(const MatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised && op.quantised.codebook_id == 8;
    }
} // namespace

std::size_t retainedROCmPrefillQSAPreScratchBytes(int row_capacity, int hidden, int low_rank) noexcept
{
    return computePreScratchLayout(row_capacity, hidden, low_rank).total_bytes;
}

std::size_t retainedROCmPrefillQSAPostScratchBytes(int row_capacity, int hidden, int feature_dim) noexcept
{
    return computePostScratchLayout(row_capacity, hidden, feature_dim).total_bytes;
}

hipError_t prepareROCmRetainedPrefillQSAPre(
    const PrefillQSAPreInvocation &invocation,
    int device,
    PrefillQSAPreAdmission &admission)
{
    admission = {};
    const int H = invocation.hidden;
    const int R = invocation.low_rank;
    if (device < 0 || invocation.row_capacity <= 1 ||
        H <= 0 || (H % 64) != 0 || R <= 0 || (R % 32) != 0 ||
        invocation.local_q_heads <= 0 || invocation.local_kv_heads <= 0 ||
        invocation.kv_token_capacity <= 0 || invocation.rotary_dim <= 0 || (invocation.rotary_dim % 8) != 0 ||
        !invocation.trunk_out || !invocation.norm_gain || !invocation.normalized_out || !invocation.activated_down_out ||
        !invocation.read_logits_out || !invocation.mixed_out ||
        !invocation.Q || !invocation.fa_gate || !invocation.K || !invocation.V ||
        !invocation.qsa_key_out || !invocation.d_ring_head || !invocation.d_cached_tokens ||
        !invocation.kv_keys_data || !invocation.kv_values_data ||
        !invocation.replay_out || !invocation.row_params_out || !invocation.scratch)
        return hipErrorInvalidValue;

    if (invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
        return hipErrorInvalidValue;

    const int n_q_gate = invocation.local_q_heads * 2 * kHeadDim;
    const int n_kv = invocation.local_kv_heads * kHeadDim;
    const auto fitsU32 = [](std::size_t a, std::size_t b) noexcept {
        return a <= (static_cast<std::size_t>(0xFFFFFFFFu) / (b ? b : 1u));
    };
    if (!fitsU32(static_cast<std::size_t>(invocation.row_capacity), 4u * static_cast<std::size_t>(H)) ||
        !fitsU32(4u * static_cast<std::size_t>(H), static_cast<std::size_t>(R)) ||
        !fitsU32(static_cast<std::size_t>(n_q_gate), static_cast<std::size_t>(H)) ||
        !fitsU32(static_cast<std::size_t>(n_kv), static_cast<std::size_t>(H)))
        return hipErrorInvalidValue;
    if (!isSupportedQuantised(invocation.hc_down, R, 4 * H) ||
        !isSupportedQuantised(invocation.hc_up, 4 * H, R) ||
        !isSupportedQuantised(invocation.wq, n_q_gate, H) ||
        !isSupportedQuantised(invocation.wk, n_kv, H) ||
        !isSupportedQuantised(invocation.wv, n_kv, H) ||
        !isSupportedFlex(invocation.injection, 4, 4 * H, true) ||
        !isSupportedFlex(invocation.qsa_key, 128, H, false) ||
        !isSupportedFlex(invocation.qsa_query, 512, H, true))
        return hipErrorInvalidValue;

    const PreScratchLayout L = computePreScratchLayout(invocation.row_capacity, H, R);
    if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu)
        return hipErrorInvalidValue;

    PrefillQSAPreInvocation bound = invocation;
    bound.scratch_off[kPreOffMixedQ8]      = static_cast<std::uint32_t>(L.mixed_q8_off);
    bound.scratch_off[kPreOffMixedScales]  = static_cast<std::uint32_t>(L.mixed_scales_off);
    bound.scratch_off[kPreOffInjPartials]  = static_cast<std::uint32_t>(L.inj_partials_off);
    bound.scratch_off[kPreOffNormQ8]       = static_cast<std::uint32_t>(L.norm_q8_off);
    bound.scratch_off[kPreOffNormScales]   = static_cast<std::uint32_t>(L.norm_scales_off);
    bound.scratch_off[kPreOffDownPartials] = static_cast<std::uint32_t>(L.down_partials_off);
    bound.scratch_off[kPreOffDownP]        = static_cast<std::uint32_t>(L.down_p_off);
    bound.scratch_off[kPreOffDownR]        = static_cast<std::uint32_t>(L.down_r_off);
    bound.scratch_off[kPreOffDownPs]       = static_cast<std::uint32_t>(L.down_ps_off);
    bound.scratch_off[kPreOffDownRs]       = static_cast<std::uint32_t>(L.down_rs_off);
    bound.scratch_off[kPreOffIdxPartials]  = static_cast<std::uint32_t>(L.idx_partials_off);

    const bool inj_fast_ok = (bound.injection.encoding == WeightEncoding::Absent ||
                              bound.injection.encoding == WeightEncoding::FP32);
    const bool q8_fast = inj_fast_ok && isQ8Fast(bound.hc_down) && isQ8Fast(bound.hc_up) &&
        isQ8Fast(bound.wq) && isQ8Fast(bound.wk) && isQ8Fast(bound.wv) &&
        (bound.qsa_key.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_key)) &&
        (bound.qsa_query.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_query));
    const bool q6_fast = !q8_fast && inj_fast_ok && isQ8Fast(bound.hc_down) && isQ8Fast(bound.hc_up) &&
        isQ6Fast(bound.wq) && isQ6Fast(bound.wk) && isQ6Fast(bound.wv) &&
        (bound.qsa_key.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_key)) &&
        (bound.qsa_query.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_query));
    const bool is_general = (!q8_fast && !q6_fast);

    if (is_general && !rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
        return hipErrorInvalidValue;

    const bool short_chunk = (bound.row_capacity <= 128);
    const void *fn = q8_fast
        ? detail::getQSAPreKernelFnQ8(short_chunk)
        : (q6_fast ? detail::getQSAPreKernelFnQ6(short_chunk) : detail::getQSAPreKernelFnGen(short_chunk));

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (prev_dev != device)
    {
        const hipError_t st = hipSetDevice(device);
        if (st != hipSuccess) return st;
    }
    int active = 0;
    hipError_t st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, kThreads, 0);
    if (st == hipSuccess)
    {
        const int cus = llaminar2::rocmHardwareMetadata().at(device).compute_units;
        if (active > 0 && cus > 0)
        {
            admission.invocation = bound;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(active * cus);
            admission.general_codebooks = is_general;
        }
        else st = hipErrorInvalidConfiguration;
    }
    if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t launchROCmRetainedPrefillQSAPre(
    const PrefillQSAPreAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillQSAPreInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

hipError_t prepareROCmRetainedPrefillQSAPost(
    const PrefillQSAPostInvocation &invocation,
    int device,
    PrefillQSAPostAdmission &admission)
{
    admission = {};
    if (device < 0 || invocation.row_capacity <= 1 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.feature_dim <= 0 || (invocation.feature_dim % 64) != 0 ||
        !invocation.attn_in_out || !invocation.fa_gate || !invocation.wo_out || !invocation.scratch ||
        !isSupportedQuantised(invocation.wo, invocation.hidden, invocation.feature_dim))
        return hipErrorInvalidValue;

    const PostScratchLayout L = computePostScratchLayout(
        invocation.row_capacity, invocation.hidden, invocation.feature_dim);
    if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu ||
        static_cast<std::size_t>(invocation.hidden) >
            (static_cast<std::size_t>(0xFFFFFFFFu) / static_cast<std::size_t>(invocation.feature_dim)))
        return hipErrorInvalidValue;

    PrefillQSAPostInvocation bound = invocation;
    bound.scratch_off[kPostOffAttnQ8]     = static_cast<std::uint32_t>(L.attn_q8_off);
    bound.scratch_off[kPostOffAttnScales] = static_cast<std::uint32_t>(L.attn_scales_off);
    bound.scratch_off[kPostOffWoPartials] = static_cast<std::uint32_t>(L.wo_partials_off);

    const bool q8_fast = isQ8Fast(bound.wo);
    const bool q6_fast = isQ6Fast(bound.wo);
    const bool is_general = (!q8_fast && !q6_fast);
    if (is_general && !rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
        return hipErrorInvalidValue;

    const bool short_chunk = (bound.row_capacity <= 128);
    const void *fn = q8_fast
        ? detail::getQSAPostKernelFnQ8(short_chunk)
        : (q6_fast ? detail::getQSAPostKernelFnQ6(short_chunk) : detail::getQSAPostKernelFnGen(short_chunk));

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (prev_dev != device)
    {
        const hipError_t st = hipSetDevice(device);
        if (st != hipSuccess) return st;
    }
    int active = 0;
    hipError_t st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, kThreads, 0);
    if (st == hipSuccess)
    {
        const int cus = llaminar2::rocmHardwareMetadata().at(device).compute_units;
        if (active > 0 && cus > 0)
        {
            admission.invocation = bound;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(active * cus);
            admission.general_codebooks = is_general;
        }
        else st = hipErrorInvalidConfiguration;
    }
    if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t launchROCmRetainedPrefillQSAPost(
    const PrefillQSAPostAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillQSAPostInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

} // namespace llaminar2::rocm::retained_prefill_qsa
