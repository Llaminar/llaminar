/**
 * @file ROCmRetainedPrefillQSA.hip
 * @brief Host admission and launch dispatcher for the persistent cooperative ROCm
 *        QSA Pre-Attention & Post-Attention Prefill megakernels.
 *
 * Kernel specializations are compiled in isolated parallel shards:
 *   - ROCmRetainedPrefillQSAShardQ8.hip  : 3/4-CTA/CU Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillQSAShardQ6.hip  : 3-CTA/CU Q6_K + Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillQSAShardQ5.hip  : 3-CTA/CU Q5_K + Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillQSAShardQ4.hip  : 3-CTA/CU Q4_K + Q8_0 fast path (0B spills)
 *   - ROCmRetainedPrefillQSAShardGen.hip : Guarded all-19-codebook compat path (0B spills)
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_Q45K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSALayout.hip.inc"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <atomic>
#include <string>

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
    PrefillQSAPreAdmission &admission,
    bool reserve_coresidency)
{
    admission = {};
    const int H = invocation.hidden;
    const int R = invocation.low_rank;
    if (device < 0 || invocation.row_capacity <= 1 ||
        H <= 0 || (H % 64) != 0 || R <= 0 || (R % 32) != 0 ||
        invocation.local_q_heads <= 0 || invocation.local_kv_heads <= 0 ||
        invocation.kv_token_capacity <= 0 || invocation.rotary_dim <= 0 || (invocation.rotary_dim % 8) != 0 ||
        !invocation.trunk_out || !invocation.norm_gain || !invocation.normalized_out ||
        !invocation.read_logits_out || !invocation.mixed_out ||
        !invocation.Q || !invocation.fa_gate ||
        (!invocation.direct_fp16_kv_only && (!invocation.K || !invocation.V)) ||
        !invocation.qsa_key_out || !invocation.d_ring_head || !invocation.d_cached_tokens ||
        !invocation.kv_keys_data || !invocation.kv_values_data ||
        !invocation.replay_out || !invocation.row_params_out || !invocation.scratch)
        return hipErrorInvalidValue;

    if (!invocation.skip_hc_prefix && invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
        return hipErrorInvalidValue;

    if (invocation.kv_is_q8_1)
    {
        constexpr std::size_t kQ81HeadBytes =
            (static_cast<std::size_t>(kHeadDim) / static_cast<std::size_t>(Q8_1Block::BLOCK_SIZE)) *
            sizeof(Q8_1Block);
        if ((reinterpret_cast<std::uintptr_t>(invocation.kv_keys_data) % alignof(Q8_1Block)) != 0u ||
            (reinterpret_cast<std::uintptr_t>(invocation.kv_values_data) % alignof(Q8_1Block)) != 0u ||
            (invocation.kv_token_stride_bytes % alignof(Q8_1Block)) != 0u ||
            (invocation.kv_head_stride_bytes % alignof(Q8_1Block)) != 0u ||
            invocation.kv_head_stride_bytes < kQ81HeadBytes ||
            (invocation.kv_k_hadamard_basis == llaminar2::kv_hadamard::KVHadamardBasis::SplitNoPE64 &&
             (invocation.rotary_dim % 64) != 0))
            return hipErrorInvalidValue;
    }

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
    if (!isSupportedFlex(invocation.hc_down, R, 4 * H, false) ||
        !isSupportedFlex(invocation.hc_up, 4 * H, R, false) ||
        !isSupportedFlex(invocation.wq, n_q_gate, H, false) ||
        !isSupportedFlex(invocation.wk, n_kv, H, false) ||
        !isSupportedFlex(invocation.wv, n_kv, H, false) ||
        !isSupportedFlex(invocation.injection, 4, 4 * H, true) ||
        !isSupportedFlex(invocation.qsa_key, 128, H, false) ||
        !isSupportedFlex(invocation.qsa_query, 512, H, true) ||
        (invocation.prepool_qsa_keys &&
         (invocation.qsa_key.encoding == WeightEncoding::NativeQuantised ||
          invocation.qsa_key.encoding == WeightEncoding::Absent)))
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

    const bool has_floating_main =
        (bound.hc_down.encoding != WeightEncoding::NativeQuantised) ||
        (bound.hc_up.encoding != WeightEncoding::NativeQuantised) ||
        (!bound.hc_up_two_term) ||
        (bound.wq.encoding != WeightEncoding::NativeQuantised) ||
        (bound.wk.encoding != WeightEncoding::NativeQuantised) ||
        (bound.wv.encoding != WeightEncoding::NativeQuantised);
    const auto isQ8OrFloat = [](const MatrixOperand &op) noexcept {
        return op.encoding != WeightEncoding::NativeQuantised || op.quantised.codebook_id == 19;
    };
    const bool float_mix_ok =
        has_floating_main &&
        isQ8OrFloat(bound.hc_down) &&
        isQ8OrFloat(bound.hc_up) &&
        isQ8OrFloat(bound.injection) &&
        isQ8OrFloat(bound.wq) &&
        isQ8OrFloat(bound.wk) &&
        isQ8OrFloat(bound.wv) &&
        isQ8OrFloat(bound.qsa_key) &&
        isQ8OrFloat(bound.qsa_query);
    if (has_floating_main && !float_mix_ok)
        return hipErrorInvalidValue;

    const auto isQ4568Op = [](const MatrixOperand &op) noexcept {
        if (op.encoding != WeightEncoding::NativeQuantised)
            return false;
        const int cb = op.quantised.codebook_id;
        return cb == 5 || cb == 7 || cb == 8 || cb == 19;
    };
    const bool inj_fast_ok = (bound.skip_hc_prefix ||
                              bound.injection.encoding == WeightEncoding::Absent ||
                              bound.injection.encoding == WeightEncoding::FP32);
    const bool inj_mix_ok = inj_fast_ok || isQ4568Op(bound.injection);
    const bool key_fast_ok = (bound.qsa_key.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_key));
    const bool query_fast_ok = (bound.qsa_query.encoding != WeightEncoding::NativeQuantised || isQ8Fast(bound.qsa_query));
    PrefillQSAPreCodebookMode pre_mode = float_mix_ok
        ? PrefillQSAPreCodebookMode::FloatMix
        : selectPrefillQSAPreCodebookMode(
              bound.hc_down.quantised.codebook_id,
              bound.hc_up.quantised.codebook_id,
              bound.wq.quantised.codebook_id,
              bound.wk.quantised.codebook_id,
              bound.wv.quantised.codebook_id,
              key_fast_ok, query_fast_ok, inj_fast_ok);
    if (pre_mode == PrefillQSAPreCodebookMode::GeneralCompat &&
        !has_floating_main && inj_mix_ok && key_fast_ok && query_fast_ok &&
        isQ4568Op(bound.hc_down) && isQ4568Op(bound.hc_up) &&
        isQ4568Op(bound.wq) && isQ4568Op(bound.wk) && isQ4568Op(bound.wv))
    {
        pre_mode = PrefillQSAPreCodebookMode::MixQ4568;
    }
    const bool is_general = isPrefillQSAPreCompatCodebookMode(pre_mode);

    if (is_general)
    {
        const std::string cb_sig =
            std::to_string(int(bound.hc_down.quantised.codebook_id)) + "/" +
            std::to_string(int(bound.hc_up.quantised.codebook_id)) + "/" +
            std::to_string(int(bound.wq.quantised.codebook_id)) + "/" +
            std::to_string(int(bound.wk.quantised.codebook_id)) + "/" +
            std::to_string(int(bound.wv.quantised.codebook_id));
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmRetainedPrefillQSAPre",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device),
            "hc_down/hc_up/wq/wk/wv=" + cb_sig);
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("codebooks", cb_sig);
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph", "rocm_prefill_qsa_compat_codebook_dispatches", 1.0, "prepare_pre",
            "ROCm:" + std::to_string(device), std::move(tags));
        if (!rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    const bool short_chunk = (bound.row_capacity <= 128);
    const bool skip_hc = bound.skip_hc_prefix;
    const void *fn = nullptr;
    switch (pre_mode)
    {
    case PrefillQSAPreCodebookMode::Q8Only: fn = detail::getQSAPreKernelFnQ8(short_chunk, skip_hc); break;
    case PrefillQSAPreCodebookMode::Q6Fast: fn = detail::getQSAPreKernelFnQ6(short_chunk, skip_hc); break;
    case PrefillQSAPreCodebookMode::Q5Fast: fn = detail::getQSAPreKernelFnQ5(short_chunk, skip_hc); break;
    case PrefillQSAPreCodebookMode::Q4Fast: fn = detail::getQSAPreKernelFnQ4(short_chunk, skip_hc); break;
    case PrefillQSAPreCodebookMode::MixQ4568: fn = detail::getQSAPreKernelFnMix(short_chunk, skip_hc); break;
    case PrefillQSAPreCodebookMode::FloatMix: fn = detail::getQSAPreKernelFnFloat(short_chunk, skip_hc); break;
    case PrefillQSAPreCodebookMode::GeneralCompat:
    default:                                fn = detail::getQSAPreKernelFnGen(short_chunk, skip_hc); break;
    }
    if (!fn)
        return hipErrorInvalidValue;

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
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device);
        const int cus = hw.compute_units;
        if (active > 0 && cus > 0)
        {
            // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
            // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with `prefillGridSync`.
            const int safe_cus = (active == 1)
                ? llaminar2::rocmSafe1WGPerCUPersistentCUs(hw)
                : cus;
            const int reserved_cus = (reserve_coresidency && cus > 8)
                ? 6
                : ((reserve_coresidency && cus > 4) ? 4 : 0);
            const int usable_cus = std::min(safe_cus, (cus > reserved_cus) ? (cus - reserved_cus) : 1);
            admission.invocation = bound;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(active * usable_cus);
            admission.general_codebooks = is_general;
        }
        else st = hipErrorInvalidConfiguration;
    }
    if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t prepareROCmRetainedPrefillQSAPre(
    const PrefillQSAPreInvocation &invocation,
    int device,
    PrefillQSAPreAdmission &admission)
{
    return prepareROCmRetainedPrefillQSAPre(invocation, device, admission, /*reserve_coresidency=*/false);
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
    PrefillQSAPostAdmission &admission,
    bool reserve_coresidency)
{
    admission = {};
    if (device < 0 || invocation.row_capacity <= 1 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.feature_dim <= 0 || (invocation.feature_dim % 64) != 0 ||
        !invocation.attn_in_out || !invocation.fa_gate || !invocation.wo_out || !invocation.scratch ||
        !isSupportedFlex(invocation.wo, invocation.hidden, invocation.feature_dim, false))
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

    const PrefillQSAPostCodebookMode post_mode =
        (bound.wo.encoding != WeightEncoding::NativeQuantised)
            ? PrefillQSAPostCodebookMode::FloatMix
            : selectPrefillQSAPostCodebookMode(bound.wo.quantised.codebook_id);
    const bool is_general = isPrefillQSAPostCompatCodebookMode(post_mode);
    if (is_general)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "ROCmRetainedPrefillQSAPost",
            llaminar2::kernels::formatCompatDeviceLabel("ROCm", device),
            "wo=" + std::to_string(int(bound.wo.quantised.codebook_id)));
        llaminar2::PerfStatsCollector::Tags tags;
        tags.emplace("codebook", std::to_string(int(bound.wo.quantised.codebook_id)));
        llaminar2::PerfStatsCollector::addCounter(
            "forward_graph", "rocm_prefill_qsa_compat_codebook_dispatches", 1.0, "prepare_post",
            "ROCm:" + std::to_string(device), std::move(tags));
        if (!rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
            return hipErrorInvalidValue;
    }

    const bool short_chunk = (bound.row_capacity <= 128);
    const void *fn = nullptr;
    switch (post_mode)
    {
    case PrefillQSAPostCodebookMode::Q8Only: fn = detail::getQSAPostKernelFnQ8(short_chunk); break;
    case PrefillQSAPostCodebookMode::Q6Fast: fn = detail::getQSAPostKernelFnQ6(short_chunk); break;
    case PrefillQSAPostCodebookMode::Q5Fast: fn = detail::getQSAPostKernelFnQ5(short_chunk); break;
    case PrefillQSAPostCodebookMode::Q4Fast: fn = detail::getQSAPostKernelFnQ4(short_chunk); break;
    case PrefillQSAPostCodebookMode::FloatMix: fn = detail::getQSAPostKernelFnFloat(short_chunk); break;
    case PrefillQSAPostCodebookMode::GeneralCompat:
    default:                                 fn = detail::getQSAPostKernelFnGen(short_chunk); break;
    }
    if (!fn)
        return hipErrorInvalidValue;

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
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device);
        const int cus = hw.compute_units;
        if (active > 0 && cus > 0)
        {
            // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
            // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with `prefillGridSync`.
            const int safe_cus = (active == 1)
                ? llaminar2::rocmSafe1WGPerCUPersistentCUs(hw)
                : cus;
            const int reserved_cus = (reserve_coresidency && cus > 8)
                ? 6
                : ((reserve_coresidency && cus > 4) ? 4 : 0);
            const int usable_cus = std::min(safe_cus, (cus > reserved_cus) ? (cus - reserved_cus) : 1);
            admission.invocation = bound;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(active * usable_cus);
            admission.general_codebooks = is_general;
        }
        else st = hipErrorInvalidConfiguration;
    }
    if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t prepareROCmRetainedPrefillQSAPost(
    const PrefillQSAPostInvocation &invocation,
    int device,
    PrefillQSAPostAdmission &admission)
{
    return prepareROCmRetainedPrefillQSAPost(invocation, device, admission, /*reserve_coresidency=*/false);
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

std::size_t retainedROCmPrefillPLEScratchBytes(int row_capacity, int hidden) noexcept
{
    return computePLEScratchLayout(row_capacity, hidden).total_bytes;
}

hipError_t prepareROCmRetainedPrefillPLE(
    const PrefillPLEInvocation &invocation,
    int device,
    PrefillPLEAdmission &admission,
    bool reserve_coresidency)
{
    admission = {};
    const int H = invocation.hidden;
    if (device < 0 || invocation.row_capacity <= 1 || H <= 0 || (H % 64) != 0 ||
        !invocation.embedding || !invocation.key_norm_gain || !invocation.query_norm_gain ||
        !invocation.conv_norm_gain || !invocation.conv_weights || !invocation.prior_conv_history ||
        !invocation.key_buf || !invocation.value_buf || !invocation.gated_buf ||
        !invocation.normalized_out || !invocation.trunk_in_out || !invocation.scratch ||
        !isSupportedFlex(invocation.w_key, 4 * H, H, false) ||
        !isSupportedFlex(invocation.w_value, H, H, false))
        return hipErrorInvalidValue;

    const PLEScratchLayout L = computePLEScratchLayout(invocation.row_capacity, H);
    if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu)
        return hipErrorInvalidValue;

    PrefillPLEInvocation bound = invocation;
    bound.scratch_off[kPLEOffCtrl]        = static_cast<std::uint32_t>(L.ctrl_off);
    bound.scratch_off[kPLEOffRowToUniq]   = static_cast<std::uint32_t>(L.row_to_uniq_off);
    bound.scratch_off[kPLEOffUniqToRow]   = static_cast<std::uint32_t>(L.uniq_to_row_off);
    bound.scratch_off[kPLEOffEmbQ8]       = static_cast<std::uint32_t>(L.emb_q8_off);
    bound.scratch_off[kPLEOffEmbScales]   = static_cast<std::uint32_t>(L.emb_scales_off);
    bound.scratch_off[kPLEOffUniqEmbFP32] = static_cast<std::uint32_t>(L.uniq_emb_fp32_off);

    const auto isFloat16Fast = [](const MatrixOperand &op) noexcept {
        return op.encoding == WeightEncoding::BF16 || op.encoding == WeightEncoding::FP16;
    };
    const auto isIQ4NLFast = [](const MatrixOperand &op) noexcept {
        return op.encoding == WeightEncoding::NativeQuantised &&
               op.quantised.codebook_id == 4 &&
               op.quantised.metadata_layout == 0u;
    };
    const bool q8_fast = isQ8Fast(bound.w_key) && isQ8Fast(bound.w_value);
    const bool float_fast = !q8_fast && ((H & 31) == 0) &&
                            isFloat16Fast(bound.w_key) && isFloat16Fast(bound.w_value);
    const bool iq4_fast = !q8_fast && !float_fast &&
                          isIQ4NLFast(bound.w_key) && isIQ4NLFast(bound.w_value);
    const bool specialized_fast = q8_fast || float_fast || iq4_fast;
    const bool need_iq = (!specialized_fast) &&
                         ((bound.w_key.encoding == WeightEncoding::NativeQuantised && bound.w_key.quantised.codebook_id != 19) ||
                          (bound.w_value.encoding == WeightEncoding::NativeQuantised && bound.w_value.quantised.codebook_id != 19));
    if (need_iq && !rocmNativeEmbeddingIQTableView(device, &bound.iq_tables))
        return hipErrorInvalidValue;

    const bool short_chunk = (bound.row_capacity <= 128);
    const void *fn = q8_fast    ? detail::getPLEKernelFnQ8(short_chunk)
                   : float_fast ? detail::getPLEKernelFnFloat(short_chunk)
                   : iq4_fast   ? detail::getPLEKernelFnIQ4(short_chunk)
                                : detail::getPLEKernelFnGen(short_chunk);
    if (!fn) return hipErrorInvalidValue;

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
        const auto &hw = llaminar2::rocmHardwareMetadata().at(device);
        const int cus = hw.compute_units;
        if (active > 0 && cus > 0)
        {
            // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
            // reserve 1 CU/SE (56 = 4 x 14 CTAs) on MI50 when launching 1 WG/CU with `prefillGridSync`.
            const int safe_cus = (active == 1)
                ? llaminar2::rocmSafe1WGPerCUPersistentCUs(hw)
                : cus;
            const int reserved_cus = (reserve_coresidency && cus > 8)
                ? 6
                : ((reserve_coresidency && cus > 4) ? 4 : 0);
            const int usable_cus = std::min(safe_cus, (cus > reserved_cus) ? (cus - reserved_cus) : 1);
            admission.invocation = bound;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(active * usable_cus);
            admission.general_codebooks = !specialized_fast;
        }
        else st = hipErrorInvalidConfiguration;
    }
    if (prev_dev >= 0 && prev_dev != device) (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t prepareROCmRetainedPrefillPLE(
    const PrefillPLEInvocation &invocation,
    int device,
    PrefillPLEAdmission &admission)
{
    return prepareROCmRetainedPrefillPLE(invocation, device, admission, /*reserve_coresidency=*/false);
}

hipError_t launchROCmRetainedPrefillPLE(
    const PrefillPLEAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u || reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillPLEInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

} // namespace llaminar2::rocm::retained_prefill_qsa
