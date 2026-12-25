/**
 * @file ROCmRetainedPrefillQSAShardMix.hip
 * @brief 3-CTA/CU zero-spill phase-dispatched `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`
 *        shard for ROCm persistent prefill QSA Pre-Attention megakernel.
 *
 * Eliminates ALL prefill QSA Pre `GeneralCompat` dispatches across ALL 21 Qwen4-35B-A3B GGUFs
 * (arbitrary combinations of `hc_down`, `hc_up`, `hc_injection`, `wq`, `wk`, `wv` in `{Q4_K, Q5_K, Q6_K, Q8_0}`).
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_QSA_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastMix.cuh"

namespace llaminar2::rocm::retained_prefill_qsa
{
namespace
{
    template <bool SplitQGate, bool ShortChunk>
    __device__ __forceinline__ void runQSAQ4568Gemm(
        PrefillQSAShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst,
        float *__restrict__ dst_gate,
        int M,
        int N,
        int K,
        int SK,
        int plane_stride_rows) noexcept
    {
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(W.codebook_id));
        const int m_t = q8MTiles<ShortChunk>(M);
        const int tiles64 = m_t * ((N + 63) >> 6) * SK;
        if (cb == 19)
        {
            phaseQ8GemmDispatch<SplitQGate, ShortChunk>(
                smem, a_q8, a_scales, W, dst, dst_gate, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
        else if (cb == 8)
        {
            if constexpr (ShortChunk)
                prefill_fast_q6k::phaseQ6KGemm32x64K2<SplitQGate>(
                    &smem, a_q8, a_scales, W, dst, dst_gate, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_q6k::phaseQ6KGemm64x64<SplitQGate>(
                    &smem, a_q8, a_scales, W, dst, dst_gate, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
        else if (cb == 7)
        {
            if constexpr (ShortChunk)
                prefill_fast_dense::phaseFastDenseGemm32x64K2<7, SplitQGate>(
                    &smem, a_q8, a_scales, W, dst, dst_gate, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_dense::phaseFastDenseGemm64x64<7, SplitQGate>(
                    &smem, a_q8, a_scales, W, dst, dst_gate, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
        else
        {
            if constexpr (ShortChunk)
                prefill_fast_dense::phaseFastDenseGemm32x64K2<5, SplitQGate>(
                    &smem, a_q8, a_scales, W, dst, dst_gate, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_dense::phaseFastDenseGemm64x64<5, SplitQGate>(
                    &smem, a_q8, a_scales, W, dst, dst_gate, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
    }

    template <bool ShortChunk, bool SkipHC>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillQSAPreMixKernel(PrefillQSAPreInvocation inv)
    {
        __shared__ PrefillQSAShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        phase0PrepareReplay(inv, live_rows);

        if constexpr (SkipHC)
        {
            phaseSkipHCPrefixQuantizeMixed(
                inv, live_rows,
                reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                reinterpret_cast<float *>(sp(kPreOffMixedScales)),
                0u);
        }
        else
        {
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kPreOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<true, false>(
                    inv, smem, live_rows,
                    reinterpret_cast<int8_t *>(sp(kPreOffNormQ8)),
                    reinterpret_cast<float *>(sp(kPreOffNormScales)),
                    inj_partials, inv_rms_buf, /*skip_norm_fp32_store=*/false, 0u);
            }
            prefillGridSync<0u>(inv.scratch);

            if (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out)
            {
                phase1bReduceInject(inv, reinterpret_cast<float *>(sp(kPreOffInjPartials)), live_rows);
            }
            else if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out)
            {
                prefill_fast_mix::phaseFastQ4568SmallN4(
                    reinterpret_cast<const int8_t *>(sp(kPreOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kPreOffNormScales)),
                    inv.injection.quantised, inv.injection_out, live_rows, inv.hidden * 4);
                prefillGridSync<1u>(inv.scratch);
            }

            {
                const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
                runQSAQ4568Gemm<false, ShortChunk>(
                    smem,
                    reinterpret_cast<const int8_t *>(sp(kPreOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kPreOffNormScales)),
                    inv.hc_down.quantised, reinterpret_cast<float *>(sp(kPreOffDownPartials)), nullptr,
                    live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
            }
            prefillGridSync<2u>(inv.scratch);

            phase2bDownReducePublish(
                inv, reinterpret_cast<const float *>(sp(kPreOffDownPartials)), live_rows,
                selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5),
                reinterpret_cast<int8_t *>(sp(kPreOffDownP)), reinterpret_cast<float *>(sp(kPreOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kPreOffDownR)), reinterpret_cast<float *>(sp(kPreOffDownRs)));
            prefillGridSync<3u>(inv.scratch);

            prefill_fast_mix::phaseFastQ4568TwoTermHCUp(
                &smem,
                reinterpret_cast<const int8_t *>(sp(kPreOffDownP)),
                reinterpret_cast<const float *>(sp(kPreOffDownPs)),
                reinterpret_cast<const int8_t *>(sp(kPreOffDownR)),
                reinterpret_cast<const float *>(sp(kPreOffDownRs)),
                inv.hc_up.quantised, inv.read_logits_out,
                live_rows, inv.hidden * 4, inv.low_rank >> 5);
            prefillGridSync<4u>(inv.scratch);
            phase3bResidualReadQ8(
                inv, live_rows,
                reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                reinterpret_cast<float *>(sp(kPreOffMixedScales)),
                0u);
        }
        prefillGridSync<5u>(inv.scratch);

        // Phase 4: Wq (SplitQGate) + Wk + Wv + qsa_key + optional qsa_query
        {
            auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kPreOffMixedQ8));
            auto *mixed_scales = reinterpret_cast<const float *>(sp(kPreOffMixedScales));
            const bool term_only = (__builtin_amdgcn_readfirstlane(inv.terminal_row_only ? 1 : 0) != 0);
            const int last_r = __builtin_amdgcn_readfirstlane(live_rows - 1);
            const int q_rows = term_only ? 1 : live_rows;
            const int q_row_cap = term_only ? 1 : inv.row_capacity;
            {
                const int8_t *q_mixed_q8 = mixed_q8 + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
                const float *q_mixed_scales = mixed_scales + (term_only ? static_cast<std::size_t>(last_r) * (inv.hidden >> 5) : 0u);
                float *q_dst = inv.Q + (term_only ? static_cast<std::size_t>(last_r) * (inv.wq.n >> 1) : 0u);
                float *gate_dst = inv.fa_gate + (term_only ? static_cast<std::size_t>(last_r) * (inv.wq.n >> 1) : 0u);
                runQSAQ4568Gemm<true, ShortChunk>(
                    smem, q_mixed_q8, q_mixed_scales,
                    inv.wq.quantised, q_dst, gate_dst, q_rows, inv.wq.n, inv.hidden, 1, q_row_cap);
            }
            {
                const std::size_t kv_stage_off = computeOverlayBKVStageOffset<false>(inv, live_rows);
                const bool use_staged_kv = (kv_stage_off != 0u);
                const std::size_t kv_k_bytes = align64(static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(inv.wk.n) * sizeof(float));
                float *const k_dst = use_staged_kv
                    ? reinterpret_cast<float *>(static_cast<std::uint8_t *>(inv.scratch) + kv_stage_off)
                    : inv.K;
                float *const v_dst = use_staged_kv
                    ? reinterpret_cast<float *>(static_cast<std::uint8_t *>(inv.scratch) + kv_stage_off + kv_k_bytes)
                    : inv.V;
                const int kv_rcap = use_staged_kv ? live_rows : inv.row_capacity;
                runQSAQ4568Gemm<false, ShortChunk>(
                    smem, mixed_q8, mixed_scales,
                    inv.wk.quantised, k_dst, nullptr, live_rows, inv.wk.n, inv.hidden, 1, kv_rcap);
                runQSAQ4568Gemm<false, ShortChunk>(
                    smem, mixed_q8, mixed_scales,
                    inv.wv.quantised, v_dst, nullptr, live_rows, inv.wv.n, inv.hidden, 1, kv_rcap);
            }

            // qsa_key_proj [128, H] + optional qsa_query_proj [512, H]
            const float *q_mixed_fp32 = inv.mixed_out + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
            const int8_t *q_mixed_q8 = mixed_q8 + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
            const float *q_mixed_scales = mixed_scales + (term_only ? static_cast<std::size_t>(last_r) * (inv.hidden >> 5) : 0u);
            const int prefix_tokens = __builtin_amdgcn_readfirstlane(inv.replay_out->prefix_tokens);
            PrepoolRowMap key_prepool{};
            int key_rows = live_rows;
            if (inv.prepool_qsa_keys &&
                inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
                inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const int p_rem = prefix_tokens & 3;
                const int lead = min(live_rows, (4 - p_rem) & 3);
                const int rem_after_lead = live_rows - lead;
                const int full_blocks = rem_after_lead >> 2;
                const int tail = rem_after_lead & 3;
                key_prepool = {lead, full_blocks, tail, live_rows, true};
                key_rows = __builtin_amdgcn_readfirstlane(lead + full_blocks + tail);
            }
            int key_sk = 1;
            if (inv.qsa_key.encoding != WeightEncoding::NativeQuantised &&
                inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const bool key_fdot2_fast = ((inv.qsa_key.encoding == WeightEncoding::FP16 || inv.qsa_key.encoding == WeightEncoding::BF16) && (inv.hidden & 31) == 0);
                key_sk = selectIndexerSplitK(key_rows, inv.qsa_key.n, key_fdot2_fast ? (inv.hidden / 32) : (inv.hidden / 16));
            }
            if (inv.qsa_key.encoding == WeightEncoding::NativeQuantised)
            {
                const int kt = q8MTiles<ShortChunk>(live_rows) * ((inv.qsa_key.n + 63) >> 6);
                phaseQ8GemmDispatch<false, ShortChunk>(
                    smem, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                    inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, 0, kt, inv.row_capacity);
            }
            else if (inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const int key_plane_stride = splitKCompactPlaneStrideRows(key_rows);
                float *dst = (key_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : inv.qsa_key_out;
                phaseFloatingGemm64x64(
                    smem, inv.mixed_out, inv.qsa_key, dst,
                    key_rows, inv.qsa_key.n, inv.hidden, key_sk, key_plane_stride, 0, key_prepool);
            }

            const bool run_query = (inv.qsa_query.encoding != WeightEncoding::Absent && inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only ||
                 (prefix_tokens + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            const bool qry_fdot2_fast = ((inv.qsa_query.encoding == WeightEncoding::FP16 || inv.qsa_query.encoding == WeightEncoding::BF16) && (inv.hidden & 31) == 0);
            const int qry_sk = (run_query && inv.qsa_query.encoding != WeightEncoding::NativeQuantised)
                ? selectIndexerSplitK(live_rows, inv.qsa_query.n, qry_fdot2_fast ? (inv.hidden / 32) : (inv.hidden / 16))
                : 1;
            float *q_idx_out = inv.qsa_query_out + (term_only ? static_cast<std::size_t>(last_r) * inv.qsa_query.n : 0u);
            const int idx_plane_stride = splitKCompactPlaneStrideRows(q_rows);
            const int key_plane_stride = splitKCompactPlaneStrideRows(key_rows);

            if (key_sk > 1)
            {
                prefillGridSync<6u>(inv.scratch);
                phaseReduceSplitK(
                    reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                    inv.qsa_key_out, key_rows, inv.qsa_key.n, key_sk, key_plane_stride, key_prepool);
                if (run_query)
                {
                    if (inv.qsa_query.encoding == WeightEncoding::NativeQuantised)
                    {
                        const int qt = q8MTiles<ShortChunk>(q_rows) * ((inv.qsa_query.n + 63) >> 6);
                        phaseQ8GemmDispatch<false, ShortChunk>(
                            smem, q_mixed_q8, q_mixed_scales, inv.qsa_query.quantised,
                            q_idx_out, nullptr, q_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, q_row_cap);
                    }
                    else
                    {
                        prefillGridSync<7u>(inv.scratch);
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : q_idx_out;
                        phaseFloatingGemm64x64(
                            smem, q_mixed_fp32, inv.qsa_query, qdst,
                            q_rows, inv.qsa_query.n, inv.hidden, qry_sk, idx_plane_stride);
                        if (qry_sk > 1)
                        {
                            prefillGridSync<0u>(inv.scratch);
                            phaseReduceSplitK(
                                reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                                q_idx_out, q_rows, inv.qsa_query.n, qry_sk, idx_plane_stride);
                        }
                    }
                }
            }
            else
            {
                if (run_query)
                {
                    if (inv.qsa_query.encoding == WeightEncoding::NativeQuantised)
                    {
                        const int qt = q8MTiles<ShortChunk>(q_rows) * ((inv.qsa_query.n + 63) >> 6);
                        phaseQ8GemmDispatch<false, ShortChunk>(
                            smem, q_mixed_q8, q_mixed_scales, inv.qsa_query.quantised,
                            q_idx_out, nullptr, q_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, q_row_cap);
                    }
                    else
                    {
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : q_idx_out;
                        phaseFloatingGemm64x64(
                            smem, q_mixed_fp32, inv.qsa_query, qdst,
                            q_rows, inv.qsa_query.n, inv.hidden, qry_sk, idx_plane_stride);
                    }
                }
                prefillGridSync<6u>(inv.scratch);
                if (run_query && qry_sk > 1)
                {
                    phaseReduceSplitK(
                        reinterpret_cast<const float *>(sp(kPreOffIdxPartials)),
                        q_idx_out, q_rows, inv.qsa_query.n, qry_sk, idx_plane_stride);
                }
            }
        }

        // Phase 5: Q/K RMSNorm + RoPE + KV Ring Append + cursor advance
        phase5QKNormRoPEKVAppend<false, true>(inv, smem, live_rows);
    }
} // namespace

namespace detail
{
const void *getQSAPreKernelFnMix(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreMixKernel<true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreMixKernel<false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreMixKernel<true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreMixKernel<false, false>);
}
} // namespace detail
} // namespace llaminar2::rocm::retained_prefill_qsa
