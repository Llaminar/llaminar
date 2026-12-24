/**
 * @file ROCmRetainedPrefillQSAShardFloat.hip
 * @brief 3-CTA/CU zero-spill BF16/FP16/FP32 + Q8_0 mixed shard for ROCm persistent prefill
 *        QSA Pre-Attention & Post-Attention megakernels.
 */
#define LLAMINAR_PREFILL_QSA_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_Q45K 0
#define LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSACommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastFloat.cuh"

namespace llaminar2::rocm::retained_prefill_qsa
{
namespace
{
    union alignas(16) PrefillQSAFloatShared
    {
        PrefillQSAShared base;
        prefill_fast_float::FloatGemm64x64Shared fgemm;
    };
    static_assert(sizeof(PrefillQSAFloatShared) <= 21504u,
                  "PrefillQSAFloatShared must fit 21,504 B (3 CTAs/CU on gfx906)");

    __device__ __forceinline__ prefill_fast_float::FloatWeightDtype toFloatDtype(WeightEncoding enc) noexcept
    {
        if (enc == WeightEncoding::FP32) return prefill_fast_float::FloatWeightDtype::FP32;
        if (enc == WeightEncoding::BF16) return prefill_fast_float::FloatWeightDtype::BF16;
        return prefill_fast_float::FloatWeightDtype::FP16;
    }

    template <bool SplitQGate, bool ShortChunk>
    __device__ __forceinline__ void runQSAMixedGemm(
        PrefillQSAFloatShared &smem,
        const float *__restrict__ a_fp32,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const MatrixOperand &op,
        float *__restrict__ dst,
        float *__restrict__ dst_gate,
        int M,
        int N,
        int K,
        int SK,
        int plane_stride_rows) noexcept
    {
        if (op.encoding == WeightEncoding::NativeQuantised)
        {
            const int tiles = q8MTiles<ShortChunk>(M) * ((N + 63) >> 6) * SK;
            phaseQ8GemmDispatch<SplitQGate, ShortChunk>(
                smem.base, a_q8, a_scales, op.quantised,
                dst, dst_gate, M, N, K, SK, 0, tiles, plane_stride_rows);
        }
        else
        {
            const int tiles = prefill_fast_float::floatGemm64x64TileCount(M, N, SK);
            prefill_fast_float::phasePrefillFloatGemm64x64<SplitQGate>(
                smem.fgemm, a_fp32, op.floating_weights, toFloatDtype(op.encoding),
                dst, dst_gate, M, N, K, SK, 0, tiles, plane_stride_rows);
        }
    }

    template <bool ShortChunk, bool SkipHC>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillQSAPreFloatKernel(PrefillQSAPreInvocation inv)
    {
        __shared__ PrefillQSAFloatShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        // Phase 0: Replay + row_params_out publication
        phase0PrepareReplay(inv, live_rows);

        if constexpr (SkipHC)
        {
            const bool any_p4_quant =
                (inv.wq.encoding == WeightEncoding::NativeQuantised) ||
                (inv.wk.encoding == WeightEncoding::NativeQuantised) ||
                (inv.wv.encoding == WeightEncoding::NativeQuantised) ||
                (inv.qsa_key.encoding == WeightEncoding::NativeQuantised) ||
                (inv.qsa_query.encoding == WeightEncoding::NativeQuantised);
            if (any_p4_quant)
            {
                phaseSkipHCPrefixQuantizeMixed(
                    inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kPreOffMixedScales)),
                    0u);
            }
        }
        else
        {
            // Phase 1: Optional prev HC write + BranchRMSNorm -> normalized_out + norm_q8 + FP32 inj partials
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kPreOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<true, false>(
                    inv, smem.base, live_rows,
                    reinterpret_cast<int8_t *>(sp(kPreOffNormQ8)),
                    reinterpret_cast<float *>(sp(kPreOffNormScales)),
                    inj_partials, inv_rms_buf, /*skip_norm_fp32_store=*/false, 0u);
            }
            prefillGridSync<0u>(inv.scratch);

            // Phase 1b: Injection completion
            if (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out)
            {
                phase1bReduceInject(inv, reinterpret_cast<float *>(sp(kPreOffInjPartials)), live_rows);
            }
            else if (inv.injection.encoding != WeightEncoding::Absent && inv.injection_out)
            {
                // Compact zero-LDS N=4 injection projection (Q8_0 / BF16 / FP16)
                const int K4 = inv.hidden * 4;
                const int gtid = static_cast<int>(blockIdx.x) * kThreads + freshTid();
                const int gstride = static_cast<int>(gridDim.x) * kThreads;
                const int total = live_rows * 4;
                if (inv.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    const int bpr = K4 >> 5;
                    const auto *nq8 = reinterpret_cast<const int8_t *>(sp(kPreOffNormQ8));
                    const auto *nsc = reinterpret_cast<const float *>(sp(kPreOffNormScales));
                    const auto *wp = static_cast<const std::uint8_t *>(inv.injection.quantised.payload);
                    const auto *ws = static_cast<const std::uint16_t *>(inv.injection.quantised.scales);
                    for (int idx = gtid; idx < total; idx += gstride)
                    {
                        const int r = idx >> 2;
                        const int c = idx & 3;
                        float acc = 0.0f;
                        for (int b = 0; b < bpr; ++b)
                        {
                            const std::size_t ab = static_cast<std::size_t>(r) * bpr + b;
                            const std::size_t wb = static_cast<std::size_t>(b) * 4u + c;
                            const uint4 w0 = *reinterpret_cast<const uint4 *>(wp + (wb << 5u));
                            const uint4 w1 = *reinterpret_cast<const uint4 *>(wp + ((wb << 5u) | 16u));
                            const uint4 a0 = *reinterpret_cast<const uint4 *>(nq8 + (ab << 5u));
                            const uint4 a1 = *reinterpret_cast<const uint4 *>(nq8 + ((ab << 5u) | 16u));
                            int d = rocm_integer_contract::signedDot4(static_cast<int>(a0.x), static_cast<int>(w0.x), 0);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a0.y), static_cast<int>(w0.y), d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a0.z), static_cast<int>(w0.z), d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a0.w), static_cast<int>(w0.w), d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.x), static_cast<int>(w1.x), d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.y), static_cast<int>(w1.y), d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.z), static_cast<int>(w1.z), d);
                            d = rocm_integer_contract::signedDot4(static_cast<int>(a1.w), static_cast<int>(w1.w), d);
                            acc = __fadd_rn(acc, __fmul_rn(static_cast<float>(d), __fmul_rn(__half2float(__ushort_as_half(ws[wb])), nsc[ab])));
                        }
                        inv.injection_out[idx] = acc;
                    }
                }
                else
                {
                    const auto *w16 = static_cast<const std::uint16_t *>(inv.injection.floating_weights);
                    const bool is_bf16 = (inv.injection.encoding == WeightEncoding::BF16);
                    for (int idx = gtid; idx < total; idx += gstride)
                    {
                        const int r = idx >> 2;
                        const int c = idx & 3;
                        const float *arow = inv.normalized_out + static_cast<std::size_t>(r) * K4;
                        const std::uint16_t *wrow = w16 + static_cast<std::size_t>(c) * K4;
                        float acc = 0.0f;
                        for (int k = 0; k < K4; ++k)
                        {
                            const float wv = is_bf16 ? __uint_as_float(static_cast<std::uint32_t>(wrow[k]) << 16u)
                                                     : __half2float(__ushort_as_half(wrow[k]));
                            acc = fmaf(arow[k], wv, acc);
                        }
                        inv.injection_out[idx] = acc;
                    }
                }
                prefillGridSync<1u>(inv.scratch);
            }

            // Phase 2: HC Down [R, 4H]
            {
                const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
                runQSAMixedGemm<false, ShortChunk>(
                    smem, inv.normalized_out,
                    reinterpret_cast<const int8_t *>(sp(kPreOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kPreOffNormScales)),
                    inv.hc_down, reinterpret_cast<float *>(sp(kPreOffDownPartials)), nullptr,
                    live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
            }
            prefillGridSync<2u>(inv.scratch);

            // Phase 2b: Split-K Reduce + /4-SiLU -> activated_down_out + TwoTermQ8
            phase2bDownReducePublish(
                inv, reinterpret_cast<const float *>(sp(kPreOffDownPartials)), live_rows,
                selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5),
                reinterpret_cast<int8_t *>(sp(kPreOffDownP)), reinterpret_cast<float *>(sp(kPreOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kPreOffDownR)), reinterpret_cast<float *>(sp(kPreOffDownRs)));
            prefillGridSync<3u>(inv.scratch);

            // Phase 3: HC Up [4H, R] + ResidualRead -> mixed_out (+ mixed_q8)
            if (inv.hc_up.encoding == WeightEncoding::NativeQuantised && inv.hc_up_two_term)
            {
                prefill_fast_float::phasePrefillQ8TwoTermHCUp(
                    reinterpret_cast<const int8_t *>(sp(kPreOffDownP)),
                    reinterpret_cast<const float *>(sp(kPreOffDownPs)),
                    reinterpret_cast<const int8_t *>(sp(kPreOffDownR)),
                    reinterpret_cast<const float *>(sp(kPreOffDownRs)),
                    static_cast<const std::uint8_t *>(inv.hc_up.quantised.payload),
                    inv.hc_up.quantised.scales,
                    inv.read_logits_out, live_rows, inv.hidden * 4, inv.low_rank >> 5);
                prefillGridSync<4u>(inv.scratch);
                phase3bResidualReadQ8(
                    inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kPreOffMixedScales)),
                    0u);
            }
            else
            {
                const float *act_down = inv.activated_down_out
                    ? inv.activated_down_out
                    : reinterpret_cast<const float *>(sp(kPreOffDownPartials));
                const int up_tiles = prefill_fast_float::floatGemm64x64TileCount(live_rows, inv.hidden * 4, 1);
                prefill_fast_float::phasePrefillFloatGemm64x64<false>(
                    smem.fgemm, act_down, inv.hc_up.floating_weights, toFloatDtype(inv.hc_up.encoding),
                    inv.read_logits_out, nullptr, live_rows, inv.hidden * 4, inv.low_rank,
                    1, 0, up_tiles, inv.row_capacity);
                prefillGridSync<4u>(inv.scratch);
                phase3bResidualReadQ8(
                    inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kPreOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kPreOffMixedScales)),
                    0u);
            }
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
                const float *q_mixed_fp32 = inv.mixed_out + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
                const int8_t *q_mixed_q8 = mixed_q8 + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
                const float *q_mixed_scales = mixed_scales + (term_only ? static_cast<std::size_t>(last_r) * (inv.hidden >> 5) : 0u);
                float *q_dst = inv.Q + (term_only ? static_cast<std::size_t>(last_r) * (inv.wq.n >> 1) : 0u);
                float *gate_dst = inv.fa_gate + (term_only ? static_cast<std::size_t>(last_r) * (inv.wq.n >> 1) : 0u);
                runQSAMixedGemm<true, ShortChunk>(
                    smem, q_mixed_fp32, q_mixed_q8, q_mixed_scales,
                    inv.wq, q_dst, gate_dst, q_rows, inv.wq.n, inv.hidden, 1, q_row_cap);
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
                runQSAMixedGemm<false, ShortChunk>(
                    smem, inv.mixed_out, mixed_q8, mixed_scales,
                    inv.wk, k_dst, nullptr, live_rows, inv.wk.n, inv.hidden, 1, kv_rcap);
                runQSAMixedGemm<false, ShortChunk>(
                    smem, inv.mixed_out, mixed_q8, mixed_scales,
                    inv.wv, v_dst, nullptr, live_rows, inv.wv.n, inv.hidden, 1, kv_rcap);
            }
            const float *q_mixed_fp32 = inv.mixed_out + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
            const int8_t *q_mixed_q8 = mixed_q8 + (term_only ? static_cast<std::size_t>(last_r) * inv.hidden : 0u);
            const float *q_mixed_scales = mixed_scales + (term_only ? static_cast<std::size_t>(last_r) * (inv.hidden >> 5) : 0u);

            // qsa_key_proj [128, H]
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
                    smem.base, mixed_q8, mixed_scales, inv.qsa_key.quantised,
                    inv.qsa_key_out, nullptr, live_rows, inv.qsa_key.n, inv.hidden, 1, 0, kt, inv.row_capacity);
            }
            else if (inv.qsa_key.encoding != WeightEncoding::Absent)
            {
                const int key_plane_stride = splitKCompactPlaneStrideRows(key_rows);
                float *dst = (key_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : inv.qsa_key_out;
                phaseFloatingGemm64x64(
                    smem.base, inv.mixed_out, inv.qsa_key, dst,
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
                            smem.base, q_mixed_q8, q_mixed_scales, inv.qsa_query.quantised,
                            q_idx_out, nullptr, q_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, q_row_cap);
                    }
                    else
                    {
                        prefillGridSync<7u>(inv.scratch);
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : q_idx_out;
                        phaseFloatingGemm64x64(
                            smem.base, q_mixed_fp32, inv.qsa_query, qdst,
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
                            smem.base, q_mixed_q8, q_mixed_scales, inv.qsa_query.quantised,
                            q_idx_out, nullptr, q_rows, inv.qsa_query.n, inv.hidden, 1, 0, qt, q_row_cap);
                    }
                    else
                    {
                        float *qdst = (qry_sk > 1) ? reinterpret_cast<float *>(sp(kPreOffIdxPartials)) : q_idx_out;
                        phaseFloatingGemm64x64(
                            smem.base, q_mixed_fp32, inv.qsa_query, qdst,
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
        phase5QKNormRoPEKVAppend<false, true>(inv, smem.base, live_rows);
    }

    template <bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillQSAPostFloatKernel(PrefillQSAPostInvocation inv)
    {
        __shared__ prefill_fast_float::FloatGemm64x64Shared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };
        const bool term_only = (__builtin_amdgcn_readfirstlane(inv.terminal_row_only ? 1 : 0) != 0);
        const int last_r = __builtin_amdgcn_readfirstlane(live_rows - 1);
        const int post_rows = term_only ? 1 : live_rows;
        const int F = __builtin_amdgcn_readfirstlane(inv.feature_dim);
        const std::size_t row_off = term_only ? static_cast<std::size_t>(last_r) * static_cast<std::size_t>(F) : 0u;

        // Phase 1: In-place sigmoid(fa_gate) * attn_in_out -> FP32
        {
            const int tid = freshTid();
            const int vf = F >> 2;
            const int total_vec = post_rows * vf;
            auto *a4 = reinterpret_cast<float4 *>(inv.attn_in_out + row_off);
            const auto *g4 = reinterpret_cast<const float4 *>(inv.fa_gate + row_off);
            const int gtid = static_cast<int>(blockIdx.x) * kThreads + tid;
            const int gstride = static_cast<int>(gridDim.x) * kThreads;
            for (int vi = gtid; vi < total_vec; vi += gstride)
            {
                const float4 av = a4[vi];
                const float4 gv = g4[vi];
                a4[vi] = make_float4(
                    av.x / (1.0f + __expf(-gv.x)),
                    av.y / (1.0f + __expf(-gv.y)),
                    av.z / (1.0f + __expf(-gv.z)),
                    av.w / (1.0f + __expf(-gv.w)));
            }
        }
        prefillGridSync<0u>(inv.scratch);

        // Phase 2: Floating Wo [H, F] -> wo_out (with optional Split-K for live_rows <= 64)
        const int sk = selectWoSplitK(live_rows, F >> 5);
        const int wo_plane_stride = splitKCompactPlaneStrideRows(post_rows);
        float *dst = (sk > 1) ? reinterpret_cast<float *>(sp(kPostOffWoPartials)) : inv.wo_out;
        const int tiles = prefill_fast_float::floatGemm64x64TileCount(post_rows, inv.hidden, sk);
        prefill_fast_float::phasePrefillFloatGemm64x64<false>(
            smem, inv.attn_in_out + row_off, inv.wo.floating_weights, toFloatDtype(inv.wo.encoding),
            dst, nullptr, post_rows, inv.hidden, F, sk, 0, tiles, wo_plane_stride);
        if (sk > 1)
        {
            prefillGridSync<1u>(inv.scratch);
            phaseReduceSplitK(dst, inv.wo_out, post_rows, inv.hidden, sk, wo_plane_stride);
        }
    }
} // namespace

namespace detail
{
const void *getQSAPreKernelFnFloat(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreFloatKernel<true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreFloatKernel<false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreFloatKernel<true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPreFloatKernel<false, false>);
}

const void *getQSAPostKernelFnFloat(bool short_chunk) noexcept
{
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostFloatKernel<true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillQSAPostFloatKernel<false>);
}
} // namespace detail
} // namespace llaminar2::rocm::retained_prefill_qsa
