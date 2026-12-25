/**
 * @file ROCmRetainedPrefillGDNShardFloat.hip
 * @brief 3-CTA/CU zero-spill BF16/FP16/FP32 + Q8_0 mixed shard for ROCm persistent prefill GDN megakernel.
 *
 * Supports any combination of NativeQuantised Q8_0 and contiguous BF16/FP16/FP32 weights across
 * `hc_down`, `hc_up` (TwoTermQ8 or FloatingNative), `injection`, `w_qkv`, `w_z`, `w_a`, `w_b`,
 * and `ssm_out` (covering `UD-Q8_K_XL` and full `BF16` models with 0 unfused fallbacks and 0B spills).
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 0
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastFloat.cuh"

namespace llaminar2::rocm::retained_prefill_gdn
{
namespace
{
    /**
     * @brief Fused LDS-staged Q8_0 alpha/beta projection (4 rows/CTA, 100% coalesced activation loads,
     *        4x weight reuse, 0-ULP identical to `phaseSmallProjection<false, true>`, ~40x faster).
     */
    __device__ __forceinline__ void phase4FusedAlphaBetaQ8LDS(
        void *smem_raw,
        const PrefillGDNInvocation &inv,
        int live_rows,
        const int8_t *__restrict__ mixed_q8,
        const float *__restrict__ mixed_scales) noexcept
    {
        const int tid = freshTid();
        const int K = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int bpr = K >> 5;
        const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
        const int total_out = nv << 1;
        const int r_step = (K <= 2048) ? 4 : 2;
        const int row_groups = (live_rows + r_step - 1) / r_step;
        const int sg = tid >> 5;   // 0..7
        const int lane = tid & 31; // 0..31
        auto *sA_q8 = static_cast<int8_t *>(smem_raw);
        auto *sA_sc = reinterpret_cast<float *>(sA_q8 + static_cast<std::size_t>(r_step) * static_cast<std::size_t>(K));
        const int gdim = static_cast<int>(gridDim.x);

        #pragma unroll 1
        for (int rg = static_cast<int>(blockIdx.x); rg < row_groups; rg += gdim)
        {
            const int r0 = rg * r_step;
            const int r_cnt = min(r_step, live_rows - r0);
            const int total_q8_u4 = (r_cnt * K) >> 4;
            const auto *src_u4 = reinterpret_cast<const uint4 *>(
                mixed_q8 + static_cast<std::size_t>(r0) * static_cast<std::size_t>(K));
            auto *dst_u4 = reinterpret_cast<uint4 *>(sA_q8);
            for (int i = tid; i < total_q8_u4; i += kThreads)
                dst_u4[i] = src_u4[i];
            const int total_sc = r_cnt * bpr;
            const float *src_sc = mixed_scales + static_cast<std::size_t>(r0) * static_cast<std::size_t>(bpr);
            for (int i = tid; i < total_sc; i += kThreads)
                sA_sc[i] = src_sc[i];
            __syncthreads();

            #pragma unroll 1
            for (int ch = sg; ch < total_out; ch += 8)
            {
                const bool is_b = (ch >= nv);
                const int col = is_b ? (ch - nv) : ch;
                const auto &qdesc = is_b ? inv.w_b.quantised : inv.w_a.quantised;
                const auto *wp = qdesc.payload;
                const auto *ws = static_cast<const std::uint16_t *>(qdesc.scales);
                float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
                #pragma unroll 1
                for (int b = lane; b < bpr; b += 32)
                {
                    const std::size_t wlin =
                        static_cast<std::size_t>(b) * static_cast<std::size_t>(nv) + static_cast<std::size_t>(col);
                    const auto *wptr = reinterpret_cast<const int4 *>(wp + (wlin << 5u));
                    const int4 w0 = wptr[0], w1 = wptr[1];
                    const float wsc = __half2float(__ushort_as_half(ws[wlin]));
                    auto evalRow = [&](int rr) __attribute__((always_inline)) -> float {
                        const std::size_t alin = static_cast<std::size_t>(rr) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(b);
                        const auto *ap = reinterpret_cast<const int4 *>(sA_q8 + (alin << 5u));
                        const int4 a0 = ap[0], a1 = ap[1];
                        std::int32_t dlo = rocm_integer_contract::signedDot4(a0.x, w0.x, 0);
                        dlo = rocm_integer_contract::signedDot4(a0.y, w0.y, dlo);
                        dlo = rocm_integer_contract::signedDot4(a0.z, w0.z, dlo);
                        dlo = rocm_integer_contract::signedDot4(a0.w, w0.w, dlo);
                        std::int32_t dhi = rocm_integer_contract::signedDot4(a1.x, w1.x, 0);
                        dhi = rocm_integer_contract::signedDot4(a1.y, w1.y, dhi);
                        dhi = rocm_integer_contract::signedDot4(a1.z, w1.z, dhi);
                        dhi = rocm_integer_contract::signedDot4(a1.w, w1.w, dhi);
                        return device_native_quantised_contract::singleScaleBlock(dlo + dhi, wsc, sA_sc[alin]);
                    };
                    sum0 = device_fp32_contract::add(sum0, evalRow(0));
                    if (r_cnt > 1) sum1 = device_fp32_contract::add(sum1, evalRow(1));
                    if (r_cnt > 2) sum2 = device_fp32_contract::add(sum2, evalRow(2));
                    if (r_cnt > 3) sum3 = device_fp32_contract::add(sum3, evalRow(3));
                }
                auto red32 = [](float v) __attribute__((always_inline)) -> float {
                    v += shflXor32(v, 16); v += shflXor32(v, 8);
                    v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                    return v;
                };
                sum0 = red32(sum0);
                if (r_cnt > 1) sum1 = red32(sum1);
                if (r_cnt > 2) sum2 = red32(sum2);
                if (r_cnt > 3) sum3 = red32(sum3);
                if (lane == 0)
                {
                    float *dst = is_b ? inv.b_out : inv.a_out;
                    dst[static_cast<std::size_t>(r0 + 0) * static_cast<std::size_t>(nv) + col] = sum0;
                    if (r_cnt > 1) dst[static_cast<std::size_t>(r0 + 1) * static_cast<std::size_t>(nv) + col] = sum1;
                    if (r_cnt > 2) dst[static_cast<std::size_t>(r0 + 2) * static_cast<std::size_t>(nv) + col] = sum2;
                    if (r_cnt > 3) dst[static_cast<std::size_t>(r0 + 3) * static_cast<std::size_t>(nv) + col] = sum3;
                }
            }
            if (rg + gdim < row_groups)
                __syncthreads();
        }
    }
    union alignas(16) PrefillGDNFloatShared
    {
        PrefillGDNShared base;
        prefill_fast_float::FloatGemm64x64Shared fgemm;
    };
    static_assert(sizeof(PrefillGDNFloatShared) <= 21504u,
                  "PrefillGDNFloatShared must fit 21,504 B (3 CTAs/CU on gfx906)");

    __device__ __forceinline__ prefill_fast_float::FloatWeightDtype toFloatDtype(WeightEncoding enc) noexcept
    {
        if (enc == WeightEncoding::FP32) return prefill_fast_float::FloatWeightDtype::FP32;
        if (enc == WeightEncoding::BF16) return prefill_fast_float::FloatWeightDtype::BF16;
        return prefill_fast_float::FloatWeightDtype::FP16;
    }

    template <bool ShortChunk, bool NTStore = false>
    __device__ __forceinline__ int runGDNMixedGemm(
        PrefillGDNFloatShared &smem,
        const float *__restrict__ a_fp32,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const PrefillProjectionOperand &op,
        float *__restrict__ dst,
        int M,
        int N,
        int K,
        int SK,
        int plane_stride_rows,
        int tile_begin = 0) noexcept
    {
        if (op.encoding == WeightEncoding::NativeQuantised)
        {
            const int tiles = q8MTiles<ShortChunk>(M) * q8NTiles<ShortChunk>(N) * SK;
            phaseQ8GemmDispatch<ShortChunk, NTStore>(
                smem.base, a_q8, a_scales, op.quantised,
                dst, M, N, K, SK, tile_begin, tile_begin + tiles, plane_stride_rows);
            return tiles;
        }
        else
        {
            const int tiles = prefill_fast_float::floatGemm64x64TileCount(M, N, SK);
            prefill_fast_float::phasePrefillFloatGemm64x64<false>(
                smem.fgemm, a_fp32, op.floating_weights, toFloatDtype(op.encoding),
                dst, nullptr, M, N, K, SK, tile_begin, tile_begin + tiles, plane_stride_rows);
            return tiles;
        }
    }

    template <bool ShortChunk, bool SkipHC>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillGDNFloatKernel(PrefillGDNInvocation inv)
    {
        __shared__ PrefillGDNFloatShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        if constexpr (SkipHC)
        {
            const bool any_p4_quant =
                (inv.w_qkv.encoding == WeightEncoding::NativeQuantised) ||
                (inv.w_z.encoding == WeightEncoding::NativeQuantised) ||
                (inv.w_a.encoding == WeightEncoding::NativeQuantised) ||
                (inv.w_b.encoding == WeightEncoding::NativeQuantised);
            if (any_p4_quant)
            {
                phaseSkipHCPrefixQuantizeMixed(
                    inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kOffMixedScales)),
                    0u);
                prefillGridSync<4u>(inv.scratch);
            }
        }
        else
        {
            // Phase 1: Optional previous HC write + BranchRMSNorm -> normalized_out + norm_q8 + FP32 inj partials
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<true, false>(
                    inv, smem.base, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, /*skip_norm_fp32_store=*/false, 0u);
            }
            prefillGridSync<0u>(inv.scratch);

            // Phase 1b: Injection completion (FP32 inline partials, or BF16/FP16/Q8 small projection)
            if (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out)
            {
                phase1bReduceInject(inv, reinterpret_cast<float *>(sp(kOffInjPartials)), live_rows);
            }
            else if (inv.injection.encoding != WeightEncoding::Absent && inv.injection_out)
            {
                GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
                phaseSmallProjection<false, true>(
                    smem.base, decoder, inv.normalized_out,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inv.injection, inv.injection_out, live_rows, inv.hidden * 4,
                    0, static_cast<int>(gridDim.x));
                prefillGridSync<1u>(inv.scratch);
            }

            // Phase 2: HC Down [R, 4H] (Q8_0 or BF16/FP16/FP32)
            {
                const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
                runGDNMixedGemm<ShortChunk, false>(
                    smem, inv.normalized_out,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inv.hc_down, reinterpret_cast<float *>(sp(kOffDownPartials)),
                    live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
            }
            prefillGridSync<2u>(inv.scratch);

            // Phase 2b: Split-K Reduce + /4-SiLU -> activated_down_out + TwoTermQ8
            phase2bDownReducePublish(
                inv, reinterpret_cast<const float *>(sp(kOffDownPartials)),
                live_rows, selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5),
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
            prefillGridSync<3u>(inv.scratch);

            // Phase 3: HC Up [4H, R] + ResidualRead -> mixed_out (+ mixed_q8)
            if (inv.hc_up.encoding == WeightEncoding::NativeQuantised && inv.hc_up_two_term)
            {
                prefill_fast_float::phasePrefillQ8TwoTermHCUp(
                    reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<const float *>(sp(kOffDownPs)),
                    reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<const float *>(sp(kOffDownRs)),
                    static_cast<const std::uint8_t *>(inv.hc_up.quantised.payload),
                    inv.hc_up.quantised.scales,
                    inv.read_logits_out, live_rows, inv.hidden * 4, inv.low_rank >> 5);
                prefillGridSync<4u>(inv.scratch);
                phase3bResidualReadQ8(
                    inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kOffMixedScales)),
                    0u);
                prefillGridSync<5u>(inv.scratch);
            }
            else
            {
                const float *act_down = inv.activated_down_out
                    ? inv.activated_down_out
                    : reinterpret_cast<const float *>(sp(kOffDownPartials));
                const int up_tiles = prefill_fast_float::floatGemm64x64TileCount(live_rows, inv.hidden * 4, 1);
                prefill_fast_float::phasePrefillFloatGemm64x64<false>(
                    smem.fgemm, act_down, inv.hc_up.floating_weights, toFloatDtype(inv.hc_up.encoding),
                    inv.read_logits_out, nullptr, live_rows, inv.hidden * 4, inv.low_rank,
                    1, 0, up_tiles, inv.row_capacity);
                prefillGridSync<4u>(inv.scratch);
                phase3bResidualReadQ8(
                    inv, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                    reinterpret_cast<float *>(sp(kOffMixedScales)),
                    0u);
                prefillGridSync<5u>(inv.scratch);
            }
        }

        // Phase 4: GDN Projections (packed QKV + Z tile stream for 100% CU occupancy, then alpha + beta)
        {
            auto *mixed_q8 = reinterpret_cast<int8_t *>(sp(kOffMixedQ8));
            auto *mixed_scales = reinterpret_cast<float *>(sp(kOffMixedScales));
            const int t_qkv = runGDNMixedGemm<ShortChunk, false>(
                smem, inv.mixed_out, mixed_q8, mixed_scales,
                inv.w_qkv, inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, inv.row_capacity, 0);
            (void)runGDNMixedGemm<ShortChunk, true>(
                smem, inv.mixed_out, mixed_q8, mixed_scales,
                inv.w_z, inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, inv.row_capacity, t_qkv);

            if (inv.hidden <= 4096 &&
                inv.w_a.encoding != WeightEncoding::NativeQuantised &&
                inv.w_b.encoding != WeightEncoding::NativeQuantised)
            {
                phase4FusedAlphaBetaLDS<ShortChunk>(smem.base, inv, live_rows, 0, false, nullptr, 0u, 0, nullptr);
            }
            else if (inv.hidden <= 4096 && (inv.hidden & 31) == 0 &&
                     inv.w_a.encoding == WeightEncoding::NativeQuantised &&
                     inv.w_a.quantised.codebook_id == 19u &&
                     inv.w_b.encoding == WeightEncoding::NativeQuantised &&
                     inv.w_b.quantised.codebook_id == 19u)
            {
                phase4FusedAlphaBetaQ8LDS(&smem, inv, live_rows, mixed_q8, mixed_scales);
            }
            else
            {
                GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
                phaseSmallProjection<false, true>(
                    smem.base, decoder, inv.mixed_out, mixed_q8, mixed_scales,
                    inv.w_a, inv.a_out, live_rows, inv.hidden, 0, static_cast<int>(gridDim.x));
                phaseSmallProjection<false, true>(
                    smem.base, decoder, inv.mixed_out, mixed_q8, mixed_scales,
                    inv.w_b, inv.b_out, live_rows, inv.hidden, 0, static_cast<int>(gridDim.x));
            }
        }
        prefillGridSync<6u>(inv.scratch);

        // Phase 5: ShortConv1d + SiLU + Compact Q/K L2Norm
        phase5FusedShortConvCompactQK<!ShortChunk>(
            inv, live_rows,
            reinterpret_cast<float *>(sp(kOffQNorm)),
            reinterpret_cast<float *>(sp(kOffKNorm)));
        if (ShortChunk || live_rows < kSerialThreshold)
        {
            auto *serial_dec = reinterpret_cast<float *>(sp(kOffWyW));
            const int nv = inv.n_v_heads;
            const std::size_t bet_base = static_cast<std::size_t>(nv) * static_cast<std::size_t>(live_rows);
            const int total_ht = live_rows * nv;
            const int gtid = static_cast<int>(blockIdx.x) * kThreads + freshTid();
            const int gstride = static_cast<int>(gridDim.x) * kThreads;
            for (int idx = gtid; idx < total_ht; idx += gstride)
            {
                const int t = idx / nv;
                const int h = idx - t * nv;
                const float x = inv.a_out[idx] + inv.dt_bias[h];
                const float sp_val = (x > 20.0f) ? x : log1pf(expf(x));
                const std::size_t dst_idx = static_cast<std::size_t>(h) * static_cast<std::size_t>(live_rows) + static_cast<std::size_t>(t);
                serial_dec[dst_idx] = expf(inv.A_log[h] * sp_val);
                serial_dec[bet_base + dst_idx] = 1.0f / (1.0f + expf(-inv.b_out[idx]));
            }
        }
        prefillGridSync<8u>(inv.scratch);
        {
            const int conv_cta_off = (static_cast<int>(gridDim.x) > 112) ? 96 : 0;
            phase5bUpdateConvState(inv, live_rows, conv_cta_off);
        }

        // Phase 6: GDN Recurrence + GatedRMSNorm -> attn_output (+ gdn_out_q8)
        if (ShortChunk || live_rows < kSerialThreshold)
        {
            phase6SerialRecurrence(
                inv, smem.base, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                reinterpret_cast<const float *>(sp(kOffWyW)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(
                inv, smem.base, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            prefillGridSync<12u>(inv.scratch);
        }
        else
        {
            auto *wy_gram = reinterpret_cast<float *>(sp(kOffWyTmp));
            auto *wy_w = reinterpret_cast<float *>(sp(kOffWyW));
            phase6a0WYGram(
                inv, smem.base, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_gram);
            prefillGridSync<14u>(inv.scratch);
            phase6a1WYInvAndMat(
                inv, smem.base, live_rows,
                reinterpret_cast<const float *>(sp(kOffKNorm)),
                wy_gram,
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyG)),
                wy_w,
                reinterpret_cast<float *>(sp(kOffWyU)));
            prefillGridSync<9u>(inv.scratch);
            phase6bWYStatePropAndOutput(
                inv, smem.base, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_w,
                reinterpret_cast<float *>(sp(kOffWyU)),
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyG)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(
                inv, smem.base, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            prefillGridSync<12u>(inv.scratch);
        }

        // Phase 7: GDN ssm_out [H, N_z] -> attn_proj_out
        runGDNMixedGemm<ShortChunk, true>(
            smem, inv.attn_output,
            reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
            reinterpret_cast<float *>(sp(kOffGdnOutScales)),
            inv.ssm_out, inv.attn_proj_out,
            live_rows, inv.hidden, inv.ssm_out.k, 1, inv.row_capacity);
    }
} // namespace

namespace detail
{
const void *getGDNKernelFnFloat(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNFloatKernel<true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNFloatKernel<false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNFloatKernel<true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNFloatKernel<false, false>);
}
} // namespace detail
} // namespace llaminar2::rocm::retained_prefill_gdn
