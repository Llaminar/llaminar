/**
 * @file ROCmRetainedPrefillGDNShardMix.hip
 * @brief 3-CTA/CU zero-spill phase-dispatched `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}`
 *        shard for ROCm persistent prefill GDN megakernel.
 *
 * Eliminates ALL prefill GDN `GeneralCompat` dispatches across ALL 21 Qwen4-35B-A3B GGUFs
 * (arbitrary combinations of `hc_down`, `hc_up`, `w_qkv`, `w_z`, `ssm_out` in `{Q4_K, Q5_K, Q6_K, Q8_0}`
 * and `w_a/w_b` in `{Q8_0, FP16, BF16, FP32}`).
 */
#define LLAMINAR_PREFILL_GDN_ENABLE_Q6K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_Q45K 1
#define LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDNCommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastMix.cuh"

namespace llaminar2::rocm::retained_prefill_gdn
{
namespace
{
    template <bool ShortChunk>
    __device__ __forceinline__ void runGDNQ4568Gemm(
        PrefillGDNShared &smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst,
        int M,
        int N,
        int K,
        int SK,
        int plane_stride_rows) noexcept
    {
        const int cb = __builtin_amdgcn_readfirstlane(static_cast<int>(W.codebook_id));
        const int m_t = q8MTiles<ShortChunk>(M);
        const int n_t64 = (N + 63) >> 6;
        const int tiles64 = m_t * n_t64 * SK;
        if (cb == 19)
        {
            const int tiles = m_t * q8NTiles<ShortChunk>(N) * SK;
            phaseQ8GemmDispatch<ShortChunk, false>(
                smem, a_q8, a_scales, W, dst, M, N, K, SK, 0, tiles, plane_stride_rows);
        }
        else if (cb == 8)
        {
            if constexpr (ShortChunk)
                prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                    &smem, a_q8, a_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_q6k::phaseQ6KGemm64x64<false>(
                    &smem, a_q8, a_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
        else if (cb == 7)
        {
            if constexpr (ShortChunk)
                prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                    &smem, a_q8, a_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_dense::phaseFastDenseGemm64x64<7, false>(
                    &smem, a_q8, a_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
        else
        {
            if constexpr (ShortChunk)
                prefill_fast_dense::phaseFastDenseGemm32x64K2<5, false>(
                    &smem, a_q8, a_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
            else
                prefill_fast_dense::phaseFastDenseGemm64x64<5, false>(
                    &smem, a_q8, a_scales, W, dst, nullptr, M, N, K, SK, 0, tiles64, plane_stride_rows);
        }
    }

    template <bool ShortChunk, bool SkipHC>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillGDNMixKernel(PrefillGDNInvocation inv)
    {
        __shared__ PrefillGDNShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        if constexpr (SkipHC)
        {
            phaseSkipHCPrefixQuantizeMixed(
                inv, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                reinterpret_cast<float *>(sp(kOffMixedScales)),
                0u);
            prefillGridSync<4u>(inv.scratch);
        }
        else
        {
            // Phase 1: Optional previous HC write + BranchRMSNorm -> normalized_out + norm_q8 + FP32 inj partials
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<true, false>(
                    inv, smem, live_rows,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, /*skip_norm_fp32_store=*/false, 0u);
            }
            prefillGridSync<0u>(inv.scratch);

            // Phase 1b: Injection completion
            if (inv.injection.encoding == WeightEncoding::FP32 && inv.injection_out)
            {
                phase1bReduceInject(inv, reinterpret_cast<float *>(sp(kOffInjPartials)), live_rows);
            }
            else if (inv.injection.encoding == WeightEncoding::NativeQuantised && inv.injection_out)
            {
                prefill_fast_mix::phaseFastQ4568SmallN4(
                    reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kOffNormScales)),
                    inv.injection.quantised, inv.injection_out, live_rows, inv.hidden * 4);
                prefillGridSync<1u>(inv.scratch);
            }

            // Phase 2: HC Down [R, 4H]
            {
                const int sk_down = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
                runGDNQ4568Gemm<ShortChunk>(
                    smem,
                    reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kOffNormScales)),
                    inv.hc_down.quantised, reinterpret_cast<float *>(sp(kOffDownPartials)),
                    live_rows, inv.low_rank, inv.hidden * 4, sk_down, live_rows);
            }
            prefillGridSync<2u>(inv.scratch);

            // Phase 2b: Split-K Reduce + /4-SiLU + TwoTermQ8
            phase2bDownReducePublish(
                inv, reinterpret_cast<const float *>(sp(kOffDownPartials)),
                live_rows, selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5),
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
            prefillGridSync<3u>(inv.scratch);

            // Phase 3: TwoTermQ8 HC_Up across {Q4_K, Q5_K, Q6_K, Q8_0} + ResidualRead -> mixed_out + mixed_q8
            prefill_fast_mix::phaseFastQ4568TwoTermHCUp(
                &smem,
                reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                reinterpret_cast<const float *>(sp(kOffDownPs)),
                reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                reinterpret_cast<const float *>(sp(kOffDownRs)),
                inv.hc_up.quantised, inv.read_logits_out,
                live_rows, inv.hidden * 4, inv.low_rank >> 5);
            prefillGridSync<4u>(inv.scratch);
            phase3bResidualReadQ8(
                inv, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                reinterpret_cast<float *>(sp(kOffMixedScales)),
                0u);
            prefillGridSync<5u>(inv.scratch);
        }

        // Phase 4: GDN Projections (QKV + Z + alpha + beta)
        {
            auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
            auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
            runGDNQ4568Gemm<ShortChunk>(
                smem, mixed_q8, mixed_scales,
                inv.w_qkv.quantised, inv.qkv_out, live_rows, inv.w_qkv.n, inv.hidden, 1, inv.row_capacity);
            runGDNQ4568Gemm<ShortChunk>(
                smem, mixed_q8, mixed_scales,
                inv.w_z.quantised, inv.z_out, live_rows, inv.w_z.n, inv.hidden, 1, inv.row_capacity);

            if (inv.hidden <= 4096 &&
                inv.w_a.encoding != WeightEncoding::NativeQuantised &&
                inv.w_b.encoding != WeightEncoding::NativeQuantised)
            {
                phase4FusedAlphaBetaLDS<ShortChunk>(smem, inv, live_rows, 0, false, nullptr, 0u, 0, nullptr);
            }
            else if (inv.hidden <= 4096 && (inv.hidden & 31) == 0 &&
                     inv.w_a.encoding == WeightEncoding::NativeQuantised &&
                     inv.w_a.quantised.codebook_id == 19u &&
                     inv.w_b.encoding == WeightEncoding::NativeQuantised &&
                     inv.w_b.quantised.codebook_id == 19u)
            {
                const int tid = freshTid();
                const int K = __builtin_amdgcn_readfirstlane(inv.hidden);
                const int bpr = K >> 5;
                const int nv = __builtin_amdgcn_readfirstlane(inv.n_v_heads);
                const int total_out = nv << 1;
                const int r_step = (K <= 2048) ? 4 : 2;
                const int row_groups = (live_rows + r_step - 1) / r_step;
                const int sg = tid >> 5;
                const int lane = tid & 31;
                auto *sA_q8 = reinterpret_cast<int8_t *>(&smem);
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
            else
            {
                GDNDecoder decoder = makeGDNDecoder(inv.iq_tables);
                phaseSmallProjection<false, true>(
                    smem, decoder, inv.mixed_out, mixed_q8, mixed_scales,
                    inv.w_a, inv.a_out, live_rows, inv.hidden, 0, static_cast<int>(gridDim.x));
                phaseSmallProjection<false, true>(
                    smem, decoder, inv.mixed_out, mixed_q8, mixed_scales,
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

        // Phase 6: GDN Recurrence + GatedRMSNorm -> gdn_out_q8
        if (ShortChunk || live_rows < kSerialThreshold)
        {
            phase6SerialRecurrence(
                inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                reinterpret_cast<const float *>(sp(kOffWyW)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(
                inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            prefillGridSync<12u>(inv.scratch);
        }
        else
        {
            auto *wy_gram = reinterpret_cast<float *>(sp(kOffWyTmp));
            auto *wy_w = reinterpret_cast<float *>(sp(kOffWyW));
            phase6a0WYGram(
                inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_gram);
            prefillGridSync<14u>(inv.scratch);
            phase6a1WYInvAndMat(
                inv, smem, live_rows,
                reinterpret_cast<const float *>(sp(kOffKNorm)),
                wy_gram,
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyG)),
                wy_w,
                reinterpret_cast<float *>(sp(kOffWyU)));
            prefillGridSync<9u>(inv.scratch);
            phase6bWYStatePropAndOutput(
                inv, smem, live_rows,
                reinterpret_cast<float *>(sp(kOffQNorm)),
                reinterpret_cast<float *>(sp(kOffKNorm)),
                wy_w,
                reinterpret_cast<float *>(sp(kOffWyU)),
                reinterpret_cast<float *>(sp(kOffWyQkt)),
                reinterpret_cast<float *>(sp(kOffWyG)));
            prefillGridSync<11u>(inv.scratch);
            phase6dGatedNormSingleQ8(
                inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffGdnOutQ8)),
                reinterpret_cast<float *>(sp(kOffGdnOutScales)));
            prefillGridSync<12u>(inv.scratch);
        }

        // Phase 7: GDN ssm_out [H, N_z] -> attn_proj_out
        runGDNQ4568Gemm<ShortChunk>(
            smem,
            reinterpret_cast<const int8_t *>(sp(kOffGdnOutQ8)),
            reinterpret_cast<const float *>(sp(kOffGdnOutScales)),
            inv.ssm_out.quantised, inv.attn_proj_out,
            live_rows, inv.hidden, inv.ssm_out.k, 1, inv.row_capacity);
    }
} // namespace

namespace detail
{
const void *getGDNKernelFnMix(bool short_chunk, bool skip_hc) noexcept
{
    if (skip_hc)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNMixKernel<true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNMixKernel<false, true>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillGDNMixKernel<true, false>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillGDNMixKernel<false, false>);
}
} // namespace detail
} // namespace llaminar2::rocm::retained_prefill_gdn
