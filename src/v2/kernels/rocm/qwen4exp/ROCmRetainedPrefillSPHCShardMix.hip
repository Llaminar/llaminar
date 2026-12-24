/**
 * @file ROCmRetainedPrefillSPHCShardMix.hip
 * @brief 3-CTA/CU zero-spill mixed `{Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)}` shard for ROCm
 *        persistent Sequence-Parallel HyperConnections (SP-HC) with fused PeerPush RS + AG.
 *
 * Eliminates SP-HC `GeneralCompat` dispatches across ALL 21 Qwen4-35B-A3B GGUFs whenever
 * `hc_down`, `hc_up`, or `hc_injection` use any combination of `{Q4_K, Q5_K, Q6_K, Q8_0}`.
 */
#define LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHCCommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastMix.cuh"

namespace llaminar2::rocm::retained_prefill_sp_hc
{
namespace
{
    union alignas(16) PrefillSPHCMixShared
    {
        PrefillSPHCShared base;
        prefill_fast_dense::DenseGemm64x64Shared dgemm;
        prefill_fast_q6k::Q6KGemm64x64Shared q6gemm;
    };
    static_assert(sizeof(PrefillSPHCMixShared) <= 21504u,
                  "PrefillSPHCMixShared must fit 21,504 B (3 CTAs/CU on gfx906)");

    template <bool QsaContract, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillSPHCMixKernel(PrefillSPHCInvocation inv)
    {
        __shared__ PrefillSPHCMixShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int global_live = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (global_live <= 0)
            return;

        if (phase0PeerPushReduceScatter(inv, smem.base.peer, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = __builtin_amdgcn_readfirstlane(slice.row_count);
        if (local_live > 0)
        {
            auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
                return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
            };

            // Phase 1: Optional HC write + BranchRMSNorm -> hc_normalized_out + norm_q8 + FP32 inj partials
            {
                auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
                auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase1HCWriteNormQ8Inj<QsaContract, ShortChunk, false, true>(
                    inv, smem.base, local_live, global_live, slice.row_start,
                    reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<float *>(sp(kOffNormScales)),
                    inj_partials, inv_rms_buf, /*skip_norm_fp32_store=*/false, 0u);
            }
            prefillGridSync<0u>(inv.scratch);

            // Phase 1b: Injection completion (FP32 / FP16 / BF16 / Q8_0 / Q6_K / Q5_K / Q4_K)
            const int k_blocks = (inv.hidden * 4) >> 5;
            if (inv.hc_injection_out != nullptr &&
                inv.hc_injection.encoding == WeightEncoding::NativeQuantised &&
                inv.hc_injection.quantised.codebook_id != 19u)
            {
                prefill_fast_mix::phaseFastQ4568SmallN4(
                    reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kOffNormScales)),
                    inv.hc_injection.quantised, inv.hc_injection_out, local_live, inv.hidden * 4);
            }
            else
            {
                phase1bReduceInjectFast<QsaContract, false, true>(
                    inv, smem.base,
                    reinterpret_cast<const float *>(sp(kOffInjPartials)),
                    reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                    reinterpret_cast<const float *>(sp(kOffNormScales)),
                    local_live, k_blocks);
            }

            // Phase 2: HC Down [R, 4H] across {Q8_0(19), Q6_K(8), Q5_K(7), Q4_K(5)}
            int down_sk = QsaContract
                ? ((ShortChunk || global_live <= 128) ? 12 : 6)
                : 6;
            if (down_sk > k_blocks) down_sk = (k_blocks > 0) ? k_blocks : 1;
            {
                auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kOffNormQ8));
                auto *norm_scales = reinterpret_cast<const float *>(sp(kOffNormScales));
                auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
                const int dn_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_down.quantised.codebook_id));
                const int m_t = (local_live + 31) >> 5;
                const int n_t = (inv.low_rank + 63) >> 6;
                const int tiles32 = m_t * n_t * down_sk;
                if (dn_cb == 19)
                {
                    if constexpr (ShortChunk)
                    {
                        if constexpr (QsaContract)
                            phaseQ8Down32x64K2(smem.base, norm_q8, norm_scales, inv.hc_down.quantised,
                                down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                        else
                            phaseQ8Down32x32K4(smem.base, norm_q8, norm_scales, inv.hc_down.quantised,
                                down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live);
                    }
                    else
                    {
                        phaseQ8Down32x64SeqK<false>(smem.base, norm_q8, norm_scales, inv.hc_down.quantised,
                            down_partials, local_live, inv.low_rank, inv.hidden * 4, down_sk, local_live, k_blocks);
                    }
                }
                else if (dn_cb == 8)
                {
                    prefill_fast_q6k::phaseQ6KGemm32x64K2<false>(
                        &smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, local_live, inv.low_rank, inv.hidden * 4,
                        down_sk, 0, tiles32, local_live);
                }
                else if (dn_cb == 7)
                {
                    prefill_fast_dense::phaseFastDenseGemm32x64K2<7, false>(
                        &smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, local_live, inv.low_rank, inv.hidden * 4,
                        down_sk, 0, tiles32, local_live);
                }
                else
                {
                    prefill_fast_dense::phaseFastDenseGemm32x64K2<5, false>(
                        &smem, norm_q8, norm_scales, inv.hc_down.quantised,
                        down_partials, nullptr, local_live, inv.low_rank, inv.hidden * 4,
                        down_sk, 0, tiles32, local_live);
                }
            }
            prefillGridSync<1u>(inv.scratch);

            // Phase 2b: Split-K Reduce + /4-SiLU + TwoTermQ8
            phase2bDownReducePublish<QsaContract>(
                inv, reinterpret_cast<const float *>(sp(kOffDownPartials)),
                local_live, down_sk,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
            prefillGridSync<2u>(inv.scratch);

            // Phase 3: TwoTermQ8 HC_Up across {Q4_K(5), Q5_K(7), Q6_K(8), Q8_0(19)} + ResidualRead
            prefill_fast_mix::phaseFastQ4568TwoTermHCUp(
                &smem,
                reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                reinterpret_cast<const float *>(sp(kOffDownPs)),
                reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                reinterpret_cast<const float *>(sp(kOffDownRs)),
                inv.hc_up.quantised, inv.hc_read_logits_out,
                local_live, inv.hidden * 4, inv.low_rank >> 5);
            prefillGridSync<3u>(inv.scratch);

            // ResidualRead across 4 branches -> local_mixed_out [local_live, H]
            {
                const int tid = freshTid();
                const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
                const int total = local_live * H;
                const int gtid = static_cast<int>(blockIdx.x) * kThreads + tid;
                const int gstride = static_cast<int>(gridDim.x) * kThreads;
                for (int idx = gtid; idx < total; idx += gstride)
                {
                    const int row = idx / H;
                    const int ch = idx - row * H;
                    const std::size_t row4 = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H);
                    float acc = 0.0f;
                    #pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const std::size_t off = row4 + static_cast<std::size_t>(br * H + ch);
                        const float lg = inv.hc_read_logits_out[off];
                        const float nv = inv.hc_normalized_out[off];
                        acc = qwen4exp::branch_norm_native::appendReadBranch(acc, lg, nv);
                    }
                    inv.local_mixed_out[idx] = acc * 0.25f;
                }
            }
        }

        phase4PeerPushAllGather(inv, smem.base.peer, inv.local_mixed_out, global_live);
    }
} // namespace

namespace detail
{
const void *getSPHCMixKernelFn(bool qsa_contract, bool short_chunk) noexcept
{
    if (qsa_contract)
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCMixKernel<true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCMixKernel<true, false>);
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCMixKernel<false, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCMixKernel<false, false>);
}
} // namespace detail
} // namespace llaminar2::rocm::retained_prefill_sp_hc
