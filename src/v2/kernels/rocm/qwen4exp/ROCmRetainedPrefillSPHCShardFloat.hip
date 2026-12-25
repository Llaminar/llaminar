/**
 * @file ROCmRetainedPrefillSPHCShardFloat.hip
 * @brief 3-CTA/CU zero-spill BF16/FP16/FP32 + Q8_0 mixed shard for ROCm persistent
 *        Sequence-Parallel HyperConnections (SP-HC) megakernel with fused PeerPush RS + AG.
 */
#define LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL 0
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHCCommon.hip.inc"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastFloat.cuh"

namespace llaminar2::rocm::retained_prefill_sp_hc
{
namespace
{
    union alignas(16) PrefillSPHCFloatShared
    {
        PrefillSPHCShared base;
        prefill_fast_float::FloatGemm64x64Shared fgemm;
    };
    static_assert(sizeof(PrefillSPHCFloatShared) <= 21504u,
                  "PrefillSPHCFloatShared must fit 21,504 B (3 CTAs/CU on gfx906)");

    __device__ __forceinline__ prefill_fast_float::FloatWeightDtype toFloatDtype(WeightEncoding enc) noexcept
    {
        if (enc == WeightEncoding::FP32) return prefill_fast_float::FloatWeightDtype::FP32;
        if (enc == WeightEncoding::BF16) return prefill_fast_float::FloatWeightDtype::BF16;
        return prefill_fast_float::FloatWeightDtype::FP16;
    }

    template <bool QsaContract, bool ShortChunk>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 2)
#endif
    void rocmRetainedPrefillSPHCFloatKernel(PrefillSPHCInvocation inv)
    {
        __shared__ PrefillSPHCFloatShared smem;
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

            // Phase 1: Optional HC write + BranchRMSNorm -> hc_normalized_out + norm_q8 + FP32/FP16/BF16 inj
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

            const int k_blocks = (inv.hidden * 4) >> 5;
            phase1bReduceInjectFast<QsaContract, false, true>(
                inv, smem.base,
                reinterpret_cast<const float *>(sp(kOffInjPartials)),
                reinterpret_cast<const int8_t *>(sp(kOffNormQ8)),
                reinterpret_cast<const float *>(sp(kOffNormScales)),
                local_live, k_blocks);

            // Phase 2: HC Down [R, 4H] (Q8_0 or BF16/FP16/FP32)
            int down_sk = QsaContract
                ? ((ShortChunk || global_live <= 128) ? 12 : 6)
                : 6;
            if (down_sk > k_blocks) down_sk = (k_blocks > 0) ? k_blocks : 1;
            {
                auto *down_partials = reinterpret_cast<float *>(sp(kOffDownPartials));
                if (inv.hc_down.encoding == WeightEncoding::NativeQuantised)
                {
                    auto *norm_q8 = reinterpret_cast<const int8_t *>(sp(kOffNormQ8));
                    auto *norm_scales = reinterpret_cast<const float *>(sp(kOffNormScales));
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
                else
                {
                    const int tiles = prefill_fast_float::floatGemm64x64TileCount(local_live, inv.low_rank, down_sk);
                    prefill_fast_float::phasePrefillFloatGemm64x64<false>(
                        smem.fgemm, inv.hc_normalized_out,
                        inv.hc_down.floating_weights, toFloatDtype(inv.hc_down.encoding),
                        down_partials, nullptr, local_live, inv.low_rank, inv.hidden * 4,
                        down_sk, 0, tiles, local_live);
                }
            }
            prefillGridSync<1u>(inv.scratch);

            // Phase 2b: Split-K Reduce + /4-SiLU (+ TwoTermQ8 when hc_up is quantised)
            float *act_down_dst = inv.hc_activated_down_out
                ? inv.hc_activated_down_out
                : reinterpret_cast<float *>(sp(kOffDownPartials));
            if (inv.hc_up.encoding == WeightEncoding::NativeQuantised)
            {
                phase2bDownReducePublish<QsaContract>(
                    inv, reinterpret_cast<const float *>(sp(kOffDownPartials)),
                    local_live, down_sk,
                    reinterpret_cast<int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<float *>(sp(kOffDownPs)),
                    reinterpret_cast<int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<float *>(sp(kOffDownRs)));
            }
            else
            {
                const int tid = freshTid();
                const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
                const int total = local_live * R;
                const std::size_t plane_stride = static_cast<std::size_t>(local_live) * static_cast<std::size_t>(R);
                const auto *down_partials = reinterpret_cast<const float *>(sp(kOffDownPartials));
                const int gtid = static_cast<int>(blockIdx.x) * kThreads + tid;
                const int gstride = static_cast<int>(gridDim.x) * kThreads;
                for (int off = gtid; off < total; off += gstride)
                {
                    float sum = 0.0f;
                    for (int s = 0; s < down_sk; ++s)
                        sum += down_partials[static_cast<std::size_t>(off) + static_cast<std::size_t>(s) * plane_stride];
                    if (inv.hc_raw_down_out && inv.hc_raw_down_out != act_down_dst)
                        inv.hc_raw_down_out[off] = sum;
                    const float scaled = sum * 0.25f;
                    const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (!isfinite(val)) __builtin_trap();
                    act_down_dst[off] = val;
                }
            }
            prefillGridSync<2u>(inv.scratch);

            // Phase 3: HC Up [4H, R] + ResidualRead -> local_mixed_out
            if (inv.hc_up.encoding == WeightEncoding::NativeQuantised && inv.hc_up_two_term)
            {
                const auto *inv_rms_buf = reinterpret_cast<const float *>(sp(kOffInjPartials)) +
                    static_cast<std::size_t>(inv.local_row_capacity) * 16u;
                phase3HCUp4ReadToMixed<false, !ShortChunk>(
                    inv, smem.base, local_live,
                    reinterpret_cast<const int8_t *>(sp(kOffDownP)),
                    reinterpret_cast<const float *>(sp(kOffDownPs)),
                    reinterpret_cast<const int8_t *>(sp(kOffDownR)),
                    reinterpret_cast<const float *>(sp(kOffDownRs)),
                    inv_rms_buf);
            }
            else
            {
                const int up_tiles = prefill_fast_float::floatGemm64x64TileCount(local_live, inv.hidden * 4, 1);
                prefill_fast_float::phasePrefillFloatGemm64x64<false>(
                    smem.fgemm, act_down_dst,
                    inv.hc_up.floating_weights, toFloatDtype(inv.hc_up.encoding),
                    inv.hc_read_logits_out, nullptr, local_live, inv.hidden * 4, inv.low_rank,
                    1, 0, up_tiles, inv.local_row_capacity);
                prefillGridSync<3u>(inv.scratch);

                // ResidualRead across 4 branches -> local_mixed_out [local_live, H]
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
                    float mixed = 0.0f;
                    #pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const std::size_t off = row4 + static_cast<std::size_t>(br * H + ch);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(
                            mixed, inv.hc_read_logits_out[off], inv.hc_normalized_out[off]);
                    }
                    inv.local_mixed_out[idx] = mixed * 0.25f;
                }
                prefillGridSync<4u>(inv.scratch);
            }
        }

        phase4PeerPushAllGather(inv, smem.base.peer, inv.local_mixed_out, global_live);
    }
} // namespace

namespace detail
{
const void *getSPHCFloatKernelFn(bool qsa_contract, bool short_chunk) noexcept
{
    if (qsa_contract)
    {
        return short_chunk
            ? reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCFloatKernel<true, true>)
            : reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCFloatKernel<true, false>);
    }
    return short_chunk
        ? reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCFloatKernel<false, true>)
        : reinterpret_cast<const void *>(&rocmRetainedPrefillSPHCFloatKernel<false, false>);
}
} // namespace detail
} // namespace llaminar2::rocm::retained_prefill_sp_hc
