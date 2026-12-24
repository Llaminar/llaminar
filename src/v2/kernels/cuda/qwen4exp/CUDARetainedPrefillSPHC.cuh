/**
 * @file CUDARetainedPrefillSPHC.cuh
 * @brief Shared CUDA device kernel template for fast Q8_0 IMMA and universal 23-codebook SP-HC shards.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillSPHC.h"
#include "kernels/cuda/ops/CUDAPeerPushRowShardedInline.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillHCUp.cuh"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"

#include <cooperative_groups.h>

namespace llaminar2::cuda::retained_prefill_sp_hc
{
namespace detail
{
    const void *getCUDASPHCCompatKernelFn() noexcept;

    union alignas(128) PrefillSPHCShared
    {
        struct
        {
            float red[256];
            float row[2560];
        } norm_work;
        retained_prefill::PrefillImmaShared imma;
        retained_prefill::PrefillTwoTermImmaShared two_term;
        float norm_256[256];
    };
    static_assert(sizeof(PrefillSPHCShared) <= 25600u,
                  "PrefillSPHCShared must fit 25,600 B for 2-CTA/SM occupancy");

    /** @brief Optional Phase 0: fused Bulk128/256 PeerPush ReduceScatter -> prev_write_block + grid sync. */
    __device__ __forceinline__ bool phase0CUDAPeerPushReduceScatter(
        const PrefillSPHCInvocation &inv,
        int global_live) noexcept
    {
        if (!inv.peer_rs_input)
            return false;
        const std::size_t peer_blocks = llaminar2::cuda::peer_push_row_sharded::cudaFusedPeerPushBlocks(
            inv.peer_push.layout, static_cast<std::size_t>(gridDim.x));
        if (inv.peer_rs_via_fp16)
        {
            (void)llaminar2::cuda::peer_push_row_sharded::cudaPeerPushReduceScatterRowsFP32ViaFP16Inline(
                inv.peer_push, inv.peer_rs_input,
                const_cast<float *>(inv.prev_write_block),
                global_live, static_cast<std::size_t>(inv.hidden), peer_blocks);
        }
        else
        {
            (void)llaminar2::cuda::peer_push_row_sharded::cudaPeerPushReduceScatterRowsFP32Inline(
                inv.peer_push, inv.peer_rs_input,
                const_cast<float *>(inv.prev_write_block),
                global_live, static_cast<std::size_t>(inv.hidden), peer_blocks);
        }
        cooperative_groups::this_grid().sync();
        return (inv.peer_push.abort && *inv.peer_push.abort != 0u);
    }

    /** @brief Optional Phase 4: grid sync + fused Bulk128 PeerPush AllGather (local_src -> peer_ag_output). */
    __device__ __forceinline__ void phase4CUDAPeerPushAllGather(
        const PrefillSPHCInvocation &inv,
        const float *local_src,
        int global_live) noexcept
    {
        if (!inv.peer_ag_output)
            return;
        cooperative_groups::this_grid().sync();
        const std::size_t peer_blocks = llaminar2::cuda::peer_push_row_sharded::cudaFusedPeerPushBlocks(
            inv.peer_push.layout, static_cast<std::size_t>(gridDim.x));
        (void)llaminar2::cuda::peer_push_row_sharded::cudaPeerPushAllGatherRowsFP32Inline(
            inv.peer_push,
            reinterpret_cast<const std::uint32_t *>(local_src),
            reinterpret_cast<std::uint32_t *>(inv.peer_ag_output),
            global_live, inv.peer_ag_columns, peer_blocks);
    }

    /** @brief Mode 0 = Fast Q8_0 (2 CTA/SM), Mode 1 = Fast IQ4_NL (2 CTA/SM), Mode 2 = Universal Compat (1 CTA/SM). */
    template <int kMode>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(256, 1)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, kMode == 2 ? 1 : 2)
#endif
    void cudaRetainedPrefillSPHCKernel(PrefillSPHCInvocation inv)
    {
        constexpr bool kCompat = (kMode == 2);
        constexpr bool kIQ4NL  = (kMode == 1);
        const int raw_live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        const int global_live = max(0, min(inv.row_capacity, raw_live));
        if (global_live <= 0)
            return;

        if (phase0CUDAPeerPushReduceScatter(inv, global_live))
            return;

        const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
        const int local_live = slice.row_count;
        if (local_live > 0)
        {
            __shared__ PrefillSPHCShared sh;
            __shared__ volatile std::uintptr_t s_scratch_addr;
            __shared__ volatile int s_ctx[4];
            if (retained_prefill::localTid() == 0)
            {
                s_scratch_addr = reinterpret_cast<std::uintptr_t>(inv.scratch);
                s_ctx[0] = local_live;
                s_ctx[1] = static_cast<int>(blockIdx.x);
                s_ctx[2] = static_cast<int>(gridDim.x);
                s_ctx[3] = 1;
            }
            __syncthreads();
            const volatile int &live_rows = s_ctx[0];
            const volatile int &cta_id    = s_ctx[1];
            const volatile int &num_ctas  = s_ctx[2];
            auto grid_sync = []() __attribute__((always_inline)) { cooperative_groups::this_grid().sync(); };

            auto sptr = [&](int idx) -> unsigned char * {
                return reinterpret_cast<unsigned char *>(s_scratch_addr) + inv.scratch_off[idx];
            };

            // Entry slice initialization (sp_first when has_previous_write == false): copy global trunk slice -> local trunk_out.
            const float *prev_res_ptr = inv.prev_write_residual;
            if (inv.read_global_trunk_offset)
            {
                const float *src_slice = inv.prev_write_residual +
                    static_cast<std::size_t>(slice.row_start) * 4u * static_cast<std::size_t>(inv.hidden);
                if (!inv.has_previous_write)
                {
                    const std::size_t total_v4 = (static_cast<std::size_t>(local_live) * 4u * static_cast<std::size_t>(inv.hidden)) >> 2;
                    const auto *src4 = reinterpret_cast<const float4 *>(src_slice);
                    auto *dst4 = reinterpret_cast<float4 *>(inv.trunk_out);
                    const std::size_t tid = static_cast<std::size_t>(retained_prefill::localTid());
                    for (std::size_t idx = static_cast<std::size_t>(cta_id) * 256u + tid;
                         idx < total_v4;
                         idx += static_cast<std::size_t>(num_ctas) * 256u)
                    {
                        dst4[idx] = src4[idx];
                    }
                    grid_sync();
                }
                else
                {
                    prev_res_ptr = src_slice;
                }
            }

            // Phase 1: Optional HC Write + BranchRMSNorm(4H) + SingleQ8 + Injection
            {
                const float *prev_blk_ptr = (inv.has_previous_write && inv.read_global_block_offset)
                    ? (inv.prev_write_block + static_cast<std::size_t>(slice.row_start) * static_cast<std::size_t>(inv.hidden))
                    : inv.prev_write_block;
                retained_prefill::phasePrefillHCWriteNormQ8(
                    sh.norm_work.red, live_rows, inv.hidden, inv.hc_eps,
                    inv.has_previous_write, prev_res_ptr, prev_blk_ptr, inv.prev_write_gates,
                    inv.trunk_out, inv.hc_norm_gain,
                    kCompat ? inv.hc_normalized_out : nullptr,
                    reinterpret_cast<int8_t *>(sptr(0)),
                    reinterpret_cast<float *>(sptr(1)),
                    kCompat ? reinterpret_cast<int16_t *>(sptr(2)) : nullptr,
                    inv.hc_injection, inv.hc_injection_out, cta_id, num_ctas,
                    (inv.hidden <= 2560) ? sh.norm_work.row : nullptr,
                    (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr,
                    kCompat ? nullptr : reinterpret_cast<float *>(sptr(2)));
                grid_sync();
                retained_prefill::phasePrefillHCFoldInjection(
                    inv.hc_injection, (inv.low_rank >= 64) ? reinterpret_cast<float *>(sptr(3)) : nullptr,
                    inv.hc_injection_out, live_rows, cta_id, num_ctas);

                if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && inv.hc_injection_out != nullptr)
                {
                    if constexpr (kCompat)
                    {
                        retained_prefill::dispatchImmaGemmAll19(
                            sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                            reinterpret_cast<int16_t *>(sptr(2)), inv.hc_injection.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_injection_out, 4});
                    }
                    else if constexpr (kIQ4NL)
                    {
                        if (inv.hc_injection.quantised.codebook_id == 4u)
                            retained_prefill::persistentHCInjectionQuant<4u>(
                                reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                                inv.hc_injection.quantised, live_rows, inv.hc_injection_out, cta_id, num_ctas);
                        else if (inv.hc_injection.quantised.codebook_id == 19u)
                            retained_prefill::persistentHCInjectionQuant<19u>(
                                reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                                inv.hc_injection.quantised, live_rows, inv.hc_injection_out, cta_id, num_ctas);
                        else
                            __trap();
                    }
                    else if (inv.hc_injection.quantised.codebook_id == 19u)
                    {
                        retained_prefill::persistentHCInjectionQuant<19u>(
                            reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                            inv.hc_injection.quantised, live_rows, inv.hc_injection_out, cta_id, num_ctas);
                    }
                    else
                    {
                        __trap();
                    }
                }

                // Phase 2a: HC Down [R, 4H] with exact 0-ULP Split-K parity matching GDN/QSA/HCFFN!
                int hc_dn_sk = 1;
                if constexpr (kCompat)
                {
                    if (retained_prefill::isFloatingWeightEncoding(inv.hc_down.encoding))
                    {
                        const int max_sk = (inv.hidden * 4) / max(1, inv.low_rank);
                        hc_dn_sk = retained_prefill::runPrefillFloatGemm(
                            reinterpret_cast<uint8_t *>(&sh.two_term),
                            inv.hc_normalized_out, inv.hc_down.floating_weights, inv.hc_down.encoding,
                            inv.hc_raw_down_out, nullptr, inv.hc_read_logits_out, nullptr,
                            live_rows, inv.low_rank, 4 * inv.hidden, inv.low_rank, 0, max_sk, cta_id, num_ctas);
                    }
                    else if (inv.hc_down.quantised.codebook_id == 19u)
                    {
                        hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                            sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                            inv.hc_down.quantised, live_rows,
                            inv.hc_raw_down_out, inv.hc_read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                            nullptr, reinterpret_cast<uint8_t *>(&sh.two_term), global_live, inv.ref_hc_down_ctas);
                    }
                    else if (inv.iq4nl_hc_fast && inv.hc_down.quantised.codebook_id == 4u)
                    {
                        hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<4>(
                            sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                            inv.hc_down.quantised, live_rows,
                            inv.hc_raw_down_out, inv.hc_read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                            nullptr, nullptr, global_live, inv.ref_hc_down_ctas);
                    }
                    else
                    {
                        retained_prefill::dispatchImmaGemmAll19(
                            sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                            reinterpret_cast<int16_t *>(sptr(2)), inv.hc_down.quantised, live_rows,
                            cta_id, num_ctas, retained_prefill::DirectStoreEpilogue{inv.hc_raw_down_out, inv.low_rank});
                    }
                }
                else if constexpr (kIQ4NL)
                {
                    hc_dn_sk = retained_prefill::persistentHCDownImmaBM16Exact<4>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                        inv.hc_down.quantised, live_rows,
                        inv.hc_raw_down_out, cta_id, num_ctas);
                }
                else
                {
                    static_assert(sizeof(sh.two_term) >= 20480u, "BK=64 HCDown requires >= 20 KB overlaid SMEM");
                    hc_dn_sk = retained_prefill::persistentHCDownImmaGemm<19, true>(
                        sh.imma, reinterpret_cast<int8_t *>(sptr(0)), reinterpret_cast<float *>(sptr(1)),
                        inv.hc_down.quantised, live_rows,
                        inv.hc_raw_down_out, inv.hc_read_logits_out, inv.hidden * 4, cta_id, num_ctas,
                        nullptr, reinterpret_cast<uint8_t *>(&sh.two_term), global_live, inv.ref_hc_down_ctas);
                }
                if (retained_prefill::localTid() == 0) s_ctx[3] = hc_dn_sk;
                __syncthreads();
                grid_sync();
            }

            // Phase 2b + 3: Split-K fold + /4-SiLU + Two-Term Q8 -> HC Up + ResidualRead -> local_mixed_out [local_live, H]
            {
                auto *down_p_codes = reinterpret_cast<int8_t *>(sptr(3));
                auto *down_p_sc    = reinterpret_cast<float *>(sptr(4));
                auto *down_r_codes = reinterpret_cast<int8_t *>(sptr(5));
                auto *down_r_sc    = reinterpret_cast<float *>(sptr(6));
                if constexpr (kCompat)
                {
                    if (retained_prefill::isFloatingWeightEncoding(inv.hc_up.encoding))
                    {
                        retained_prefill::phasePrefillHCDownSiluFloatOnly(
                            live_rows, inv.low_rank, inv.hc_raw_down_out, inv.hc_activated_down_out,
                            (s_ctx[3] > 1) ? inv.hc_read_logits_out : nullptr, s_ctx[3], cta_id, num_ctas);
                        grid_sync();
                        (void)retained_prefill::runPrefillFloatGemm(
                            reinterpret_cast<uint8_t *>(&sh.two_term),
                            inv.hc_activated_down_out, inv.hc_up.floating_weights, inv.hc_up.encoding,
                            inv.hc_read_logits_out, nullptr, nullptr, nullptr,
                            live_rows, 4 * inv.hidden, inv.low_rank, 4 * inv.hidden, 0, 1, cta_id, num_ctas);
                    }
                    else
                    {
                        retained_prefill::phasePrefillHCDownSiluTwoTerm(
                            live_rows, inv.low_rank, inv.hc_raw_down_out, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                            (s_ctx[3] > 1) ? inv.hc_read_logits_out : nullptr, s_ctx[3]);
                        grid_sync();
                        retained_prefill::dispatchTwoTermImmaGemmAll19(
                            sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                            inv.hc_up.quantised, live_rows, inv.hc_read_logits_out, cta_id, num_ctas);
                    }
                    grid_sync();
                    retained_prefill::phasePrefillHCReadNormQ8(
                        sh.norm_256, live_rows, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.local_mixed_out,
                        false, nullptr, 0.0f, false, nullptr,
                        reinterpret_cast<int8_t *>(sptr(7)),
                        reinterpret_cast<float *>(sptr(8)),
                        reinterpret_cast<int16_t *>(sptr(9)),
                        nullptr, nullptr, cta_id, num_ctas);
                }
                else
                {
                    retained_prefill::phasePrefillHCDownSiluTwoTerm(
                        live_rows, inv.low_rank, inv.hc_raw_down_out, inv.hc_activated_down_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas,
                        (s_ctx[3] > 1) ? inv.hc_read_logits_out : nullptr, s_ctx[3]);
                    grid_sync();
                    retained_prefill::persistentFusedHCUpReadQ8<kIQ4NL ? 4u : 19u>(
                        sh.two_term, down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_up.quantised, live_rows, inv.hidden,
                        inv.trunk_out, inv.hc_norm_gain, reinterpret_cast<const float *>(sptr(2)),
                        inv.local_mixed_out,
                        nullptr, nullptr, nullptr,
                        cta_id, num_ctas);
                }
            }
        }

        phase4CUDAPeerPushAllGather(inv, inv.local_mixed_out, global_live);
    }
} // namespace detail
} // namespace llaminar2::cuda::retained_prefill_sp_hc
