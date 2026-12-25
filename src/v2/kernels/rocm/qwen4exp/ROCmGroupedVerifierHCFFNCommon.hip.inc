/**
 * @file ROCmGroupedVerifierHCFFNCommon.hip.inc
 * @brief Compact, hardware-optimal, 0-ULP, spill-free persistent cooperative ROCm Grouped MTP
 *        Verifier Post-Attention HC+Router+Shared+Routed MoE megakernel body.
 *
 * Implements exact 0-ULP serial-M1 grouped verification across 1..16 rows with:
 *   - Phases 1-3: Zero-stack register-cached BranchRMSNorm+Q8, 32-CTA Injection, CTA-parallel
 *                 split-K HC_Down, fused fold+/4-SiLU+TwoTermQ8, and single-pass fused HC_Up +
 *                 ResidualRead + mixed_q8 + mixedHalf2 (eliminates intermediate gridBarrier)
 *   - Phase 4a: 128B-coalesced wave64-broadcast FP16 router (~7 us vs 153 us!) + SharedGateDot
 *   - Phase 4b: Exact 0-ULP `router_native::selectProbabilities` Top-K + live placement-bank check
 *   - Phase 4c: 256-thread 100%-LDS bitmask + `__popc` prefix-sum active-expert directory (~2 us!)
 *   - Phase 5: Single-loop fused Gate+Up (`count==1` fast path, 2x fewer activation loads & syncs)
 *              + compact 4-row `exactTileIndirectProjFast4` (with AS3 LDS IQ3/IQ2 grid staging)
 *   - Phase 6: Compact zero-LDS 256-col `directDownProj256` (`kb >= bpr`) + general split-K path
 *   - Phase 7: Deterministic ascending RouteFold + SharedGateAdd + zero-tail clear
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedDecodeEquivalentMath.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"
#include "kernels/rocm/moe/ROCmOriginalRouterPhase.hip.inc"
#include "kernels/rocm/moe/ROCmSharedExpertGateAddBody.cuh"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
{
    using namespace grouped_verifier;
    using native_runtime_abi::DeviceMoELayerRuntimeView;
    using native_runtime_abi::DeviceMoEPlacementBankView;
    using native_runtime_abi::kDeviceMoEMaxExperts;
    using native_runtime_abi::kDeviceMoEMaxTopK;

    /** @brief Compact phase-local scratch addressor keeping SGPR pressure minimal. */
    struct HCFFNScratchLayout
    {
        VerifierHCScratch hc;
        std::size_t hc_tail;
        int cap;
        int H;
        int E;
        int top_k;
        int Fr;
        int Fs;

        __device__ __forceinline__ std::size_t slots() const noexcept
        {
            return static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k);
        }
        __device__ __forceinline__ float *routerLogits() const noexcept
        {
            return reinterpret_cast<float *>(hc.raw + hc_tail);
        }
        __device__ __forceinline__ std::size_t offSharedGate() const noexcept
        {
            return hc_tail + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(E) * sizeof(float));
        }
        __device__ __forceinline__ float *sharedGateVals() const noexcept
        {
            return reinterpret_cast<float *>(hc.raw + offSharedGate());
        }
        __device__ __forceinline__ std::size_t offSlotEid() const noexcept
        {
            return offSharedGate() + align64(static_cast<std::size_t>(cap) * sizeof(float));
        }
        __device__ __forceinline__ std::int32_t *slotExpertId() const noexcept
        {
            return reinterpret_cast<std::int32_t *>(hc.raw + offSlotEid());
        }
        __device__ __forceinline__ float *slotWeight() const noexcept
        {
            return reinterpret_cast<float *>(hc.raw + offSlotEid() + align64(slots() * sizeof(std::int32_t)));
        }
        __device__ __forceinline__ std::uint8_t *slotIsLocal() const noexcept
        {
            return reinterpret_cast<std::uint8_t *>(
                hc.raw + offSlotEid() + align64(slots() * sizeof(std::int32_t)) + align64(slots() * sizeof(float)));
        }
        __device__ __forceinline__ std::size_t offNumActive() const noexcept
        {
            return offSlotEid() + align64(slots() * sizeof(std::int32_t)) +
                   align64(slots() * sizeof(float)) + align64(slots() * sizeof(std::uint8_t));
        }
        __device__ __forceinline__ std::uint32_t *numActiveExperts() const noexcept
        {
            return reinterpret_cast<std::uint32_t *>(hc.raw + offNumActive());
        }
        /// @brief Dynamic CTA work-stealing counter for Phase 5 (uses unused padding inside align64 header).
        __device__ __forceinline__ std::uint32_t *phase5TileCounter() const noexcept
        {
            return numActiveExperts() + 1;
        }
        /// @brief Dynamic CTA work-stealing counter for Phase 6 (uses unused padding inside align64 header).
        __device__ __forceinline__ std::uint32_t *phase6TileCounter() const noexcept
        {
            return numActiveExperts() + 2;
        }
        __device__ __forceinline__ std::int32_t *activeExpertIds() const noexcept
        {
            return reinterpret_cast<std::int32_t *>(hc.raw + offNumActive() + align64(sizeof(std::uint32_t)));
        }
        __device__ __forceinline__ std::int32_t *activeSlotCounts() const noexcept
        {
            return reinterpret_cast<std::int32_t *>(
                hc.raw + offNumActive() + align64(sizeof(std::uint32_t)) + align64(slots() * sizeof(std::int32_t)));
        }
        __device__ __forceinline__ std::int16_t *activeSlots() const noexcept
        {
            return reinterpret_cast<std::int16_t *>(
                hc.raw + offNumActive() + align64(sizeof(std::uint32_t)) + 2u * align64(slots() * sizeof(std::int32_t)));
        }
        __device__ __forceinline__ std::size_t offRoutedQ8() const noexcept
        {
            return offNumActive() + align64(sizeof(std::uint32_t)) +
                   2u * align64(slots() * sizeof(std::int32_t)) +
                   align64(slots() * static_cast<std::size_t>(cap) * sizeof(std::int16_t));
        }
        __device__ __forceinline__ std::int8_t *routedQ8() const noexcept
        {
            return reinterpret_cast<std::int8_t *>(hc.raw + offRoutedQ8());
        }
        __device__ __forceinline__ float2 *routedMeta() const noexcept
        {
            return reinterpret_cast<float2 *>(
                hc.raw + offRoutedQ8() + align64(slots() * static_cast<std::size_t>(Fr) * sizeof(std::int8_t)));
        }
        __device__ __forceinline__ std::size_t offSharedQ8() const noexcept
        {
            return offRoutedQ8() +
                   align64(slots() * static_cast<std::size_t>(Fr) * sizeof(std::int8_t)) +
                   align64(slots() * (static_cast<std::size_t>(Fr) / 32u) * sizeof(float2));
        }
        __device__ __forceinline__ std::int8_t *sharedQ8() const noexcept
        {
            return reinterpret_cast<std::int8_t *>(hc.raw + offSharedQ8());
        }
        __device__ __forceinline__ float2 *sharedMeta() const noexcept
        {
            return reinterpret_cast<float2 *>(
                hc.raw + offSharedQ8() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(Fs) * sizeof(std::int8_t)));
        }
        __device__ __forceinline__ float *sharedRaw() const noexcept
        {
            return reinterpret_cast<float *>(
                hc.raw + offSharedQ8() +
                align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(Fs) * sizeof(std::int8_t)) +
                align64(static_cast<std::size_t>(cap) * (static_cast<std::size_t>(Fs) / 32u) * sizeof(float2)));
        }
    };

    /** @brief Compile-time LDS bytes for AS3 IQ grid staging (0 for non-IQ-grid codebooks). */
    template <int CB>
    inline constexpr std::size_t kIQGridLdsBytes =
        (CB == 12) ? (256u * sizeof(std::uint32_t)) :
        (CB == 13) ? (1024u * sizeof(std::uint64_t)) : 0u;

    /** @brief Overlaid LDS union sized tightly per codebook shard (8.5 KB base; +1 KB IQ3_XXS; +8 KB IQ2_S). */
    template <int RoutedGuCB>
    struct VerifierHCFFNShared
    {
        union
        {
            struct
            {
                float fold[2816];       ///< 11.0 KB split-K fold / bank-free HC_Down / P1_Norm [0..255]+[256..2815].
                float gate_tile[4][32]; ///< 512 B gate outputs for 4-row SwiGLU+Q8 epilogue.
            } proj;
            router_native::RouterSelectionShared router_sel; ///< 2240 B exact original router selection LDS.
            struct
            {
                float s_max[4];
                float s_sum[4];
                std::uint32_t s_ok[4];
                std::uint32_t s_keys[64];
                std::uint32_t s_ids[64];
                float s_vals[64];
                std::int32_t selected_ids[kDeviceMoEMaxTopK];
                float selected_weights[kDeviceMoEMaxTopK];
            } topk512;
            struct
            {
                std::uint32_t mask[16];                              ///<   64 B 512-bit active expert bitmask
                std::uint32_t mask_heavy[16];                        ///<   64 B 512-bit count>=2 expert bitmask
                std::uint32_t word_off_heavy[16];                    ///<   64 B prefix sum of heavy popcounts
                std::uint32_t word_off_single[16];                   ///<   64 B prefix sum of single popcounts (+ n_heavy)
                std::int16_t expert_to_bucket[kDeviceMoEMaxExperts]; ///< 1024 B
                std::int32_t slot_eid[256];                          ///< 1024 B
                std::uint8_t slot_loc[256];                          ///<  256 B
                std::uint32_t act_cnt[256];                          ///< 1024 B
                std::int32_t n_active;
            } group;
            float warp_sums[16];
        } u;
        std::uint32_t dyn_tile; ///< 4 B CTA-broadcast dynamic work-stealing tile index.
        alignas(8) std::uint8_t iq_grid[kIQGridLdsBytes<RoutedGuCB> > 0 ? kIQGridLdsBytes<RoutedGuCB> : 8u];
    };

    /** @brief Exact 0-ULP MoE SwiGLU-Q8 width-32 quantizer using canonical deterministic reciprocal. */
    __device__ __forceinline__ void quantizeBlock32MoEExact(
        float val,
        std::int8_t *dst_q8,
        float2 *dst_meta,
        std::size_t elem_off,
        std::size_t blk_off) noexcept
    {
        float maximum = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            maximum = fmaxf(maximum, __shfl_xor(maximum, mask, 32));
        const float scale = rocm::decode_equivalent::q8Scale(maximum);
        const int q = rocm::decode_equivalent::quantizeQ8FromScale(val, scale);
        const unsigned q0 = static_cast<unsigned>(q) & 0xFFu;
        const unsigned q1 = static_cast<unsigned>(__shfl_xor(q, 1, 32)) & 0xFFu;
        const unsigned q2 = static_cast<unsigned>(__shfl_xor(q, 2, 32)) & 0xFFu;
        const unsigned q3 = static_cast<unsigned>(__shfl_xor(q, 3, 32)) & 0xFFu;
        if ((threadIdx.x & 3u) == 0u)
        {
            const unsigned packed = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            *reinterpret_cast<unsigned *>(dst_q8 + elem_off) = packed;
        }
        int sum = q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            sum += __shfl_xor(sum, mask, 32);
        if ((threadIdx.x & 31u) == 0u)
            dst_meta[blk_off] = make_float2(scale, static_cast<float>(sum));
    }

    /**
     * @brief Single-row fused Gate+Up+SwiGLU+Q8 tile projection (`count == 1`, `bpr <= 80`, `actual_parts <= 16`).
     *
     * Stages ALL `bpr` blocks of `mixed_q8` + `mixed_meta` into LDS via 1-shot 16B `loadG4`,
     * hoists superblock scales (`SbMode = 2`, ZERO per-block `mins` loads!), and runs peeled
     * 2-in-flight (or staggered Gate+Up on compact 4-bit/IQ codebooks) HBM2 streaming across
     * ALL fast codebooks (including IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, IQ3_XXS, IQ2_S!).
     */
    template <int FixedCB>
    __device__ __forceinline__ void fusedGateUpSingleRowFast(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int Fr,
        int H,
        int src_row,
        int dst_slot,
        int blk,
        int fr_blocks,
        const std::int8_t *x_q8,
        const float2 *x_meta,
        std::int8_t *routed_q8,
        float2 *routed_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_fold) noexcept // 2048 floats (8192 B): [0..799] = q8+meta, [1024..2047] = gate/up partials
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int c_local = tid & 31;
        const int p_lane = tid >> 5;
        const int col = col_base + c_local;
        const int bpr = H >> 5;
        const int kb = (k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions);
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;

        const std::int8_t *rx_q8 = x_q8 + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(H);
        const float2 *rx_meta = x_meta + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(bpr);

        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_fold);
        const int total_i4 = bpr << 1;
        auto *lds_meta = reinterpret_cast<float2 *>(lds_q8_u4 + total_i4);
        const auto *g_q8_u4 = reinterpret_cast<const uint4 *>(rx_q8);
        if (tid < total_i4)
            lds_q8_u4[tid] = fast_cb::loadG4<false>(g_q8_u4 + tid);
        if (tid < bpr)
            lds_meta[tid] = rx_meta[tid];
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
        const int n_passes = (actual_parts > 8) ? 2 : 1;

        auto runSingleProj = [&](const DeviceNativeQuantisedMatrixDesc &desc, int b0, int b1) __attribute__((always_inline)) -> float {
            const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(Fr));
            float acc = 0.0f;
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                const bool sb_hoist = (up.is_sb != 0u) &&
                    ((((static_cast<std::uint32_t>(b1 - 1) + up.sb_phase) >> 3) -
                      ((static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3)) <= 1u);
                if (__builtin_expect(sb_hoist, 1))
                {
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                        static_cast<std::uint32_t>(col));
                    auto cur = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                        up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = b0; b + 1 < b1; ++b)
                    {
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 2>(
                            cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        cur = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                            up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                        acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            acc, w, s_lo, s_hi, lds_q8_i4[b * 2], lds_q8_i4[b * 2 + 1], lds_meta[b]);
                    }
                    {
                        const int b = b1 - 1;
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 2>(
                            cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            acc, w, s_lo, s_hi, lds_q8_i4[b * 2], lds_q8_i4[b * 2 + 1], lds_meta[b]);
                    }
                    return acc;
                }
            }
            auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(
                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
            for (int b = b0; b + 1 < b1; ++b)
            {
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                cur = fast_cb::prefetchFastBlock<FixedCB, true>(
                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                    acc, w, s_lo, s_hi, lds_q8_i4[b * 2], lds_q8_i4[b * 2 + 1], lds_meta[b]);
            }
            {
                const int b = b1 - 1;
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                    acc, w, s_lo, s_hi, lds_q8_i4[b * 2], lds_q8_i4[b * 2 + 1], lds_meta[b]);
            }
            return acc;
        };

#pragma unroll 1
        for (int pass = 0; pass < n_passes; ++pass)
        {
            const int p = pass * 8 + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            if (p < actual_parts && b0 < b1)
            {
                constexpr bool kCompactStagger =
                    (FixedCB == 5 || FixedCB == 4 || FixedCB == 12 || FixedCB == 13 || FixedCB == 26 || FixedCB == 0);
                if constexpr (kCompactStagger)
                {
                    const auto up_g = fast_cb::hoistUniformPlanes(gate_desc, static_cast<std::uint32_t>(Fr));
                    const auto up_u = fast_cb::hoistUniformPlanes(up_desc, static_cast<std::uint32_t>(Fr));
                    const bool sb_hoist = fast_cb::kHasSuperblockLayout<FixedCB> &&
                        (up_g.is_sb != 0u) && (up_u.is_sb != 0u) &&
                        ((((static_cast<std::uint32_t>(b1 - 1) + up_g.sb_phase) >> 3) -
                          ((static_cast<std::uint32_t>(b0) + up_g.sb_phase) >> 3)) <= 1u) &&
                        ((((static_cast<std::uint32_t>(b1 - 1) + up_u.sb_phase) >> 3) -
                          ((static_cast<std::uint32_t>(b0) + up_u.sb_phase) >> 3)) <= 1u);
                    if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                    {
                        if (__builtin_expect(sb_hoist, 1))
                        {
                            const auto hsb_g = fast_cb::hoistSuperblockWords<FixedCB>(
                                up_g, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1), static_cast<std::uint32_t>(col));
                            const auto hsb_u = fast_cb::hoistSuperblockWords<FixedCB>(
                                up_u, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1), static_cast<std::uint32_t>(col));
                            auto raw_g = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                                up_g, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                            auto raw_u = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                                up_u, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                            {
                                const int4 a0 = lds_q8_i4[b * 2];
                                const int4 a1 = lds_q8_i4[b * 2 + 1];
                                const float2 mt = lds_meta[b];
                                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up_g.n + static_cast<std::uint32_t>(col);
                                std::int32_t w[8];
                                float s_lo = 0.0f, s_hi = 0.0f;
                                fast_cb::decodeFastBlock<FixedCB, 2>(
                                    raw_g, up_g, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb_g);
                                if (b + 1 < b1)
                                    raw_g = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                                        up_g, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                acc_g = fast_cb::accumulateFastBlockSingleRow<FixedCB>(acc_g, w, s_lo, s_hi, a0, a1, mt);
                                fast_cb::decodeFastBlock<FixedCB, 2>(
                                    raw_u, up_u, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb_u);
                                if (b + 1 < b1)
                                    raw_u = fast_cb::prefetchFastBlock<FixedCB, true, 2>(
                                        up_u, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                acc_u = fast_cb::accumulateFastBlockSingleRow<FixedCB>(acc_u, w, s_lo, s_hi, a0, a1, mt);
                            }
                            goto single_done;
                        }
                    }
                    {
                        auto raw_g = fast_cb::prefetchFastBlock<FixedCB, true>(
                            up_g, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                        auto raw_u = fast_cb::prefetchFastBlock<FixedCB, true>(
                            up_u, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const int4 a0 = lds_q8_i4[b * 2];
                            const int4 a1 = lds_q8_i4[b * 2 + 1];
                            const float2 mt = lds_meta[b];
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up_g.n + static_cast<std::uint32_t>(col);
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            fast_cb::decodeFastBlock<FixedCB>(raw_g, up_g, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            if (b + 1 < b1)
                                raw_g = fast_cb::prefetchFastBlock<FixedCB, true>(
                                    up_g, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            acc_g = fast_cb::accumulateFastBlockSingleRow<FixedCB>(acc_g, w, s_lo, s_hi, a0, a1, mt);
                            fast_cb::decodeFastBlock<FixedCB>(raw_u, up_u, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            if (b + 1 < b1)
                                raw_u = fast_cb::prefetchFastBlock<FixedCB, true>(
                                    up_u, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            acc_u = fast_cb::accumulateFastBlockSingleRow<FixedCB>(acc_u, w, s_lo, s_hi, a0, a1, mt);
                        }
                    }
                single_done:;
                }
                else
                {
                    acc_g = runSingleProj(gate_desc, b0, b1);
                    acc_u = runSingleProj(up_desc, b0, b1);
                }
            }
            if (p < actual_parts)
            {
                lds_fold[1024 + p * 32 + c_local] = acc_g;
                lds_fold[1536 + p * 32 + c_local] = acc_u;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (p_lane == 0)
        {
            float run_g = 0.0f;
            float run_u = 0.0f;
            for (int pi = 0; pi < actual_parts; ++pi)
            {
                run_g = rocm_native_quantised_accumulate_rn(run_g, lds_fold[1024 + pi * 32 + c_local]);
                run_u = rocm_native_quantised_accumulate_rn(run_u, lds_fold[1536 + pi * 32 + c_local]);
            }
            const float sw = rocm::decode_equivalent::swigluValue(run_g, run_u);
            const std::size_t elem_off =
                static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(Fr) +
                static_cast<std::size_t>(col);
            const std::size_t blk_off =
                static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(fr_blocks) +
                static_cast<std::size_t>(blk);
            quantizeBlock32MoEExact(sw, routed_q8, routed_meta, elem_off, blk_off);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /**
     * @brief Unified multi-row (`rc = 1..4`) fused Gate+Up+SwiGLU+Q8 tile projection with
     *        16B `loadG4` LDS-staged activations, `HoistedSuperblock` (`SbMode = 2`), and
     *        peeled 2-in-flight HBM2 prefetch across ALL fast codebooks!
     */
    template <int FixedCB, bool NT = true, typename EpilogueFn>
    __device__ __forceinline__ void fusedGateUpMultiRowFast(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int N,
        int H,
        int r_count,
        const int (&src_rows)[4],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_fold, // 2048 floats (8192 B)
        EpilogueFn epilogue_fn) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int c_local = tid & 31;
        const int p_lane = tid >> 5;
        const int col = col_base + c_local;
        const int bpr = H >> 5;
        const int kb = (k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions);
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;

        float run_g = 0.0f;
        float run_u = 0.0f;
        // Choose partition chunk size <= 8 so `r_count * n_blks * 40 B <= 8192 B` for ANY H <= 20480!
        const int p_step = (bpp <= 5) ? 8 : ((bpp <= 10) ? 4 : ((bpp <= 20) ? 2 : 1));

#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += p_step)
        {
            const int p_chunk = (actual_parts - p_base < p_step) ? (actual_parts - p_base) : p_step;
            const int blk_start = p_base * bpp;
            const int blk_end = ((p_base + p_chunk) * bpp < bpr) ? ((p_base + p_chunk) * bpp) : bpr;
            const int n_blks = blk_end - blk_start;

            const int p = p_base + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc_g[4]{};
            float acc_u[4]{};

            auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_fold);
            const int i4_per_row = n_blks << 1;
            auto *lds_meta = reinterpret_cast<float2 *>(lds_q8_u4 + r_count * i4_per_row);
#pragma unroll 1
            for (int r = 0; r < r_count; ++r)
            {
                const int srow = src_rows[r];
                const auto *row_u4 = reinterpret_cast<const uint4 *>(
                    x_q8 + static_cast<std::size_t>(srow) * static_cast<std::size_t>(H) +
                    static_cast<std::size_t>(blk_start) * 32u);
                for (int j = tid; j < i4_per_row; j += kThreads)
                    lds_q8_u4[r * i4_per_row + j] = fast_cb::loadG4<false>(row_u4 + j);
                if (tid < n_blks)
                {
                    lds_meta[r * n_blks + tid] =
                        x_meta[static_cast<std::size_t>(srow) * static_cast<std::size_t>(bpr) +
                               static_cast<std::size_t>(blk_start + tid)];
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
            if (p_lane < p_chunk && p < actual_parts && b0 < b1)
            {
                auto runMultiProj = [&](const DeviceNativeQuantisedMatrixDesc &desc, float (&acc)[4]) __attribute__((always_inline)) {
                    const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
                    auto accumBlk = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                        const int lb = b - blk_start;
                        auto rA0 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[(r * n_blks + lb) * 2]; };
                        auto rA1 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[(r * n_blks + lb) * 2 + 1]; };
                        auto rM = [&](int r) __attribute__((always_inline)) { return lds_meta[r * n_blks + lb]; };
                        fast_cb::accumulateFastBlockRows<FixedCB, 4>(acc, r_count, w, s_lo, s_hi, rA0, rA1, rM);
                    };
                    if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                    {
                        const bool sb_hoist = (up.is_sb != 0u) &&
                            ((((static_cast<std::uint32_t>(b1 - 1) + up.sb_phase) >> 3) -
                              ((static_cast<std::uint32_t>(b0) + up.sb_phase) >> 3)) <= 1u);
                        if (__builtin_expect(sb_hoist, 1))
                        {
                            const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                                up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                                static_cast<std::uint32_t>(col));
                            if constexpr (FixedCB != 8 && FixedCB != 24)
                            {
                                auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                    up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                                for (int b = b0; b + 1 < b1; ++b)
                                {
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(
                                        cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                        up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                                {
                                    const int b = b1 - 1;
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(
                                        cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                            }
                            else
                            {
#pragma unroll 1
                                for (int b = b0; b < b1; ++b)
                                {
                                    const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                                        up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                                    std::int32_t w[8];
                                    float s_lo = 0.0f, s_hi = 0.0f;
                                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                                    fast_cb::decodeFastBlock<FixedCB, 2>(
                                        cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                                    accumBlk(b, w, s_lo, s_hi);
                                }
                            }
                            return;
                        }
                    }
                    if constexpr (FixedCB != 8 && FixedCB != 24)
                    {
                        auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                                up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            accumBlk(b, w, s_lo, s_hi);
                        }
                        {
                            const int b = b1 - 1;
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
                    }
                };
                runMultiProj(gate_desc, acc_g);
                runMultiProj(up_desc, acc_u);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                if (r < r_count)
                {
                    lds_fold[(r * 8 + p_lane) * 32 + c_local] = acc_g[r];
                    lds_fold[1024 + (r * 8 + p_lane) * 32 + c_local] = acc_u[r];
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (p_lane < r_count)
            {
                float tg = run_g;
                float tu = run_u;
                const int base = p_lane * 8 * 32 + c_local;
                for (int pi = 0; pi < p_chunk; ++pi)
                {
                    tg = rocm_native_quantised_accumulate_rn(tg, lds_fold[base + pi * 32]);
                    tu = rocm_native_quantised_accumulate_rn(tu, lds_fold[1024 + base + pi * 32]);
                }
                run_g = tg;
                run_u = tu;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (p_lane < r_count)
            epilogue_fn(p_lane, c_local, run_g, run_u);
    }

    /**
     * @brief Compact, exact 0-ULP 32-column tile projection over `r_count <= 4` indirect rows
     *        with NT streaming weight loads and chunked 8-partition LDS fold.
     *
     * Note: Always uses `RMax == 4` (even for `FixedCB < 0`, guaranteeing `universalAccumulateRows<4>`
     * has `TM/2 == 2 >= 1` and keeping ISA compact inside MI50's 32 KB L1 I-cache!).
     */
    template <int FixedCB, bool NT>
    __device__ __forceinline__ float exactTileIndirectProjFast4(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int col_base,
        int N,
        int K,
        int r_count,
        const int (&src_rows)[4],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_fold) noexcept // >= 1024 floats (4 KB)
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int c_local = tid & 31;
        const int p_lane = tid >> 5;
        const int col = col_base + c_local;
        const int bpr = K >> 5;
        const int kb = (k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions);
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;

        if constexpr (fast_cb::kHasFastPath<FixedCB>)
        {
            const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
            float running_out = 0.0f;

#pragma unroll 1
            for (int p_base = 0; p_base < actual_parts; p_base += 8)
            {
                const int p = p_base + p_lane;
                const int b0 = p * bpp;
                const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
                float acc[4]{};
                if (p < actual_parts && b0 < b1)
                {
                    constexpr bool kPrefetch2 = false;
                    if constexpr (kPrefetch2)
                    {
                        auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            fast_cb::FastBlockRaw<FixedCB> nxt{};
                            if (b + 1 < b1)
                                nxt = fast_cb::prefetchFastBlock<FixedCB, NT>(
                                    up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::size_t lin =
                                static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                                static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            auto readA0 = [&](int r) __attribute__((always_inline)) {
                                return fast_cb::loadActInt4(
                                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                                    static_cast<std::size_t>(b) * 32u);
                            };
                            auto readA1 = [&](int r) __attribute__((always_inline)) {
                                return fast_cb::loadActInt4(
                                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                                    static_cast<std::size_t>(b) * 32u + 16u);
                            };
                            auto readMeta = [&](int r) __attribute__((always_inline)) {
                                return x_meta[static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) +
                                              static_cast<std::size_t>(b)];
                            };
                            fast_cb::accumulateFastBlockRows<FixedCB, 4>(acc, r_count, w, s_lo, s_hi, readA0, readA1, readMeta);
                            cur = nxt;
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::size_t lin =
                                static_cast<std::size_t>(b) * static_cast<std::size_t>(up.n) +
                                static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            auto readA0 = [&](int r) __attribute__((always_inline)) {
                                return fast_cb::loadActInt4(
                                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                                    static_cast<std::size_t>(b) * 32u);
                            };
                            auto readA1 = [&](int r) __attribute__((always_inline)) {
                                return fast_cb::loadActInt4(
                                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                                    static_cast<std::size_t>(b) * 32u + 16u);
                            };
                            auto readMeta = [&](int r) __attribute__((always_inline)) {
                                return x_meta[static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) +
                                              static_cast<std::size_t>(b)];
                            };
                            fast_cb::accumulateFastBlockRows<FixedCB, 4>(acc, r_count, w, s_lo, s_hi, readA0, readA1, readMeta);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (r < r_count)
                        lds_fold[(r * 8 + p_lane) * 32 + c_local] = acc[r];
                __syncthreads();
                const int p_chunk = (actual_parts - p_base < 8) ? (actual_parts - p_base) : 8;
                if (p_lane < r_count)
                {
                    float tot = running_out;
                    const int base = p_lane * 8 * 32 + c_local;
                    for (int pi = 0; pi < p_chunk; ++pi)
                        tot = rocm_native_quantised_accumulate_rn(tot, lds_fold[base + pi * 32]);
                    running_out = tot;
                }
                __syncthreads();
            }
            return running_out;
        }
        else
        {
            const std::uint32_t kind = prefill_universal::codebookContributionKind(
                static_cast<int>(__builtin_amdgcn_readfirstlane(desc.codebook_id)));
            float running_out = 0.0f;
#pragma unroll 1
            for (int p_base = 0; p_base < actual_parts; p_base += 8)
            {
                const int p = p_base + p_lane;
                const int b0 = p * bpp;
                const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
                float acc[4]{};
                if (p < actual_parts)
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto blk = decodeVerifierBlock<FixedCB, NT, true>(
                            decoder, desc, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                        auto readA0 = [&](int r) __attribute__((always_inline)) {
                            return *reinterpret_cast<const int4 *>(
                                x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                                static_cast<std::size_t>(b) * 32u);
                        };
                        auto readA1 = [&](int r) __attribute__((always_inline)) {
                            return *reinterpret_cast<const int4 *>(
                                x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) +
                                static_cast<std::size_t>(b) * 32u + 16u);
                        };
                        auto readMeta = [&](int r) __attribute__((always_inline)) {
                            return x_meta[static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) +
                                          static_cast<std::size_t>(b)];
                        };
                        prefill_universal::universalAccumulateRows<4>(acc, r_count, blk, kind, readA0, readA1, readMeta);
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (r < r_count)
                        lds_fold[(r * 8 + p_lane) * 32 + c_local] = acc[r];
                __syncthreads();
                const int p_chunk = (actual_parts - p_base < 8) ? (actual_parts - p_base) : 8;
                if (p_lane < r_count)
                {
                    float tot = running_out;
                    const int base = p_lane * 8 * 32 + c_local;
                    for (int pi = 0; pi < p_chunk; ++pi)
                        tot = rocm_native_quantised_accumulate_rn(tot, lds_fold[base + pi * 32]);
                    running_out = tot;
                }
                __syncthreads();
            }
            return running_out;
        }
    }

    /**
     * @brief Compact, 16B-loadG4 LDS-staged, 256-col-per-CTA direct Down projection
     *        for `kb >= bpr && bpr <= 32` (`bpp == 1`, formally certified 0-ULP).
     *
     * Uses `HoistedSuperblock` (`SbMode = 2`, ZERO per-block `mins` loads!) and peeled
     * 2-in-flight HBM2 prefetch across ALL fast codebooks (including Q6_K, Q8_0, IQ4_XS!).
     */
    template <int FixedCB, bool NT, typename StoreFn>
    __device__ __forceinline__ void directDownProj256(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int N,
        int K,
        int r_count,
        const int (&src_rows)[4],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold,
        StoreFn store_fn) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bpr = K >> 5;
        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_fold);
        const int i4_per_row = bpr << 1;
        auto *lds_meta = reinterpret_cast<float2 *>(lds_q8_u4 + r_count * i4_per_row);
#pragma unroll 1
        for (int r = 0; r < r_count; ++r)
        {
            const int srow = src_rows[r];
            const auto *row_u4 = reinterpret_cast<const uint4 *>(
                x_q8 + static_cast<std::size_t>(srow) * static_cast<std::size_t>(K));
            if (tid < i4_per_row)
                lds_q8_u4[r * i4_per_row + tid] = fast_cb::loadG4<false>(row_u4 + tid);
            if (tid < bpr)
            {
                lds_meta[r * bpr + tid] =
                    x_meta[static_cast<std::size_t>(srow) * static_cast<std::size_t>(bpr) +
                           static_cast<std::size_t>(tid)];
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        if (col < N && bpr > 0)
        {
            const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_q8_u4);
            const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
            float acc[4]{};
            auto accumDown = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                auto readA0 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[(r * bpr + b) * 2]; };
                auto readA1 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[(r * bpr + b) * 2 + 1]; };
                auto readMeta = [&](int r) __attribute__((always_inline)) { return lds_meta[r * bpr + b]; };
                fast_cb::accumulateFastBlockRows<FixedCB, 4>(acc, r_count, w, s_lo, s_hi, readA0, readA1, readMeta);
            };
            bool did_hoist = false;
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                const bool sb_hoist = (up.is_sb != 0u) &&
                    ((((static_cast<std::uint32_t>(bpr - 1) + up.sb_phase) >> 3) -
                      (up.sb_phase >> 3)) <= 1u);
                if (__builtin_expect(sb_hoist, 1))
                {
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
                    auto cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = 0; b + 1 < bpr; ++b)
                    {
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 2>(
                            cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        cur = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(
                            up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                        accumDown(b, w, s_lo, s_hi);
                    }
                    {
                        const int b = bpr - 1;
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 2>(
                            cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        accumDown(b, w, s_lo, s_hi);
                    }
                    did_hoist = true;
                }
            }
            if (!did_hoist)
            {
                auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = 0; b + 1 < bpr; ++b)
                {
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    cur = fast_cb::prefetchFastBlock<FixedCB, NT>(
                        up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    accumDown(b, w, s_lo, s_hi);
                }
                {
                    const int b = bpr - 1;
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    accumDown(b, w, s_lo, s_hi);
                }
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (r < r_count) store_fn(r, col, acc[r]);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /** @brief Ultra-compact 0-ULP Phase-6 fallback for exotic `!direct_ok` shapes (`kb < bpr` or `bpr > 32`). */
    template <int FixedCB, typename StoreFn>
    __device__ __forceinline__ void fallbackDownProjFast(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int col,
        int N,
        int K,
        int r_count,
        const int (&src_rows)[4],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        StoreFn store_fn) noexcept
    {
        if (col >= N)
            return;
        const int bpr = K >> 5;
        const int kb = (k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions);
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;
        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
        float total[4]{};
#pragma unroll 1
        for (int p = 0; p < actual_parts; ++p)
        {
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float part[4]{};
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(
                    up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                auto rA0 = [&](int r) __attribute__((always_inline)) {
                    return fast_cb::loadActInt4(
                        x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u);
                };
                auto rA1 = [&](int r) __attribute__((always_inline)) {
                    return fast_cb::loadActInt4(
                        x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u + 16u);
                };
                auto rM = [&](int r) __attribute__((always_inline)) {
                    return x_meta[static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(b)];
                };
                fast_cb::accumulateFastBlockRows<FixedCB, 4>(part, r_count, w, s_lo, s_hi, rA0, rA1, rM);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (r < r_count) total[r] = rocm_native_quantised_accumulate_rn(total[r], part[r]);
        }
#pragma unroll
        for (int r = 0; r < 4; ++r)
            if (r < r_count) store_fn(r, col, total[r]);
    }

    /** @brief Dynamic CTA work-stealing tile claim (uniform across all 256 threads in CTA). */
    __device__ __forceinline__ int claimNextTile(
        std::uint32_t *counter, int total_tiles, std::uint32_t &lds_slot) noexcept
    {
        if (threadIdx.x == 0u)
            lds_slot = atomicAdd(counter, 1u);
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        const int t = static_cast<int>(__builtin_amdgcn_readfirstlane(lds_slot));
        return (t < total_tiles) ? t : -1;
    }

    /**
     * @brief Exact 0-ULP 4-wave (256-thread, 2 experts/lane) 512-expert softmax + Top-K.
     *
     * Matches `router_native::selectProbabilities` bit-for-bit across `max_val`, `expf`,
     * `sum`, `inv_sum`, `orderedRouteKey32` ordering, lowest-expert-ID tie-breaking, and
     * ascending top-K weight normalization — using ONLY 3 `workgroupJoin<LDSOnly>()` joins
     * and ZERO 512-element LDS probability writes (~2.5 us vs 22.0 us!).
     *
     * @return true if completed (all finite); false if NaN detected (caller falls back to selectProbabilities).
     */
    template <typename TopKShared>
    __device__ __forceinline__ bool selectExact512Wave4(
        const float *row_logits,
        int top_k,
        bool norm_topk_prob,
        TopKShared &tk) noexcept
    {
        const unsigned tid = static_cast<unsigned>(threadIdx.x);
        const unsigned wave = tid >> 6;
        const unsigned lane = tid & 63u;

        // Exact ThreadPair max_val + sum + inv_sum matching ROCmOriginalRouterPhase.hip.inc bit-for-bit.
        const float v0 = __uint_as_float(fast_cb::loadG32<false>(row_logits + tid));
        const float v1 = __uint_as_float(fast_cb::loadG32<false>(row_logits + tid + 256u));
        float max_val = fmaxf(fmaxf(-FLT_MAX, v0), v1);
        max_val = moe_wave_contract::rocm_moe_wave_reduce_max_f32(max_val);
        if (lane == 0u)
            tk.s_max[wave] = max_val;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        {
            const float m = (lane < 4u) ? tk.s_max[lane] : -FLT_MAX;
            max_val = __shfl(moe_wave_contract::rocm_moe_wave_reduce_max_f32(m), 0);
        }

        const float e0 = expf(v0 - max_val);
        const float e1 = expf(v1 - max_val);
        float sum = (0.0f + e0) + e1;
        sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
        if (lane == 0u)
            tk.s_sum[wave] = sum;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        {
            const float s = (lane < 4u) ? tk.s_sum[lane] : 0.0f;
            sum = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32(s), 0);
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        const float p0 = e0 * inv_sum;
        const float p1 = e1 * inv_sum;

        const bool w_ok = (__ballot((p0 != p0) || (p1 != p1)) == 0ull);
        if (lane == 0u)
            tk.s_ok[wave] = w_ok ? 1u : 0u;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (__builtin_expect((tk.s_ok[0] & tk.s_ok[1] & tk.s_ok[2] & tk.s_ok[3]) == 0u, 0))
            return false;

        // Per-wave top-K across 2 halves (half 0 = [wave*64..+63], half 1 = [256+wave*64..+63]).
        // On exact key tie, half 0 always has strictly smaller expert ID -> pick half 0 when best0 >= best1.
        unsigned k0 = router_native::orderedRouteKey32(p0);
        unsigned k1 = router_native::orderedRouteKey32(p1);
        const unsigned base = wave << 4;
#pragma unroll 1
        for (int slot = 0; slot < top_k; ++slot)
        {
            const unsigned best0 = __builtin_amdgcn_readfirstlane(router_native::waveMaxU32(k0));
            const unsigned best1 = __builtin_amdgcn_readfirstlane(router_native::waveMaxU32(k1));
            if (best0 >= best1)
            {
                const unsigned wl = static_cast<unsigned>(__builtin_ctzll(__ballot(k0 == best0)));
                const float wv = __builtin_bit_cast(
                    float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, p0), static_cast<int>(wl)));
                if (lane == 0u)
                {
                    tk.s_keys[base + static_cast<unsigned>(slot)] = best0;
                    tk.s_ids[base + static_cast<unsigned>(slot)] = (wave << 6) | wl;
                    tk.s_vals[base + static_cast<unsigned>(slot)] = wv;
                }
                if (lane == wl) k0 = 0u;
            }
            else
            {
                const unsigned wl = static_cast<unsigned>(__builtin_ctzll(__ballot(k1 == best1)));
                const float wv = __builtin_bit_cast(
                    float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, p1), static_cast<int>(wl)));
                if (lane == 0u)
                {
                    tk.s_keys[base + static_cast<unsigned>(slot)] = best1;
                    tk.s_ids[base + static_cast<unsigned>(slot)] = 256u + ((wave << 6) | wl);
                    tk.s_vals[base + static_cast<unsigned>(slot)] = wv;
                }
                if (lane == wl) k1 = 0u;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        // Wave-0 exact 4-stream merge breaking ties strictly by lowest global expert ID!
        if (tid < 64u)
        {
            const bool is4 = (lane < 4u);
            unsigned ptr = 0u;
            const unsigned lbase = lane << 4;
            unsigned cur_key = is4 ? tk.s_keys[lbase] : 0u;
            unsigned cur_id = is4 ? tk.s_ids[lbase] : 0xFFFFu;
            float cur_val = is4 ? tk.s_vals[lbase] : 0.0f;
            float sel_sum = 0.0f;
#pragma unroll 1
            for (int slot = 0; slot < top_k; ++slot)
            {
                unsigned mk = cur_key;
                const unsigned mk2 = __shfl_xor(mk, 2, 64);
                mk = (mk >= mk2) ? mk : mk2;
                const unsigned mk1 = __shfl_xor(mk, 1, 64);
                mk = (mk >= mk1) ? mk : mk1;
                const unsigned best_k = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(mk), 0));

                unsigned mid = (is4 && cur_key == best_k) ? cur_id : 0xFFFFu;
                const unsigned mid2 = __shfl_xor(mid, 2, 64);
                mid = (mid <= mid2) ? mid : mid2;
                const unsigned mid1 = __shfl_xor(mid, 1, 64);
                mid = (mid <= mid1) ? mid : mid1;
                const unsigned best_id = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(mid), 0));

                const unsigned win_w = static_cast<unsigned>(__builtin_ctzll(__ballot(is4 && cur_id == best_id) & 0xFull));
                const float win_val = __builtin_bit_cast(
                    float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, cur_val), static_cast<int>(win_w)));
                if (lane == 0u)
                {
                    tk.selected_ids[slot] = static_cast<std::int32_t>(best_id);
                    tk.selected_weights[slot] = win_val;
                    sel_sum += win_val;
                }
                if (slot + 1 < top_k && lane == win_w)
                {
                    ++ptr;
                    cur_key = tk.s_keys[lbase + ptr];
                    cur_id = tk.s_ids[lbase + ptr];
                    cur_val = tk.s_vals[lbase + ptr];
                }
            }
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
            if (norm_topk_prob)
            {
                const float topk_sum = __shfl(sel_sum, 0, 64);
                if (topk_sum > 0.0f && static_cast<int>(lane) < top_k)
                    tk.selected_weights[lane] *= 1.0f / topk_sum;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        return true;
    }

    /**
     * @brief Exact 0-ULP FP16/FP32/BF16 router logits across `live` rows matching M1 serial decode.
     *
     * FP16 path stages 128B-coalesced `mixed_h2` tiles into bank-conflict-free swizzled LDS (`8 KB`),
     * overlapping 2-in-flight NT `w4` weight prefetch with pure-LDS `ds_read_b128` + `__shfl` +
     * `v_dot2_f32_f16` (zero `hx2` global loads in inner loop, zero `vmcnt` stalls!).
     */
    __device__ __forceinline__ void computeRouterLogitsExact(
        const VerifierMatrixOperand &router_w,
        const float *mixed_out,
        const std::uint32_t *mixed_h2,
        float *logits_out,
        int live,
        int E,
        int H,
        float *lds_red) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        if (router_w.encoding == WeightEncoding::FP16 && (H & 1) == 0)
        {
            const int pair_count = H >> 1;
            const int part_pairs = (pair_count + router_native::kROCmFP16RouterKParts - 1) /
                                   router_native::kROCmFP16RouterKParts;
            const int e_off = tid >> 6;        // 0..3 (1 full wave64/expert)
            const int p = (tid >> 3) & 7;      // 0..7 (8 K-parts)
            const int r_slot = tid & 7;        // 0..7 (8 verifier rows)
            const int k0 = p * part_pairs;
            const int k1 = (k0 + part_pairs < pair_count) ? (k0 + part_pairs) : pair_count;
            const auto *gate_base = static_cast<const std::uint32_t *>(router_w.floating_weights);
            const int expert_tiles = (E + 3) >> 2;
            const bool lds_fast = (pair_count == part_pairs * 8) && (part_pairs >= 32) && ((part_pairs & 31) == 0);

            for (int et = static_cast<int>(blockIdx.x); et < expert_tiles; et += static_cast<int>(grid_size))
            {
                const int e = et * 4 + e_off;
                const bool e_ok = (e < E);
                const std::uint32_t *w2 =
                    gate_base + static_cast<std::size_t>(e_ok ? e : 0) * static_cast<std::size_t>(pair_count);

                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int chunk_rows = (live - r_base < 8) ? (live - r_base) : 8;
                    const int row = r_base + r_slot;
                    const bool row_ok = e_ok && (row < live);
                    float part_sum = 0.0f;

                    if (lds_fast)
                    {
                        auto *lds_hx4 = reinterpret_cast<uint4 *>(lds_red);
                        const int r_w0 = tid >> 6;        // 0..3
                        const int p_w = (tid >> 3) & 7;   // 0..7
                        const int k_w = tid & 7;          // 0..7 (consecutive lanes -> 128B coalesced!)
                        uint4 w4_cur = e_ok
                            ? fast_cb::loadG4Align4<true>(w2 + k0 + r_slot * 4)
                            : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
                        for (int off = 0; off < part_pairs; off += 32)
                        {
                            const int col_off = p_w * part_pairs + off + k_w * 4;
                            if (r_w0 < chunk_rows)
                            {
                                lds_hx4[((k_w * 8 + p_w) * 8) + (r_w0 ^ k_w)] =
                                    fast_cb::loadG4Align4<false>(
                                        mixed_h2 + static_cast<std::size_t>(r_base + r_w0) * static_cast<std::size_t>(pair_count) + col_off);
                            }
                            if (r_w0 + 4 < chunk_rows)
                            {
                                lds_hx4[((k_w * 8 + p_w) * 8) + ((r_w0 + 4) ^ k_w)] =
                                    fast_cb::loadG4Align4<false>(
                                        mixed_h2 + static_cast<std::size_t>(r_base + r_w0 + 4) * static_cast<std::size_t>(pair_count) + col_off);
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                            const uint4 w4_nxt = (e_ok && off + 32 < part_pairs)
                                ? fast_cb::loadG4Align4<true>(w2 + k0 + off + 32 + r_slot * 4)
                                : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                            for (int k = 0; k < 8; ++k)
                            {
                                const int src_lane = (p << 3) | k;
                                const std::uint32_t wx = __shfl(w4_cur.x, src_lane, 64);
                                const std::uint32_t wy = __shfl(w4_cur.y, src_lane, 64);
                                const std::uint32_t wz = __shfl(w4_cur.z, src_lane, 64);
                                const std::uint32_t ww = __shfl(w4_cur.w, src_lane, 64);
                                if (row_ok)
                                {
                                    const uint4 h4 = lds_hx4[((k * 8 + p) * 8) + (r_slot ^ k)];
                                    part_sum = router_native::router_fp16_fdot2_pair(h4.x, wx, part_sum);
                                    part_sum = router_native::router_fp16_fdot2_pair(h4.y, wy, part_sum);
                                    part_sum = router_native::router_fp16_fdot2_pair(h4.z, wz, part_sum);
                                    part_sum = router_native::router_fp16_fdot2_pair(h4.w, ww, part_sum);
                                }
                            }
                            w4_cur = w4_nxt;
                            if (off + 32 < part_pairs || r_base + 8 < live)
                                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                    else
                    {
                        const std::uint32_t *hx2 =
                            mixed_h2 + static_cast<std::size_t>(row_ok ? row : 0) * static_cast<std::size_t>(pair_count);
                        for (int i = k0; i < k1; ++i)
                        {
                            if (row_ok)
                            {
                                part_sum = router_native::router_fp16_fdot2_pair(
                                    fast_cb::loadG32<false>(hx2 + i),
                                    fast_cb::loadG32<false>(w2 + i),
                                    part_sum);
                            }
                        }
                    }
                    const float s0 = __shfl(part_sum, (0 << 3) | r_slot, 64);
                    const float s1 = __shfl(part_sum, (1 << 3) | r_slot, 64);
                    const float s2 = __shfl(part_sum, (2 << 3) | r_slot, 64);
                    const float s3 = __shfl(part_sum, (3 << 3) | r_slot, 64);
                    const float s4 = __shfl(part_sum, (4 << 3) | r_slot, 64);
                    const float s5 = __shfl(part_sum, (5 << 3) | r_slot, 64);
                    const float s6 = __shfl(part_sum, (6 << 3) | r_slot, 64);
                    const float s7 = __shfl(part_sum, (7 << 3) | r_slot, 64);
                    if (p == 0 && row_ok)
                    {
                        float tot = s0;
                        tot = __fadd_rn(tot, s1);
                        tot = __fadd_rn(tot, s2);
                        tot = __fadd_rn(tot, s3);
                        tot = __fadd_rn(tot, s4);
                        tot = __fadd_rn(tot, s5);
                        tot = __fadd_rn(tot, s6);
                        tot = __fadd_rn(tot, s7);
                        logits_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(E) + static_cast<std::size_t>(e)] = tot;
                    }
                }
            }
            return;
        }

        // Exact M1 128-lane-team FP32 / BF16 / odd-K FP16 router projection (2 teams/CTA, 4-row weight reuse)
        const int team = tid >> 7;
        const int tid128 = tid & 127;
        const int lane = tid128 % warpSize;
        const int warp_in_team = tid128 / warpSize;
        const int waves_per_team = 128 / warpSize;
        const int r_tiles = (live + 3) >> 2;
        const int e_pairs = (E + 1) >> 1;
        const int total_pairs = e_pairs * r_tiles;

        for (int pair_idx = static_cast<int>(blockIdx.x);
             pair_idx < total_pairs;
             pair_idx += static_cast<int>(grid_size))
        {
            const int ep = pair_idx % e_pairs;
            const int r_tile = pair_idx / e_pairs;
            const int e = ep * 2 + team;
            const bool active = (e < E);
            const int row_base = r_tile << 2;
            const int tile_rows = (live - row_base < 4) ? (live - row_base) : 4;
            float sum[4]{};
            if (active)
            {
                if (router_w.encoding == WeightEncoding::FP32 && (H & 3) == 0)
                {
                    const int d4 = H >> 2;
                    const auto *w4 = reinterpret_cast<const float4 *>(
                        static_cast<const float *>(router_w.floating_weights) +
                        static_cast<std::size_t>(e) * static_cast<std::size_t>(H));
                    for (int i = tid128; i < d4; i += 128)
                    {
                        const uint4 wu = fast_cb::loadG4<true>(w4 + i);
                        const float wx = __uint_as_float(wu.x);
                        const float wy = __uint_as_float(wu.y);
                        const float wz = __uint_as_float(wu.z);
                        const float ww = __uint_as_float(wu.w);
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < tile_rows)
                            {
                                const auto *x4 = reinterpret_cast<const float4 *>(
                                    mixed_out + static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(H));
                                const float4 xv = x4[i];
                                sum[r] += xv.x * wx + xv.y * wy + xv.z * wz + xv.w * ww;
                            }
                        }
                    }
                }
                else if (router_w.encoding == WeightEncoding::FP32)
                {
                    const float *w = static_cast<const float *>(router_w.floating_weights) +
                                     static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
                    for (int i = tid128; i < H; i += 128)
                    {
                        const float wv = __uint_as_float(fast_cb::loadG32<true>(w + i));
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            if (r < tile_rows)
                                sum[r] += mixed_out[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(H) + i] * wv;
                    }
                }
                else if (router_w.encoding == WeightEncoding::BF16)
                {
                    const auto *w = static_cast<const std::uint16_t *>(router_w.floating_weights) +
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
                    for (int i = tid128; i < H; i += 128)
                    {
                        const float wv = __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(w + i)) << 16u);
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            if (r < tile_rows)
                                sum[r] += mixed_out[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(H) + i] * wv;
                    }
                }
                else if (router_w.encoding == WeightEncoding::FP16)
                {
                    const auto *w = static_cast<const std::uint16_t *>(router_w.floating_weights) +
                                    static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
                    for (int i = tid128; i < H; i += 128)
                    {
                        const float wv = __half2float(__ushort_as_half(fast_cb::loadG16<true>(w + i)));
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            if (r < tile_rows)
                                sum[r] += router_native::router_fp16_operand(
                                              mixed_out[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(H) + i]) * wv;
                    }
                }
            }
            for (int r = 0; r < tile_rows; ++r)
            {
                float sr = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum[r]);
                if (lane == 0) lds_red[team * 8 + warp_in_team] = sr;
                __syncthreads();
                if (warp_in_team == 0)
                {
                    float bsum = (lane < waves_per_team) ? lds_red[team * 8 + lane] : 0.0f;
                    bsum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(bsum);
                    if (lane == 0 && active)
                        logits_out[static_cast<std::size_t>(row_base + r) * static_cast<std::size_t>(E) + static_cast<std::size_t>(e)] = bsum;
                }
                __syncthreads();
            }
        }
    }

    /**
     * @brief Persistent cooperative grouped verifier Post-Attention HC+Router+Shared+Routed MoE megakernel.
     */
    template <int HcCB, int ShGuCB, int ShDnCB, int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads, (HcCB >= 0 && RoutedGuCB >= 0) ? 3 : 2)
    void groupedVerifierHCFFNKernel(GroupedVerifierHCFFNInvocation inv)
    {
        __shared__ VerifierHCFFNShared<RoutedGuCB> shared;

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int E = __builtin_amdgcn_readfirstlane(inv.num_experts);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        const int tid = static_cast<int>(threadIdx.x);
        const unsigned grid_size = gridDim.x;

        // Validate live placement-epoch execution bank on all launches (even live == 0).
        const auto *rt = reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime_layer);
        const std::uint32_t exec_bank_idx = router_native::runtime_require_decode_execution_bank(rt);
        const DeviceMoEPlacementBankView *banks = router_native::runtime_placement_banks(rt);
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = banks[exec_bank_idx];

        if (live == 0)
        {
            const std::size_t total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(H);
            for (std::size_t idx = static_cast<std::size_t>(blockIdx.x) * kThreads + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(grid_size) * kThreads)
            {
                if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                inv.combined_out[idx] = 0.0f;
            }
            return;
        }

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        const HCFFNScratchLayout sc{hc_sc, hc_tail, cap, H, E, top_k, Fr, Fs};
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // Phases 1-3: Zero-stack HC Prefix + Fused HC_Up/ResidualRead/mixed_q8/mixedHalf2
        executeVerifierHCPrefix<HcCB, HcCB, true>(
            inv.hc, sc.hc, live, decoder, shared.u.proj.fold, barrier_phase);

        // Phase 4a: LDS-Staged 2-in-Flight Router Logits + Overlapped SharedGateDot on Idle CTAs
        {
            float *router_logits = sc.routerLogits();
            float *shared_gate_vals = sc.sharedGateVals();
            const int expert_tiles = (E + 3) >> 2;
            const bool overlap_shared_gate =
                (inv.router_weights.encoding == WeightEncoding::FP16) && ((H & 1) == 0) &&
                (static_cast<int>(grid_size) >= expert_tiles + live);
            if (overlap_shared_gate)
            {
                if (static_cast<int>(blockIdx.x) < expert_tiles)
                {
                    computeRouterLogitsExact(
                        inv.router_weights, inv.hc.mixed_out, sc.hc.mixedHalf2(),
                        router_logits, live, E, H, shared.u.proj.fold);
                }
                else
                {
                    const int row = static_cast<int>(blockIdx.x) - expert_tiles;
                    if (row < live)
                    {
                        const float gv = moe_shared_gate::gateValue256(
                            inv.hc.mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H),
                            inv.shared_gate_inp, H, shared.u.warp_sums);
                        if (tid == 0)
                            shared_gate_vals[row] = gv;
                    }
                }
            }
            else
            {
                computeRouterLogitsExact(
                    inv.router_weights, inv.hc.mixed_out, sc.hc.mixedHalf2(),
                    router_logits, live, E, H, shared.u.proj.fold);
                for (int row = static_cast<int>(blockIdx.x); row < live; row += static_cast<int>(grid_size))
                {
                    const float gv = moe_shared_gate::gateValue256(
                        inv.hc.mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H),
                        inv.shared_gate_inp, H, shared.u.warp_sums);
                    if (tid == 0)
                        shared_gate_vals[row] = gv;
                    __syncthreads();
                }
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // Phase 4b: Exact 0-ULP 4-Wave 512-Expert Softmax + Top-K (~2.5 us vs 22.0 us!) + Live Local Bank Check
        {
            float *router_logits = sc.routerLogits();
            std::int32_t *slot_eid = sc.slotExpertId();
            float *slot_wt = sc.slotWeight();
            std::uint8_t *slot_loc = sc.slotIsLocal();
            for (int row = static_cast<int>(blockIdx.x); row < live; row += static_cast<int>(grid_size))
            {
                float *row_logits = router_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(E);
                bool used_fast = false;
                if (__builtin_expect(E == 512 && top_k >= 1 && top_k <= 16, 1))
                {
                    used_fast = selectExact512Wave4(row_logits, top_k, inv.norm_topk_prob, shared.u.topk512);
                }
                if (__builtin_expect(!used_fast, 0))
                {
                    router_native::selectProbabilities<false, 256, false>(
                        row_logits, row_logits, E, top_k, inv.norm_topk_prob, shared.u.router_sel);
                }
                if (tid < top_k)
                {
                    const int slot = row * top_k + tid;
                    const int eid = used_fast ? shared.u.topk512.selected_ids[tid]
                                              : shared.u.router_sel.selected_ids[tid];
                    const float wt = used_fast ? shared.u.topk512.selected_weights[tid]
                                               : shared.u.router_sel.selected_weights[tid];
                    inv.routing_indices_out[slot] = static_cast<float>(eid);
                    inv.routing_weights_out[slot] = wt;
                    slot_eid[slot] = eid;
                    slot_wt[slot] = wt;
                    const bool local_ok = (rt->intermediate_shard.localIntermediateColumns() != 0u)
                        ? (router_native::runtime_intermediate_shard_row(rt, bank, eid).disposition ==
                           MoEIntermediateShardRowDisposition::Local)
                        : (bank.local_compute_mask[eid] != 0u);
                    slot_loc[slot] = local_ok ? std::uint8_t{1} : std::uint8_t{0};
                }
                if (row + static_cast<int>(grid_size) < live)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // Phase 4c: 256-Thread Parallel 100%-LDS 2-Bucket Active-Expert Directory (Heavy count>=2 FIRST, Single LAST!)
        if (blockIdx.x == 0u)
        {
            const int total_slots = live * top_k;
            const std::int32_t *g_slot_eid = sc.slotExpertId();
            const std::uint8_t *g_slot_loc = sc.slotIsLocal();
            std::int32_t *g_act_eid = sc.activeExpertIds();
            std::int32_t *g_act_cnt = sc.activeSlotCounts();
            std::int16_t *g_act_slots = sc.activeSlots();

            if (tid < 16)
            {
                shared.u.group.mask[tid] = 0u;
                shared.u.group.mask_heavy[tid] = 0u;
            }
            if (tid < total_slots)
            {
                shared.u.group.slot_eid[tid] = g_slot_eid[tid];
                shared.u.group.slot_loc[tid] = g_slot_loc[tid];
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots && shared.u.group.slot_loc[tid])
            {
                const int eid = shared.u.group.slot_eid[tid];
                const std::uint32_t bit = 1u << (eid & 31);
                const std::uint32_t old = atomicOr(&shared.u.group.mask[eid >> 5], bit);
                if (old & bit)
                    atomicOr(&shared.u.group.mask_heavy[eid >> 5], bit);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < 16)
            {
                const std::uint32_t mh = shared.u.group.mask_heavy[tid];
                const std::uint32_t ms = shared.u.group.mask[tid] & ~mh;
                const std::uint32_t ch = __popc(mh);
                const std::uint32_t cs = __popc(ms);
                std::uint32_t inc_h = ch;
                std::uint32_t inc_s = cs;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t up_h = __shfl_up(inc_h, d, 16);
                    const std::uint32_t up_s = __shfl_up(inc_s, d, 16);
                    if (tid >= d)
                    {
                        inc_h += up_h;
                        inc_s += up_s;
                    }
                }
                const std::uint32_t n_heavy = __shfl(inc_h, 15, 16);
                shared.u.group.word_off_heavy[tid] = inc_h - ch;
                shared.u.group.word_off_single[tid] = n_heavy + (inc_s - cs);
                if (tid == 15) shared.u.group.n_active = static_cast<int>(n_heavy + inc_s);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            for (int e = tid; e < E; e += kThreads)
            {
                const int w_idx = e >> 5;
                const std::uint32_t mh = shared.u.group.mask_heavy[w_idx];
                const std::uint32_t ms = shared.u.group.mask[w_idx] & ~mh;
                const int bit = e & 31;
                const std::uint32_t below_mask = (1u << bit) - 1u;
                if ((mh >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.group.word_off_heavy[w_idx]) + __popc(mh & below_mask);
                    shared.u.group.expert_to_bucket[e] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = e;
                    shared.u.group.act_cnt[b] = 0u;
                }
                else if ((ms >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.group.word_off_single[w_idx]) + __popc(ms & below_mask);
                    shared.u.group.expert_to_bucket[e] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = e;
                    shared.u.group.act_cnt[b] = 0u;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots && shared.u.group.slot_loc[tid])
            {
                const int b = static_cast<int>(shared.u.group.expert_to_bucket[shared.u.group.slot_eid[tid]]);
                const std::uint32_t pos = atomicAdd(&shared.u.group.act_cnt[b], 1u);
                g_act_slots[b * cap + static_cast<int>(pos)] = static_cast<std::int16_t>(tid);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int na = shared.u.group.n_active;
            for (int u = tid; u < na; u += kThreads)
                g_act_cnt[u] = static_cast<std::int32_t>(shared.u.group.act_cnt[u]);
            if (tid == 0)
            {
                *sc.numActiveExperts() = static_cast<std::uint32_t>(na);
                *sc.phase5TileCounter() = 0u;
                *sc.phase6TileCounter() = 0u;
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        const int n_active = static_cast<int>(__builtin_amdgcn_readfirstlane(*sc.numActiveExperts()));
        const int c_local = tid & 31;
        const int p_lane = tid >> 5;
        const int n_rh = (live + 3) >> 2;

        // Stage IQ3_XXS (1 KB) or IQ2_S (8 KB) lookup table into AS3 LDS once for Phase 5!
        const std::uint32_t *iq3_lds = nullptr;
        const std::uint64_t *iq2_lds = nullptr;
        if constexpr (RoutedGuCB == 12)
        {
            auto *dst = reinterpret_cast<std::uint32_t *>(shared.iq_grid);
            dst[tid] = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + tid);
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            iq3_lds = dst;
        }
        else if constexpr (RoutedGuCB == 13)
        {
            auto *dst = reinterpret_cast<std::uint64_t *>(shared.iq_grid);
            for (int i = tid; i < 1024; i += kThreads)
                dst[i] = decoder.d_iq2s_grid[i];
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            iq2_lds = dst;
        }

        // Phase 5: Dynamic Work-Stealing (Split <=4-Row Shared + Heavy Routed -> Single Routed)
        //          with HoistedSuperblock (SbMode=2) + Peeled 2-in-Flight Prefetch across ALL M=1..16!
        {
            const std::int32_t *g_act_eid = sc.activeExpertIds();
            const std::int32_t *g_act_cnt = sc.activeSlotCounts();
            const std::int16_t *g_act_slots = sc.activeSlots();
            std::int8_t *routed_q8 = sc.routedQ8();
            float2 *routed_meta = sc.routedMeta();
            std::int8_t *shared_q8 = sc.sharedQ8();
            float2 *shared_meta = sc.sharedMeta();

            const int fr_blocks = Fr >> 5;
            const int fs_blocks = Fs >> 5;
            const int sh_tiles = fs_blocks * n_rh;
            const int routed_tiles = n_active * fr_blocks;
            const int total_tiles = sh_tiles + routed_tiles;
            const int h_bpr = H >> 5;
            const int r_kb = (inv.routed_gate_k_partitions < 1) ? 1 : (inv.routed_gate_k_partitions > h_bpr ? h_bpr : inv.routed_gate_k_partitions);
            const int r_bpp = (h_bpr + r_kb - 1) / r_kb;
            const int r_parts = (h_bpr + r_bpp - 1) / r_bpp;
            const bool routed_single_ok = (h_bpr <= 80) && (r_parts <= 16);
            std::uint32_t *p5_ctr = sc.phase5TileCounter();

            for (int tile = claimNextTile(p5_ctr, total_tiles, shared.dyn_tile);
                 tile >= 0;
                 tile = claimNextTile(p5_ctr, total_tiles, shared.dyn_tile))
            {
                if (tile < sh_tiles)
                {
                    const int rh = tile / fs_blocks;
                    const int blk = tile - rh * fs_blocks;
                    const int col_base = blk << 5;
                    const int r0 = rh << 2;
                    const int rc = (live - r0 < 4) ? (live - r0) : 4;
                    const int src_rows[4] = {r0, r0 + 1, r0 + 2, r0 + 3};
                    if constexpr (fast_cb::kHasFastPath<ShGuCB>)
                    {
                        fusedGateUpMultiRowFast<ShGuCB, (ShGuCB != 8)>(
                            inv.shared_gate.quantised, inv.shared_up.quantised, inv.shared_gate.k_partitions,
                            col_base, Fs, H, rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta,
                            decoder, nullptr, nullptr, shared.u.proj.fold,
                            [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                const int row = r0 + lane_r;
                                if (inv.shared_gate_scratch)
                                {
                                    inv.shared_gate_scratch[
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                        static_cast<std::size_t>(col_base + cl)] = gv;
                                }
                                if (inv.shared_up_scratch)
                                {
                                    inv.shared_up_scratch[
                                        static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                        static_cast<std::size_t>(col_base + cl)] = uv;
                                }
                                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                const std::size_t elem_off =
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + cl);
                                const std::size_t blk_off =
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(fs_blocks) +
                                    static_cast<std::size_t>(blk);
                                quantizeBlock32MoEExact(sw, shared_q8, shared_meta, elem_off, blk_off);
                            });
                    }
                    else
                    {
                        const float gv = exactTileIndirectProjFast4<ShGuCB, true>(
                            inv.shared_gate.quantised, inv.shared_gate.k_partitions, col_base, Fs, H,
                            rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta,
                            decoder, nullptr, nullptr, shared.u.proj.fold);
                        if (p_lane < rc)
                        {
                            shared.u.proj.gate_tile[p_lane][c_local] = gv;
                            if (inv.shared_gate_scratch)
                            {
                                inv.shared_gate_scratch[
                                    static_cast<std::size_t>(r0 + p_lane) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + c_local)] = gv;
                            }
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        const float uv = exactTileIndirectProjFast4<ShGuCB, true>(
                            inv.shared_up.quantised, inv.shared_up.k_partitions, col_base, Fs, H,
                            rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta,
                            decoder, nullptr, nullptr, shared.u.proj.fold);
                        if (p_lane < rc)
                        {
                            const int row = r0 + p_lane;
                            if (inv.shared_up_scratch)
                            {
                                inv.shared_up_scratch[
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + c_local)] = uv;
                            }
                            const float sw = rocm::decode_equivalent::swigluValue(
                                shared.u.proj.gate_tile[p_lane][c_local], uv);
                            const std::size_t elem_off =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                static_cast<std::size_t>(col_base + c_local);
                            const std::size_t blk_off =
                                static_cast<std::size_t>(row) * static_cast<std::size_t>(fs_blocks) +
                                static_cast<std::size_t>(blk);
                            quantizeBlock32MoEExact(sw, shared_q8, shared_meta, elem_off, blk_off);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                else
                {
                    const int rt_tile = tile - sh_tiles;
                    const int u = (fr_blocks == 5) ? (rt_tile / 5) : (rt_tile / fr_blocks);
                    const int blk = rt_tile - u * fr_blocks;
                    const int col_base = blk << 5;
                    const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                    const int count = __builtin_amdgcn_readfirstlane(g_act_cnt[u]);
                    const auto &ed = bank.experts[eid];

                    if constexpr (fast_cb::kHasFastPath<RoutedGuCB>)
                    {
                        if (count == 1 && routed_single_ok)
                        {
                            const int sl = static_cast<int>(g_act_slots[u * cap]);
                            const int srow = (top_k == 10) ? (sl / 10) : (sl / top_k);
                            fusedGateUpSingleRowFast<RoutedGuCB>(
                                ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr, H,
                                srow, sl, blk, fr_blocks,
                                sc.hc.mixed_q8, sc.hc.mixed_meta, routed_q8, routed_meta,
                                decoder, iq3_lds, iq2_lds, shared.u.proj.fold);
                            continue;
                        }
                    }

                    for (int r0 = 0; r0 < count; r0 += 4)
                    {
                        const int rc = (count - r0 < 4) ? (count - r0) : 4;
                        int src_rows[4] = {0, 0, 0, 0};
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < rc)
                            {
                                const int sl = static_cast<int>(g_act_slots[u * cap + r0 + r]);
                                src_rows[r] = (top_k == 10) ? (sl / 10) : (sl / top_k);
                            }
                        }
                        if constexpr (fast_cb::kHasFastPath<RoutedGuCB>)
                        {
                            fusedGateUpMultiRowFast<RoutedGuCB, !(ShGuCB == 8 && RoutedGuCB == 24)>(
                                ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr, H,
                                rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta,
                                decoder, iq3_lds, iq2_lds, shared.u.proj.fold,
                                [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                    const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                    const int sl = static_cast<int>(g_act_slots[u * cap + r0 + lane_r]);
                                    const std::size_t elem_off =
                                        static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) +
                                        static_cast<std::size_t>(col_base + cl);
                                    const std::size_t blk_off =
                                        static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) +
                                        static_cast<std::size_t>(blk);
                                    quantizeBlock32MoEExact(sw, routed_q8, routed_meta, elem_off, blk_off);
                                });
                        }
                        else
                        {
                            const float gv = exactTileIndirectProjFast4<RoutedGuCB, true>(
                                ed.gate, inv.routed_gate_k_partitions, col_base, Fr, H,
                                rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta,
                                decoder, iq3_lds, iq2_lds, shared.u.proj.fold);
                            if (p_lane < rc)
                                shared.u.proj.gate_tile[p_lane][c_local] = gv;
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                            const float uv = exactTileIndirectProjFast4<RoutedGuCB, true>(
                                ed.up, inv.routed_up_k_partitions, col_base, Fr, H,
                                rc, src_rows, sc.hc.mixed_q8, sc.hc.mixed_meta,
                                decoder, iq3_lds, iq2_lds, shared.u.proj.fold);
                            if (p_lane < rc)
                            {
                                const float sw = rocm::decode_equivalent::swigluValue(
                                    shared.u.proj.gate_tile[p_lane][c_local], uv);
                                const int sl = static_cast<int>(g_act_slots[u * cap + r0 + p_lane]);
                                const std::size_t elem_off =
                                    static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) +
                                    static_cast<std::size_t>(col_base + c_local);
                                const std::size_t blk_off =
                                    static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) +
                                    static_cast<std::size_t>(blk);
                                quantizeBlock32MoEExact(sw, routed_q8, routed_meta, elem_off, blk_off);
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                }
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // Phase 6: Dynamic Work-Stealing (Split <=4-Row Shared + Heavy Routed -> Single Routed)
        //          with HoistedSuperblock (SbMode=2) + Peeled 2-in-Flight Direct Down across ALL M=1..16!
        {
            const std::int32_t *g_act_eid = sc.activeExpertIds();
            const std::int32_t *g_act_cnt = sc.activeSlotCounts();
            const std::int16_t *g_act_slots = sc.activeSlots();
            const float *slot_wt = sc.slotWeight();
            const std::int8_t *routed_q8 = sc.routedQ8();
            const float2 *routed_meta = sc.routedMeta();
            const std::int8_t *shared_q8 = sc.sharedQ8();
            const float2 *shared_meta = sc.sharedMeta();
            float *shared_raw = sc.sharedRaw();

            const int fr_bpr = Fr >> 5;
            const int fs_bpr = Fs >> 5;
            const bool direct_ok = fast_cb::kHasFastPath<RoutedDnCB> && fast_cb::kHasFastPath<ShDnCB> &&
                                   (fr_bpr <= 32) && (fs_bpr <= 32) &&
                                   (inv.routed_down_k_partitions >= fr_bpr) &&
                                   (inv.shared_down.k_partitions >= fs_bpr);

            if constexpr (fast_cb::kHasFastPath<RoutedDnCB> && fast_cb::kHasFastPath<ShDnCB>)
            {
                const int h_tiles = (H + kThreads - 1) / kThreads;
                const int sh_tiles = h_tiles * n_rh;
                const int routed_tiles = n_active * h_tiles;
                const int total_tiles = sh_tiles + routed_tiles;
                std::uint32_t *p6_ctr = sc.phase6TileCounter();

                if (__builtin_expect(direct_ok, 1))
                {
                    for (int tile = claimNextTile(p6_ctr, total_tiles, shared.dyn_tile);
                         tile >= 0;
                         tile = claimNextTile(p6_ctr, total_tiles, shared.dyn_tile))
                    {
                        if (tile < sh_tiles)
                        {
                            const int rh = (h_tiles == 10) ? (tile / 10) : (tile / h_tiles);
                            const int ht = tile - rh * h_tiles;
                            const int col = ht * kThreads + tid;
                            const int r0 = rh << 2;
                            const int rc = (live - r0 < 4) ? (live - r0) : 4;
                            const int rows4[4] = {r0, r0 + 1, r0 + 2, r0 + 3};
                            directDownProj256<ShDnCB, true>(
                                inv.shared_down.quantised, col, H, Fs, rc, rows4, shared_q8, shared_meta,
                                decoder, shared.u.proj.fold,
                                [&](int r, int c, float raw) __attribute__((always_inline)) {
                                    const float val = rocm_native_quantised_accumulate_rn(
                                        0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                                    shared_raw[static_cast<std::size_t>(r0 + r) * static_cast<std::size_t>(H) + c] = val;
                                });
                        }
                        else
                        {
                            const int rt_tile = tile - sh_tiles;
                            const int u = (h_tiles == 10) ? (rt_tile / 10) : (rt_tile / h_tiles);
                            const int ht = rt_tile - u * h_tiles;
                            const int col = ht * kThreads + tid;
                            const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                            const int count = __builtin_amdgcn_readfirstlane(g_act_cnt[u]);
                            const auto &ed = bank.experts[eid];

                            for (int r0 = 0; r0 < count; r0 += 4)
                            {
                                const int rc = (count - r0 < 4) ? (count - r0) : 4;
                                int slots4[4] = {0, 0, 0, 0};
                                float wts4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                                for (int r = 0; r < 4; ++r)
                                {
                                    if (r < rc)
                                    {
                                        const int sl = static_cast<int>(g_act_slots[u * cap + r0 + r]);
                                        slots4[r] = sl;
                                        wts4[r] = slot_wt[sl];
                                    }
                                }
                                directDownProj256<RoutedDnCB, true>(
                                    ed.down, col, H, Fr, rc, slots4, routed_q8, routed_meta,
                                    decoder, shared.u.proj.fold,
                                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                                        inv.route_partials[static_cast<std::size_t>(slots4[r]) * static_cast<std::size_t>(H) + c] =
                                            rocm_native_quantised_weight_route_rn(wts4[r], raw);
                                    });
                            }
                        }
                    }
                }
                else
                {
                    // Compact fallback for exotic `!direct_ok` shapes (avoids 25 KB dead exactTileIndirectProjFast4 bloat!).
                    for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(grid_size))
                    {
                        if (tile < sh_tiles)
                        {
                            const int rh = tile / h_tiles;
                            const int ht = tile - rh * h_tiles;
                            const int col = ht * kThreads + tid;
                            const int r0 = rh << 2;
                            const int rc = (live - r0 < 4) ? (live - r0) : 4;
                            const int rows4[4] = {r0, r0 + 1, r0 + 2, r0 + 3};
                            fallbackDownProjFast<ShDnCB>(
                                inv.shared_down.quantised, inv.shared_down.k_partitions, col, H, Fs,
                                rc, rows4, shared_q8, shared_meta, decoder,
                                [&](int r, int c, float raw) __attribute__((always_inline)) {
                                    const float val = rocm_native_quantised_accumulate_rn(
                                        0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                                    shared_raw[static_cast<std::size_t>(r0 + r) * static_cast<std::size_t>(H) + c] = val;
                                });
                        }
                        else
                        {
                            const int rt_tile = tile - sh_tiles;
                            const int u = rt_tile / h_tiles;
                            const int ht = rt_tile - u * h_tiles;
                            const int col = ht * kThreads + tid;
                            const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                            const int count = __builtin_amdgcn_readfirstlane(g_act_cnt[u]);
                            const auto &ed = bank.experts[eid];
                            for (int r0 = 0; r0 < count; r0 += 4)
                            {
                                const int rc = (count - r0 < 4) ? (count - r0) : 4;
                                int slots4[4] = {0, 0, 0, 0};
                                float wts4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                                for (int r = 0; r < 4; ++r)
                                {
                                    if (r < rc)
                                    {
                                        const int sl = static_cast<int>(g_act_slots[u * cap + r0 + r]);
                                        slots4[r] = sl;
                                        wts4[r] = slot_wt[sl];
                                    }
                                }
                                fallbackDownProjFast<RoutedDnCB>(
                                    ed.down, inv.routed_down_k_partitions, col, H, Fr,
                                    rc, slots4, routed_q8, routed_meta, decoder,
                                    [&](int r, int c, float raw) __attribute__((always_inline)) {
                                        inv.route_partials[static_cast<std::size_t>(slots4[r]) * static_cast<std::size_t>(H) + c] =
                                            rocm_native_quantised_weight_route_rn(wts4[r], raw);
                                    });
                            }
                        }
                    }
                }
            }
            else
            {
                const int h_blocks = H >> 5;
                const int routed_tiles = n_active * h_blocks;
                const int total_tiles = routed_tiles + h_blocks;

                for (int tile = static_cast<int>(blockIdx.x); tile < total_tiles; tile += static_cast<int>(grid_size))
                {
                    if (tile < routed_tiles)
                    {
                        const int u = tile / h_blocks;
                        const int blk = tile - u * h_blocks;
                        const int col_base = blk << 5;
                        const int eid = __builtin_amdgcn_readfirstlane(g_act_eid[u]);
                        const int count = __builtin_amdgcn_readfirstlane(g_act_cnt[u]);
                        const auto &ed = bank.experts[eid];

                        for (int r0 = 0; r0 < count; r0 += 4)
                        {
                            const int rc = (count - r0 < 4) ? (count - r0) : 4;
                            int slots4[4] = {0, 0, 0, 0};
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                                if (r < rc) slots4[r] = static_cast<int>(g_act_slots[u * cap + r0 + r]);
                            const float raw = exactTileIndirectProjFast4<RoutedDnCB, true>(
                                ed.down, inv.routed_down_k_partitions, col_base, H, Fr,
                                rc, slots4, routed_q8, routed_meta, decoder, nullptr, nullptr, shared.u.proj.fold);
                            if (p_lane < rc)
                            {
                                const int sl = static_cast<int>(g_act_slots[u * cap + r0 + p_lane]);
                                inv.route_partials[
                                    static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) +
                                    static_cast<std::size_t>(col_base + c_local)] =
                                    rocm_native_quantised_weight_route_rn(slot_wt[sl], raw);
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                    else
                    {
                        const int blk = tile - routed_tiles;
                        const int col_base = blk << 5;
                        for (int r0 = 0; r0 < live; r0 += 4)
                        {
                            const int rc = (live - r0 < 4) ? (live - r0) : 4;
                            const int rows4[4] = {r0, r0 + 1, r0 + 2, r0 + 3};
                            const float raw = exactTileIndirectProjFast4<ShDnCB, true>(
                                inv.shared_down.quantised, inv.shared_down.k_partitions, col_base, H, Fs,
                                rc, rows4, shared_q8, shared_meta, decoder, nullptr, nullptr, shared.u.proj.fold);
                            if (p_lane < rc)
                            {
                                const int row = r0 + p_lane;
                                const float val = rocm_native_quantised_accumulate_rn(
                                    0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                                shared_raw[
                                    static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                    static_cast<std::size_t>(col_base + c_local)] = val;
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                }
            }
        }
        gridBarrier(sc.hc.bar, grid_size, barrier_phase);

        // Phase 7: Division-Free 4-Wide-Prefetched Deterministic Ascending RouteFold + SharedGateAdd + Zero Tail
        {
            const std::uint8_t *slot_loc = sc.slotIsLocal();
            const float *shared_gate_vals = sc.sharedGateVals();
            const float *shared_raw = sc.sharedRaw();
            const int h_tiles = (H + kThreads - 1) / kThreads;
            const int total_tasks = cap * h_tiles;
            for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(grid_size))
            {
                const int row = (h_tiles == 10) ? (task / 10) : (task / h_tiles);
                const int ht = task - row * h_tiles;
                const int col = ht * kThreads + tid;
                if (col >= H)
                    continue;
                const std::size_t idx = static_cast<std::size_t>(row) * static_cast<std::size_t>(H) +
                                        static_cast<std::size_t>(col);
                if (row < live)
                {
                    const int slot_base = row * top_k;
                    const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(shared_raw + idx));
                    const float sh_gate_v = __builtin_bit_cast(
                        float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, shared_gate_vals[row])));
                    std::uint32_t loc_mask = 0u;
#pragma unroll 1
                    for (int route = 0; route < top_k; ++route)
                    {
                        if (slot_loc[slot_base + route])
                            loc_mask |= (1u << static_cast<unsigned>(route));
                    }
                    loc_mask = __builtin_amdgcn_readfirstlane(loc_mask);
                    const float *rp_base = inv.route_partials +
                        static_cast<std::size_t>(slot_base) * static_cast<std::size_t>(H) +
                        static_cast<std::size_t>(col);
                    float routed = 0.0f;
                    int route = 0;
                    for (; route + 4 <= top_k; route += 4)
                    {
                        float c0 = ((loc_mask >> static_cast<unsigned>(route + 0)) & 1u)
                            ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 0) * static_cast<std::size_t>(H)))
                            : 0.0f;
                        float c1 = ((loc_mask >> static_cast<unsigned>(route + 1)) & 1u)
                            ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 1) * static_cast<std::size_t>(H)))
                            : 0.0f;
                        float c2 = ((loc_mask >> static_cast<unsigned>(route + 2)) & 1u)
                            ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 2) * static_cast<std::size_t>(H)))
                            : 0.0f;
                        float c3 = ((loc_mask >> static_cast<unsigned>(route + 3)) & 1u)
                            ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 3) * static_cast<std::size_t>(H)))
                            : 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3));
#endif
                        routed = rocm_native_quantised_accumulate_rn(routed, c0);
                        routed = rocm_native_quantised_accumulate_rn(routed, c1);
                        routed = rocm_native_quantised_accumulate_rn(routed, c2);
                        routed = rocm_native_quantised_accumulate_rn(routed, c3);
                    }
                    for (; route < top_k; ++route)
                    {
                        const float c = ((loc_mask >> static_cast<unsigned>(route)) & 1u)
                            ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route) * static_cast<std::size_t>(H)))
                            : 0.0f;
                        routed = rocm_native_quantised_accumulate_rn(routed, c);
                    }
                    const float sh_gated = device_fp32_contract::multiply(sh_gate_v, sh_raw_v);
                    if (inv.routed_out) inv.routed_out[idx] = routed;
                    if (inv.shared_output) inv.shared_output[idx] = sh_gated;
                    inv.combined_out[idx] = device_fp32_contract::add(routed, sh_gated);
                }
                else
                {
                    if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                    if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                    inv.combined_out[idx] = 0.0f;
                }
            }
        }
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
