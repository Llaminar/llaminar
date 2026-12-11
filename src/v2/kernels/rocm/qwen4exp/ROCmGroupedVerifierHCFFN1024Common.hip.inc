/**
 * @file ROCmGroupedVerifierHCFFN1024Common.hip.inc
 * @brief Single-launch 1024-thread (60 CTAs = 1 CTA/CU on MI50, 64 KB LDS) persistent
 *        cooperative megakernel body for ROCm Grouped MTP Verifier Post-Attention
 *        HC + Router + Shared + Routed MoE across M = 1..16 live rows.
 *
 * Architecture highlights (strictly preserving 0-ULP serial-M1 equivalence & 0B spills):
 *   - Phases 1..3 (`executeVerifierHCPrefix1024Q8`): ONLY 3 grid barriers (ZERO `P2c`,
 *     ZERO global `partials`, ZERO global `mixed_q8` write, overlapped `P2a_Injection`).
 *   - Phase 4a (`P4a_Router`): 8 x 128-lane teams/CTA (`480` concurrent experts across 60 CUs),
 *     peeled 2-in-flight `slc`-only FP32 loads, `SharedGateDot` overlapped on 28 light CTAs.
 *   - Phase 4bc + Overlapped `Shared GU`: CTA 0 runs 16-wave parallel in-register Top-K
 *     (`selectExact512Wave1`, 1 wave64/row for ALL M=1..16 rows, ZERO LDS barriers!) +
 *     100%-LDS 2-bucket ActiveDir (ZERO `P4b->P4c` grid barrier, ZERO serial descriptor chase!),
 *     while CTAs 1..59 quantize `mixed_out` directly into 64 KB LDS (`lds_mixed_q8/meta`) and
 *     CTAs 1..sh_tiles run 1-pass `Shared Gate+Up+SwiGLU+Q8` overlapped with CTA 0!
 *   - Phase 5 (`P5_Routed_GU`): `32 cols x 16 K-parts x 2 mats (Gate=w0..7, Up=w8..15) = 1024t`,
 *     persistent 64 KB LDS `mixed_q8/meta` (ZERO per-tile staging!), 1 single pass (`n_passes=1`),
 *     full 2-in-flight `slc`-only + `HoistedSuperblock` across ALL 12 fast codebooks, parallel
 *     per-expert descriptor geometry validation (`blk == 0 && tid == 0`).
 *   - Phase 6 (`P6_Down`): 4 independent 256-thread quadrants/CTA, batched 4-tile dynamic claim,
 *     zero-LDS zero-barrier `directDownProj256` with dedicated `count == 1` fast path.
 *   - Phase 7 (`P7_Fold`): 60 x 1024 4-wide prefetched deterministic ascending RouteFold + SharedGateAdd.
 */
#pragma once

#include "kernels/rocm/qwen4exp/ROCmGroupedVerifierHCFFN.h"
#include "kernels/rocm/qwen4exp/ROCmGroupedVerifier1024Prefix.cuh"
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

    /** @brief Exact HCFFN scratch bank layout matching `groupedVerifierHCFFNScratchBytes`. */
    struct HCFFN1024ScratchLayout
    {
        VerifierHCScratch hc;
        std::size_t base_off;
        int cap;
        int H;
        int E;
        int top_k;
        int Fr;
        int Fs;

        __device__ __forceinline__ std::uint8_t *base() const noexcept
        {
            return reinterpret_cast<std::uint8_t *>(hc.bar) + base_off;
        }
        __device__ __forceinline__ std::size_t offRouterLogits() const noexcept { return 0u; }
        __device__ __forceinline__ std::size_t offSharedGateVals() const noexcept
        {
            return offRouterLogits() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(E) * sizeof(float));
        }
        __device__ __forceinline__ std::size_t offSlotEid() const noexcept
        {
            return offSharedGateVals() + align64(static_cast<std::size_t>(cap) * sizeof(float));
        }
        __device__ __forceinline__ std::size_t offSlotWt() const noexcept
        {
            return offSlotEid() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * sizeof(std::int32_t));
        }
        __device__ __forceinline__ std::size_t offSlotLoc() const noexcept
        {
            return offSlotWt() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * sizeof(float));
        }
        __device__ __forceinline__ std::size_t offNumActive() const noexcept
        {
            return offSlotLoc() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * sizeof(std::uint8_t));
        }
        __device__ __forceinline__ std::size_t offActEid() const noexcept { return offNumActive() + align64(sizeof(std::uint32_t)); }
        __device__ __forceinline__ std::size_t offActCnt() const noexcept
        {
            return offActEid() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * sizeof(std::int32_t));
        }
        __device__ __forceinline__ std::size_t offActSlots() const noexcept
        {
            return offActCnt() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * sizeof(std::int32_t));
        }
        __device__ __forceinline__ std::size_t offRoutedQ8() const noexcept
        {
            return offActSlots() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(cap) * sizeof(std::int16_t));
        }
        __device__ __forceinline__ std::size_t offRoutedMeta() const noexcept
        {
            return offRoutedQ8() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(Fr) * sizeof(std::int8_t));
        }
        __device__ __forceinline__ std::size_t offSharedQ8() const noexcept
        {
            return offRoutedMeta() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(top_k) * static_cast<std::size_t>(Fr >> 5) * sizeof(float2));
        }
        __device__ __forceinline__ std::size_t offSharedMeta() const noexcept
        {
            return offSharedQ8() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(Fs) * sizeof(std::int8_t));
        }
        __device__ __forceinline__ std::size_t offSharedRaw() const noexcept
        {
            return offSharedMeta() + align64(static_cast<std::size_t>(cap) * static_cast<std::size_t>(Fs >> 5) * sizeof(float2));
        }

        __device__ __forceinline__ float *routerLogits() const noexcept { return reinterpret_cast<float *>(base() + offRouterLogits()); }
        __device__ __forceinline__ float *sharedGateVals() const noexcept { return reinterpret_cast<float *>(base() + offSharedGateVals()); }
        __device__ __forceinline__ std::int32_t *slotExpertId() const noexcept { return reinterpret_cast<std::int32_t *>(base() + offSlotEid()); }
        __device__ __forceinline__ float *slotWeight() const noexcept { return reinterpret_cast<float *>(base() + offSlotWt()); }
        __device__ __forceinline__ std::uint8_t *slotIsLocal() const noexcept { return reinterpret_cast<std::uint8_t *>(base() + offSlotLoc()); }
        __device__ __forceinline__ std::uint32_t *numActiveExperts() const noexcept { return reinterpret_cast<std::uint32_t *>(base() + offNumActive()); }
        __device__ __forceinline__ std::uint32_t *phase5TileCounter() const noexcept { return numActiveExperts() + 1; }
        __device__ __forceinline__ std::uint32_t *phase6TileCounter() const noexcept { return numActiveExperts() + 2; }
        __device__ __forceinline__ std::int32_t *activeExpertIds() const noexcept { return reinterpret_cast<std::int32_t *>(base() + offActEid()); }
        __device__ __forceinline__ std::int32_t *activeSlotCounts() const noexcept { return reinterpret_cast<std::int32_t *>(base() + offActCnt()); }
        __device__ __forceinline__ std::int16_t *activeSlots() const noexcept { return reinterpret_cast<std::int16_t *>(base() + offActSlots()); }
        __device__ __forceinline__ std::int8_t *routedQ8() const noexcept { return reinterpret_cast<std::int8_t *>(base() + offRoutedQ8()); }
        __device__ __forceinline__ float2 *routedMeta() const noexcept { return reinterpret_cast<float2 *>(base() + offRoutedMeta()); }
        __device__ __forceinline__ std::int8_t *sharedQ8() const noexcept { return reinterpret_cast<std::int8_t *>(base() + offSharedQ8()); }
        __device__ __forceinline__ float2 *sharedMeta() const noexcept { return reinterpret_cast<float2 *>(base() + offSharedMeta()); }
        __device__ __forceinline__ float *sharedRaw() const noexcept { return reinterpret_cast<float *>(base() + offSharedRaw()); }
    };

    inline constexpr std::size_t kHCFFN1024ArenaBytes = 64000u; // 62.5 KB <= 64 KB LDS (fits 1 CTA/CU!)
    /// @brief Symmetric mixed-codebook sentinel for layers pairing IQ2_S (13) and IQ2_XXS (15) across gate/up.
    inline constexpr int kMixedIQ2S_IQ2XXS = 1013;

    /** @brief Overlaid 62.5 KB LDS union for 1024-thread persistent HCFFN (fits 1 CTA/CU on MI50/RDNA3!). */
    struct VerifierHCFFN1024Shared
    {
        union
        {
            alignas(16) std::uint8_t raw[kHCFFN1024ArenaBytes]; ///< 64,000 B: P5 mixed_q8 + mixed_meta + iq_grid + fold
            float prefix[kPrefix1024LdsFloats];                 ///< 61,440 B: Phases 1..3 HC prefix & P4a router
            struct
            {
                std::uint32_t mask_all[16];
                std::uint32_t mask[16];
                std::uint32_t mask_heavy[16];
                std::uint32_t word_off_heavy[16];
                std::uint32_t word_off_single[16];
                std::int16_t expert_to_bucket[kDeviceMoEMaxExperts];
                std::uint8_t expert_local[kDeviceMoEMaxExperts];
                std::int32_t slot_eid[256];
                std::uint8_t slot_loc[256];
                std::uint32_t act_cnt[256];
                std::int32_t n_active;
                float warp_sums[16];
                float red_prob[512];
                unsigned red_keys[512];
            } dir;
        } u;
        std::uint32_t dyn_tile;        ///< 4 B CTA-broadcast dynamic tile index
        std::uint32_t dyn_tile_pair[2]; ///< 8 B double-buffered dynamic tile index for 1-barrier Phase 5
    };
    static_assert(sizeof(VerifierHCFFN1024Shared) <= 65536u, "VerifierHCFFN1024Shared must fit in 64 KB LDS");

    /** @brief Exact 0-ULP MoE SwiGLU-Q8 width-32 quantizer using 2-insn hardware half scale + deterministic reciprocal. */
    __device__ __forceinline__ void quantizeBlock32MoE1024(
        float val,
        std::int8_t *dst_q8,
        float2 *dst_meta,
        std::size_t elem_off,
        std::size_t blk_off) noexcept
    {
        float maximum = fabsf(val);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        maximum = fmaxf(maximum, __uint_as_float(static_cast<unsigned>(
            __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(maximum)), 0xB1, 0xF, 0xF, true))));
        maximum = fmaxf(maximum, __uint_as_float(static_cast<unsigned>(
            __builtin_amdgcn_mov_dpp(static_cast<int>(__float_as_uint(maximum)), 0x4E, 0xF, 0xF, true))));
        maximum = fmaxf(maximum, swizzleXorFloat1024<4>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<8>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<16>(maximum));
#else
        maximum = fmaxf(maximum, swizzleXorFloat1024<16>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<8>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<4>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<2>(maximum));
        maximum = fmaxf(maximum, swizzleXorFloat1024<1>(maximum));
#endif
        const float scale = fastCanonicalQ8Scale(maximum);
        const int q = rocm::decode_equivalent::quantizeQ8FromScale(val, scale);
        const unsigned q0 = static_cast<unsigned>(q) & 0xFFu;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const unsigned q1 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(q, 0xB1, 0xF, 0xF, true)) & 0xFFu;
        const unsigned q2 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(q, 0x4E, 0xF, 0xF, true)) & 0xFFu;
        const unsigned q3 = static_cast<unsigned>(__builtin_amdgcn_mov_dpp(q, 0x1B, 0xF, 0xF, true)) & 0xFFu;
#else
        const unsigned q1 = static_cast<unsigned>(swizzleXorInt1024<1>(q)) & 0xFFu;
        const unsigned q2 = static_cast<unsigned>(swizzleXorInt1024<2>(q)) & 0xFFu;
        const unsigned q3 = static_cast<unsigned>(swizzleXorInt1024<3>(q)) & 0xFFu;
#endif
        if ((threadIdx.x & 3u) == 0u)
        {
            const unsigned packed = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
            *reinterpret_cast<unsigned *>(dst_q8 + elem_off) = packed;
        }
        int sum = q;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        sum += __builtin_amdgcn_mov_dpp(sum, 0xB1, 0xF, 0xF, true);
        sum += __builtin_amdgcn_mov_dpp(sum, 0x4E, 0xF, 0xF, true);
        sum += swizzleXorInt1024<4>(sum);
        sum += swizzleXorInt1024<8>(sum);
        sum += swizzleXorInt1024<16>(sum);
#else
        sum += swizzleXorInt1024<16>(sum);
        sum += swizzleXorInt1024<8>(sum);
        sum += swizzleXorInt1024<4>(sum);
        sum += swizzleXorInt1024<2>(sum);
        sum += swizzleXorInt1024<1>(sum);
#endif
        if ((threadIdx.x & 31u) == 0u)
            dst_meta[blk_off] = make_float2(scale, static_cast<float>(sum));
    }

    /**
     * @brief Overlapped free-wave (`12..15`) `SharedGateDot` (`bid < live`) & `mixed_q8` (`bid >= live`)
     *        executed concurrently with Router waves `0..11` (anti-LICM fence keeps VGPR live ranges disjoint!).
     */
    __device__ __forceinline__ void runRouterOverlapAux1024(
        int bid,
        int gdim,
        int live,
        const float *mixed_base,
        const float *shared_gate_inp,
        float *shared_gate_vals,
        std::int8_t *mixed_q8_out,
        float2 *mixed_meta_out,
        float *sg_lds) noexcept
    {
        int t_aux = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(t_aux));
#endif
        const int wave_aux = __builtin_amdgcn_readfirstlane(t_aux >> 6);
        const int wlane_aux = t_aux & 63;
        const int w4 = wave_aux - 12; // 0..3
        if (bid < live)
        {
            const int t256 = (w4 << 6) | wlane_aux;
            const float *hx = fast_cb::uniformPtr(
                mixed_base + static_cast<std::size_t>(bid) * 2560u);
            const auto *x4 = reinterpret_cast<const float4 *>(hx);
            const auto *g4 = reinterpret_cast<const float4 *>(shared_gate_inp);
            float sum = 0.0f;
            for (int i = t256; i < 640; i += 256)
            {
                const float4 xv = x4[i];
                const float4 gv = g4[i];
                sum += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
            }
            sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
            if (wlane_aux == 0)
                sg_lds[w4] = sum;
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            unsigned arr = 0u;
            if (wlane_aux == 0)
                arr = atomicAdd(reinterpret_cast<std::uint32_t *>(sg_lds + 4), 1u);
            if (__builtin_amdgcn_readfirstlane(arr) == 3u)
            {
                float tot = (wlane_aux < 4) ? sg_lds[wlane_aux] : 0.0f;
                tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                if (wlane_aux == 0)
                    shared_gate_vals[bid] = 1.0f / (1.0f + expf(-tot));
            }
        }
        else
        {
            const int q_ctas = gdim - live;
            const int q_bid = bid - live;
            const int sg_loc = (w4 << 1) | (wlane_aux >> 5); // 0..7 (8 subwarps/CTA)
            const int wl32 = wlane_aux & 31;
            const int total_h_blks = live * 80;
            for (int b = q_bid * 8 + sg_loc; b < total_h_blks; b += q_ctas * 8)
            {
                const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl32);
                const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_base + eoff));
                quantizeBlock32MoE1024(mv, mixed_q8_out, mixed_meta_out, eoff, static_cast<std::size_t>(b));
            }
        }
    }

    /**
     * @brief Exact 0-ULP FP32/FP16/BF16 router in 1024-thread CTAs with overlapped free-wave
     *        `mixed_q8` quantization & `SharedGateDot` (returns true when both auxiliary ops ran).
     */
    __device__ __forceinline__ bool computeRouterLogits1024(
        const VerifierMatrixOperand &router_w,
        const float *mixed_out,
        float *logits_out,
        int live,
        int E,
        int H,
        float *lds_red,
        const float *shared_gate_inp,
        float *shared_gate_vals,
        std::int8_t *mixed_q8_out,
        float2 *mixed_meta_out) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const int team = __builtin_amdgcn_readfirstlane(tid >> 7); // 0..7 (8 teams/CTA!)
        const int tid128 = tid & 127;
        const int lane = tid128 % warpSize;
        const int warp_in_team = tid128 / warpSize;
        const int waves_per_team = 128 / warpSize;

        const int e_begin = (bid * E) / gdim;
        const int e_end = ((bid + 1) * E) / gdim;
        const float *mixed_base = fast_cb::uniformPtr(mixed_out);
        const bool overlap_aux =
            (H == 2560) && (gdim > live) && (shared_gate_inp != nullptr) &&
            (shared_gate_vals != nullptr) && (mixed_q8_out != nullptr) && (mixed_meta_out != nullptr);

        if (__builtin_expect(router_w.encoding == WeightEncoding::FP32 && (H & 3) == 0, 1))
        {
            const int d4 = __builtin_amdgcn_readfirstlane(H >> 2);
            const auto *gate_base = fast_cb::uniformPtr(static_cast<const float *>(router_w.floating_weights));
            const int nl = __builtin_amdgcn_readfirstlane(e_end - e_begin);

#if defined(__GFX9__)
            // 1-Pass 1-Wave-Per-Expert (up to 16 experts in ONE pass -> ZERO Pass-2 tail!)
            // + Pre-Barrier HBM2 Weight Prefetch (`w0_0, w1_0` & `w0_3, w1_3` overlap LDS staging!)
            // + Free-Wave (`12..15`) Concurrent `mixed_q8` + `SharedGateDot` (when `nl <= 12`)!
            if (__builtin_expect(d4 == 640 && nl > 0 && nl <= 16, 1))
            {
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int wlane = tid & 63;
                const bool w_act = (wave < nl);
                const int e = e_begin + wave;
                const float *w_row = gate_base + static_cast<std::size_t>(w_act ? e : 0) * 2560u;
                const auto r_w = fast_cb::makeSlcBufferRsrc(w_row);
                auto *lds_x4 = reinterpret_cast<float4 *>(lds_red);
                const bool can_overlap = overlap_aux && (nl <= 12);

#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int tile_rows = __builtin_amdgcn_readfirstlane(
                        (live - r_base < 8) ? (live - r_base) : 8);
                    const auto *x_src4 = reinterpret_cast<const uint4 *>(
                        mixed_base + static_cast<std::size_t>(r_base) * 2560u);
                    float sum0[8]{};
                    float sum1[8]{};
                    const std::uint32_t voff_w = static_cast<std::uint32_t>(wlane) * 16u;

                    // Stage 0: i in [0..383] (49,152 B <= 64,000 B; `lds_red + 12288` free for SharedGateDot!)
                    {
                        const int total0 = tile_rows * 384;
                        for (int idx = tid; idx < total0; idx += kThreads1024)
                        {
                            const unsigned b128 = static_cast<unsigned>(idx) >> 7u;
                            const int r = static_cast<int>((b128 * 21846u) >> 16u);
                            const int ii = idx - r * 384;
                            const uint4 xv = fast_cb::loadG4<false>(x_src4 + r * 640 + ii);
                            lds_x4[idx] = make_float4(
                                __uint_as_float(xv.x), __uint_as_float(xv.y),
                                __uint_as_float(xv.z), __uint_as_float(xv.w));
                        }
                        if (r_base == 0 && tid == 0)
                            reinterpret_cast<std::uint32_t *>(lds_red + 12292)[0] = 0u;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (w_act)
                        {
                            auto accumHalf0 = [&](float (&dst)[8], int off, const uint4 &w) __attribute__((always_inline)) {
                                const float wx = __uint_as_float(w.x), wy = __uint_as_float(w.y);
                                const float wz = __uint_as_float(w.z), ww = __uint_as_float(w.w);
#pragma unroll
                                for (int r = 0; r < 8; ++r)
                                {
                                    if (r < tile_rows)
                                    {
                                        const float4 xv = lds_x4[r * 384 + off];
                                        dst[r] += xv.x * wx + xv.y * wy + xv.z * wz + xv.w * ww;
                                    }
                                }
                            };
#pragma unroll 1
                            for (int cc = 0; cc < 3; ++cc)
                            {
                                const std::uint32_t soff = static_cast<std::uint32_t>(cc) * 2048u;
                                const uint4 wa = fast_cb::loadBufSlc4(r_w, voff_w, soff);
                                const uint4 wb = fast_cb::loadBufSlc4(r_w, voff_w, soff + 1024u);
                                const int base_off = (cc << 7) + wlane;
                                accumHalf0(sum0, base_off, wa);
                                accumHalf0(sum1, base_off + 64, wb);
                            }
                        }
                        else if (r_base == 0 && wave >= 12 && can_overlap)
                        {
                            runRouterOverlapAux1024(
                                bid, gdim, live, mixed_base, shared_gate_inp,
                                shared_gate_vals, mixed_q8_out, mixed_meta_out, lds_red + 12288);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }

                    // Stage 1: i in [384..639] (k = 3, 4 -> 256 float4s x 8 rows = 32,768 B!)
                    {
                        const int total1 = tile_rows * 256;
                        for (int idx = tid; idx < total1; idx += kThreads1024)
                        {
                            const int r = idx >> 8;
                            const int ii = idx & 255;
                            const uint4 xv = fast_cb::loadG4<false>(x_src4 + r * 640 + 384 + ii);
                            lds_x4[idx] = make_float4(
                                __uint_as_float(xv.x), __uint_as_float(xv.y),
                                __uint_as_float(xv.z), __uint_as_float(xv.w));
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (w_act)
                        {
                            auto accumHalf1 = [&](float (&dst)[8], int off, const uint4 &w) __attribute__((always_inline)) {
                                const float wx = __uint_as_float(w.x), wy = __uint_as_float(w.y);
                                const float wz = __uint_as_float(w.z), ww = __uint_as_float(w.w);
#pragma unroll
                                for (int r = 0; r < 8; ++r)
                                {
                                    if (r < tile_rows)
                                    {
                                        const float4 xv = lds_x4[r * 256 + off];
                                        dst[r] += xv.x * wx + xv.y * wy + xv.z * wz + xv.w * ww;
                                    }
                                }
                            };
#pragma unroll 1
                            for (int cc = 0; cc < 2; ++cc)
                            {
                                const std::uint32_t soff = 6144u + static_cast<std::uint32_t>(cc) * 2048u;
                                const uint4 wa = fast_cb::loadBufSlc4(r_w, voff_w, soff);
                                const uint4 wb = fast_cb::loadBufSlc4(r_w, voff_w, soff + 1024u);
                                const int base_off = (cc << 7) + wlane;
                                accumHalf1(sum0, base_off, wa);
                                accumHalf1(sum1, base_off + 64, wb);
                            }
                            // Exact 0-ULP 2-wave64 (=128-lane) reduction in-register (ZERO barrier!):
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                            {
                                if (r < tile_rows)
                                {
                                    const float sr0 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum0[r]);
                                    const float sr1 = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum1[r]);
                                    if (wlane == 0)
                                    {
                                        logits_out[static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(E) +
                                                   static_cast<std::size_t>(e)] = sr0 + sr1;
                                    }
                                }
                            }
                        }
                    }
                    if (r_base + 8 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                return can_overlap;
            }
#endif

#pragma unroll 1
            for (int e_base = e_begin; e_base < e_end; e_base += 8)
            {
                const int e = e_base + team;
                const bool active = (e < e_end);
#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int tile_rows = __builtin_amdgcn_readfirstlane(
                        (live - r_base < 8) ? (live - r_base) : 8);
                    float sum[8]{};
                    if (active && tid128 < d4)
                    {
                        const float *w_row = gate_base + static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const auto r_w = fast_cb::makeSlcBufferRsrc(w_row);
                        uint4 wu_cur = fast_cb::loadBufSlc4(r_w, static_cast<std::uint32_t>(tid128) * 16u);
#else
                        const auto *w4 = reinterpret_cast<const float4 *>(w_row);
                        uint4 wu_cur = fast_cb::loadG4<true>(w4 + tid128);
#endif
                        const float *x_tile = fast_cb::uniformPtr(
                            mixed_base + static_cast<std::size_t>(r_base) * static_cast<std::size_t>(H));
#pragma unroll 1
                        for (int i = tid128; i < d4; i += 128)
                        {
                            uint4 wu_nxt{};
                            if (i + 128 < d4)
                            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                wu_nxt = fast_cb::loadBufSlc4(r_w, static_cast<std::uint32_t>(i + 128) * 16u);
#else
                                wu_nxt = fast_cb::loadG4<true>(w4 + i + 128);
#endif
                            }
                            const float wx = __uint_as_float(wu_cur.x);
                            const float wy = __uint_as_float(wu_cur.y);
                            const float wz = __uint_as_float(wu_cur.z);
                            const float ww = __uint_as_float(wu_cur.w);
                            const std::size_t ioff = static_cast<std::size_t>(i) * 4u;
#pragma unroll
                            for (int r = 0; r < 8; ++r)
                            {
                                if (r < tile_rows)
                                {
                                    const uint4 xu = fast_cb::loadG4<false>(
                                        x_tile + static_cast<std::size_t>(r) * static_cast<std::size_t>(H) + ioff);
                                    sum[r] += __uint_as_float(xu.x) * wx + __uint_as_float(xu.y) * wy +
                                              __uint_as_float(xu.z) * wz + __uint_as_float(xu.w) * ww;
                                }
                            }
                            wu_cur = wu_nxt;
                        }
                    }

                    // Exact 1-barrier batched 8-row wave reduction (lds_red[8 teams * 8 rows * 4 warps = 256 floats]).
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        if (r < tile_rows)
                        {
                            const float sr = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum[r]);
                            if (lane == 0)
                                lds_red[(team * 8 + r) * 4 + warp_in_team] = sr;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (warp_in_team == 0)
                    {
#pragma unroll 1
                        for (int r = 0; r < tile_rows; ++r)
                        {
                            float bsum = (lane < waves_per_team) ? lds_red[(team * 8 + r) * 4 + lane] : 0.0f;
                            bsum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(bsum);
                            if (lane == 0 && active)
                            {
                                logits_out[static_cast<std::size_t>(r_base + r) * static_cast<std::size_t>(E) +
                                           static_cast<std::size_t>(e)] = bsum;
                            }
                        }
                    }
                    if (r_base + 8 < live || e_base + 8 < e_end)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            return false;
        }

        // Exact FP16 (`kROCmFP16RouterKParts = 8` ascending partition reduction):
        // Zero-`lds_w`, 1-barrier, ALL-`nl`-waves-concurrent `slc`-only wave-deduped Router (`8` rows share
        // identical 16B weight offset -> 1.000x HBM2!) + 100%-overlapped `mixed_q8` & `SharedGateDot` on FREE
        // waves `12..15` across ALL 60 CTAs!
        if (router_w.encoding == WeightEncoding::FP16 && (H & 1) == 0)
        {
            const int pair_count = __builtin_amdgcn_readfirstlane(H >> 1);
            const int part_pairs = __builtin_amdgcn_readfirstlane(
                (pair_count + router_native::kROCmFP16RouterKParts - 1) /
                router_native::kROCmFP16RouterKParts);
            const auto *gate_base = fast_cb::uniformPtr(static_cast<const std::uint32_t *>(router_w.floating_weights));
            const int nl = __builtin_amdgcn_readfirstlane(e_end - e_begin);
#if defined(__GFX9__)
            const bool lds_fast =
                (pair_count == 1280) && (part_pairs == 160) && (E > 0) &&
                (((E + gdim - 1) / gdim) <= 9) && (live <= 16);
            if (__builtin_expect(lds_fast, 1))
            {
                // Single-pass 1.000x-weight 2-stage K-split FP16 router for M = 1..16 (H = 2560):
                //   - Stage 0: c = 0..2 (24 uint4/part * 8 parts = 192 uint4/row -> 49,152 B lds_h2)
                //              + 9 * 64 * 16 B = 9,216 B swizzled lds_w + 20 B lds_aux = 58,388 B <= 64,000 B.
                //   - Stage 1: c = 3..4 (16 uint4/part * 8 parts = 128 uint4/row -> 32,768 B lds_h2).
                //   - 128 B coalesced `slc` weight bursts pre-issued before each LDS barrier, bank-conflict-free
                //     swizzled LDS reads, exact ascending per-partition fdot2 + p = 0..7 __fadd_rn (0-ULP!).
                //   - Overlaps SharedGateDot (`bid < live`, waves 12..15) and FP32 mixed_q8 quantization
                //     across ALL free waves `9..15` on every CTA during Stage 0!
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_red);
                auto *lds_h2 = reinterpret_cast<uint4 *>(lds_raw);
                auto *lds_w = reinterpret_cast<uint4 *>(lds_raw + 49152u);
                float *lds_aux = reinterpret_cast<float *>(lds_raw + 58368u);
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int wlane = tid & 63;
                const int p_loc = wlane >> 3; // 0..7
                const int r_loc = wlane & 7;  // 0..7
                const int r0_safe = (r_loc < live) ? r_loc : 0;
                const int r1_safe = (r_loc + 8 < live) ? (r_loc + 8) : 0;
                const int w_swz = (p_loc << 3) | (r_loc ^ p_loc);
                const std::uint32_t wb = static_cast<std::uint32_t>(p_loc * 40 + r_loc) * 16u;
                const auto r_wbuf = fast_cb::makeSlcBufferRsrc(
                    gate_base + static_cast<std::size_t>((wave < nl) ? (e_begin + wave) : 0) * 1280u);
                float acc0 = 0.0f;
                float acc1 = 0.0f;

                // Stage 0: c = 0, 1, 2 (jj in 0..23)
                {
                    const int total0 = live * 192;
#pragma unroll 1
                    for (int u = tid; u < total0; u += kThreads1024)
                    {
                        // Exact u / 192 for u < 3072 (`u >> 6 < 48`) and rem / 24 for rem < 192 (`rem >> 3 < 24`).
                        const unsigned r = ((static_cast<unsigned>(u) >> 6u) * 21846u) >> 16u;
                        const unsigned rem = static_cast<unsigned>(u) - r * 192u;
                        const unsigned pp = ((rem >> 3u) * 21846u) >> 16u;
                        const unsigned jj = rem - pp * 24u;
                        const unsigned kj = pp * 40u + jj;
                        const std::size_t foff =
                            static_cast<std::size_t>(r) * 2560u + static_cast<std::size_t>(kj) * 8u;
                        const uint4 a = fast_cb::loadG4<false>(mixed_base + foff);
                        const uint4 b = fast_cb::loadG4<false>(mixed_base + foff + 4u);
                        lds_h2[rem * 16u + ((r ^ rem) & 15u)] = make_uint4(
                            packHalf2BitsExact(__uint_as_float(a.x), __uint_as_float(a.y)),
                            packHalf2BitsExact(__uint_as_float(a.z), __uint_as_float(a.w)),
                            packHalf2BitsExact(__uint_as_float(b.x), __uint_as_float(b.y)),
                            packHalf2BitsExact(__uint_as_float(b.z), __uint_as_float(b.w)));
                    }
                    if (tid == 0)
                        reinterpret_cast<std::uint32_t *>(lds_aux + 4)[0] = 0u;
                    uint4 w0{}, w1{}, w2{};
                    if (wave < nl)
                    {
                        w0 = fast_cb::loadBufSlc4(r_wbuf, wb + 0u);
                        w1 = fast_cb::loadBufSlc4(r_wbuf, wb + 128u);
                        w2 = fast_cb::loadBufSlc4(r_wbuf, wb + 256u);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (wave < nl)
                    {
                        uint4 *my_w = lds_w + wave * 64;
#pragma unroll 1
                        for (int c = 0; c < 3; ++c)
                        {
                            my_w[w_swz] = make_uint4(
                                (c == 0) ? w0.x : ((c == 1) ? w1.x : w2.x),
                                (c == 0) ? w0.y : ((c == 1) ? w1.y : w2.y),
                                (c == 0) ? w0.z : ((c == 1) ? w1.z : w2.z),
                                (c == 0) ? w0.w : ((c == 1) ? w1.w : w2.w));
                            __builtin_amdgcn_wave_barrier();
                            const int rem_base = p_loc * 24 + (c << 3);
#pragma unroll 1
                            for (int k = 0; k < 8; ++k)
                            {
                                const int rem = rem_base + k;
                                const uint4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                                const uint4 xv0 = lds_h2[rem * 16 + ((r0_safe ^ rem) & 15)];
                                const uint4 xv1 = lds_h2[rem * 16 + ((r1_safe ^ rem) & 15)];
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.x, ww.x, acc0);
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.y, ww.y, acc0);
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.z, ww.z, acc0);
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.w, ww.w, acc0);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.x, ww.x, acc1);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.y, ww.y, acc1);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.z, ww.z, acc1);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.w, ww.w, acc1);
                            }
                        }
                    }
                    else if (overlap_aux && wave >= 9)
                    {
                        if (bid < live && wave >= 12)
                        {
                            runRouterOverlapAux1024(
                                bid, gdim, live, mixed_base, shared_gate_inp,
                                shared_gate_vals, mixed_q8_out, mixed_meta_out, lds_aux);
                        }
                        else
                        {
                            const int tot_sw = live * 6 + (gdim - live) * 14;
                            const int w_off = (bid < live)
                                ? (bid * 3 + (wave - 9))
                                : (live * 3 + (bid - live) * 7 + (wave - 9));
                            const int sw_id = w_off * 2 + (wlane >> 5);
                            const int wl32 = wlane & 31;
                            const int total_h_blks = live * 80;
                            for (int b = sw_id; b < total_h_blks; b += tot_sw)
                            {
                                const std::size_t eoff =
                                    static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl32);
                                const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_base + eoff));
                                quantizeBlock32MoE1024(
                                    mv, mixed_q8_out, mixed_meta_out, eoff, static_cast<std::size_t>(b));
                            }
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }

                // Stage 1: c = 3, 4 (jj in 24..39 -> 128 uint4/row = 32,768 B lds_h2)
                {
                    const int total1 = live * 128;
#pragma unroll 1
                    for (int u = tid; u < total1; u += kThreads1024)
                    {
                        const unsigned r = static_cast<unsigned>(u) >> 7u;
                        const unsigned rem = static_cast<unsigned>(u) & 127u;
                        const unsigned pp = rem >> 4u;
                        const unsigned jj = 24u + (rem & 15u);
                        const unsigned kj = pp * 40u + jj;
                        const std::size_t foff =
                            static_cast<std::size_t>(r) * 2560u + static_cast<std::size_t>(kj) * 8u;
                        const uint4 a = fast_cb::loadG4<false>(mixed_base + foff);
                        const uint4 b = fast_cb::loadG4<false>(mixed_base + foff + 4u);
                        lds_h2[rem * 16u + ((r ^ rem) & 15u)] = make_uint4(
                            packHalf2BitsExact(__uint_as_float(a.x), __uint_as_float(a.y)),
                            packHalf2BitsExact(__uint_as_float(a.z), __uint_as_float(a.w)),
                            packHalf2BitsExact(__uint_as_float(b.x), __uint_as_float(b.y)),
                            packHalf2BitsExact(__uint_as_float(b.z), __uint_as_float(b.w)));
                    }
                    uint4 w3{}, w4{};
                    if (wave < nl)
                    {
                        w3 = fast_cb::loadBufSlc4(r_wbuf, wb + 384u);
                        w4 = fast_cb::loadBufSlc4(r_wbuf, wb + 512u);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (wave < nl)
                    {
                        uint4 *my_w = lds_w + wave * 64;
#pragma unroll 1
                        for (int c = 0; c < 2; ++c)
                        {
                            my_w[w_swz] = make_uint4(
                                (c == 0) ? w3.x : w4.x,
                                (c == 0) ? w3.y : w4.y,
                                (c == 0) ? w3.z : w4.z,
                                (c == 0) ? w3.w : w4.w);
                            __builtin_amdgcn_wave_barrier();
                            const int rem_base = (p_loc << 4) + (c << 3);
#pragma unroll 1
                            for (int k = 0; k < 8; ++k)
                            {
                                const int rem = rem_base + k;
                                const uint4 ww = my_w[(p_loc << 3) | (k ^ p_loc)];
                                const uint4 xv0 = lds_h2[rem * 16 + ((r0_safe ^ rem) & 15)];
                                const uint4 xv1 = lds_h2[rem * 16 + ((r1_safe ^ rem) & 15)];
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.x, ww.x, acc0);
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.y, ww.y, acc0);
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.z, ww.z, acc0);
                                acc0 = router_native::router_fp16_fdot2_pair(xv0.w, ww.w, acc0);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.x, ww.x, acc1);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.y, ww.y, acc1);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.z, ww.z, acc1);
                                acc1 = router_native::router_fp16_fdot2_pair(xv1.w, ww.w, acc1);
                            }
                        }
                        float tot0 = acc0;
                        float tot1 = acc1;
#pragma unroll
                        for (int pp = 1; pp < 8; ++pp)
                        {
                            tot0 = __fadd_rn(tot0, __shfl(acc0, (pp << 3) | r_loc, 64));
                            tot1 = __fadd_rn(tot1, __shfl(acc1, (pp << 3) | r_loc, 64));
                        }
                        if (p_loc == 0)
                        {
                            if (r_loc < live)
                            {
                                logits_out[static_cast<std::size_t>(r_loc) * static_cast<std::size_t>(E) +
                                           static_cast<std::size_t>(e_begin + wave)] = tot0;
                            }
                            if (r_loc + 8 < live)
                            {
                                logits_out[static_cast<std::size_t>(r_loc + 8) * static_cast<std::size_t>(E) +
                                           static_cast<std::size_t>(e_begin + wave)] = tot1;
                            }
                        }
                    }
                }
                return overlap_aux;
            }
#endif
            const int e_slot = __builtin_amdgcn_readfirstlane(tid >> 6);
            const int p = (tid >> 3) & 7;
            const int r_slot = tid & 7;
            const int k0 = p * part_pairs;
            const int k1 = (k0 + part_pairs < pair_count) ? (k0 + part_pairs) : pair_count;
            for (int e_base = e_begin; e_base < e_end; e_base += 16)
            {
                const int e = e_base + e_slot;
                const bool e_ok = (e < e_end);
                const std::uint32_t *w2 =
                    gate_base + static_cast<std::size_t>(e_ok ? e : 0) * static_cast<std::size_t>(pair_count);
                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int row = r_base + r_slot;
                    const bool row_ok = e_ok && (row < live);
                    float part_sum = 0.0f;
                    if (row_ok)
                    {
                        const float *xr = mixed_base + static_cast<std::size_t>(row) * static_cast<std::size_t>(H);
                        for (int i = k0; i < k1; ++i)
                        {
                            const std::uint32_t hx2 = packHalf2BitsExact(xr[i * 2], xr[i * 2 + 1]);
                            part_sum = router_native::router_fp16_fdot2_pair(hx2, fast_cb::loadG32<false>(w2 + i), part_sum);
                        }
                    }
                    lds_red[(e_slot * 8 + p) * 8 + r_slot] = part_sum;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (p == 0 && row_ok)
                    {
                        float tot = lds_red[(e_slot * 8 + 0) * 8 + r_slot];
#pragma unroll
                        for (int pi = 1; pi < 8; ++pi)
                            tot = __fadd_rn(tot, lds_red[(e_slot * 8 + pi) * 8 + r_slot]);
                        logits_out[static_cast<std::size_t>(row) * static_cast<std::size_t>(E) +
                                   static_cast<std::size_t>(e)] = tot;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            return false;
        }

        // General 8-team 128-lane fallback (odd-K FP32 / BF16 / odd-K FP16).
        for (int e_base = e_begin; e_base < e_end; e_base += 8)
        {
            const int e = e_base + team;
            const bool active = (e < e_end);
            for (int r = 0; r < live; ++r)
            {
                float s = 0.0f;
                if (active)
                {
                    const float *xr = mixed_base + static_cast<std::size_t>(r) * static_cast<std::size_t>(H);
                    if (router_w.encoding == WeightEncoding::FP32)
                    {
                        const float *w = static_cast<const float *>(router_w.floating_weights) +
                                         static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
#pragma unroll 1
                        for (int i = tid128; i < H; i += 128)
                            s += xr[i] * __uint_as_float(fast_cb::loadG32<true>(w + i));
                    }
                    else if (router_w.encoding == WeightEncoding::BF16)
                    {
                        const auto *w = static_cast<const std::uint16_t *>(router_w.floating_weights) +
                                        static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
#pragma unroll 1
                        for (int i = tid128; i < H; i += 128)
                            s += xr[i] * __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(w + i)) << 16u);
                    }
                    else
                    {
                        const auto *w = static_cast<const std::uint16_t *>(router_w.floating_weights) +
                                        static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
#pragma unroll 1
                        for (int i = tid128; i < H; i += 128)
                            s += router_native::router_fp16_operand(xr[i]) *
                                 __half2float(__ushort_as_half(fast_cb::loadG16<true>(w + i)));
                    }
                }
                const float sr = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(s);
                if (lane == 0)
                    lds_red[team * 4 + warp_in_team] = sr;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (warp_in_team == 0)
                {
                    float bsum = (lane < waves_per_team) ? lds_red[team * 4 + lane] : 0.0f;
                    bsum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(bsum);
                    if (lane == 0 && active)
                        logits_out[static_cast<std::size_t>(r) * static_cast<std::size_t>(E) +
                                   static_cast<std::size_t>(e)] = bsum;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        return false;
    }

#if defined(__GFX9__)
    /** @brief Zero-LDS-port 4-DPP + scalar wave64 unsigned max returning uniform SGPR value. */
    __device__ __forceinline__ unsigned waveMaxU32Fast(unsigned v) noexcept
    {
        unsigned r = v;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile(
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 row_shl:8 row_mask:0xf bank_mask:0x1"
            : "+v"(r));
        const unsigned m0 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(r), 0));
        const unsigned m1 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(r), 16));
        const unsigned m2 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(r), 32));
        const unsigned m3 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(r), 48));
        const unsigned a = (m0 > m1) ? m0 : m1;
        const unsigned b = (m2 > m3) ? m2 : m3;
        return (a > b) ? a : b;
#else
        return router_native::waveMaxU32(r);
#endif
    }

    /**
     * @brief Exact 0-ULP 1-wave64-per-row 512-expert softmax + Top-K inside CTA 0 (ALL 16 rows in parallel!).
     *
     * Preserves the EXACT 4-wave64 reduction tree of `router_native::selectProbabilities`
     * (4 partial wave sums over [0..63]+[256..319], [64..127]+[320..383], [128..191]+[384..447],
     * [192..255]+[448..511] combined via `rocm_moe_wave_reduce_sum_f32`), lowest-expert-ID
     * tie-breaking, and ascending top-K weight normalization — with ZERO LDS and ZERO barriers!
     */
    __device__ __forceinline__ void selectExact512Wave1PerRow(
        const float *row_logits,
        int row,
        int top_k,
        bool norm_topk_prob,
        const DeviceMoELayerRuntimeView *rt,
        const DeviceMoEPlacementBankView &bank,
        float *routing_indices_out,
        float *routing_weights_out,
        std::int32_t *slot_eid,
        float *slot_wt,
        std::uint8_t *slot_loc,
        std::int32_t *lds_slot_eid,
        std::uint8_t *lds_slot_loc,
        float *lds_row_p) noexcept
    {
        const unsigned lane = static_cast<unsigned>(threadIdx.x) & 63u;
        float v[8];
        float m = -FLT_MAX;
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            v[i] = __uint_as_float(fast_cb::loadG32<false>(row_logits + i * 64 + static_cast<int>(lane)));
            m = fmaxf(m, v[i]);
        }
        const float max_val = __shfl(moe_wave_contract::rocm_moe_wave_reduce_max_f32(m), 0);

        float e[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            e[i] = expf(v[i] - max_val);

        // Exact 4-wave64 tree sum matching `router_native::selectProbabilities` bit-for-bit!
        const float s0 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[0]) + e[4]), 0);
        const float s1 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[1]) + e[5]), 0);
        const float s2 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[2]) + e[6]), 0);
        const float s3 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32((0.0f + e[3]) + e[7]), 0);
        const float s_in = (lane == 0u) ? s0 : ((lane == 1u) ? s1 : ((lane == 2u) ? s2 : ((lane == 3u) ? s3 : 0.0f)));
        const float sum = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32(s_in), 0);
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        (void)lds_row_p;
        unsigned k[8];
        bool any_nan = false;
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const float pi = e[i] * inv_sum;
            any_nan = any_nan || (pi != pi);
            k[i] = router_native::orderedRouteKey32(pi);
        }
        if (__builtin_expect(__ballot(any_nan) != 0ull, 0))
            __builtin_trap();

        int my_eid = 0;
        float my_wt = 0.0f;
        float sel_sum = 0.0f;
        // Precompute each lane's initial argmax `(bk, bi)` ONCE (strictly `>` keeps lowest chunk index on ties!).
        // Inside the `top_k` loop, ONLY the single winning lane `lane == wl` modifies `k[win_i]` and rescans!
        unsigned bk = k[0];
        unsigned bi = 0u;
#pragma unroll
        for (int i = 1; i < 8; ++i)
        {
            if (k[i] > bk)
            {
                bk = k[i];
                bi = static_cast<unsigned>(i);
            }
        }
#pragma unroll 1
        for (int slot = 0; slot < top_k; ++slot)
        {
            const unsigned best_k = waveMaxU32Fast(bk);
            const unsigned long long hit_mask = __ballot(bk == best_k);
            int win_eid;
            if (__builtin_expect((hit_mask & (hit_mask - 1ull)) == 0ull, 1))
            {
                const unsigned wl0 = static_cast<unsigned>(__ffsll(static_cast<long long>(hit_mask)) - 1);
                const unsigned wb0 = static_cast<unsigned>(
                    __builtin_amdgcn_readlane(static_cast<int>(bi), static_cast<int>(wl0)));
                win_eid = static_cast<int>((wb0 << 6u) | wl0);
            }
            else
            {
                const unsigned cand_eid = (bk == best_k) ? ((bi << 6u) | lane) : 1024u;
                win_eid = static_cast<int>(~waveMaxU32Fast(~cand_eid));
            }
            const int win_i = win_eid >> 6;
            const unsigned wl = static_cast<unsigned>(win_eid & 63);
            // Exact bijection for non-negative non-NaN softmax probabilities (ZERO LDS writes/reads!).
            const float win_val = router_native::orderedRouteKey32ToFloat(best_k);
            if (lane == wl)
            {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (win_i == i) k[i] = 0u;
                unsigned nbk = k[0];
                unsigned nbi = 0u;
#pragma unroll
                for (int i = 1; i < 8; ++i)
                {
                    if (k[i] > nbk)
                    {
                        nbk = k[i];
                        nbi = static_cast<unsigned>(i);
                    }
                }
                bk = nbk;
                bi = nbi;
            }
            if (static_cast<int>(lane) == slot)
            {
                my_eid = win_eid;
                my_wt = win_val;
            }
            sel_sum += win_val;
        }

        if (static_cast<int>(lane) < top_k)
        {
            if (norm_topk_prob && sel_sum > 0.0f)
                my_wt *= 1.0f / sel_sum;
            const int slot = row * top_k + static_cast<int>(lane);
            routing_indices_out[slot] = static_cast<float>(my_eid);
            routing_weights_out[slot] = my_wt;
            slot_eid[slot] = my_eid;
            slot_wt[slot] = my_wt;
            lds_slot_eid[slot] = my_eid;
            (void)rt;
            (void)bank;
            (void)slot_loc;
            (void)lds_slot_loc;
        }
    }

    /**
     * @brief Exact 0-ULP interleaved 4-way GFX9 DPP wave64 FP32 sum reduction (zero LDS/bpermute).
     *
     * Interleaving 4 independent DPP vectors hides the 2-cycle VALU->DPP hazard between stages,
     * and the final `v_readlane_b32` tree `((r0 + r16) + (r32 + r48))` matches
     * `moe_wave_contract::rocm_moe_wave_reduce_sum_f32` bit-for-bit across all FP32 values.
     */
    __device__ __forceinline__ void waveReduceSum4F32DppFast(
        float &x0, float &x1, float &x2, float &x3) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %2, %2, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %1, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %2, %2, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "v_add_f32_dpp %0, %0, %0 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "v_add_f32_dpp %1, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "v_add_f32_dpp %2, %2, %2 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "v_add_f32_dpp %3, %3, %3 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "v_add_f32_dpp %0, %0, %0 row_shl:8 row_mask:0xf bank_mask:0x1\n\t"
            "v_add_f32_dpp %1, %1, %1 row_shl:8 row_mask:0xf bank_mask:0x1\n\t"
            "v_add_f32_dpp %2, %2, %2 row_shl:8 row_mask:0xf bank_mask:0x1\n\t"
            "v_add_f32_dpp %3, %3, %3 row_shl:8 row_mask:0xf bank_mask:0x1"
            : "+v"(x0), "+v"(x1), "+v"(x2), "+v"(x3));
        auto finish = [](float x) __attribute__((always_inline)) -> float {
            const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 0));
            const float r16 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 16));
            const float r32 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 32));
            const float r48 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 48));
            return __fadd_rn(__fadd_rn(r0, r16), __fadd_rn(r32, r48));
        };
        x0 = finish(x0);
        x1 = finish(x1);
        x2 = finish(x2);
        x3 = finish(x3);
#else
        x0 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32(x0), 0);
        x1 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32(x1), 0);
        x2 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32(x2), 0);
        x3 = __shfl(moe_wave_contract::rocm_moe_wave_reduce_sum_f32(x3), 0);
#endif
    }

    /**
     * @brief Exact GFX9 DPP wave64 FP32 max reduction with broadcast via `v_readlane_b32` (zero LDS).
     */
    __device__ __forceinline__ float waveReduceMaxF32DppFast(float x) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        __asm__ volatile(
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "s_nop 1\n\t"
            "v_max_f32_dpp %0, %0, %0 row_shl:8 row_mask:0xf bank_mask:0x1"
            : "+v"(x));
        const float r0 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 0));
        const float r16 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 16));
        const float r32 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 32));
        const float r48 = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 48));
        return fmaxf(fmaxf(r0, r16), fmaxf(r32, r48));
#else
        return __shfl(moe_wave_contract::rocm_moe_wave_reduce_max_f32(x), 0);
#endif
    }

    /**
     * @brief Exact 0-ULP single-wave64 (8 experts/lane) 512-expert softmax + ballot-compacted Top-K.
     *
     * Executes entirely on one wave64 with ZERO workgroup barriers so sibling waves can stage
     * `mixed_q8`/`mixed_meta`/IQ tables completely decoupled until the grid barrier.
     * - Softmax sum preserves the exact IEEE-754 pairing tree `((s0+s1)+(s2+s3))` with
     *   `si = ((0.0f + e[i]) + e[i+4])` via `waveReduceSum4F32DppFast`, matching the 4-wave reference.
     * - Since NaNs trap and `expf(x) >= +0.0f`, `inv_sum >= +0.0f`, every `pi` is non-negative (`+0.0f`
     *   or positive), so `__float_as_uint(pi) | 0x80000000u` is bit-identical to `orderedRouteKey32(pi)`.
     * - Inclusive `>=` threshold compaction (`top1/16`, adaptive retry `top1/256`, `top1/~2.8`, `top1/~1.4`)
     *   uses `v_mbcnt_lo/hi` into `lds_cand_k[64]` (`256 B`) + `lds_cand_eid[64]` (`128 B`), guaranteeing
     *   all boundary ties stay inside the candidate set. Distributions with `cnt < top_k || cnt > 64`
     *   run the exact 8-element per-lane scan with lowest-expert-id tie-breaking.
     */
    __device__ __forceinline__ void selectExact512Wave1PerRow(
        const float *row_logits,
        int row,
        int top_k,
        bool norm_topk_prob,
        const std::uint8_t *local_mask_ptr,
        float *routing_indices_out,
        float *routing_weights_out,
        std::int32_t *slot_eid,
        float *slot_wt,
        std::uint8_t *slot_loc,
        std::uint32_t *lds_cand_k,
        std::uint16_t *lds_cand_eid) noexcept
    {
        const unsigned lane = static_cast<unsigned>(threadIdx.x) & 63u;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            v[i] = __uint_as_float(fast_cb::loadG32<false>(row_logits + i * 64 + static_cast<int>(lane)));
        const float m = fmaxf(fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3])),
                              fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7])));
        const float max_val = waveReduceMaxF32DppFast(m);

        float e[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            e[i] = expf(v[i] - max_val);

        float s0 = __fadd_rn(__fadd_rn(0.0f, e[0]), e[4]);
        float s1 = __fadd_rn(__fadd_rn(0.0f, e[1]), e[5]);
        float s2 = __fadd_rn(__fadd_rn(0.0f, e[2]), e[6]);
        float s3 = __fadd_rn(__fadd_rn(0.0f, e[3]), e[7]);
        waveReduceSum4F32DppFast(s0, s1, s2, s3);
        const float sum = __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

        unsigned k[8];
        bool any_nan = false;
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            const float pi = e[i] * inv_sum;
            any_nan = any_nan || (pi != pi);
            k[i] = __float_as_uint(pi) | 0x80000000u;
        }
        if (__builtin_expect(__ballot(any_nan) != 0ull, 0))
            __builtin_trap();

        const unsigned k_top1 = __float_as_uint(inv_sum) | 0x80000000u;
        auto countGe = [&](unsigned thr) __attribute__((always_inline)) -> int {
            int c = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                c += __popcll(__ballot(k[i] >= thr));
            return c;
        };
        unsigned thr = (k_top1 > 0x82000000u) ? (k_top1 - 0x02000000u) : 0x80000000u; // top1 / 16
        int cnt = countGe(thr);
        if (cnt < top_k)
        {
            thr = (k_top1 > 0x84000000u) ? (k_top1 - 0x04000000u) : 0x80000000u; // top1 / 256
            cnt = countGe(thr);
        }
        else if (cnt > 64)
        {
            thr = (k_top1 > 0x80C00000u) ? (k_top1 - 0x00C00000u) : 0x80000000u; // top1 / ~2.8
            cnt = countGe(thr);
            if (cnt > 64)
            {
                thr = (k_top1 > 0x80400000u) ? (k_top1 - 0x00400000u) : 0x80000000u; // top1 / ~1.4
                cnt = countGe(thr);
            }
        }

        int my_eid = 0;
        float my_wt = 0.0f;
        float sel_sum = 0.0f;
        if (__builtin_expect(cnt >= top_k && cnt <= 64, 1))
        {
            int off = 0;
            [[maybe_unused]] const unsigned long long low_mask = (1ull << lane) - 1ull;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                const unsigned long long bm = __ballot(k[i] >= thr);
                if (bm != 0ull)
                {
                    if ((bm >> lane) & 1ull)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        const int pos = off + static_cast<int>(__builtin_amdgcn_mbcnt_hi(
                            static_cast<unsigned>(bm >> 32u),
                            __builtin_amdgcn_mbcnt_lo(static_cast<unsigned>(bm), 0u)));
#else
                        const int pos = off + __popcll(bm & low_mask);
#endif
                        lds_cand_k[pos] = k[i];
                        lds_cand_eid[pos] = static_cast<std::uint16_t>((static_cast<unsigned>(i) << 6u) | lane);
                    }
                    off += __popcll(bm);
                }
            }
            __builtin_amdgcn_wave_barrier();
            unsigned ck = (static_cast<int>(lane) < cnt) ? lds_cand_k[lane] : 0u;
            const unsigned ceid = (static_cast<int>(lane) < cnt) ? static_cast<unsigned>(lds_cand_eid[lane]) : 1024u;
#pragma unroll 1
            for (int slot = 0; slot < top_k; ++slot)
            {
                const unsigned best_k = waveMaxU32Fast(ck);
                const unsigned long long hit_mask = __ballot(ck == best_k);
                unsigned wl;
                int win_eid;
                if (__builtin_expect((hit_mask & (hit_mask - 1ull)) == 0ull, 1))
                {
                    wl = static_cast<unsigned>(__ffsll(static_cast<long long>(hit_mask)) - 1);
                    win_eid = __builtin_amdgcn_readlane(static_cast<int>(ceid), static_cast<int>(wl));
                }
                else
                {
                    const unsigned cand_e = (ck == best_k) ? ceid : 1024u;
                    win_eid = static_cast<int>(~waveMaxU32Fast(~cand_e));
                    const unsigned long long em = __ballot(static_cast<int>(ceid) == win_eid);
                    wl = static_cast<unsigned>(__ffsll(static_cast<long long>(em)) - 1);
                }
                if (lane == wl)
                    ck = 0u;
                const float win_val = __uint_as_float(best_k & 0x7fffffffu);
                if (static_cast<int>(lane) == slot)
                {
                    my_eid = win_eid;
                    my_wt = win_val;
                }
                sel_sum += win_val;
            }
        }
        else
        {
            unsigned bk = k[0];
            unsigned bi = 0u;
#pragma unroll
            for (int i = 1; i < 8; ++i)
            {
                if (k[i] > bk)
                {
                    bk = k[i];
                    bi = static_cast<unsigned>(i);
                }
            }
#pragma unroll 1
            for (int slot = 0; slot < top_k; ++slot)
            {
                const unsigned best_k = waveMaxU32Fast(bk);
                const unsigned long long hit_mask = __ballot(bk == best_k);
                int win_eid;
                if (__builtin_expect((hit_mask & (hit_mask - 1ull)) == 0ull, 1))
                {
                    const unsigned wl0 = static_cast<unsigned>(__ffsll(static_cast<long long>(hit_mask)) - 1);
                    const unsigned wb0 = static_cast<unsigned>(
                        __builtin_amdgcn_readlane(static_cast<int>(bi), static_cast<int>(wl0)));
                    win_eid = static_cast<int>((wb0 << 6u) | wl0);
                }
                else
                {
                    const unsigned cand_eid = (bk == best_k) ? ((bi << 6u) | lane) : 1024u;
                    win_eid = static_cast<int>(~waveMaxU32Fast(~cand_eid));
                }
                const int win_i = win_eid >> 6;
                const unsigned wl = static_cast<unsigned>(win_eid & 63);
                const float win_val = __uint_as_float(best_k & 0x7fffffffu);
                if (lane == wl)
                {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        if (win_i == i)
                            k[i] = 0u;
                    }
                    unsigned nbk = k[0];
                    unsigned nbi = 0u;
#pragma unroll
                    for (int i = 1; i < 8; ++i)
                    {
                        if (k[i] > nbk)
                        {
                            nbk = k[i];
                            nbi = static_cast<unsigned>(i);
                        }
                    }
                    bk = nbk;
                    bi = nbi;
                }
                if (static_cast<int>(lane) == slot)
                {
                    my_eid = win_eid;
                    my_wt = win_val;
                }
                sel_sum += win_val;
            }
        }
        if (static_cast<int>(lane) < top_k)
        {
            const int slot = row * top_k + static_cast<int>(lane);
            const std::uint8_t is_loc = (local_mask_ptr[my_eid] != 0u) ? std::uint8_t{1} : std::uint8_t{0};
            if (norm_topk_prob && sel_sum > 0.0f)
                my_wt *= 1.0f / sel_sum;
            routing_indices_out[slot] = static_cast<float>(my_eid);
            routing_weights_out[slot] = my_wt;
            slot_eid[slot] = my_eid;
            slot_wt[slot] = my_wt;
            slot_loc[slot] = is_loc;
        }
    }
#endif

    /** @brief Portable 0-ULP Top-K fallback inside CTA 0 (for wave32 or E != 512). */
    __device__ __forceinline__ void selectExactPortable1024(
        const float *row_logits,
        int row,
        int E,
        int top_k,
        bool norm_topk_prob,
        const DeviceMoELayerRuntimeView *rt,
        const DeviceMoEPlacementBankView &bank,
        VerifierHCFFN1024Shared &shared,
        float *routing_indices_out,
        float *routing_weights_out,
        std::int32_t *slot_eid,
        float *slot_wt,
        std::uint8_t *slot_loc) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < E)
            shared.u.dir.red_prob[tid] = row_logits[tid];
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid == 0)
        {
            float max_val = -FLT_MAX;
            for (int e = 0; e < E; ++e)
                max_val = fmaxf(max_val, shared.u.dir.red_prob[e]);
            float sum = 0.0f;
            for (int e = 0; e < E; ++e)
            {
                const float ev = expf(shared.u.dir.red_prob[e] - max_val);
                shared.u.dir.red_prob[e] = ev;
                sum += ev;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int e = 0; e < E; ++e)
            {
                const float pv = shared.u.dir.red_prob[e] * inv_sum;
                if (pv != pv) __builtin_trap();
                shared.u.dir.red_prob[e] = pv;
                shared.u.dir.red_keys[e] = router_native::orderedRouteKey32(pv);
            }
            float sel_sum = 0.0f;
            for (int slot = 0; slot < top_k; ++slot)
            {
                unsigned best_k = 0u;
                int best_e = 0;
                for (int e = 0; e < E; ++e)
                {
                    if (shared.u.dir.red_keys[e] > best_k)
                    {
                        best_k = shared.u.dir.red_keys[e];
                        best_e = e;
                    }
                }
                const float wv = shared.u.dir.red_prob[best_e];
                shared.u.dir.red_keys[best_e] = 0u;
                const int gslot = row * top_k + slot;
                routing_indices_out[gslot] = static_cast<float>(best_e);
                slot_eid[gslot] = best_e;
                slot_wt[gslot] = wv;
                sel_sum += wv;
                shared.u.dir.slot_eid[gslot] = best_e;
                (void)rt;
                (void)bank;
                (void)slot_loc;
            }
            for (int slot = 0; slot < top_k; ++slot)
            {
                const int gslot = row * top_k + slot;
                float wv = slot_wt[gslot];
                if (norm_topk_prob && sel_sum > 0.0f)
                    wv *= 1.0f / sel_sum;
                slot_wt[gslot] = wv;
                routing_weights_out[gslot] = wv;
            }
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }

    /** @brief Default no-op hook for `pre_last_bar_fn` parameters in Phase-5 helpers. */
    struct NoopPreBar1024
    {
        __device__ __forceinline__ void operator()() const noexcept {}
    };

    /**
     * @brief 1-pass 1024-thread (`32 cols x 16 K-parts x 2 mats`) single-row Gate+Up+SwiGLU+Q8!
     *
     * True 5-in-flight unrolled 5-block HBM2 burst on GFX9 for hot codebooks
     * (`Q4_K`/`IQ4_XS`/`IQ3_XXS`/`IQ2_XXS`/`IQ4_NL`/`Q2_0`) + true 2-in-flight Ping-Pong A/B
     * for all remaining fast codebooks, plus optional pre-fold-barrier `pre_last_bar_fn` for
     * 1-barrier double-buffered tile stealing.
     */
    template <int FixedCB, typename PreBarFn = NoopPreBar1024>
    __device__ __forceinline__ void fusedGateUpSingleRow1024(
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
        const std::int8_t *act_q8,   // persistent LDS or global [live, H]
        const float2 *act_meta,      // persistent LDS or global [live, bpr]
        std::int8_t *routed_q8,
        float2 *routed_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_fold,             // >= 1024 floats (4 KB): [0..511]=gate, [512..1023]=up
        PreBarFn pre_last_bar_fn = {}) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const bool is_up = __builtin_amdgcn_readfirstlane(tid >= 512) != 0;
        const int lt = tid & 511;
        const int p_lane = lt >> 5;  // 0..15
        const int c_local = lt & 31; // 0..31
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int bpr = __builtin_amdgcn_readfirstlane(H >> 5);
        const int kb = __builtin_amdgcn_readfirstlane((k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto *rx_q8_i4 = reinterpret_cast<const int4 *>(
            act_q8 + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(H));
        const float2 *rx_meta = act_meta + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(bpr);
        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fr));

        float run_g = 0.0f;
        float run_u = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += 16)
        {
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
            const int p = p_base + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc = 0.0f;

            if (p < actual_parts && b0 < b1)
            {
#if defined(__GFX9__)
                if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                            static_cast<std::uint32_t>(col));
                        auto consumeSb = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                                acc, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2]; },
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2 + 1]; },
                                [&]() __attribute__((always_inline)) { return rx_meta[bk]; },
                                static_cast<std::uint32_t>(bk), hsb);
                        };
                        if constexpr (FixedCB == 5 || FixedCB == 24 || FixedCB == 12 ||
                                      FixedCB == 13 || FixedCB == 14 || FixedCB == 15)
                        {
                            if (__builtin_expect((b1 - b0) == 5, 1))
                            {
                                // 5-in-flight unrolled HBM2 burst: hides full latency in 1 wave round!
                                const auto r0 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 0), static_cast<std::uint32_t>(col));
                                const auto r1 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 1), static_cast<std::uint32_t>(col));
                                const auto r2 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 2), static_cast<std::uint32_t>(col));
                                const auto r3 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 3), static_cast<std::uint32_t>(col));
                                const auto r4 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 4), static_cast<std::uint32_t>(col));
                                const fast_cb::FastBlockRaw<FixedCB> rarr[5] = {r0, r1, r2, r3, r4};
#pragma unroll
                                for (int k = 0; k < 5; ++k)
                                    consumeSb(b0 + k, rarr[k]);
                            }
                            else
                            {
                                auto cur = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                                for (int b = b0; b + 1 < b1; ++b)
                                {
                                    const auto nxt = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                    consumeSb(b, cur);
                                    cur = nxt;
                                }
                                consumeSb(b1 - 1, cur);
                            }
                        }
                        else
                        {
                            // Ping-Pong A/B (ZERO `cur = nxt` PHI -> SIInsertWaitcnts emits true vmcnt(2)!).
                            auto rA = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                            int b = b0;
#pragma unroll 1
                            for (; b + 1 < b1; b += 2)
                            {
                                const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                consumeSb(b, rA);
                                if (b + 2 < b1)
                                    rA = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                                consumeSb(b + 1, rB);
                            }
                            if (b < b1)
                                consumeSb(b, rA);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, true, -1>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(
                                cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                acc, w, s_lo, s_hi, rx_q8_i4[b * 2], rx_q8_i4[b * 2 + 1], rx_meta[b]);
                        }
                    }
                }
                else if constexpr (FixedCB == 4 || FixedCB == 26 || FixedCB == 0 || FixedCB == 25)
                {
                    if (__builtin_expect((b1 - b0) == 5, 1))
                    {
                        const auto r0 = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b0 + 0), static_cast<std::uint32_t>(col));
                        const auto r1 = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b0 + 1), static_cast<std::uint32_t>(col));
                        const auto r2 = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b0 + 2), static_cast<std::uint32_t>(col));
                        const auto r3 = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b0 + 3), static_cast<std::uint32_t>(col));
                        const auto r4 = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b0 + 4), static_cast<std::uint32_t>(col));
                        const fast_cb::FastBlockRaw<FixedCB> rarr[5] = {r0, r1, r2, r3, r4};
#pragma unroll
                        for (int k = 0; k < 5; ++k)
                        {
                            const int bk = b0 + k;
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                                acc, rarr[k], up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2]; },
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2 + 1]; },
                                [&]() __attribute__((always_inline)) { return rx_meta[bk]; });
                        }
                    }
                    else
                    {
                        auto cur = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            const auto nxt = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                                acc, cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2]; },
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[b * 2 + 1]; },
                                [&]() __attribute__((always_inline)) { return rx_meta[b]; });
                            cur = nxt;
                        }
                        const int blast = b1 - 1;
                        const std::uint32_t lin = static_cast<std::uint32_t>(blast) * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                            acc, cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[blast * 2]; },
                            [&]() __attribute__((always_inline)) { return rx_q8_i4[blast * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return rx_meta[blast]; });
                    }
                }
                else
#endif
                {
                    auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(
                        up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = b0; b + 1 < b1; ++b)
                    {
                        const auto nxt = fast_cb::prefetchFastBlock<FixedCB, true>(
                            up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB>(
                            cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                        acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            acc, w, s_lo, s_hi, rx_q8_i4[b * 2], rx_q8_i4[b * 2 + 1], rx_meta[b]);
                        cur = nxt;
                    }
                    {
                        const int b = b1 - 1;
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB>(
                            cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                        acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            acc, w, s_lo, s_hi, rx_q8_i4[b * 2], rx_q8_i4[b * 2 + 1], rx_meta[b]);
                    }
                }
            }
            {
                // Keep fold/epilogue LDS addresses out of the K-loop VGPR live set (prevents LICM spills!).
                int t_fold = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(t_fold));
#endif
                lds_fold[t_fold] = acc;
            }
            if (p_base + 16 >= actual_parts)
                pre_last_bar_fn();
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 32)
            {
                int t_r = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(t_r));
#endif
                int pi = 0;
                for (; pi + 4 <= p_chunk; pi += 4)
                {
                    float g0 = lds_fold[(pi + 0) * 32 + t_r], g1 = lds_fold[(pi + 1) * 32 + t_r];
                    float g2 = lds_fold[(pi + 2) * 32 + t_r], g3 = lds_fold[(pi + 3) * 32 + t_r];
                    float u0 = lds_fold[512 + (pi + 0) * 32 + t_r], u1 = lds_fold[512 + (pi + 1) * 32 + t_r];
                    float u2 = lds_fold[512 + (pi + 2) * 32 + t_r], u3 = lds_fold[512 + (pi + 3) * 32 + t_r];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                      "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
#endif
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
                }
                for (; pi < p_chunk; ++pi)
                {
                    run_g = rocm_native_quantised_accumulate_rn(run_g, lds_fold[pi * 32 + t_r]);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, lds_fold[512 + pi * 32 + t_r]);
                }
            }
            if (p_base + 16 < actual_parts)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (tid < 32)
        {
            int t_ep = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(t_ep));
#endif
            const float sw = rocm::decode_equivalent::swigluValue(run_g, run_u);
            const std::size_t elem_off =
                static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(Fr) +
                static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(col_base) + t_ep);
            const std::size_t blk_off =
                static_cast<std::size_t>(dst_slot) * static_cast<std::size_t>(fr_blocks) +
                static_cast<std::size_t>(blk);
            quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
        }
    }

    /**
     * @brief 1-pass 1024-thread (`32 cols x 16 K-parts x 2 mats`) multi-row (`rc = 1..RMax`) Gate+Up!
     *
     * Uses `NoD8` (`accumulateFastBlockRawMultiRowNoD8`) + `HoistedSuperblock` (`SbMode = 2`) on GFX9
     * so `RMax = 8` fits spill-free (`V <= 64, P = 0`) with true 2-in-flight Ping-Pong A/B, adaptive
     * LDS fold chunking across `M = 1..16`, and optional pre-last-barrier `pre_last_bar_fn`!
     */
    template <int FixedCB, int RMax, typename EpilogueFn, typename PreBarFn = NoopPreBar1024>
    __device__ __forceinline__ void fusedGateUpMultiRow1024(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int N,
        int H,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float *lds_fold,
        int fold_cap_rows, // 8 (32 KB), 4 (16 KB), 2 (8 KB), or 1 (4 KB)
        EpilogueFn epilogue_fn,
        PreBarFn pre_last_bar_fn = {}) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        const bool is_up = __builtin_amdgcn_readfirstlane(tid >= 512) != 0;
        const int lt = tid & 511;
        const int p_lane = lt >> 5;  // 0..15
        const int c_local = lt & 31; // 0..31
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int bpr = __builtin_amdgcn_readfirstlane(H >> 5);
        const int kb = __builtin_amdgcn_readfirstlane((k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(N));
        const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8);
        const int i4_stride = bpr << 1;

        float run_g = 0.0f;
        float run_u = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += 16)
        {
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
            const int p = p_base + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc[RMax]{};

            if (p < actual_parts && b0 < b1)
            {
                auto accumBlk = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                    auto rA0 = [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; };
                    auto rA1 = [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; };
                    auto rM = [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; };
                    fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rA0, rA1, rM);
                };
                constexpr bool kUseOneInFlight = (FixedCB == 7 || FixedCB == 8);
#if defined(__GFX9__)
                if constexpr (RMax == 1)
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto cur = fast_cb::prefetchFastBlock<FixedCB, true, 0>(
                            up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 0, RMax>(
                            acc, r_count, cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                            [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; });
                    }
                }
                else if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                            static_cast<std::uint32_t>(col));
                        auto consumeSbNoD8 = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 2, RMax>(
                                acc, r_count, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + bk * 2]; },
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + bk * 2 + 1]; },
                                [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + bk]; },
                                static_cast<std::uint32_t>(bk), hsb);
                        };
                        if constexpr (kUseOneInFlight)
                        {
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                                consumeSbNoD8(b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                        }
                        else
                        {
                            auto rA = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                            for (int b = b0; b + 1 < b1; ++b)
                            {
                                const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                consumeSbNoD8(b, rA);
                                rA = rB;
                            }
                            consumeSbNoD8(b1 - 1, rA);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, true, 0>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 0, RMax>(
                                acc, r_count, cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                                [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; });
                        }
                    }
                }
                else
                {
                    auto consumeNoD8 = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 0, RMax>(
                            acc, r_count, raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid,
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + bk * 2]; },
                            [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + bk * 2 + 1]; },
                            [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + bk]; });
                    };
                    if constexpr (kUseOneInFlight)
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            consumeNoD8(b, fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                    }
                    else
                    {
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            consumeNoD8(b, rA);
                            rA = rB;
                        }
                        consumeNoD8(b1 - 1, rA);
                    }
                }
                (void)accumBlk;
#else
                {
                    if constexpr (kUseOneInFlight)
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(
                                cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
                    }
                    else
                    {
                        auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            const auto nxt = fast_cb::prefetchFastBlock<FixedCB, true>(
                                up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(
                                cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                            cur = nxt;
                        }
                        {
                            const int b = b1 - 1;
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB>(
                                cur, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi);
                            accumBlk(b, w, s_lo, s_hi);
                        }
                    }
                }
#endif
            }

            const bool last_p = (p_base + 16 >= actual_parts);
            // Fast 1-barrier fold when `fold_cap_rows >= r_count`, or adaptive chunked fold for M=9..16!
            if (__builtin_expect(fold_cap_rows >= r_count, 1))
            {
                int t_fold = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(t_fold));
#endif
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                        lds_fold[r * 1024 + t_fold] = acc[r];
                }
                if (last_p)
                    pre_last_bar_fn();
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < r_count * 32)
                {
                    int t_r = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(t_r));
#endif
                    const int lr = t_r >> 5;
                    const int cl = t_r & 31;
                    const float *gp = lds_fold + (lr * 2 + 0) * 512 + cl;
                    const float *up_p = lds_fold + (lr * 2 + 1) * 512 + cl;
                    int pi = 0;
                    for (; pi + 4 <= p_chunk; pi += 4)
                    {
                        float g0 = gp[(pi + 0) * 32], g1 = gp[(pi + 1) * 32], g2 = gp[(pi + 2) * 32], g3 = gp[(pi + 3) * 32];
                        float u0 = up_p[(pi + 0) * 32], u1 = up_p[(pi + 1) * 32], u2 = up_p[(pi + 2) * 32], u3 = up_p[(pi + 3) * 32];
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                          "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
#endif
                        run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                        run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                        run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                        run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                        run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                        run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                        run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                        run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
                    }
                    for (; pi < p_chunk; ++pi)
                    {
                        run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 32]);
                        run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 32]);
                    }
                }
            }
            else
            {
                int t_fold = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(t_fold));
#endif
#pragma unroll 1
                for (int fr0 = 0; fr0 < r_count; fr0 += fold_cap_rows)
                {
                    const int frc = (r_count - fr0 < fold_cap_rows) ? (r_count - fr0) : fold_cap_rows;
                    for (int k = 0; k < frc; ++k)
                    {
                        const int idx = fr0 + k;
                        float av = acc[0];
                        prefill_universal::staticFor<RMax>([&](auto RI) {
                            if constexpr (RI.value > 0)
                            {
                                if (idx == RI.value) av = acc[RI.value];
                            }
                        });
                        lds_fold[k * 1024 + t_fold] = av;
                    }
                    if (last_p && (fr0 + fold_cap_rows >= r_count))
                        pre_last_bar_fn();
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int lr = t_fold >> 5;
                    const int cl = t_fold & 31;
                    if (lr >= fr0 && lr < fr0 + frc)
                    {
                        const int k = lr - fr0;
                        const float *gp = lds_fold + (k * 2 + 0) * 512 + cl;
                        const float *up_p = lds_fold + (k * 2 + 1) * 512 + cl;
                        int pi = 0;
                        for (; pi + 4 <= p_chunk; pi += 4)
                        {
                            float g0 = gp[(pi + 0) * 32], g1 = gp[(pi + 1) * 32], g2 = gp[(pi + 2) * 32], g3 = gp[(pi + 3) * 32];
                            float u0 = up_p[(pi + 0) * 32], u1 = up_p[(pi + 1) * 32], u2 = up_p[(pi + 2) * 32], u3 = up_p[(pi + 3) * 32];
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                              "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
#endif
                            run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                            run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                            run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                            run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                            run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                            run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                            run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                            run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
                        }
                        for (; pi < p_chunk; ++pi)
                        {
                            run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 32]);
                            run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 32]);
                        }
                    }
                    if (fr0 + fold_cap_rows < r_count)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            if (!last_p)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (tid < r_count * 32)
        {
            int t_ep = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(t_ep));
#endif
            epilogue_fn(t_ep >> 5, t_ep & 31, run_g, run_u);
        }
    }

    /**
     * @brief Single-pass 1.000x-weight 4-col Shared Gate+Up+SwiGLU for `r_count <= 16` (`M = 1..16`, `H = 2560`,
     *        `40` CTAs on `Fs = 160`) using `acc[2]` (`r_loc` and `r_loc + 8`) and `4 KB` fold buffer!
     */
    template <int FixedCB>
    __device__ __forceinline__ void fusedSharedGateUp4Col16RowFast(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int Fs,
        int H,
        int live, // 1..16
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold,     // >= 1,024 floats (4 KB); uses 2,048 floats (8 KB) when avail_8k
        bool avail_8k,
        float *shared_raw_sw,
        float *shared_gate_scratch,
        float *shared_up_scratch) noexcept
    {
#if defined(__GFX9__)
        const int tid = static_cast<int>(threadIdx.x);
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const bool is_up = __builtin_amdgcn_readfirstlane(wave >= 8) != 0;
        const int p_slot = __builtin_amdgcn_readfirstlane(wave & 7);
        const int lane = tid & 63;
        const int r_loc = lane >> 3;             // 0..7
        const int p_lane = (p_slot << 1) | ((lane >> 2) & 1); // 0..15
        const int c_local = lane & 3;            // 0..3
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int bpr = __builtin_amdgcn_readfirstlane(H >> 5);
        const int kb = __builtin_amdgcn_readfirstlane((k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const int r0 = (r_loc < live) ? r_loc : 0;
        const int r1 = (r_loc + 8 < live) ? (r_loc + 8) : 0;
        const int my_rc = (r_loc + 8 < live) ? 2 : ((r_loc < live) ? 1 : 0);
        const bool has_hi = __builtin_amdgcn_readfirstlane(live > 8) != 0;
        const int lo_rows = __builtin_amdgcn_readfirstlane((live < 8) ? live : 8);
        const int hi_rows = __builtin_amdgcn_readfirstlane((live > 8) ? (live - 8) : 0);

        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fs));
        const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8);
        const int i4_stride = bpr << 1;
        const auto *r0_i4 = q8_i4 + r0 * i4_stride;
        const auto *r1_i4 = q8_i4 + r1 * i4_stride;
        const float2 *r0_mt = act_meta + r0 * bpr;
        const float2 *r1_mt = act_meta + r1 * bpr;

        float run_g0 = 0.0f, run_u0 = 0.0f;
        float run_g1 = 0.0f, run_u1 = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += 16)
        {
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
            const int p = p_base + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc[2]{};

            if (my_rc > 0 && p < actual_parts && b0 < b1)
            {
                auto rA0 = [&](int ri) __attribute__((always_inline)) { return (ri == 0) ? r0_i4 : r1_i4; };
                auto rMt = [&](int ri) __attribute__((always_inline)) { return (ri == 0) ? r0_mt : r1_mt; };
                if constexpr (FixedCB == 19)
                {
                    // Q8_0 L1D-cached 3-in-flight burst (8 rows share identical `col` in 1 wave -> 1.000x HBM2!)
                    const auto r_wp = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_ws = fast_cb::makeSlcBufferRsrc(up.scales);
                    auto ldQ8 = [&](int bk, uint4 &w0, uint4 &w1, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        w0 = fast_cb::loadBufL1D4(r_wp, lin << 5u);
                        w1 = fast_cb::loadBufL1D4(r_wp, (lin << 5u) | 16u);
                        const std::uint32_t sw = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                        sv = (lin & 1u) ? static_cast<std::uint16_t>(sw >> 16u)
                                        : static_cast<std::uint16_t>(sw & 0xFFFFu);
                    };
                    auto csQ8 = [&](int bk, const uint4 &w0, const uint4 &w1, std::uint16_t sv) __attribute__((always_inline)) {
                        const float wsf = __half2float(__ushort_as_half(sv));
                        const int4 x00 = r0_i4[bk * 2], x01 = r0_i4[bk * 2 + 1];
                        int d0 = rocm_integer_contract::signedDot4(x00.x, static_cast<int>(w0.x), 0);
                        d0 = rocm_integer_contract::signedDot4(x00.y, static_cast<int>(w0.y), d0);
                        d0 = rocm_integer_contract::signedDot4(x00.z, static_cast<int>(w0.z), d0);
                        d0 = rocm_integer_contract::signedDot4(x00.w, static_cast<int>(w0.w), d0);
                        d0 = rocm_integer_contract::signedDot4(x01.x, static_cast<int>(w1.x), d0);
                        d0 = rocm_integer_contract::signedDot4(x01.y, static_cast<int>(w1.y), d0);
                        d0 = rocm_integer_contract::signedDot4(x01.z, static_cast<int>(w1.z), d0);
                        d0 = rocm_integer_contract::signedDot4(x01.w, static_cast<int>(w1.w), d0);
                        acc[0] = device_fp32_contract::add(
                            acc[0], device_native_quantised_contract::singleScaleBlock(d0, wsf, r0_mt[bk].x));
                        if (my_rc == 2)
                        {
                            const int4 x10 = r1_i4[bk * 2], x11 = r1_i4[bk * 2 + 1];
                            int d1 = rocm_integer_contract::signedDot4(x10.x, static_cast<int>(w0.x), 0);
                            d1 = rocm_integer_contract::signedDot4(x10.y, static_cast<int>(w0.y), d1);
                            d1 = rocm_integer_contract::signedDot4(x10.z, static_cast<int>(w0.z), d1);
                            d1 = rocm_integer_contract::signedDot4(x10.w, static_cast<int>(w0.w), d1);
                            d1 = rocm_integer_contract::signedDot4(x11.x, static_cast<int>(w1.x), d1);
                            d1 = rocm_integer_contract::signedDot4(x11.y, static_cast<int>(w1.y), d1);
                            d1 = rocm_integer_contract::signedDot4(x11.z, static_cast<int>(w1.z), d1);
                            d1 = rocm_integer_contract::signedDot4(x11.w, static_cast<int>(w1.w), d1);
                            acc[1] = device_fp32_contract::add(
                                acc[1], device_native_quantised_contract::singleScaleBlock(d1, wsf, r1_mt[bk].x));
                        }
                    };
                    if (__builtin_expect((b1 - b0) == 5, 1))
                    {
                        uint4 w0a{}, w0b{}, w1a{}, w1b{}, w2a{}, w2b{};
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                        ldQ8(b0 + 0, w0a, w0b, s0);
                        ldQ8(b0 + 1, w1a, w1b, s1);
                        ldQ8(b0 + 2, w2a, w2b, s2);
                        csQ8(b0 + 0, w0a, w0b, s0); ldQ8(b0 + 3, w0a, w0b, s0);
                        csQ8(b0 + 1, w1a, w1b, s1); ldQ8(b0 + 4, w1a, w1b, s1);
                        csQ8(b0 + 2, w2a, w2b, s2);
                        csQ8(b0 + 3, w0a, w0b, s0);
                        csQ8(b0 + 4, w1a, w1b, s1);
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            uint4 wa{}, wb{}; std::uint16_t sv = 0u;
                            ldQ8(b, wa, wb, sv);
                            csQ8(b, wa, wb, sv);
                        }
                    }
                    (void)rA0; (void)rMt;
                }
                else if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    // Caller `fast_p4bc` guarantees superblock layout and `bpp <= 8` (H=2560, k_partitions>=10).
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                        static_cast<std::uint32_t>(col));
                    auto csSb = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 2, 2>(
                            acc, my_rc, raw, up, lin, decoder, nullptr, nullptr,
                            [&](int ri) __attribute__((always_inline)) { return rA0(ri)[bk * 2]; },
                            [&](int ri) __attribute__((always_inline)) { return rA0(ri)[bk * 2 + 1]; },
                            [&](int ri) __attribute__((always_inline)) { return rMt(ri)[bk]; },
                            static_cast<std::uint32_t>(bk), hsb);
                    };
#if defined(__GFX9__)
                    if constexpr (FixedCB == 7 || FixedCB == 8 || FixedCB == 19)
#else
                    if constexpr (FixedCB == 7 || FixedCB == 8)
#endif
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            csSb(b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                    }
                    else
                    {
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b + 1 < b1; ++b)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            csSb(b, rA);
                            rA = rB;
                        }
                        csSb(b1 - 1, rA);
                    }
                }
                else
                {
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, 0>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 0, 2>(
                            acc, my_rc, raw, up, lin, decoder, nullptr, nullptr,
                            [&](int ri) __attribute__((always_inline)) { return rA0(ri)[b * 2]; },
                            [&](int ri) __attribute__((always_inline)) { return rA0(ri)[b * 2 + 1]; },
                            [&](int ri) __attribute__((always_inline)) { return rMt(ri)[b]; });
                    }
                }
            }

            auto reduceHalf = [&](const float *base, int lr, int cl, float &rg, float &ru) __attribute__((always_inline)) {
                const float *gp = base + (lr * 2 + 0) * 64 + cl;
                const float *up_p = base + (lr * 2 + 1) * 64 + cl;
                int pi = 0;
                for (; pi + 4 <= p_chunk; pi += 4)
                {
                    float g0 = gp[(pi + 0) * 4], g1 = gp[(pi + 1) * 4], g2 = gp[(pi + 2) * 4], g3 = gp[(pi + 3) * 4];
                    float u0 = up_p[(pi + 0) * 4], u1 = up_p[(pi + 1) * 4], u2 = up_p[(pi + 2) * 4], u3 = up_p[(pi + 3) * 4];
                    asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                      "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
                    rg = rocm_native_quantised_accumulate_rn(rg, g0);
                    rg = rocm_native_quantised_accumulate_rn(rg, g1);
                    rg = rocm_native_quantised_accumulate_rn(rg, g2);
                    rg = rocm_native_quantised_accumulate_rn(rg, g3);
                    ru = rocm_native_quantised_accumulate_rn(ru, u0);
                    ru = rocm_native_quantised_accumulate_rn(ru, u1);
                    ru = rocm_native_quantised_accumulate_rn(ru, u2);
                    ru = rocm_native_quantised_accumulate_rn(ru, u3);
                }
                for (; pi < p_chunk; ++pi)
                {
                    rg = rocm_native_quantised_accumulate_rn(rg, gp[pi * 4]);
                    ru = rocm_native_quantised_accumulate_rn(ru, up_p[pi * 4]);
                }
            };

            const int slot_off = (r_loc * 2 + (is_up ? 1 : 0)) * 64 + p_lane * 4 + c_local;
            if (avail_8k)
            {
                if (my_rc >= 1) lds_fold[slot_off] = acc[0];
                if (my_rc == 2) lds_fold[1024 + slot_off] = acc[1];
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < live * 4)
                {
                    const int row = tid >> 2;
                    const int cl = tid & 3;
                    if (row < 8)
                        reduceHalf(lds_fold, row, cl, run_g0, run_u0);
                    else
                        reduceHalf(lds_fold + 1024, row - 8, cl, run_g1, run_u1);
                }
            }
            else
            {
                if (my_rc >= 1) lds_fold[slot_off] = acc[0];
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < lo_rows * 4)
                    reduceHalf(lds_fold, tid >> 2, tid & 3, run_g0, run_u0);
                if (has_hi)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (my_rc == 2) lds_fold[slot_off] = acc[1];
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < hi_rows * 4)
                        reduceHalf(lds_fold, tid >> 2, tid & 3, run_g1, run_u1);
                }
            }
            if (p_base + 16 < actual_parts)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        auto emitRow = [&](int row, int cl, float rg, float ru) __attribute__((always_inline)) {
            const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) +
                                    static_cast<std::size_t>(col_base + cl);
            if (shared_gate_scratch) shared_gate_scratch[off] = rg;
            if (shared_up_scratch) shared_up_scratch[off] = ru;
            shared_raw_sw[off] = rocm::decode_equivalent::swigluValue(rg, ru);
        };
        if (avail_8k)
        {
            if (tid < live * 4)
            {
                const int row = tid >> 2;
                emitRow(row, tid & 3, (row < 8) ? run_g0 : run_g1, (row < 8) ? run_u0 : run_u1);
            }
        }
        else
        {
            if (tid < lo_rows * 4)
                emitRow(tid >> 2, tid & 3, run_g0, run_u0);
            if (has_hi && tid < hi_rows * 4)
                emitRow(8 + (tid >> 2), tid & 3, run_g1, run_u1);
        }
#else
        (void)gate_desc; (void)up_desc; (void)k_partitions; (void)col_base; (void)Fs; (void)H;
        (void)live; (void)act_q8; (void)act_meta; (void)decoder; (void)lds_fold; (void)avail_8k;
        (void)shared_raw_sw; (void)shared_gate_scratch; (void)shared_up_scratch;
#endif
    }

    /**
     * @brief 4-col x 16-K-part x 2-mat x 8-row (1024-thread, 40 CTAs!) Shared Gate+Up+SwiGLU!
     *
     * Runs 40 balanced CTAs (`bid 1..40`) for `Fs = 160` at `1.00x` HBM2 weight read across ALL
     * `r_count <= 8` rows (each thread owns ONLY `float acc`, ZERO spills, 680 B working set fits
     * 100% in L1D across all 8 rows -> ~5.5 us!), hiding 100% of Shared GU behind CTA 0!
     */
    template <int FixedCB>
    __device__ __forceinline__ void fusedSharedGateUp4Col1024(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int Fs,
        int H,
        int r_base,
        int r_count, // <= 8
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        float *lds_fold,     // >= 8 * 2 * 16 * 4 = 1,024 floats (4 KB)
        float *shared_raw_sw,
        float *shared_gate_scratch,
        float *shared_up_scratch) noexcept
    {
        const int tid = static_cast<int>(threadIdx.x);
        // Silicon-optimal 8-row-in-1-wave layout:
        //   - wave = 0..15 => is_up = (wave >= 8) (100% wave-uniform descriptor!), p_slot = wave & 7
        //   - lane = 0..63 => r_loc = lane >> 3 (ALL 8 rows share 1 wave -> 8x hardware wave-dedup = 1.00x HBM2!),
        //                     p_hi = (lane >> 2) & 1 (2 K-parts/wave -> all 16 K-parts in 1 single pass!),
        //                     c_local = lane & 3 (4 contiguous cols = 128B coalesced Q8_0!).
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const bool is_up = __builtin_amdgcn_readfirstlane(wave >= 8) != 0;
        const int p_slot = __builtin_amdgcn_readfirstlane(wave & 7);
        const int lane = tid & 63;
        const int r_loc = lane >> 3;           // 0..7
        const int p_hi = (lane >> 2) & 1;      // 0..1
        const int p_lane = (p_slot << 1) | p_hi; // 0..15 (16 K-parts)
        const int c_local = lane & 3;          // 0..3 (4 contiguous cols)
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int bpr = __builtin_amdgcn_readfirstlane(H >> 5);
        const int kb = __builtin_amdgcn_readfirstlane((k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const bool r_act = (r_loc < r_count);
        const int src_row = r_base + (r_act ? r_loc : 0);

        const auto up = fast_cb::hoistUniformPlanes(is_up ? up_desc : gate_desc, static_cast<std::uint32_t>(Fs));
        const auto *rx_q8_i4 = reinterpret_cast<const int4 *>(
            act_q8 + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(H));
        const float2 *rx_meta = act_meta + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(bpr);

        float run_g = 0.0f;
        float run_u = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += 16)
        {
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
            const int p = p_base + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc = 0.0f;

            if (r_act && p < actual_parts && b0 < b1)
            {
#if defined(__GFX9__)
                {
                    // Compact non-canonical path (canonical M=1..16 uses fusedSharedGateUp4Col16RowFast).
#pragma unroll 1
                    for (int b = b0; b < b1; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, 0>(
                            up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 0>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                        acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            acc, w, s_lo, s_hi, rx_q8_i4[b * 2], rx_q8_i4[b * 2 + 1], rx_meta[b]);
                    }
                }
#else
                {
                    auto consumeSh = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                        acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            acc, w, s_lo, s_hi, rx_q8_i4[bk * 2], rx_q8_i4[bk * 2 + 1], rx_meta[bk]);
                    };
                    if constexpr (FixedCB == 7 || FixedCB == 8)
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                            consumeSh(b, fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                    }
                    else
                    {
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                        int b = b0;
#pragma unroll 1
                        for (; b + 1 < b1; b += 2)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            consumeSh(b, rA);
                            if (b + 2 < b1)
                                rA = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                            consumeSh(b + 1, rB);
                        }
                        if (b < b1)
                            consumeSh(b, rA);
                    }
                }
#endif
            }
            if (r_act)
                lds_fold[(r_loc * 2 + (is_up ? 1 : 0)) * 64 + p_lane * 4 + c_local] = acc;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < r_count * 4)
            {
                const int lr = tid >> 2;
                const int cl = tid & 3;
                const float *gp = lds_fold + (lr * 2 + 0) * 64 + cl;
                const float *up_p = lds_fold + (lr * 2 + 1) * 64 + cl;
#if defined(__GFX9__)
#pragma unroll 1
                for (int pi = 0; pi < p_chunk; ++pi)
                {
                    run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 4]);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 4]);
                }
#else
                int pi = 0;
                for (; pi + 4 <= p_chunk; pi += 4)
                {
                    float g0 = gp[(pi + 0) * 4], g1 = gp[(pi + 1) * 4], g2 = gp[(pi + 2) * 4], g3 = gp[(pi + 3) * 4];
                    float u0 = up_p[(pi + 0) * 4], u1 = up_p[(pi + 1) * 4], u2 = up_p[(pi + 2) * 4], u3 = up_p[(pi + 3) * 4];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3),
                                      "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
#endif
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g0);
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g1);
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g2);
                    run_g = rocm_native_quantised_accumulate_rn(run_g, g3);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u0);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u1);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u2);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, u3);
                }
                for (; pi < p_chunk; ++pi)
                {
                    run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 4]);
                    run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 4]);
                }
#endif
            }
            if (p_base + 16 < actual_parts)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (tid < r_count * 4)
        {
            const int row = r_base + (tid >> 2);
            const int c = col_base + (tid & 3);
            const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(Fs) + static_cast<std::size_t>(c);
            if (shared_gate_scratch) shared_gate_scratch[off] = run_g;
            if (shared_up_scratch) shared_up_scratch[off] = run_u;
            shared_raw_sw[off] = rocm::decode_equivalent::swigluValue(run_g, run_u);
        }
    }

    /**
     * @brief Wave-private-LDS-staged, zero-barrier direct Down with 3-in-flight single-row &
     *        TRUE 2-in-flight HoistedSuperblock multi-row (`RMax = 4 or 8`).
     */

    /**
     * @brief Shared GFX9 zero-LDS Scalar-K$ Direct-Down fast path (`N == 2560, bpr == 5`):
     *        - `Q5_1 (7)` PerBlock `c == 1` (`Pipe = 3`)
     *        - `Q8_0 (19)` `c == 1` (`Pipe = 3`) AND `c >= 2` (`Pipe = 2`)
     *        - `Q5_0 (6)`, `IQ4_NL (4)`, `Q2_0 (26)` `c == 1` (`Pipe = 3`)
     */
    template <int FixedCB, bool NT, int RMax, typename StoreFn>
    __device__ __forceinline__ bool tryDirectDownScalarK2560(
        const fast_cb::UniformMatrixPlanes &up,
        int col,
        int N,
        int bpr,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        StoreFn &&store_fn) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        if (col < N)
        {
            if constexpr (FixedCB == 7)
            {
                if (__builtin_expect(up.is_sb == 0u && r_count == 1 && bpr == 5 && N == 2560, 1))
                {
                    using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
                    using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    using SmemU8 = const U8 __attribute__((address_space(4))) *;
                    using SmemU2 = const U2 __attribute__((address_space(4))) *;
                    const int sr0 = src_rows[0];
                    const auto *s_q8 = toPrefixSmemPtr(x_q8 + static_cast<std::size_t>(sr0) * 160u);
                    const auto *s_mt = toPrefixSmemPtr(x_meta + static_cast<std::size_t>(sr0) * 5u);
                    const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                    const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
                    const std::uint32_t cu = static_cast<std::uint32_t>(col);
                    const std::uint32_t p_base = cu * 20u;
                    const std::uint32_t sm_base = cu * 2u;
                    auto ld5pb = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint16_t &sv, std::uint16_t &mv) __attribute__((always_inline)) {
                        const std::uint32_t bu = static_cast<std::uint32_t>(b);
                        pv = NT ? fast_cb::loadBufSlc4(r_p, p_base + bu * 51200u)
                                : fast_cb::loadBufL1D4(r_p, p_base + bu * 51200u);
                        qv = NT ? fast_cb::loadBufSlc32(r_p, p_base + bu * 51200u + 16u)
                                : fast_cb::loadBufL1D32(r_p, p_base + bu * 51200u + 16u);
                        sv = fast_cb::loadBufL1D16(r_s, sm_base + bu * 5120u);
                        mv = fast_cb::loadBufL1D16(r_m, sm_base + bu * 5120u);
                    };
                    float a = 0.0f;
                    auto cs1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint16_t sv, std::uint16_t mv) __attribute__((always_inline)) {
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                        const float s_lo = __half2float(__ushort_as_half(sv));
                        const float s_mn = __half2float(__ushort_as_half(mv));
                        int dv = prefixSignedDot4SV(xq[0], (pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu), 0);
                        dv = prefixSignedDot4SV(xq[1], (pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu), dv);
                        dv = prefixSignedDot4SV(xq[2], (pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu), dv);
                        dv = prefixSignedDot4SV(xq[3], (pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu), dv);
                        dv = prefixSignedDot4SV(xq[4], ((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu), dv);
                        dv = prefixSignedDot4SV(xq[5], ((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu), dv);
                        dv = prefixSignedDot4SV(xq[6], ((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu), dv);
                        dv = prefixSignedDot4SV(xq[7], ((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu), dv);
                        const float mtx = __uint_as_float(xm[0]);
                        const float mty = __uint_as_float(xm[1]);
                        a = device_fp32_contract::add(
                            a, device_native_quantised_contract::accumulate(
                                   device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx),
                                   device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mty), s_mn, mtx)));
                    };
                    uint4 p0{}, p1{}, p2{};
                    std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u;
                    std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u, m0 = 0u, m1 = 0u, m2 = 0u;
                    ld5pb(0, p0, q0, s0, m0);
                    ld5pb(1, p1, q1, s1, m1);
                    ld5pb(2, p2, q2, s2, m2);
                    cs1(0, p0, q0, s0, m0); ld5pb(3, p0, q0, s0, m0);
                    cs1(1, p1, q1, s1, m1); ld5pb(4, p1, q1, s1, m1);
                    cs1(2, p2, q2, s2, m2);
                    cs1(3, p0, q0, s0, m0);
                    cs1(4, p1, q1, s1, m1);
                    store_fn(0, col, a);
                    return true;
                }
            }
            else if constexpr (FixedCB == 19)
            {
                if (__builtin_expect(bpr == 5 && N == 2560, 1))
                {
                    using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
                    using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    using SmemU8 = const U8 __attribute__((address_space(4))) *;
                    using SmemU2 = const U2 __attribute__((address_space(4))) *;
                    const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                    const std::uint32_t cu = static_cast<std::uint32_t>(col);
                    const std::uint32_t p_base = cu * 32u;
                    const std::uint32_t s_base = cu * 2u;
                    auto ldQ8 = [&](int b, uint4 &qa, uint4 &qb, std::uint16_t &sv) __attribute__((always_inline)) {
                        const std::uint32_t bu = static_cast<std::uint32_t>(b);
                        const std::uint32_t po = p_base + bu * 81920u;
                        qa = NT ? fast_cb::loadBufSlc4(r_p, po) : fast_cb::loadBufL1D4(r_p, po);
                        qb = NT ? fast_cb::loadBufSlc4(r_p, po + 16u) : fast_cb::loadBufL1D4(r_p, po + 16u);
                        sv = fast_cb::loadBufL1D16(r_s, s_base + bu * 5120u);
                    };
                    if (__builtin_expect(r_count == 1, 1))
                    {
                        const int sr0 = src_rows[0];
                        const auto *s_q8 = toPrefixSmemPtr(x_q8 + static_cast<std::size_t>(sr0) * 160u);
                        const auto *s_mt = toPrefixSmemPtr(x_meta + static_cast<std::size_t>(sr0) * 5u);
                        float a = 0.0f;
                        auto cs1 = [&](int b, const uint4 &qa, const uint4 &qb, std::uint16_t sv) __attribute__((always_inline)) {
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                            const float s_lo = __half2float(__ushort_as_half(sv));
                            int dv = prefixSignedDot4SV(xq[0], qa.x, 0);
                            dv = prefixSignedDot4SV(xq[1], qa.y, dv);
                            dv = prefixSignedDot4SV(xq[2], qa.z, dv);
                            dv = prefixSignedDot4SV(xq[3], qa.w, dv);
                            dv = prefixSignedDot4SV(xq[4], qb.x, dv);
                            dv = prefixSignedDot4SV(xq[5], qb.y, dv);
                            dv = prefixSignedDot4SV(xq[6], qb.z, dv);
                            dv = prefixSignedDot4SV(xq[7], qb.w, dv);
                            a = device_fp32_contract::add(
                                a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                        };
                        uint4 a0{}, b0{}, a1{}, b1{}, a2{}, b2{};
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                        ldQ8(0, a0, b0, s0);
                        ldQ8(1, a1, b1, s1);
                        ldQ8(2, a2, b2, s2);
                        cs1(0, a0, b0, s0); ldQ8(3, a0, b0, s0);
                        cs1(1, a1, b1, s1); ldQ8(4, a1, b1, s1);
                        cs1(2, a2, b2, s2);
                        cs1(3, a0, b0, s0);
                        cs1(4, a1, b1, s1);
                        store_fn(0, col, a);
                        return true;
                    }
                    else
                    {
                        const auto *s_q8_g = toPrefixSmemPtr(x_q8);
                        const auto *s_mt_g = toPrefixSmemPtr(x_meta);
                        float acc[RMax]{};
                        auto csM = [&](int b, const uint4 &qa, const uint4 &qb, std::uint16_t sv) __attribute__((always_inline)) {
                            const float s_lo = __half2float(__ushort_as_half(sv));
                            const std::uint32_t q8_bo = static_cast<std::uint32_t>(b) * 32u;
                            const std::uint32_t mt_bo = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                            for (int r = 0; r < RMax; ++r)
                            {
                                if (r < r_count)
                                {
                                    const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                                    const U8 xq = *reinterpret_cast<SmemU8>(s_q8_g + sr * 160u + q8_bo);
                                    const U2 xm = *reinterpret_cast<SmemU2>(s_mt_g + sr * 40u + mt_bo);
                                    int dv = prefixSignedDot4SV(xq[0], qa.x, 0);
                                    dv = prefixSignedDot4SV(xq[1], qa.y, dv);
                                    dv = prefixSignedDot4SV(xq[2], qa.z, dv);
                                    dv = prefixSignedDot4SV(xq[3], qa.w, dv);
                                    dv = prefixSignedDot4SV(xq[4], qb.x, dv);
                                    dv = prefixSignedDot4SV(xq[5], qb.y, dv);
                                    dv = prefixSignedDot4SV(xq[6], qb.z, dv);
                                    dv = prefixSignedDot4SV(xq[7], qb.w, dv);
                                    acc[r] = device_fp32_contract::add(
                                        acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                                }
                            }
                        };
                        uint4 a0{}, b0{}, a1{}, b1{};
                        std::uint16_t s0 = 0u, s1 = 0u;
                        ldQ8(0, a0, b0, s0);
                        ldQ8(1, a1, b1, s1); csM(0, a0, b0, s0);
                        ldQ8(2, a0, b0, s0); csM(1, a1, b1, s1);
                        ldQ8(3, a1, b1, s1); csM(2, a0, b0, s0);
                        ldQ8(4, a0, b0, s0); csM(3, a1, b1, s1);
                        csM(4, a0, b0, s0);
#pragma unroll
                        for (int r = 0; r < RMax; ++r)
                            if (r < r_count) store_fn(r, col, acc[r]);
                        return true;
                    }
                }
            }
            else if constexpr (false && (FixedCB == 6 || FixedCB == 4 || FixedCB == 26))
            {
                if (__builtin_expect(r_count == 1 && bpr == 5 && N == 2560, 1))
                {
                    using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
                    using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
                    using SmemU8 = const U8 __attribute__((address_space(4))) *;
                    using SmemU2 = const U2 __attribute__((address_space(4))) *;
                    const int sr0 = src_rows[0];
                    const auto *s_q8 = toPrefixSmemPtr(x_q8 + static_cast<std::size_t>(sr0) * 160u);
                    const auto *s_mt = toPrefixSmemPtr(x_meta + static_cast<std::size_t>(sr0) * 5u);
                    const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                    const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                    const std::uint32_t cu = static_cast<std::uint32_t>(col);
                    const std::uint32_t s_base = cu * 2u;
                    if constexpr (FixedCB == 6)
                    {
                        const std::uint32_t p_base = cu * 20u;
                        auto ldB = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t bu = static_cast<std::uint32_t>(b);
                            const std::uint32_t po = p_base + bu * 51200u;
                            pv = NT ? fast_cb::loadBufSlc4(r_p, po) : fast_cb::loadBufL1D4(r_p, po);
                            qv = NT ? fast_cb::loadBufSlc32(r_p, po + 16u) : fast_cb::loadBufL1D32(r_p, po + 16u);
                            sv = fast_cb::loadBufL1D16(r_s, s_base + bu * 5120u);
                        };
                        float a = 0.0f;
                        auto cs1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint16_t sv) __attribute__((always_inline)) {
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                            const float s_lo = __half2float(__ushort_as_half(sv));
                            int dv = prefixSignedDot4SV(xq[0], (((pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu)) + 0x70707070u) ^ 0x80808080u, 0);
                            dv = prefixSignedDot4SV(xq[1], (((pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                            dv = prefixSignedDot4SV(xq[2], (((pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                            dv = prefixSignedDot4SV(xq[3], (((pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                            dv = prefixSignedDot4SV(xq[4], ((((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                            dv = prefixSignedDot4SV(xq[5], ((((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                            dv = prefixSignedDot4SV(xq[6], ((((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                            dv = prefixSignedDot4SV(xq[7], ((((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu)) + 0x70707070u) ^ 0x80808080u, dv);
                            a = device_fp32_contract::add(
                                a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                        };
                        uint4 p0{}, p1{}, p2{};
                        std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u;
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                        ldB(0, p0, q0, s0); ldB(1, p1, q1, s1); ldB(2, p2, q2, s2);
                        cs1(0, p0, q0, s0); ldB(3, p0, q0, s0);
                        cs1(1, p1, q1, s1); ldB(4, p1, q1, s1);
                        cs1(2, p2, q2, s2); cs1(3, p0, q0, s0); cs1(4, p1, q1, s1);
                        store_fn(0, col, a);
                        return true;
                    }
                    else if constexpr (FixedCB == 4)
                    {
                        const std::uint32_t p_base = cu * 16u;
                        auto ldB = [&](int b, uint4 &pv, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t bu = static_cast<std::uint32_t>(b);
                            const std::uint32_t po = p_base + bu * 40960u;
                            pv = NT ? fast_cb::loadBufSlc4(r_p, po) : fast_cb::loadBufL1D4(r_p, po);
                            sv = fast_cb::loadBufL1D16(r_s, s_base + bu * 5120u);
                        };
                        float a = 0.0f;
                        auto cs1 = [&](int b, const uint4 &pv, std::uint16_t sv) __attribute__((always_inline)) {
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                            const float s_lo = __half2float(__ushort_as_half(sv));
                            std::uint32_t c03020100 = 0x03020100u;
                            asm("" : "+v"(c03020100));
                            auto decIQ4 = [&](std::uint32_t w, std::uint32_t &olo, std::uint32_t &ohi) __attribute__((always_inline)) {
                                constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                                constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                                const std::uint32_t li = w & 0x07070707u;
                                const std::uint32_t lp0 = __builtin_amdgcn_perm(kL1, kL0, li);
                                const std::uint32_t lp1 = __builtin_amdgcn_perm(kL3, kL2, li);
                                std::uint32_t lsel;
                                __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(lsel) : "s"(0x04040404u), "v"(w >> 1u), "v"(c03020100));
                                olo = __builtin_amdgcn_perm(lp1, lp0, lsel);
                                const std::uint32_t hw = w >> 4u;
                                const std::uint32_t hi = hw & 0x07070707u;
                                const std::uint32_t hp0 = __builtin_amdgcn_perm(kL1, kL0, hi);
                                const std::uint32_t hp1 = __builtin_amdgcn_perm(kL3, kL2, hi);
                                std::uint32_t hsel;
                                __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(hsel) : "s"(0x04040404u), "v"(hw >> 1u), "v"(c03020100));
                                ohi = __builtin_amdgcn_perm(hp1, hp0, hsel);
                            };
                            std::uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
                            decIQ4(pv.x, w0, w4); decIQ4(pv.y, w1, w5); decIQ4(pv.z, w2, w6); decIQ4(pv.w, w3, w7);
                            int dv = prefixSignedDot4SV(xq[0], w0, 0);
                            dv = prefixSignedDot4SV(xq[1], w1, dv);
                            dv = prefixSignedDot4SV(xq[2], w2, dv);
                            dv = prefixSignedDot4SV(xq[3], w3, dv);
                            dv = prefixSignedDot4SV(xq[4], w4, dv);
                            dv = prefixSignedDot4SV(xq[5], w5, dv);
                            dv = prefixSignedDot4SV(xq[6], w6, dv);
                            dv = prefixSignedDot4SV(xq[7], w7, dv);
                            a = device_fp32_contract::add(
                                a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                        };
                        uint4 p0{}, p1{}, p2{};
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                        ldB(0, p0, s0); ldB(1, p1, s1); ldB(2, p2, s2);
                        cs1(0, p0, s0); ldB(3, p0, s0);
                        cs1(1, p1, s1); ldB(4, p1, s1);
                        cs1(2, p2, s2); cs1(3, p0, s0); cs1(4, p1, s1);
                        store_fn(0, col, a);
                        return true;
                    }
                    else
                    {
                        const std::uint32_t p_base = cu * 8u;
                        auto ldB = [&](int b, uint2 &pv, std::uint16_t &sv) __attribute__((always_inline)) {
                            const std::uint32_t bu = static_cast<std::uint32_t>(b);
                            const std::uint32_t po = p_base + bu * 20480u;
                            pv = NT ? fast_cb::loadBufSlc2(r_p, po) : fast_cb::loadBufL1D2(r_p, po);
                            sv = fast_cb::loadBufL1D16(r_s, s_base + bu * 5120u);
                        };
                        float a = 0.0f;
                        auto cs1 = [&](int b, const uint2 &pv, std::uint16_t sv) __attribute__((always_inline)) {
                            const U8 xq = *reinterpret_cast<SmemU8>(s_q8 + static_cast<std::uint32_t>(b) * 32u);
                            const U2 xm = *reinterpret_cast<SmemU2>(s_mt + static_cast<std::uint32_t>(b) * 8u);
                            const float s_lo = __half2float(__ushort_as_half(sv));
                            std::int32_t w0, w1, w2, w3, w4, w5, w6, w7;
                            fast_cb::fastDecodeQ2_0Word(pv.x, w0, w1, w2, w3);
                            fast_cb::fastDecodeQ2_0Word(pv.y, w4, w5, w6, w7);
                            int dv = prefixSignedDot4SV(xq[0], static_cast<std::uint32_t>(w0), 0);
                            dv = prefixSignedDot4SV(xq[1], static_cast<std::uint32_t>(w1), dv);
                            dv = prefixSignedDot4SV(xq[2], static_cast<std::uint32_t>(w2), dv);
                            dv = prefixSignedDot4SV(xq[3], static_cast<std::uint32_t>(w3), dv);
                            dv = prefixSignedDot4SV(xq[4], static_cast<std::uint32_t>(w4), dv);
                            dv = prefixSignedDot4SV(xq[5], static_cast<std::uint32_t>(w5), dv);
                            dv = prefixSignedDot4SV(xq[6], static_cast<std::uint32_t>(w6), dv);
                            dv = prefixSignedDot4SV(xq[7], static_cast<std::uint32_t>(w7), dv);
                            a = device_fp32_contract::add(
                                a, device_native_quantised_contract::singleScaleBlock(dv, s_lo, __uint_as_float(xm[0])));
                        };
                        uint2 p0{}, p1{}, p2{};
                        std::uint16_t s0 = 0u, s1 = 0u, s2 = 0u;
                        ldB(0, p0, s0); ldB(1, p1, s1); ldB(2, p2, s2);
                        cs1(0, p0, s0); ldB(3, p0, s0);
                        cs1(1, p1, s1); ldB(4, p1, s1);
                        cs1(2, p2, s2); cs1(3, p0, s0); cs1(4, p1, s1);
                        store_fn(0, col, a);
                        return true;
                    }
                }
            }
        }
#else
        (void)up; (void)col; (void)N; (void)bpr; (void)r_count; (void)src_rows; (void)x_q8; (void)x_meta; (void)store_fn;
#endif
        return false;
    }

    template <int FixedCB, bool NT, int RMax, typename StoreFn>
    __device__ __forceinline__ void directDownProj256Fast(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int col,
        int N,
        int K,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *x_q8,
        const float2 *x_meta,
        int lane_w,
        int wave_w,
        std::uint8_t *wave_lds, // nullptr or >= RMax * 10 * 40 B wave-private LDS
        rocm_q8_residual::NativeDecoder &decoder,
        StoreFn store_fn) noexcept
    {
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        if (bpr <= 0)
            return;

        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
        if (tryDirectDownScalarK2560<FixedCB, NT, RMax>(up, col, N, bpr, r_count, src_rows, x_q8, x_meta, store_fn))
            return;

        // Wave-private LDS activation staging (ZERO s_barrier! Eliminates activation vmcnt pollution!).
        const bool use_lds = (wave_lds != nullptr) && (bpr <= 10) && (r_count <= 8);
        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(wave_lds);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(wave_lds);
        auto *lds_meta_u2 = reinterpret_cast<uint2 *>(wave_lds + static_cast<std::size_t>(r_count * bpr) * 32u);
        const auto *lds_meta_f2 = reinterpret_cast<const float2 *>(lds_meta_u2);
        if (use_lds)
        {
            const int i4_row = bpr << 1;
            if (__builtin_expect(r_count == 1, 1))
            {
                const int sr0 = src_rows[0];
                for (int idx = lane_w; idx < i4_row; idx += wave_w)
                {
                    lds_q8_u4[idx] = fast_cb::loadG4<false>(
                        x_q8 + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(idx) * 16u);
                }
                if (lane_w < bpr)
                {
                    lds_meta_u2[lane_w] = fast_cb::loadG2<false>(
                        x_meta + static_cast<std::size_t>(sr0) * static_cast<std::size_t>(bpr) + lane_w);
                }
            }
            else
            {
                // Stage uniform src_rows in wave-private LDS so dynamic indexing never forces VGPR scratch.
                auto *lds_srows = reinterpret_cast<int *>(
                    wave_lds + static_cast<std::size_t>(r_count * bpr) * 40u);
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int rr = R.value;
                    if (rr < r_count && lane_w == rr)
                        lds_srows[rr] = src_rows[rr];
                });
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_wave_barrier();
#endif
                const int total_u4 = r_count * i4_row;
                for (int idx = lane_w; idx < total_u4; idx += wave_w)
                {
                    const int rr = (bpr == 5) ? ((idx * 6554) >> 16) : (idx / i4_row);
                    const int j = idx - rr * i4_row;
                    lds_q8_u4[idx] = fast_cb::loadG4<false>(
                        x_q8 + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(K) +
                        static_cast<std::size_t>(j) * 16u);
                }
                const int total_m = r_count * bpr;
                for (int idx = lane_w; idx < total_m; idx += wave_w)
                {
                    const int rr = (bpr == 5) ? ((idx * 13108) >> 16) : (idx / bpr);
                    const int b = idx - rr * bpr;
                    lds_meta_u2[idx] = fast_cb::loadG2<false>(
                        x_meta + static_cast<std::size_t>(lds_srows[rr]) * static_cast<std::size_t>(bpr) + b);
                }
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
        }

        if (col >= N)
            return;

#if defined(__GFX9__)
        if constexpr (FixedCB == 7)
        {
            if (__builtin_expect(use_lds && up.is_sb == 0u && bpr <= 8 && N == 2560, 1))
            {
                // Multi-row Q5_1 PerBlock (`is_sb == 0`): Pipe=2 overlapped prefetch across r = 0..RMax-1!
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
                const std::uint32_t cu = static_cast<std::uint32_t>(col);
                const std::uint32_t p_base = cu * 20u;
                const std::uint32_t sm_base = cu * 2u;
                auto ld5pb = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint16_t &sv, std::uint16_t &mv) __attribute__((always_inline)) {
                    const std::uint32_t bu = static_cast<std::uint32_t>(b);
                    pv = NT ? fast_cb::loadBufSlc4(r_p, p_base + bu * 51200u)
                            : fast_cb::loadBufL1D4(r_p, p_base + bu * 51200u);
                    qv = NT ? fast_cb::loadBufSlc32(r_p, p_base + bu * 51200u + 16u)
                            : fast_cb::loadBufL1D32(r_p, p_base + bu * 51200u + 16u);
                    sv = fast_cb::loadBufL1D16(r_s, sm_base + bu * 5120u);
                    mv = fast_cb::loadBufL1D16(r_m, sm_base + bu * 5120u);
                };
                float acc5[RMax]{};
                const int i4_row5 = bpr << 1;
                uint4 pA{};
                std::uint32_t qA = 0u;
                std::uint16_t sA = 0u, mA = 0u;
                ld5pb(0, pA, qA, sA, mA);
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const float s_lo = __half2float(__ushort_as_half(sA));
                    const float s_mn = __half2float(__ushort_as_half(mA));
                    const int u0 = static_cast<int>((pA.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 0) & 0xFu));
                    const int u1 = static_cast<int>((pA.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 4) & 0xFu));
                    const int u2 = static_cast<int>((pA.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 8) & 0xFu));
                    const int u3 = static_cast<int>((pA.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 12) & 0xFu));
                    const int u4 = static_cast<int>(((pA.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 16) & 0xFu));
                    const int u5 = static_cast<int>(((pA.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 20) & 0xFu));
                    const int u6 = static_cast<int>(((pA.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 24) & 0xFu));
                    const int u7 = static_cast<int>(((pA.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 28) & 0xFu));
                    if (b + 1 < bpr)
                        ld5pb(b + 1, pA, qA, sA, mA);
#pragma unroll
                    for (int r = 0; r < RMax; ++r)
                    {
                        if (r < r_count)
                        {
                            const int4 x0 = lds_q8_i4[r * i4_row5 + b * 2];
                            int dv = rocm_integer_contract::signedDot4(x0.x, u0, 0);
                            dv = rocm_integer_contract::signedDot4(x0.y, u1, dv);
                            dv = rocm_integer_contract::signedDot4(x0.z, u2, dv);
                            dv = rocm_integer_contract::signedDot4(x0.w, u3, dv);
                            asm volatile("" : "+v"(dv));
                            const int4 x1 = lds_q8_i4[r * i4_row5 + b * 2 + 1];
                            dv = rocm_integer_contract::signedDot4(x1.x, u4, dv);
                            dv = rocm_integer_contract::signedDot4(x1.y, u5, dv);
                            dv = rocm_integer_contract::signedDot4(x1.z, u6, dv);
                            dv = rocm_integer_contract::signedDot4(x1.w, u7, dv);
                            const float2 mt = lds_meta_f2[r * bpr + b];
                            acc5[r] = device_fp32_contract::add(
                                acc5[r], device_native_quantised_contract::accumulate(
                                             device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                             device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc5[r]);
                return;
            }
            if (__builtin_expect(use_lds && up.is_sb != 0u && bpr <= 8 && N == 2560, 1))
            {
                // Hoisted Q5_K (`is_sb == 1`, 43/48L UD-Q4_K_XL): C1-Pipe3 + Multi-Pipe2 with `q5HighBitsFast`!
                const auto r_p = fast_cb::makeSlcBufferRsrc(up.payload);
                const auto r_s = fast_cb::makeSlcBufferRsrc(up.scales);
                const auto r_m = fast_cb::makeSlcBufferRsrc(up.mins);
                auto ld5 = [&](int b, uint4 &pv, std::uint32_t &qv, std::uint32_t &sv) __attribute__((always_inline)) {
                    const std::uint32_t bu = static_cast<std::uint32_t>(b);
                    const std::uint32_t cu = static_cast<std::uint32_t>(col);
                    const std::uint32_t poff = cu * 20u + bu * 51200u;
                    pv = NT ? fast_cb::loadBufSlc4(r_p, poff)
                            : fast_cb::loadBufL1D4(r_p, poff);
                    qv = NT ? fast_cb::loadBufSlc32(r_p, poff + 16u)
                            : fast_cb::loadBufL1D32(r_p, poff + 16u);
                    sv = fast_cb::loadBufL1D32(r_s, (up.code_shift + cu * 12u + bu * 30720u) >> 3u);
                };
                if (__builtin_expect(r_count == 1 && bpr == 5, 1))
                {
                    const std::uint32_t idx0 = up.sb_phase >> 3u;
                    const std::uint32_t idx1 = (4u + up.sb_phase) >> 3u;
                    const std::uint32_t w0 = fast_cb::loadBufL1D32(r_m, (idx0 * 2560u + static_cast<std::uint32_t>(col)) * 4u);
                    const std::uint32_t w1 = (idx1 != idx0)
                        ? fast_cb::loadBufL1D32(r_m, (idx1 * 2560u + static_cast<std::uint32_t>(col)) * 4u)
                        : w0;
                    float a = 0.0f;
                    auto cs1 = [&](int b, const uint4 &pv, std::uint32_t qv, std::uint32_t sv) __attribute__((always_inline)) {
                        const std::uint32_t sc_sh = (up.code_shift + ((static_cast<std::uint32_t>(col) & 1u) << 2u)) & 7u;
                        const std::uint32_t code = (sv >> sc_sh) & 0xFFFu;
                        const std::uint32_t ww = (((static_cast<std::uint32_t>(b) + up.sb_phase) >> 3u) == idx0) ? w0 : w1;
                        const float dv_s = __half2float(__ushort_as_half(static_cast<std::uint16_t>(ww & 0xFFFFu)));
                        const float mv_s = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(ww >> 16u)));
                        const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                        const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                        const int4 x0 = lds_q8_i4[b * 2];
                        int dv = rocm_integer_contract::signedDot4(x0.x, static_cast<int>((pv.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 0) & 0xFu)), 0);
                        dv = rocm_integer_contract::signedDot4(x0.y, static_cast<int>((pv.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 4) & 0xFu)), dv);
                        dv = rocm_integer_contract::signedDot4(x0.z, static_cast<int>((pv.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 8) & 0xFu)), dv);
                        dv = rocm_integer_contract::signedDot4(x0.w, static_cast<int>((pv.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 12) & 0xFu)), dv);
                        const int4 x1 = lds_q8_i4[b * 2 + 1];
                        dv = rocm_integer_contract::signedDot4(x1.x, static_cast<int>(((pv.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 16) & 0xFu)), dv);
                        dv = rocm_integer_contract::signedDot4(x1.y, static_cast<int>(((pv.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 20) & 0xFu)), dv);
                        dv = rocm_integer_contract::signedDot4(x1.z, static_cast<int>(((pv.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 24) & 0xFu)), dv);
                        dv = rocm_integer_contract::signedDot4(x1.w, static_cast<int>(((pv.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qv >> 28) & 0xFu)), dv);
                        const float2 mt = lds_meta_f2[b];
                        a = device_fp32_contract::add(
                            a, device_native_quantised_contract::accumulate(
                                   device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                   device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                    };
                    uint4 p0{}, p1{}, p2{};
                    std::uint32_t q0 = 0u, q1 = 0u, q2 = 0u, s0 = 0u, s1 = 0u, s2 = 0u;
                    ld5(0, p0, q0, s0);
                    ld5(1, p1, q1, s1);
                    ld5(2, p2, q2, s2);
                    cs1(0, p0, q0, s0); ld5(3, p0, q0, s0);
                    cs1(1, p1, q1, s1); ld5(4, p1, q1, s1);
                    cs1(2, p2, q2, s2);
                    cs1(3, p0, q0, s0);
                    cs1(4, p1, q1, s1);
                    store_fn(0, col, a);
                    return;
                }
                const std::uint32_t idx0m = up.sb_phase >> 3u;
                const std::uint32_t idx1m = (static_cast<std::uint32_t>(bpr - 1) + up.sb_phase) >> 3u;
                const std::uint32_t wm0 = fast_cb::loadBufL1D32(r_m, (idx0m * 2560u + static_cast<std::uint32_t>(col)) * 4u);
                const std::uint32_t wm1 = (idx1m != idx0m)
                    ? fast_cb::loadBufL1D32(r_m, (idx1m * 2560u + static_cast<std::uint32_t>(col)) * 4u)
                    : wm0;
                float acc5[RMax]{};
                const int i4_row5 = bpr << 1;
                uint4 pA{};
                std::uint32_t qA = 0u, sA = 0u;
                ld5(0, pA, qA, sA);
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const std::uint32_t ww = (((static_cast<std::uint32_t>(b) + up.sb_phase) >> 3u) == idx0m) ? wm0 : wm1;
                    const std::uint32_t sc_sh = (up.code_shift + ((static_cast<std::uint32_t>(col) & 1u) << 2u)) & 7u;
                    const std::uint32_t code = (sA >> sc_sh) & 0xFFFu;
                    const float dv_s = __half2float(__ushort_as_half(static_cast<std::uint16_t>(ww & 0xFFFFu)));
                    const float mv_s = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(ww >> 16u)));
                    const float s_lo = __fadd_rn(__half2float(__float2half_rn(dv_s * static_cast<float>(code & 63u))), 0.0f);
                    const float s_mn = __fadd_rn(__half2float(__float2half_rn(mv_s * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                    const int u0 = static_cast<int>((pA.x & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 0) & 0xFu));
                    const int u1 = static_cast<int>((pA.y & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 4) & 0xFu));
                    const int u2 = static_cast<int>((pA.z & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 8) & 0xFu));
                    const int u3 = static_cast<int>((pA.w & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 12) & 0xFu));
                    const int u4 = static_cast<int>(((pA.x >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 16) & 0xFu));
                    const int u5 = static_cast<int>(((pA.y >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 20) & 0xFu));
                    const int u6 = static_cast<int>(((pA.z >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 24) & 0xFu));
                    const int u7 = static_cast<int>(((pA.w >> 4u) & 0x0F0F0F0Fu) | fast_cb::q5HighBitsFast((qA >> 28) & 0xFu));
                    // Issue next block's HBM2 prefetch AFTER pA/qA/sA die -> overlaps entire r=0..RMax-1 dot loop w/ -6 VGPRs!
                    if (b + 1 < bpr)
                        ld5(b + 1, pA, qA, sA);
#pragma unroll
                    for (int r = 0; r < RMax; ++r)
                    {
                        if (r < r_count)
                        {
                            const int4 x0 = lds_q8_i4[r * i4_row5 + b * 2];
                            int dv = rocm_integer_contract::signedDot4(x0.x, u0, 0);
                            dv = rocm_integer_contract::signedDot4(x0.y, u1, dv);
                            dv = rocm_integer_contract::signedDot4(x0.z, u2, dv);
                            dv = rocm_integer_contract::signedDot4(x0.w, u3, dv);
                            asm volatile("" : "+v"(dv));
                            const int4 x1 = lds_q8_i4[r * i4_row5 + b * 2 + 1];
                            dv = rocm_integer_contract::signedDot4(x1.x, u4, dv);
                            dv = rocm_integer_contract::signedDot4(x1.y, u5, dv);
                            dv = rocm_integer_contract::signedDot4(x1.z, u6, dv);
                            dv = rocm_integer_contract::signedDot4(x1.w, u7, dv);
                            const float2 mt = lds_meta_f2[r * bpr + b];
                            acc5[r] = device_fp32_contract::add(
                                acc5[r], device_native_quantised_contract::accumulate(
                                             device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x),
                                             device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mt.y), s_mn, mt.x)));
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc5[r]);
                return;
            }
        }
#endif
#if defined(__GFX9__)
        if constexpr (FixedCB == 7)
        {
            float acc[RMax]{};
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                auto rdA0 = [&](int r) __attribute__((always_inline)) { return fast_cb::loadActInt4(x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u); };
                auto rdA1 = [&](int r) __attribute__((always_inline)) { return fast_cb::loadActInt4(x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u + 16u); };
                auto rdMt = [&](int r) __attribute__((always_inline)) { const uint2 mu = fast_cb::loadG2<false>(x_meta + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(b)); return make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y)); };
                fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rdA0, rdA1, rdMt);
            }
#pragma unroll
            for (int r = 0; r < RMax; ++r)
                if (r < r_count) store_fn(r, col, acc[r]);
            return;
        }
        else
#endif
        if (__builtin_expect(r_count == 1, 1))
        {
            const std::int8_t *rx_q8 = fast_cb::uniformPtr(
                x_q8 + static_cast<std::size_t>(src_rows[0]) * static_cast<std::size_t>(K));
            const float2 *rx_meta = fast_cb::uniformPtr(
                x_meta + static_cast<std::size_t>(src_rows[0]) * static_cast<std::size_t>(bpr));
            float acc = 0.0f;
            auto accum1 = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
                int4 a0, a1;
                float2 mt;
                if (use_lds)
                {
                    a0 = lds_q8_i4[b * 2];
                    a1 = lds_q8_i4[b * 2 + 1];
                    mt = lds_meta_f2[b];
                }
                else
                {
                    a0 = fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u);
                    a1 = fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u + 16u);
                    const uint2 mu = fast_cb::loadG2<false>(rx_meta + b);
                    mt = make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y));
                }
                acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(acc, w, s_lo, s_hi, a0, a1, mt);
            };
#if defined(__GFX9__)
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB> && FixedCB != 7 && FixedCB != 8)
            {
                if (__builtin_expect(up.is_sb != 0u && bpr <= 8, 1))
                {
                    if (__builtin_expect(use_lds, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
                        auto consumeSbLds = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                                acc, raw, up, lin, decoder, nullptr, nullptr,
                                [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                                [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                                [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; },
                                static_cast<std::uint32_t>(b), hsb);
                        };
                        if constexpr (FixedCB == 5 || FixedCB == 24 || FixedCB == 12)
                        {
                            if (__builtin_expect(bpr == 5, 1))
                            {
                                auto r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
                                auto r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 1u, static_cast<std::uint32_t>(col));
                                auto r2 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 2u, static_cast<std::uint32_t>(col));
                                consumeSbLds(0, r0); r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 3u, static_cast<std::uint32_t>(col));
                                consumeSbLds(1, r1); r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 4u, static_cast<std::uint32_t>(col));
                                consumeSbLds(2, r2);
                                consumeSbLds(3, r0);
                                consumeSbLds(4, r1);
                                store_fn(0, col, acc);
                                return;
                            }
                        }
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
                        int b = 0;
#pragma unroll 1
                        for (; b + 1 < bpr; b += 2)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            consumeSbLds(b, rA);
                            if (b + 2 < bpr)
                                rA = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                            consumeSbLds(b + 1, rB);
                        }
                        if (b < bpr)
                            consumeSbLds(b, rA);
                    }
                    else
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                        {
                            const auto raw = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                                acc, raw, up, lin, decoder, nullptr, nullptr,
                                [&]() __attribute__((always_inline)) { return fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u); },
                                [&]() __attribute__((always_inline)) { return fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u + 16u); },
                                [&]() __attribute__((always_inline)) {
                                    const uint2 mu = fast_cb::loadG2<false>(rx_meta + b);
                                    return make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y));
                                },
                                static_cast<std::uint32_t>(b), hsb);
                        }
                    }
                    store_fn(0, col, acc);
                    return;
                }
            }
            else if constexpr (FixedCB == 6 || FixedCB == 4 || FixedCB == 26)
            {
                if (__builtin_expect(use_lds && bpr == 5, 1))
                {
                    auto acc1 = [&](std::uint32_t bk, const fast_cb::FastBlockRaw<FixedCB> &rv) __attribute__((always_inline)) {
                        const std::uint32_t lin = bk * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                            acc, rv, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2u]; },
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[bk * 2u + 1u]; },
                            [&]() __attribute__((always_inline)) { return lds_meta_f2[bk]; });
                    };
                    auto r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 0u, static_cast<std::uint32_t>(col));
                    auto r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 1u, static_cast<std::uint32_t>(col));
                    auto r2 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 2u, static_cast<std::uint32_t>(col));
                    acc1(0u, r0); r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 3u, static_cast<std::uint32_t>(col));
                    acc1(1u, r1); r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 4u, static_cast<std::uint32_t>(col));
                    acc1(2u, r2);
                    acc1(3u, r0);
                    acc1(4u, r1);
                    store_fn(0, col, acc);
                    return;
                }
            }
#endif
            if constexpr (FixedCB == 7 || FixedCB == 8)
            {
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const auto raw = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    if (use_lds)
                    {
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; });
                    }
                    else
                    {
                        std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                        fast_cb::decodeFastBlock<FixedCB, 0>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                        accum1(b, w, s_lo, s_hi);
                    }
                }
            }
            else if (__builtin_expect(use_lds, 1))
            {
                auto consumeLds = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 0>(
                        acc, raw, up, lin, decoder, nullptr, nullptr,
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                        [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                        [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; });
                };
                auto rA = fast_cb::prefetchFastBlock<FixedCB, NT>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = 0; b + 1 < bpr; ++b)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    consumeLds(b, rA);
                    rA = rB;
                }
                consumeLds(bpr - 1, rA);
            }
            else
            {
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    accum1(b, w, s_lo, s_hi);
                }
            }
            store_fn(0, col, acc);
            return;
        }

        float acc[RMax]{};
        const int i4_row = bpr << 1;
        auto accumDownGmem = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
            auto readA0 = [&](int r) __attribute__((always_inline)) {
                return fast_cb::loadActInt4(
                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u);
            };
            auto readA1 = [&](int r) __attribute__((always_inline)) {
                return fast_cb::loadActInt4(
                    x_q8 + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(K) + static_cast<std::size_t>(b) * 32u + 16u);
            };
            auto readMeta = [&](int r) __attribute__((always_inline)) {
                const uint2 mu = fast_cb::loadG2<false>(
                    x_meta + static_cast<std::size_t>(src_rows[r]) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(b));
                return make_float2(__uint_as_float(mu.x), __uint_as_float(mu.y));
            };
            fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, readA0, readA1, readMeta);
        };
        constexpr bool kDownMultiPipe2 =
            (FixedCB != 7 && FixedCB != 8 && FixedCB != 12 && FixedCB != 13 && FixedCB != 14);
#if defined(__GFX9__)
        if constexpr (fast_cb::kHasSuperblockLayout<FixedCB> && FixedCB != 7 && FixedCB != 8)
        {
            if (__builtin_expect(up.is_sb != 0u && bpr <= 8, 1))
            {
                const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                    up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
                if (__builtin_expect(use_lds, 1))
                {
                    auto csSbNoD8 = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        auto rdA0 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; };
                        auto rdA1 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; };
                        auto rdMt = [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; };
                        if constexpr (FixedCB == 8)
                        {
                            std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                            fast_cb::decodeFastBlock<FixedCB, 2>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                            fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rdA0, rdA1, rdMt);
                        }
                        else
                        {
                            fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 2, RMax>(
                                acc, r_count, raw, up, lin, decoder, nullptr, nullptr,
                                rdA0, rdA1, rdMt, static_cast<std::uint32_t>(b), hsb);
                        }
                    };
                    if constexpr (kDownMultiPipe2)
                    {
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = 0; b + 1 < bpr; ++b)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            csSbNoD8(b, rA);
                            rA = rB;
                        }
                        csSbNoD8(bpr - 1, rA);
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                            csSbNoD8(b, fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                    }
                }
                else
                {
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 2>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        accumDownGmem(b, w, s_lo, s_hi);
                    }
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return;
            }
        }
#endif
        if (__builtin_expect(use_lds, 1))
        {
            auto csNoD8 = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                auto rdA0 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; };
                auto rdA1 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; };
                auto rdMt = [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; };
                if constexpr (FixedCB == 8 || FixedCB == 7)
                {
                    std::int32_t w[8]; float s_lo = 0.0f, s_hi = 0.0f;
                    fast_cb::decodeFastBlock<FixedCB, 0>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, rdA0, rdA1, rdMt);
                }
                else
                {
                    fast_cb::accumulateFastBlockRawMultiRowNoD8<FixedCB, 0, RMax>(
                        acc, r_count, raw, up, lin, decoder, nullptr, nullptr, rdA0, rdA1, rdMt);
                }
            };
#if defined(__GFX9__)
            if constexpr (kDownMultiPipe2 && !fast_cb::kHasSuperblockLayout<FixedCB> && FixedCB != 19)
#else
            if constexpr (kDownMultiPipe2 && !fast_cb::kHasSuperblockLayout<FixedCB>)
#endif
            {
                auto rA = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, 0u, static_cast<std::uint32_t>(col));
#pragma unroll 1
                for (int b = 0; b + 1 < bpr; ++b)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    csNoD8(b, rA);
                    rA = rB;
                }
                csNoD8(bpr - 1, rA);
            }
            else
            {
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                    csNoD8(b, fast_cb::prefetchFastBlock<FixedCB, NT, 0>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
            }
        }
        else
        {
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                accumDownGmem(b, w, s_lo, s_hi);
            }
        }
#pragma unroll
        for (int r = 0; r < RMax; ++r)
            if (r < r_count) store_fn(r, col, acc[r]);
    }

    /** @brief Compact 1-row 0-ULP Phase-6 fallback for exotic `!direct_ok` shapes (`kb < bpr` or `bpr > 32`). */
    template <int FixedCB>
    __device__ __forceinline__ float fallbackDownProjRow1024(
        const DeviceNativeQuantisedMatrixDesc &desc,
        int k_partitions,
        int col,
        int N,
        int K,
        int src_row,
        const std::int8_t *x_q8,
        const float2 *x_meta,
        rocm_q8_residual::NativeDecoder &decoder) noexcept
    {
        const int bpr = K >> 5;
        const int kb = (k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions);
        const int bpp = (bpr + kb - 1) / kb;
        const int actual_parts = (bpr + bpp - 1) / bpp;
        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
        const std::int8_t *rx_q8 = x_q8 + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(K);
        const float2 *rx_meta = x_meta + static_cast<std::size_t>(src_row) * static_cast<std::size_t>(bpr);
        float total = 0.0f;
#pragma unroll 1
        for (int p = 0; p < actual_parts; ++p)
        {
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float part = 0.0f;
#pragma unroll 1
            for (int b = b0; b < b1; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, true>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                part = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                    part, w, s_lo, s_hi,
                    fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u),
                    fast_cb::loadActInt4(rx_q8 + static_cast<std::size_t>(b) * 32u + 16u),
                    rx_meta[b]);
            }
            total = rocm_native_quantised_accumulate_rn(total, part);
        }
        return total;
    }

    /** @brief Dynamic CTA tile claim (batch = 1 for P5, batch = 4 for P6 quadrants). */
    template <unsigned Batch = 1u>
    __device__ __forceinline__ int claimNextTile1024(
        std::uint32_t *counter, int total_tiles, std::uint32_t &lds_slot) noexcept
    {
        if (threadIdx.x == 0u)
            lds_slot = atomicAdd(counter, Batch);
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        const int t = static_cast<int>(__builtin_amdgcn_readfirstlane(lds_slot));
        return (t < total_tiles) ? t : -1;
    }

    /**
     * @brief Portable 0-ULP 1024-thread IQ4_NL (`HcCB == 4`) HyperConnection Prefix (Phases 1..3)
     *        supporting `M = 1..16` and arbitrary `(H, R, down_kb, gdim)` on `gfx906` and `gfx1100`.
     *
     * Kept local to `HCFFN1024Common.hip.inc` because only `hc_ffn_{down,up}` uses `IQ4_NL`
     * across the shipping model suite (`hc_attn_*` remains `Q8_0`), avoiding cross-kernel churn
     * in `ROCmGroupedVerifier1024Prefix.cuh`.
     */
    template <bool WriteGlobalMixedQ8 = false, bool MoEMixedReciprocal = false>
    __device__ __forceinline__ void executeVerifierHCPrefix1024IQ4NL(
        const VerifierHCPrefixArgs &hc,
        const VerifierHCScratch &sc,
        int live,
        float *lds_buf, // >= kPrefix1024LdsFloats (15,360 floats = 61,440 B)
        unsigned &barrier_phase) noexcept
    {
        int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid));
#endif
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;
        const int H = __builtin_amdgcn_readfirstlane(hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(hc.low_rank);
        const int blocks4h = __builtin_amdgcn_readfirstlane((4 * H) >> 5);
        const int blocks_r = __builtin_amdgcn_readfirstlane(R >> 5);

        // Phase 1: BranchRMSNorm (+ optional PrevWrite) + normQ8
        {
            const int total_branches = live * 4;
            std::int8_t *norm_q8 = sc.normQ8();
            float2 *norm_meta = sc.normMeta();
            for (int task = bid; task < total_branches; task += gdim)
            {
                const int row = task >> 2;
                const int branch = task & 3;
                const std::size_t base = static_cast<std::size_t>(task) * static_cast<std::size_t>(H);
                const float *branch_gain = fast_cb::uniformPtr(
                    hc.norm_gain + static_cast<std::size_t>(branch) * static_cast<std::size_t>(H));
                if (__builtin_expect(H == 2560, 1))
                {
                    float *lds_vals = lds_buf + 256;
                    auto *lds_vals4 = reinterpret_cast<float4 *>(lds_vals);
                    float4 my_g4{};
                    float4 my_p4{};
                    if (tid < 640)
                    {
                        const uint4 gu = fast_cb::loadG4<false>(branch_gain + (tid << 2));
                        my_g4 = make_float4(__uint_as_float(gu.x), __uint_as_float(gu.y),
                                            __uint_as_float(gu.z), __uint_as_float(gu.w));
                        if (hc.has_previous_write)
                        {
                            const float *res = fast_cb::uniformPtr(hc.prev_write_residual + base);
                            const float *blk = fast_cb::uniformPtr(
                                hc.prev_write_block + static_cast<std::size_t>(row) * 2560u);
                            const uint4 rvu = fast_cb::loadG4<false>(res + (tid << 2));
                            const uint4 bvu = fast_cb::loadG4<false>(blk + (tid << 2));
                            const float gate = qwen4exp::branch_norm_native::residualGate(
                                __uint_as_float(__builtin_amdgcn_readfirstlane(
                                    fast_cb::loadG32<false>(hc.prev_write_gates + task))));
                            my_p4.x = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.x), gate, __uint_as_float(bvu.x));
                            my_p4.y = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.y), gate, __uint_as_float(bvu.y));
                            my_p4.z = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.z), gate, __uint_as_float(bvu.z));
                            my_p4.w = qwen4exp::branch_norm_native::residualValue(__uint_as_float(rvu.w), gate, __uint_as_float(bvu.w));
                            reinterpret_cast<float4 *>(hc.trunk_out + base)[tid] = my_p4;
                        }
                        else
                        {
                            const uint4 svu = fast_cb::loadG4<false>(fast_cb::uniformPtr(hc.trunk_out + base) + (tid << 2));
                            my_p4 = make_float4(__uint_as_float(svu.x), __uint_as_float(svu.y),
                                                __uint_as_float(svu.z), __uint_as_float(svu.w));
                        }
                        lds_vals4[tid] = my_p4;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    float partial = 0.0f;
                    if (tid < 256)
                    {
#pragma unroll
                        for (int k = 0; k < 10; ++k)
                        {
                            const float vk = lds_vals[tid + k * 256];
                            partial = fmaf(vk, vk, partial);
                        }
                    }
                    (void)qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
                    if (tid < 640)
                    {
                        const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], 2560, hc.hc_eps);
                        float4 n4{};
                        n4.x = qwen4exp::branch_norm_native::normalizedElement(my_p4.x, inv_rms, my_g4.x);
                        n4.y = qwen4exp::branch_norm_native::normalizedElement(my_p4.y, inv_rms, my_g4.y);
                        n4.z = qwen4exp::branch_norm_native::normalizedElement(my_p4.z, inv_rms, my_g4.z);
                        n4.w = qwen4exp::branch_norm_native::normalizedElement(my_p4.w, inv_rms, my_g4.w);
                        reinterpret_cast<float4 *>(hc.normalized_out + base)[tid] = n4;
                        quantizeQuad8LaneExact(
                            n4, norm_q8 + base + static_cast<std::size_t>(tid << 2),
                            norm_meta, (base >> 5) + static_cast<std::size_t>(tid >> 3), tid & 7);
                    }
                    if (task + gdim < total_branches)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
                else
                {
                    if (hc.has_previous_write)
                    {
                        const float *res = fast_cb::uniformPtr(hc.prev_write_residual + base);
                        const float *blk = fast_cb::uniformPtr(
                            hc.prev_write_block + static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                        const float gate = qwen4exp::branch_norm_native::residualGate(
                            __uint_as_float(__builtin_amdgcn_readfirstlane(
                                fast_cb::loadG32<false>(hc.prev_write_gates + task))));
                        for (int idx = tid; idx < H; idx += kThreads1024)
                            hc.trunk_out[base + static_cast<std::size_t>(idx)] =
                                qwen4exp::branch_norm_native::residualValue(res[idx], gate, blk[idx]);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    float partial = 0.0f;
                    if (tid < 256)
                    {
                        for (int idx = tid; idx < H; idx += 256)
                        {
                            const float v = hc.trunk_out[base + static_cast<std::size_t>(idx)];
                            partial = fmaf(v, v, partial);
                        }
                    }
                    (void)qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        partial, lds_buf, static_cast<unsigned>(tid), tid < 256);
                    const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(lds_buf[0], H, hc.hc_eps);
                    const int h_blks = H >> 5;
                    const int sg = tid >> 5;
                    const int wl = tid & 31;
                    for (int b = sg; b < h_blks; b += 32)
                    {
                        const int ch = (b << 5) + wl;
                        const float nv = qwen4exp::branch_norm_native::normalizedElement(
                            hc.trunk_out[base + static_cast<std::size_t>(ch)], inv_rms, branch_gain[ch]);
                        hc.normalized_out[base + static_cast<std::size_t>(ch)] = nv;
                        quantizeBlock32Exact<false>(
                            nv, norm_q8, norm_meta, base + static_cast<std::size_t>(ch),
                            (base >> 5) + static_cast<std::size_t>(b));
                    }
                    if (task + gdim < total_branches)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);
        }

        // Phase 2: IQ4_NL HC_Down + Injection
        const int down_kb = __builtin_amdgcn_readfirstlane(
            (hc.hc_down.k_partitions > 0)
                ? ((hc.hc_down.k_partitions > blocks4h) ? blocks4h : hc.hc_down.k_partitions)
                : 1);
        const bool fast_iq4_down = (H == 2560 && R == 320 && down_kb == 16 && live <= 16);
        float *raw_down_dst = hc.raw_down_out ? hc.raw_down_out : sc.hcDownPartials();
        {
            const std::int8_t *norm_q8 = fast_cb::uniformPtr(sc.normQ8());
            const float2 *norm_meta = fast_cb::uniformPtr(sc.normMeta());
            const auto up_d = fast_cb::hoistUniformPlanes(hc.hc_down.quantised, static_cast<std::uint32_t>(R));
            const auto *ws_d = static_cast<const std::uint16_t *>(up_d.scales);
            if (__builtin_expect(fast_iq4_down, 1))
            {
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                auto *lds_q8_u4 = reinterpret_cast<uint4 *>(lds_raw);
                const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(lds_raw);
                float *lds_sc = reinterpret_cast<float *>(lds_raw + 10240u);
                const auto *g_nq8_u4 = reinterpret_cast<const uint4 *>(norm_q8);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const auto r_wp = fast_cb::makeSlcBufferRsrc(up_d.payload);
                const auto r_ws = fast_cb::makeSlcBufferRsrc(ws_d);
#endif
                // 80 tiles = 16 K-parts x 5 column chunks of 64 cols (320 cols total).
#pragma unroll 1
                for (int pc_blk = bid; pc_blk < 80; pc_blk += gdim)
                {
                    if (pc_blk > bid)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int part = pc_blk / 5;
                    const int ct = pc_blk - part * 5;
                    const int blk_base = part * 20;
                    const int total_u4 = live * 40;
                    if (tid < total_u4)
                    {
                        const int r = tid / 40;
                        const int rem = tid - r * 40;
                        lds_q8_u4[tid] = fast_cb::loadG4<false>(g_nq8_u4 + r * 640 + (blk_base << 1) + rem);
                    }
                    const int total_sc = live * 20;
                    if (tid < total_sc)
                    {
                        const int r = tid / 20;
                        const int rem = tid - r * 20;
                        lds_sc[tid] = norm_meta[r * 320 + blk_base + rem].x;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int r = tid >> 6;
                    const int col = (ct << 6) + (tid & 63);
                    if (r < live)
                    {
                        float acc = 0.0f;
#pragma unroll 1
                        for (int j = 0; j < 20; ++j)
                        {
                            const std::uint32_t lin =
                                static_cast<std::uint32_t>(blk_base + j) * 320u + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            const uint4 wv = fast_cb::loadBufL1D4(r_wp, lin << 4u);
                            const std::uint32_t s32 = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                            const std::uint16_t sv = (lin & 1u)
                                ? static_cast<std::uint16_t>(s32 >> 16u)
                                : static_cast<std::uint16_t>(s32 & 0xFFFFu);
#else
                            const uint4 wv = fast_cb::loadG4<false>(up_d.payload + static_cast<std::size_t>(lin) * 16u);
                            const std::uint16_t sv = fast_cb::loadG16<false>(ws_d + lin);
#endif
                            std::uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                            std::uint32_t u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                            fast_cb::decodeNibbleLutWord<4>(wv.x, u0, u4);
                            fast_cb::decodeNibbleLutWord<4>(wv.y, u1, u5);
                            fast_cb::decodeNibbleLutWord<4>(wv.z, u2, u6);
                            fast_cb::decodeNibbleLutWord<4>(wv.w, u3, u7);
                            const int4 a0 = lds_q8_i4[(r * 20 + j) << 1];
                            const int4 a1 = lds_q8_i4[((r * 20 + j) << 1) | 1];
                            int dv = rocm_integer_contract::signedDot4(a0.x, static_cast<int>(u0), 0);
                            dv = rocm_integer_contract::signedDot4(a0.y, static_cast<int>(u1), dv);
                            dv = rocm_integer_contract::signedDot4(a0.z, static_cast<int>(u2), dv);
                            dv = rocm_integer_contract::signedDot4(a0.w, static_cast<int>(u3), dv);
                            dv = rocm_integer_contract::signedDot4(a1.x, static_cast<int>(u4), dv);
                            dv = rocm_integer_contract::signedDot4(a1.y, static_cast<int>(u5), dv);
                            dv = rocm_integer_contract::signedDot4(a1.z, static_cast<int>(u6), dv);
                            dv = rocm_integer_contract::signedDot4(a1.w, static_cast<int>(u7), dv);
                            const float wsf = __half2float(__ushort_as_half(sv));
                            acc = device_fp32_contract::add(
                                acc, device_native_quantised_contract::singleScaleBlock(dv, wsf, lds_sc[r * 20 + j]));
                        }
                        sc.hcDownPartials()[static_cast<std::size_t>(r) * 5120u +
                                            static_cast<std::size_t>(part) * 320u +
                                            static_cast<std::size_t>(col)] = acc;
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            else
            {
                const int stride = (blocks4h + down_kb - 1) / down_kb;
                const int actual_parts = (blocks4h + stride - 1) / stride;
                const int total = live * R;
                for (int idx = bid * kThreads1024 + tid; idx < total; idx += gdim * kThreads1024)
                {
                    const int row = idx / R;
                    const int col = idx - row * R;
                    float tot = 0.0f;
                    for (int p = 0; p < actual_parts; ++p)
                    {
                        const int b0 = p * stride;
                        const int b1 = (b0 + stride < blocks4h) ? (b0 + stride) : blocks4h;
                        float part = 0.0f;
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto cur = fast_cb::prefetchFastBlock<4, false>(
                                up_d, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            std::uint32_t lo = 0u, hi = 0u;
                            fast_cb::decodeNibbleLutWord<4>(cur.p0.x, lo, hi); w[0] = static_cast<std::int32_t>(lo); w[4] = static_cast<std::int32_t>(hi);
                            fast_cb::decodeNibbleLutWord<4>(cur.p0.y, lo, hi); w[1] = static_cast<std::int32_t>(lo); w[5] = static_cast<std::int32_t>(hi);
                            fast_cb::decodeNibbleLutWord<4>(cur.p0.z, lo, hi); w[2] = static_cast<std::int32_t>(lo); w[6] = static_cast<std::int32_t>(hi);
                            fast_cb::decodeNibbleLutWord<4>(cur.p0.w, lo, hi); w[3] = static_cast<std::int32_t>(lo); w[7] = static_cast<std::int32_t>(hi);
                            const float wsf = __half2float(__ushort_as_half(static_cast<std::uint16_t>(cur.sc_raw)));
                            const std::size_t qoff = static_cast<std::size_t>(row) * static_cast<std::size_t>(4 * H) +
                                                     static_cast<std::size_t>(b) * 32u;
                            const std::size_t moff = static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks4h) +
                                                     static_cast<std::size_t>(b);
                            part = fast_cb::accumulateFastBlockSingleRow<4>(
                                part, w, wsf, 0.0f,
                                fast_cb::loadActInt4(norm_q8 + qoff),
                                fast_cb::loadActInt4(norm_q8 + qoff + 16u), norm_meta[moff]);
                        }
                        tot = device_fp32_contract::add(tot, part);
                    }
                    raw_down_dst[idx] = tot;
                }
            }
            if (hc.injection_out && hc.injection.n > 0)
            {
                if (hc.injection.encoding == WeightEncoding::NativeQuantised)
                {
                    q8Injection1024(hc.injection, live, norm_q8, norm_meta, hc.injection_out, lds_buf, tid);
                }
                else
                {
                    const int inj_n = __builtin_amdgcn_readfirstlane(hc.injection.n);
                    const int inj_tasks = live * inj_n;
                    for (int ti = bid; ti < inj_tasks; ti += gdim)
                    {
                        const int r = ti / inj_n;
                        const int c = ti - r * inj_n;
                        floatingProjOneTask1024(hc.injection, r, c, hc.normalized_out, hc.injection_out, lds_buf, tid);
                    }
                }
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);
        }

        // Phase 3a: Ascending fold + /4-SiLU + TwoTermQ8 -> global scratch
        {
            const int all_blks = live * blocks_r;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            const float *down_partials = fast_cb::uniformPtr(sc.hcDownPartials());
            for (int b = bid + sg * gdim; b < all_blks; b += gdim * 32)
            {
                const int r = b / blocks_r;
                const int col = (b - r * blocks_r) * 32 + wl;
                const std::size_t off = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                float raw = 0.0f;
                if (__builtin_expect(fast_iq4_down, 1))
                {
                    const float *dp = down_partials + static_cast<std::size_t>(r) * 5120u + static_cast<std::size_t>(col);
#pragma unroll
                    for (int p = 0; p < 16; ++p)
                        raw = device_fp32_contract::add(raw, __uint_as_float(fast_cb::loadG32<false>(dp + p * 320)));
                    if (hc.raw_down_out)
                        hc.raw_down_out[off] = raw;
                }
                else
                {
                    raw = raw_down_dst[off];
                }
                const float scaled = raw * 0.25f;
                const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (__builtin_expect(!isfinite(val), 0))
                    __builtin_trap();
                if (hc.activated_down_out)
                    hc.activated_down_out[off] = val;
                quantizeTwoTermBlock32ToGlobal(val, sc, b, wl);
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);
        }

        // Phase 3b: IQ4_NL TwoTermQ8 HC_Up + ResidualRead
        {
            const auto up_u = fast_cb::hoistUniformPlanes(hc.hc_up.quantised, static_cast<std::uint32_t>(4 * H));
            const auto *ws_u = static_cast<const std::uint16_t *>(up_u.scales);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const auto r_wp = fast_cb::makeSlcBufferRsrc(up_u.payload);
            const auto r_ws = fast_cb::makeSlcBufferRsrc(ws_u);
#endif
            if (__builtin_expect(blocks_r <= 10 && live <= 16, 1))
            {
                auto *lds_raw = reinterpret_cast<std::uint8_t *>(lds_buf);
                auto *lds_p_u4 = reinterpret_cast<uint4 *>(lds_raw);
                auto *lds_r_u4 = reinterpret_cast<uint4 *>(lds_raw + 5120u);
                const auto *lds_p_i4 = reinterpret_cast<const int4 *>(lds_raw);
                const auto *lds_r_i4 = reinterpret_cast<const int4 *>(lds_raw + 5120u);
                float *lds_ps = reinterpret_cast<float *>(lds_raw + 10240u);
                float *lds_rs = reinterpret_cast<float *>(lds_raw + 10880u);
                float *lds_logits = reinterpret_cast<float *>(lds_raw + 11520u); // 16 * 4 * 64 * 4 = 16,384 B (total 27,904 B <= 61,440 B)
                const int all_blks = live * blocks_r;
                const int all_u4 = all_blks << 1;
                if (tid < all_u4)
                {
                    lds_p_u4[tid] = fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.downP())) + tid);
                    lds_r_u4[tid] = fast_cb::loadG4<false>(reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.downR())) + tid);
                }
                if (tid < all_blks)
                {
                    lds_ps[tid] = fast_cb::uniformPtr(sc.downPMeta())[tid].x;
                    lds_rs[tid] = fast_cb::uniformPtr(sc.downRMeta())[tid].x;
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                const int ch0 = __builtin_amdgcn_readfirstlane((bid * H) / gdim);
                const int ch1 = __builtin_amdgcn_readfirstlane(((bid + 1) * H) / gdim);
                const int n_ch = ch1 - ch0;
                const int r = tid >> 6;
                const int kl = tid & 63;
#pragma unroll 1
                for (int c_base = 0; c_base < n_ch; c_base += 64)
                {
                    const int tc = (n_ch - c_base < 64) ? (n_ch - c_base) : 64;
                    const int tot_k = tc * 4;
#pragma unroll 1
                    for (int k_base = 0; k_base < tot_k; k_base += 64)
                    {
                        const int k_idx = k_base + kl;
                        if (r < live && k_idx < tot_k)
                        {
                            const int br = k_idx / tc;
                            const int c = k_idx - br * tc;
                            const int col = br * H + ch0 + c_base + c;
                            float sp = 0.0f, sr = 0.0f;
#pragma unroll 1
                            for (int bk = 0; bk < blocks_r; ++bk)
                            {
                                const std::uint32_t lin =
                                    static_cast<std::uint32_t>(bk) * up_u.n + static_cast<std::uint32_t>(col);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                const uint4 wv = fast_cb::loadBufL1D4(r_wp, lin << 4u);
                                const std::uint32_t sw = fast_cb::loadBufL1D32(r_ws, (lin & ~1u) << 1u);
                                const std::uint16_t sv = (lin & 1u)
                                    ? static_cast<std::uint16_t>(sw >> 16u)
                                    : static_cast<std::uint16_t>(sw & 0xFFFFu);
#else
                                const uint4 wv = fast_cb::loadG4<false>(up_u.payload + static_cast<std::size_t>(lin) * 16u);
                                const std::uint16_t sv = fast_cb::loadG16<false>(ws_u + lin);
#endif
                                std::uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                                std::uint32_t u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                                fast_cb::decodeNibbleLutWord<4>(wv.x, u0, u4);
                                fast_cb::decodeNibbleLutWord<4>(wv.y, u1, u5);
                                fast_cb::decodeNibbleLutWord<4>(wv.z, u2, u6);
                                fast_cb::decodeNibbleLutWord<4>(wv.w, u3, u7);
                                const float wsf = __half2float(__ushort_as_half(sv));
                                const int lidx = r * blocks_r + bk;
                                const int4 p0 = lds_p_i4[lidx << 1], p1 = lds_p_i4[(lidx << 1) | 1];
                                int dp = rocm_integer_contract::signedDot4(p0.x, static_cast<int>(u0), 0);
                                dp = rocm_integer_contract::signedDot4(p0.y, static_cast<int>(u1), dp);
                                dp = rocm_integer_contract::signedDot4(p0.z, static_cast<int>(u2), dp);
                                dp = rocm_integer_contract::signedDot4(p0.w, static_cast<int>(u3), dp);
                                dp = rocm_integer_contract::signedDot4(p1.x, static_cast<int>(u4), dp);
                                dp = rocm_integer_contract::signedDot4(p1.y, static_cast<int>(u5), dp);
                                dp = rocm_integer_contract::signedDot4(p1.z, static_cast<int>(u6), dp);
                                dp = rocm_integer_contract::signedDot4(p1.w, static_cast<int>(u7), dp);
                                sp = device_fp32_contract::add(
                                    sp, device_native_quantised_contract::singleScaleBlock(dp, wsf, lds_ps[lidx]));
                                const int4 q0 = lds_r_i4[lidx << 1], q1 = lds_r_i4[(lidx << 1) | 1];
                                int dq = rocm_integer_contract::signedDot4(q0.x, static_cast<int>(u0), 0);
                                dq = rocm_integer_contract::signedDot4(q0.y, static_cast<int>(u1), dq);
                                dq = rocm_integer_contract::signedDot4(q0.z, static_cast<int>(u2), dq);
                                dq = rocm_integer_contract::signedDot4(q0.w, static_cast<int>(u3), dq);
                                dq = rocm_integer_contract::signedDot4(q1.x, static_cast<int>(u4), dq);
                                dq = rocm_integer_contract::signedDot4(q1.y, static_cast<int>(u5), dq);
                                dq = rocm_integer_contract::signedDot4(q1.z, static_cast<int>(u6), dq);
                                dq = rocm_integer_contract::signedDot4(q1.w, static_cast<int>(u7), dq);
                                sr = device_fp32_contract::add(
                                    sr, device_native_quantised_contract::singleScaleBlock(dq, wsf, lds_rs[lidx]));
                            }
                            const float v = device_fp32_contract::add(sp, sr);
                            if (hc.read_logits_out)
                                hc.read_logits_out[static_cast<std::size_t>(r) * static_cast<std::size_t>(4 * H) +
                                                   static_cast<std::size_t>(col)] = v;
                            lds_logits[(r * 4 + br) * 64 + c] = v;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (r < live && kl < tc)
                    {
                        const int ch = ch0 + c_base + kl;
                        const float *nr = hc.normalized_out +
                            static_cast<std::size_t>(r) * static_cast<std::size_t>(4 * H) +
                            static_cast<std::size_t>(ch);
                        float mixed = 0.0f;
                        mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 0) * 64 + kl], nr[0]);
                        mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 1) * 64 + kl], nr[H]);
                        mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 2) * 64 + kl], nr[2 * H]);
                        mixed = appendReadBranch0ULP(mixed, lds_logits[(r * 4 + 3) * 64 + kl], nr[3 * H]);
                        hc.mixed_out[static_cast<std::size_t>(r) * static_cast<std::size_t>(H) +
                                     static_cast<std::size_t>(ch)] = mixed * 0.25f;
                    }
                    if (c_base + 64 < n_ch)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            else
            {
                const std::int8_t *dp_g = fast_cb::uniformPtr(sc.downP());
                const std::int8_t *dr_g = fast_cb::uniformPtr(sc.downR());
                const float2 *dpm_g = fast_cb::uniformPtr(sc.downPMeta());
                const float2 *drm_g = fast_cb::uniformPtr(sc.downRMeta());
                const int total = live * H;
                for (int idx = bid * kThreads1024 + tid; idx < total; idx += gdim * kThreads1024)
                {
                    const int r = idx / H;
                    const int ch = idx - r * H;
                    float mixed = 0.0f;
                    for (int br = 0; br < 4; ++br)
                    {
                        const int col = br * H + ch;
                        float sp = 0.0f, sr = 0.0f;
                        for (int bk = 0; bk < blocks_r; ++bk)
                        {
                            const std::size_t lin = static_cast<std::size_t>(bk) * up_u.n + static_cast<std::size_t>(col);
                            const uint4 wv = fast_cb::loadG4<false>(up_u.payload + lin * 16u);
                            const float wsf = __half2float(__ushort_as_half(fast_cb::loadG16<false>(ws_u + lin)));
                            std::int32_t w[8];
                            std::uint32_t lo = 0u, hi = 0u;
                            fast_cb::decodeNibbleLutWord<4>(wv.x, lo, hi); w[0] = static_cast<std::int32_t>(lo); w[4] = static_cast<std::int32_t>(hi);
                            fast_cb::decodeNibbleLutWord<4>(wv.y, lo, hi); w[1] = static_cast<std::int32_t>(lo); w[5] = static_cast<std::int32_t>(hi);
                            fast_cb::decodeNibbleLutWord<4>(wv.z, lo, hi); w[2] = static_cast<std::int32_t>(lo); w[6] = static_cast<std::int32_t>(hi);
                            fast_cb::decodeNibbleLutWord<4>(wv.w, lo, hi); w[3] = static_cast<std::int32_t>(lo); w[7] = static_cast<std::int32_t>(hi);
                            const std::size_t qoff = static_cast<std::size_t>(r) * static_cast<std::size_t>(R) +
                                                     static_cast<std::size_t>(bk) * 32u;
                            const std::size_t moff = static_cast<std::size_t>(r) * static_cast<std::size_t>(blocks_r) +
                                                     static_cast<std::size_t>(bk);
                            sp = fast_cb::accumulateFastBlockSingleRow<4>(
                                sp, w, wsf, 0.0f, fast_cb::loadActInt4(dp_g + qoff), fast_cb::loadActInt4(dp_g + qoff + 16u), dpm_g[moff]);
                            sr = fast_cb::accumulateFastBlockSingleRow<4>(
                                sr, w, wsf, 0.0f, fast_cb::loadActInt4(dr_g + qoff), fast_cb::loadActInt4(dr_g + qoff + 16u), drm_g[moff]);
                        }
                        const float v = device_fp32_contract::add(sp, sr);
                        const std::size_t off4 = static_cast<std::size_t>(r) * static_cast<std::size_t>(4 * H) +
                                                 static_cast<std::size_t>(col);
                        if (hc.read_logits_out)
                            hc.read_logits_out[off4] = v;
                        mixed = appendReadBranch0ULP(mixed, v, hc.normalized_out[off4]);
                    }
                    hc.mixed_out[idx] = mixed * 0.25f;
                }
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);
        }
        if constexpr (WriteGlobalMixedQ8)
        {
            const int total_blks = live * (H >> 5);
            const int sg = tid >> 5;
            const int wl = tid & 31;
            for (int b = bid * 32 + sg; b < total_blks; b += gdim * 32)
            {
                const std::size_t elem = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                quantizeBlock32Exact<MoEMixedReciprocal>(
                    hc.mixed_out[elem], sc.mixed_q8, sc.mixed_meta, elem, static_cast<std::size_t>(b));
            }
            gridBarrier1024(sc.bar, grid_size, barrier_phase, true);
        }
        barrier_phase = __builtin_amdgcn_readfirstlane(barrier_phase);
    }

    /**
     * @brief Symmetric 1024-thread mixed `{IQ2_S (13), IQ2_XXS (15)}` Gate+Up helper for `HCFFN1024`.
     *
     * Because `is_up = (tid >= 512)` is wave-uniform, every wave selects its matrix codebook once
     * (`13` uses LDS `iq2s_lds`, `15` uses optional `iq2xxs_lds` or L1D-hot `decoder.d_iq2xxs_grid`).
     */
    template <int RMax, typename EpilogueFn>
    __device__ __forceinline__ void fusedGateUpMixedIQ2_1024(
        const DeviceNativeQuantisedMatrixDesc &gate_desc,
        const DeviceNativeQuantisedMatrixDesc &up_desc,
        int k_partitions,
        int col_base,
        int N,
        int H,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *act_q8,
        const float2 *act_meta,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint64_t *iq2s_lds,
        const std::uint64_t *iq2xxs_lds,
        float *lds_fold,
        int fold_cap_rows,
        EpilogueFn epilogue_fn) noexcept
    {
        int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(tid));
#endif
        const bool is_up = __builtin_amdgcn_readfirstlane(tid >= 512) != 0;
        const int lt = tid & 511;
        const int p_lane = lt >> 5;
        const int c_local = lt & 31;
        const int col = __builtin_amdgcn_readfirstlane(col_base) + c_local;
        const int bpr = __builtin_amdgcn_readfirstlane(H >> 5);
        const int kb = __builtin_amdgcn_readfirstlane((k_partitions < 1) ? 1 : (k_partitions > bpr ? bpr : k_partitions));
        const int bpp = __builtin_amdgcn_readfirstlane((bpr + kb - 1) / kb);
        const int actual_parts = __builtin_amdgcn_readfirstlane((bpr + bpp - 1) / bpp);

        const auto &mat_desc = is_up ? up_desc : gate_desc;
        const int mat_cb = __builtin_amdgcn_readfirstlane(static_cast<int>(mat_desc.codebook_id));
        const auto up = fast_cb::hoistUniformPlanes(mat_desc, static_cast<std::uint32_t>(N));
        const auto *q8_i4 = reinterpret_cast<const int4 *>(act_q8);
        const int i4_stride = bpr << 1;

        float run_g = 0.0f;
        float run_u = 0.0f;
#pragma unroll 1
        for (int p_base = 0; p_base < actual_parts; p_base += 16)
        {
            const int p_chunk = __builtin_amdgcn_readfirstlane(
                (actual_parts - p_base < 16) ? (actual_parts - p_base) : 16);
            const int p = p_base + p_lane;
            const int b0 = p * bpp;
            const int b1 = (b0 + bpp < bpr) ? (b0 + bpp) : bpr;
            float acc[RMax]{};

            if (p < actual_parts && b0 < b1)
            {
                auto evalCB = [&](auto cb_tag, const std::uint64_t *grid_lds) __attribute__((always_inline)) {
                    constexpr int CB = decltype(cb_tag)::value;
                    if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<CB>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                            static_cast<std::uint32_t>(col));
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto raw = fast_cb::prefetchFastBlock<CB, true, 2>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<CB, 2>(
                                raw, up, lin, decoder, nullptr, grid_lds, w, s_lo, s_hi,
                                static_cast<std::uint32_t>(b), hsb);
                            fast_cb::accumulateFastBlockRows<CB, RMax>(
                                acc, r_count, w, s_lo, s_hi,
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                                [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; });
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto raw = fast_cb::prefetchFastBlock<CB, true, 0>(
                                up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<CB, 0>(
                                raw, up, lin, decoder, nullptr, grid_lds, w, s_lo, s_hi);
                            fast_cb::accumulateFastBlockRows<CB, RMax>(
                                acc, r_count, w, s_lo, s_hi,
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2]; },
                                [&](int r) __attribute__((always_inline)) { return q8_i4[src_rows[r] * i4_stride + b * 2 + 1]; },
                                [&](int r) __attribute__((always_inline)) { return act_meta[src_rows[r] * bpr + b]; });
                        }
                    }
                };
                if (mat_cb == 13)
                    evalCB(std::integral_constant<int, 13>{}, iq2s_lds);
                else if (mat_cb == 15)
                    evalCB(std::integral_constant<int, 15>{}, iq2xxs_lds);
                else
                    __builtin_trap();
            }

            if (__builtin_expect(fold_cap_rows >= r_count, 1))
            {
                int t_fold = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(t_fold));
#endif
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                        lds_fold[r * 1024 + t_fold] = acc[r];
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < r_count * 32)
                {
                    const int lr = tid >> 5;
                    const int cl = tid & 31;
                    const float *gp = lds_fold + (lr * 2 + 0) * 512 + cl;
                    const float *up_p = lds_fold + (lr * 2 + 1) * 512 + cl;
                    for (int pi = 0; pi < p_chunk; ++pi)
                    {
                        run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 32]);
                        run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 32]);
                    }
                }
            }
            else
            {
                int t_fold = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(t_fold));
#endif
#pragma unroll 1
                for (int fr0 = 0; fr0 < r_count; fr0 += fold_cap_rows)
                {
                    const int frc = (r_count - fr0 < fold_cap_rows) ? (r_count - fr0) : fold_cap_rows;
                    for (int k = 0; k < frc; ++k)
                    {
                        const int idx = fr0 + k;
                        float av = acc[0];
                        prefill_universal::staticFor<RMax>([&](auto RI) {
                            if constexpr (RI.value > 0)
                            {
                                if (idx == RI.value) av = acc[RI.value];
                            }
                        });
                        lds_fold[k * 1024 + t_fold] = av;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int lr = t_fold >> 5;
                    const int cl = t_fold & 31;
                    if (lr >= fr0 && lr < fr0 + frc)
                    {
                        const int k = lr - fr0;
                        const float *gp = lds_fold + (k * 2 + 0) * 512 + cl;
                        const float *up_p = lds_fold + (k * 2 + 1) * 512 + cl;
                        for (int pi = 0; pi < p_chunk; ++pi)
                        {
                            run_g = rocm_native_quantised_accumulate_rn(run_g, gp[pi * 32]);
                            run_u = rocm_native_quantised_accumulate_rn(run_u, up_p[pi * 32]);
                        }
                    }
                    if (fr0 + fold_cap_rows < r_count)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            if (p_base + 16 < actual_parts)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (tid < r_count * 32)
            epilogue_fn(tid >> 5, tid & 31, run_g, run_u);
    }

    /**
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative HCFFN megakernel.
     */

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    // Per-lane 64-bit GFX9 global load helpers for dual-matrix (`lanes 0..31 = Gate`,
    // `lanes 32..63 = Up`) 32-column waves. Using 64-bit per-lane pointers eliminates
    // the 32-bit `buffer_rsrc` 3.5 GB Gate/Up pointer-span ceiling on large multi-GB
    // models (e.g. 9–24 GB/GPU MoE weight slabs), frees 12 SRD SGPRs, and preserves
    // single-instruction 64-lane `global_load_*` issue with compiler-tracked `vmcnt`
    // pipelining (16B/8B aligned payloads bypass L2 via `__builtin_nontemporal_load`;
    // 24B/12B/9B payloads and packed metadata use byte-addressable L1D-cached loads).
    using G64U4 = std::uint32_t __attribute__((ext_vector_type(4)));
    using G64U3 = std::uint32_t __attribute__((ext_vector_type(3)));
    using G64U2 = std::uint32_t __attribute__((ext_vector_type(2)));
    using G64U4A1 = G64U4 __attribute__((aligned(1)));
    using G64U3A1 = G64U3 __attribute__((aligned(1)));
    using G64U2A1 = G64U2 __attribute__((aligned(1)));
    using G64U1A1 = std::uint32_t __attribute__((aligned(1)));
    using G64U16A1 = std::uint16_t __attribute__((aligned(1)));

    __device__ __forceinline__ uint4 ldG64Nt4(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        const G64U4 v = __builtin_nontemporal_load(reinterpret_cast<const G64U4 *>(p + off));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    __device__ __forceinline__ uint4 ldG64A1_4(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        const G64U4 v = *reinterpret_cast<const G64U4A1 *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    __device__ __forceinline__ uint4 ldG64A1_3(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        const G64U3 v = *reinterpret_cast<const G64U3A1 *>(p + off);
        return make_uint4(v[0], v[1], v[2], 0u);
    }
    __device__ __forceinline__ uint2 ldG64Nt2(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        const G64U2 v = __builtin_nontemporal_load(reinterpret_cast<const G64U2 *>(p + off));
        return make_uint2(v[0], v[1]);
    }
    __device__ __forceinline__ uint2 ldG64A1_2(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        const G64U2 v = *reinterpret_cast<const G64U2A1 *>(p + off);
        return make_uint2(v[0], v[1]);
    }
    __device__ __forceinline__ std::uint32_t ldG64L1_32(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        return *reinterpret_cast<const G64U1A1 *>(p + off);
    }
    __device__ __forceinline__ std::uint16_t ldG64L1_16(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        return *reinterpret_cast<const G64U16A1 *>(p + off);
    }
    __device__ __forceinline__ std::uint32_t ldG64L1_8(const std::uint8_t *p, std::uint32_t off) noexcept
    {
        return static_cast<std::uint32_t>(p[off]);
    }

    /**
     * @brief L1I-Compact Unified 32-Col Gate+Up Scalar-K$ Core (`lanes 0..31 = Gate`, `lanes 32..63 = Up`):
     *        - ONE single instantiation serves ALL 3 K-split tiers via wave-uniform SGPRs:
     *            * Tier 1 (4-Wave K-Quarter): `n_parts_u = 4`,  `b_start = sub*20`, `row_stride = 832`
     *            * Tier 2 (2-Wave K-Half):    `n_parts_u = 8`,  `b_start = sub*40`, `row_stride = 576`
     *            * Tier 3 (1-Wave Full-K):    `n_parts_u = 16`, `b_start = 0`,      `store_parts = false`
     *        - 1-body `#pragma unroll 1` 5-block inner loop keeps `.text` ~7x smaller (~6 KB total)!
     *        - Lookahead `next_sb` superblock prefetch (ZERO `s_waitcnt vmcnt(0)` stalls across K!).
     */
    template <int CB, int RMax, int Pipe>
    __device__ __forceinline__ void wave32ColGUScalarKCoreCompact(
        bool is_up,
        int wlane,
        int n_parts_u,      // uniform: 4, 8, or 16
        int sub_u,          // uniform: 0..3 (Quad), 0..1 (Pair), 0 (Full-K)
        bool store_parts_u, // uniform: true for Quad/Pair, false for Full-K
        int row_stride_u,   // uniform: 832 (Quad) or 576 (Pair)
        const fast_cb::UniformMatrixPlanes &up_g,
        const fast_cb::UniformMatrixPlanes &up_u,
        int col,
        int Fr,
        int r_count,
        const int (&src_rows)[RMax],
        const std::int8_t *mixed_q8_g,
        const float2 *mixed_meta_g,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        float (&lo_out)[RMax],
        float *tile_lds) noexcept
    {
        using U8 = std::uint32_t __attribute__((ext_vector_type(8)));
        using U2 = std::uint32_t __attribute__((ext_vector_type(2)));
        using SmemU8 = const U8 __attribute__((address_space(4))) *;
        using SmemU2 = const U2 __attribute__((address_space(4))) *;

        const auto *s_q8_base = toPrefixSmemPtr(mixed_q8_g);
        const auto *s_mt_base = toPrefixSmemPtr(mixed_meta_g);
        const std::uint32_t n = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(Fr));
        const std::uint32_t col_u = static_cast<std::uint32_t>(col);
        const int n_blk = n_parts_u * 5;
        const int b_start = sub_u * n_blk;
        const std::uint32_t lin_base = static_cast<std::uint32_t>(b_start) * n + col_u;
        const bool store_hi_u = store_parts_u && (sub_u > 0);
        const int slot_base_u = 1 + (sub_u - 1) * n_parts_u;

        const int sb_phase_i = static_cast<int>(is_up ? up_u.sb_phase : up_g.sb_phase);
        const std::uint32_t code_shift_u = is_up ? up_u.code_shift : up_g.code_shift;
        const int sb_u0 = (b_start + sb_phase_i) >> 3;
        const int sb_max = (b_start + n_blk - 1 + sb_phase_i) >> 3;
        const std::uint8_t *const p_mat = is_up ? up_u.payload : up_g.payload;
        const std::uint8_t *const s_mat = static_cast<const std::uint8_t *>(is_up ? up_u.scales : up_g.scales);
        const std::uint8_t *const m_mat = static_cast<const std::uint8_t *>(is_up ? up_u.mins : up_g.mins);

#pragma unroll
        for (int r = 0; r < RMax; ++r) lo_out[r] = 0.0f;

        auto emitPart = [&](int pi, const float (&pacc)[RMax]) __attribute__((always_inline)) {
            if (store_hi_u)
            {
                const int slot_off = ((slot_base_u + pi) << 6) + wlane;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) tile_lds[r * row_stride_u + slot_off] = pacc[r];
                return;
            }
#pragma unroll
            for (int r = 0; r < RMax; ++r)
                if (r < r_count) lo_out[r] = rocm_native_quantised_accumulate_rn(lo_out[r], pacc[r]);
        };

        if constexpr (CB == 5)
        {
            const std::uint8_t *const p_base = p_mat + static_cast<std::size_t>(lin_base) * 16u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_bit = code_shift_u + lin_base * 12u;
            const std::uint8_t *const s_base = s_mat + static_cast<std::size_t>(s_bit >> 3u);
            const std::uint32_t sc_shift = s_bit & 7u;
            const std::uint32_t s_step = (n * 12u) >> 3u;
            const std::uint8_t *const m_base =
                m_mat + static_cast<std::size_t>(static_cast<std::uint32_t>(sb_u0) * n + col_u) * 4u;
            const std::uint32_t m_step = n * 4u;

            auto ldB = [&](int bo, uint4 &pv, std::uint32_t &sv) __attribute__((always_inline)) {
                const std::uint32_t uo = static_cast<std::uint32_t>(bo);
                pv = ldG64Nt4(p_base, uo * p_step);
                sv = ldG64L1_32(s_base, uo * s_step);
            };
            int cur_sb = sb_u0;
            std::uint32_t w_cur = ldG64L1_32(m_base, 0u);
            std::uint32_t w_nxt = (sb_u0 + 1 <= sb_max) ? ldG64L1_32(m_base, m_step) : w_cur;
            uint4 p0{}, p1{}, p2{};
            std::uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
            ldB(0, p0, s0);
            if constexpr (Pipe == 3) { ldB(1, p1, s1); ldB(2, p2, s2); }
            float cur_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w_cur & 0xFFFFu)));
            float cur_m = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w_cur >> 16u)));

            auto doB = [&](int bo, const uint4 &pv, std::uint32_t sv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    const std::uint32_t w = w_nxt;
                    if (sb + 1 <= sb_max)
                        w_nxt = ldG64L1_32(m_base, static_cast<std::uint32_t>(sb + 1 - sb_u0) * m_step);
                    cur_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(w & 0xFFFFu)));
                    cur_m = -__half2float(__ushort_as_half(static_cast<std::uint16_t>(w >> 16u)));
                }
                const std::uint32_t code = (sv >> sc_shift) & 0xFFFu;
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(cur_d * static_cast<float>(code & 63u))), 0.0f);
                const float s_mn = __fadd_rn(__half2float(__float2half_rn(cur_m * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                const std::uint32_t q8_boff = static_cast<std::uint32_t>(b) * 32u;
                const std::uint32_t mt_boff = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_base + sr * 2560u + q8_boff);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_base + sr * 640u + mt_boff);
                        int dv = prefixSignedDot4SV(xq[0], pv.x & 0x0F0F0F0Fu, 0);
                        dv = prefixSignedDot4SV(xq[1], pv.y & 0x0F0F0F0Fu, dv);
                        dv = prefixSignedDot4SV(xq[2], pv.z & 0x0F0F0F0Fu, dv);
                        dv = prefixSignedDot4SV(xq[3], pv.w & 0x0F0F0F0Fu, dv);
                        dv = prefixSignedDot4SV(xq[4], (pv.x >> 4u) & 0x0F0F0F0Fu, dv);
                        dv = prefixSignedDot4SV(xq[5], (pv.y >> 4u) & 0x0F0F0F0Fu, dv);
                        dv = prefixSignedDot4SV(xq[6], (pv.z >> 4u) & 0x0F0F0F0Fu, dv);
                        dv = prefixSignedDot4SV(xq[7], (pv.w >> 4u) & 0x0F0F0F0Fu, dv);
                        const float mtx = __uint_as_float(xm[0]);
                        const float mty = __uint_as_float(xm[1]);
                        pacc[r] = device_fp32_contract::add(
                            pacc[r], device_native_quantised_contract::accumulate(
                                         device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx),
                                         device_native_quantised_contract::singleScaleCorrection(static_cast<int>(mty), s_mn, mtx)));
                    }
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < n_parts_u; ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, s0, pacc); ldB(bo0 + 3, p0, s0);
                    doB(bo0 + 1, p1, s1, pacc); ldB(bo0 + 4, p1, s1);
                    doB(bo0 + 2, p2, s2, pacc); if (bo0 + 5 < n_blk) ldB(bo0 + 5, p2, s2);
                    doB(bo0 + 3, p0, s0, pacc); if (bo0 + 6 < n_blk) ldB(bo0 + 6, p0, s0);
                    doB(bo0 + 4, p1, s1, pacc); if (bo0 + 7 < n_blk) ldB(bo0 + 7, p1, s1);
                    const uint4 tp = p2; const std::uint32_t ts = s2;
                    p2 = p1; s2 = s1; p1 = p0; s1 = s0; p0 = tp; s0 = ts;
                }
                else
                {
#pragma unroll 1
                    for (int bi = 0; bi < 4; bi += 2)
                    {
                        ldB(bo0 + bi + 1, p1, s1); doB(bo0 + bi + 0, p0, s0, pacc);
                        ldB(bo0 + bi + 2, p0, s0); doB(bo0 + bi + 1, p1, s1, pacc);
                    }
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, s1);
                    doB(bo0 + 4, p0, s0, pacc);
                    p0 = p1; s0 = s1;
                }
                emitPart(pi, pacc);
            }
        }
        else if constexpr (CB == 8)
        {
            const std::uint8_t *const p_base = p_mat + static_cast<std::size_t>(lin_base) * 24u;
            const std::uint32_t p_step = n * 24u;
            const std::uint32_t s_bit = code_shift_u + lin_base * 16u;
            const std::uint8_t *const s_base = s_mat + static_cast<std::size_t>(s_bit >> 3u);
            const std::uint32_t sc_shift = s_bit & 7u;
            const std::uint32_t s_step = n * 2u;
            const std::uint8_t *const m_base =
                m_mat + static_cast<std::size_t>(static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;

            auto ldB = [&](int bo, uint4 &ql, uint2 &qh, std::uint32_t &sw) __attribute__((always_inline)) {
                const std::uint32_t uo = static_cast<std::uint32_t>(bo);
                const std::uint32_t po = uo * p_step;
                ql = ldG64A1_4(p_base, po);
                qh = ldG64A1_2(p_base + 16u, po);
                sw = ldG64L1_32(s_base, uo * s_step);
            };
            int cur_sb = sb_u0;
            std::uint16_t d_cur = ldG64L1_16(m_base, 0u);
            std::uint16_t d_nxt = (sb_u0 + 1 <= sb_max) ? ldG64L1_16(m_base, m_step) : d_cur;
            uint4 ql0{}, ql1{};
            uint2 qh0{}, qh1{};
            std::uint32_t sw0 = 0u, sw1 = 0u;
            ldB(0, ql0, qh0, sw0);
            float cur_d = __half2float(__ushort_as_half(d_cur));

            auto doB = [&](int bo, const uint4 &ql, const uint2 &qh, std::uint32_t sw, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    const std::uint16_t dw = d_nxt;
                    if (sb + 1 <= sb_max)
                        d_nxt = ldG64L1_16(m_base, static_cast<std::uint32_t>(sb + 1 - sb_u0) * m_step);
                    cur_d = __half2float(__ushort_as_half(dw));
                }
                const std::uint16_t cw = static_cast<std::uint16_t>((sw >> sc_shift) & 0xFFFFu);
                const float s_lo = device_fp32_contract::multiply(cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw)));
                const float s_hi = device_fp32_contract::multiply(cur_d, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw)));
                const std::uint32_t w0 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.x, (qh.x >> 0u) & 0xFFu));
                const std::uint32_t w1 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.y, (qh.x >> 8u) & 0xFFu));
                const std::uint32_t w2 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.z, (qh.x >> 16u) & 0xFFu));
                const std::uint32_t w3 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.w, (qh.x >> 24u) & 0xFFu));
                const std::uint32_t w4 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.x >> 4u, (qh.y >> 0u) & 0xFFu));
                const std::uint32_t w5 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.y >> 4u, (qh.y >> 8u) & 0xFFu));
                const std::uint32_t w6 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.z >> 4u, (qh.y >> 16u) & 0xFFu));
                const std::uint32_t w7 = static_cast<std::uint32_t>(fast_cb::decodeQ6Word(ql.w >> 4u, (qh.y >> 24u) & 0xFFu));
                const std::uint32_t q8_boff = static_cast<std::uint32_t>(b) * 32u;
                const std::uint32_t mt_boff = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_base + sr * 2560u + q8_boff);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_base + sr * 640u + mt_boff);
                        int dlo = prefixSignedDot4SV(xq[0], w0, 0);
                        dlo = prefixSignedDot4SV(xq[1], w1, dlo);
                        dlo = prefixSignedDot4SV(xq[2], w2, dlo);
                        dlo = prefixSignedDot4SV(xq[3], w3, dlo);
                        int dhi = prefixSignedDot4SV(xq[4], w4, 0);
                        dhi = prefixSignedDot4SV(xq[5], w5, dhi);
                        dhi = prefixSignedDot4SV(xq[6], w6, dhi);
                        dhi = prefixSignedDot4SV(xq[7], w7, dhi);
                        const float mtx = __uint_as_float(xm[0]);
                        pacc[r] = device_fp32_contract::add(
                            pacc[r], device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, mtx));
                    }
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < n_parts_u; ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
#pragma unroll 1
                for (int bi = 0; bi < 4; bi += 2)
                {
                    ldB(bo0 + bi + 1, ql1, qh1, sw1); doB(bo0 + bi + 0, ql0, qh0, sw0, pacc);
                    ldB(bo0 + bi + 2, ql0, qh0, sw0); doB(bo0 + bi + 1, ql1, qh1, sw1, pacc);
                }
                if (bo0 + 5 < n_blk) ldB(bo0 + 5, ql1, qh1, sw1);
                doB(bo0 + 4, ql0, qh0, sw0, pacc);
                ql0 = ql1; qh0 = qh1; sw0 = sw1;
                emitPart(pi, pacc);
            }
        }
        else if constexpr (CB == 24 || CB == 4)
        {
            const std::uint8_t *const p_base = p_mat + static_cast<std::size_t>(lin_base) * 16u;
            const std::uint32_t p_step = n * 16u;
            const std::uint32_t s_bit = code_shift_u + lin_base * 6u;
            const std::uint8_t *const s_base = (CB == 24)
                ? (s_mat + static_cast<std::size_t>(s_bit >> 3u))
                : (s_mat + static_cast<std::size_t>(lin_base) * 2u);
            const std::uint32_t sc_shift = s_bit & 7u;
            const std::uint32_t s_step = (CB == 24) ? ((n * 6u) >> 3u) : (n * 2u);
            const std::uint8_t *const m_base =
                m_mat + static_cast<std::size_t>(static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;

            auto ldB = [&](int bo, uint4 &pv, std::uint32_t &sv) __attribute__((always_inline)) {
                const std::uint32_t uo = static_cast<std::uint32_t>(bo);
                pv = ldG64Nt4(p_base, uo * p_step);
                if constexpr (CB == 24)
                    sv = ldG64L1_32(s_base, uo * s_step);
                else
                    sv = static_cast<std::uint32_t>(ldG64L1_16(s_base, uo * s_step));
            };
            int cur_sb = sb_u0;
            std::uint16_t d_cur = (CB == 24) ? ldG64L1_16(m_base, 0u) : 0u;
            std::uint16_t d_nxt = (CB == 24 && sb_u0 + 1 <= sb_max) ? ldG64L1_16(m_base, m_step) : d_cur;
            uint4 p0{}, p1{}, p2{};
            std::uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
            ldB(0, p0, s0);
            if constexpr (Pipe == 3) { ldB(1, p1, s1); ldB(2, p2, s2); }
            float cur_d = (CB == 24) ? __half2float(__ushort_as_half(d_cur)) : 0.0f;

            auto doB = [&](int bo, const uint4 &pv, std::uint32_t sv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                float s_lo = 0.0f;
                if constexpr (CB == 24)
                {
                    const int sb = (b + sb_phase_i) >> 3;
                    if (sb != cur_sb)
                    {
                        cur_sb = sb;
                        const std::uint16_t dw = d_nxt;
                        if (sb + 1 <= sb_max)
                            d_nxt = ldG64L1_16(m_base, static_cast<std::uint32_t>(sb + 1 - sb_u0) * m_step);
                        cur_d = __half2float(__ushort_as_half(dw));
                    }
                    const std::uint32_t ls = (sv >> sc_shift) & 63u;
                    s_lo = device_fp32_contract::multiply(cur_d, static_cast<float>(static_cast<int>(ls) - 32));
                }
                else
                {
                    s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sv)));
                }
                std::uint32_t c03020100 = 0x03020100u;
                asm("" : "+v"(c03020100));
                auto decIQ4 = [&](std::uint32_t w, std::uint32_t &olo, std::uint32_t &ohi) __attribute__((always_inline)) {
                    constexpr std::uint32_t kL0 = 0xbfad9881u, kL1 = 0xf6eaddcfu;
                    constexpr std::uint32_t kL2 = 0x26190d01u, kL3 = 0x71594535u;
                    const std::uint32_t li = w & 0x07070707u;
                    const std::uint32_t lp0 = __builtin_amdgcn_perm(kL1, kL0, li);
                    const std::uint32_t lp1 = __builtin_amdgcn_perm(kL3, kL2, li);
                    std::uint32_t lsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(lsel) : "s"(0x04040404u), "v"(w >> 1u), "v"(c03020100));
                    olo = __builtin_amdgcn_perm(lp1, lp0, lsel);
                    const std::uint32_t hw = w >> 4u;
                    const std::uint32_t hi = hw & 0x07070707u;
                    const std::uint32_t hp0 = __builtin_amdgcn_perm(kL1, kL0, hi);
                    const std::uint32_t hp1 = __builtin_amdgcn_perm(kL3, kL2, hi);
                    std::uint32_t hsel;
                    __asm__("v_bfi_b32 %0, %1, %2, %3" : "=v"(hsel) : "s"(0x04040404u), "v"(hw >> 1u), "v"(c03020100));
                    ohi = __builtin_amdgcn_perm(hp1, hp0, hsel);
                };
                std::uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u, w5 = 0u, w6 = 0u, w7 = 0u;
                decIQ4(pv.x, w0, w4); decIQ4(pv.y, w1, w5); decIQ4(pv.z, w2, w6); decIQ4(pv.w, w3, w7);
                const std::uint32_t q8_boff = static_cast<std::uint32_t>(b) * 32u;
                const std::uint32_t mt_boff = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_base + sr * 2560u + q8_boff);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_base + sr * 640u + mt_boff);
                        int dv = prefixSignedDot4SV(xq[0], w0, 0);
                        dv = prefixSignedDot4SV(xq[1], w1, dv);
                        dv = prefixSignedDot4SV(xq[2], w2, dv);
                        dv = prefixSignedDot4SV(xq[3], w3, dv);
                        dv = prefixSignedDot4SV(xq[4], w4, dv);
                        dv = prefixSignedDot4SV(xq[5], w5, dv);
                        dv = prefixSignedDot4SV(xq[6], w6, dv);
                        dv = prefixSignedDot4SV(xq[7], w7, dv);
                        const float mtx = __uint_as_float(xm[0]);
                        pacc[r] = device_fp32_contract::add(
                            pacc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx));
                    }
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < n_parts_u; ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, s0, pacc); ldB(bo0 + 3, p0, s0);
                    doB(bo0 + 1, p1, s1, pacc); ldB(bo0 + 4, p1, s1);
                    doB(bo0 + 2, p2, s2, pacc); if (bo0 + 5 < n_blk) ldB(bo0 + 5, p2, s2);
                    doB(bo0 + 3, p0, s0, pacc); if (bo0 + 6 < n_blk) ldB(bo0 + 6, p0, s0);
                    doB(bo0 + 4, p1, s1, pacc); if (bo0 + 7 < n_blk) ldB(bo0 + 7, p1, s1);
                    const uint4 tp = p2; const std::uint32_t ts = s2;
                    p2 = p1; s2 = s1; p1 = p0; s1 = s0; p0 = tp; s0 = ts;
                }
                else
                {
#pragma unroll 1
                    for (int bi = 0; bi < 4; bi += 2)
                    {
                        ldB(bo0 + bi + 1, p1, s1); doB(bo0 + bi + 0, p0, s0, pacc);
                        ldB(bo0 + bi + 2, p0, s0); doB(bo0 + bi + 1, p1, s1, pacc);
                    }
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, s1);
                    doB(bo0 + 4, p0, s0, pacc);
                    p0 = p1; s0 = s1;
                }
                emitPart(pi, pacc);
            }
        }
        else if constexpr (CB == 12)
        {
            const std::uint8_t *const p_base = p_mat + static_cast<std::size_t>(lin_base) * 12u;
            const std::uint32_t p_step = n * 12u;
            const std::uint8_t *const m_base =
                m_mat + static_cast<std::size_t>(static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint4 &pv) __attribute__((always_inline)) {
                pv = ldG64A1_3(p_base, static_cast<std::uint32_t>(bo) * p_step);
            };
            int cur_sb = sb_u0;
            std::uint16_t d_cur = ldG64L1_16(m_base, 0u);
            std::uint16_t d_nxt = (sb_u0 + 1 <= sb_max) ? ldG64L1_16(m_base, m_step) : d_cur;
            uint4 p0{}, p1{}, p2{};
            ldB(0, p0);
            if constexpr (Pipe == 3) { ldB(1, p1); ldB(2, p2); }
            float cur_d = __half2float(__ushort_as_half(d_cur));
            auto doB = [&](int bo, const uint4 &pv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    const std::uint16_t dw = d_nxt;
                    if (sb + 1 <= sb_max)
                        d_nxt = ldG64L1_16(m_base, static_cast<std::uint32_t>(sb + 1 - sb_u0) * m_step);
                    cur_d = __half2float(__ushort_as_half(dw));
                }
                const std::uint32_t idx0 = pv.x, idx1 = pv.y, raw_signs = pv.z;
                const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<12u>(raw_signs);
                const std::uint32_t code = ((raw_signs & 0x80808080u) * 0x00204081u) >> 28u;
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code)), 0.5f);
                const float s_lo = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
                const std::uint32_t w0 = fast_cb::applySigns4NonZero(iq3_lds_grid[idx0 & 0xFFu], signs32 & 0x0Fu);
                const std::uint32_t w1 = fast_cb::applySigns4NonZero(iq3_lds_grid[(idx0 >> 8u) & 0xFFu], (signs32 >> 4u) & 0x0Fu);
                const std::uint32_t w2 = fast_cb::applySigns4NonZero(iq3_lds_grid[(idx0 >> 16u) & 0xFFu], (signs32 >> 8u) & 0x0Fu);
                const std::uint32_t w3 = fast_cb::applySigns4NonZero(iq3_lds_grid[(idx0 >> 24u) & 0xFFu], (signs32 >> 12u) & 0x0Fu);
                const std::uint32_t w4 = fast_cb::applySigns4NonZero(iq3_lds_grid[idx1 & 0xFFu], (signs32 >> 16u) & 0x0Fu);
                const std::uint32_t w5 = fast_cb::applySigns4NonZero(iq3_lds_grid[(idx1 >> 8u) & 0xFFu], (signs32 >> 20u) & 0x0Fu);
                const std::uint32_t w6 = fast_cb::applySigns4NonZero(iq3_lds_grid[(idx1 >> 16u) & 0xFFu], (signs32 >> 24u) & 0x0Fu);
                const std::uint32_t w7 = fast_cb::applySigns4NonZero(iq3_lds_grid[(idx1 >> 24u) & 0xFFu], (signs32 >> 28u) & 0x0Fu);
                const std::uint32_t q8_boff = static_cast<std::uint32_t>(b) * 32u;
                const std::uint32_t mt_boff = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_base + sr * 2560u + q8_boff);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_base + sr * 640u + mt_boff);
                        int dv = prefixSignedDot4SV(xq[0], w0, 0);
                        dv = prefixSignedDot4SV(xq[1], w1, dv);
                        dv = prefixSignedDot4SV(xq[2], w2, dv);
                        dv = prefixSignedDot4SV(xq[3], w3, dv);
                        dv = prefixSignedDot4SV(xq[4], w4, dv);
                        dv = prefixSignedDot4SV(xq[5], w5, dv);
                        dv = prefixSignedDot4SV(xq[6], w6, dv);
                        dv = prefixSignedDot4SV(xq[7], w7, dv);
                        const float mtx = __uint_as_float(xm[0]);
                        pacc[r] = device_fp32_contract::add(
                            pacc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx));
                    }
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < n_parts_u; ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, pacc); ldB(bo0 + 3, p0);
                    doB(bo0 + 1, p1, pacc); ldB(bo0 + 4, p1);
                    doB(bo0 + 2, p2, pacc); if (bo0 + 5 < n_blk) ldB(bo0 + 5, p2);
                    doB(bo0 + 3, p0, pacc); if (bo0 + 6 < n_blk) ldB(bo0 + 6, p0);
                    doB(bo0 + 4, p1, pacc); if (bo0 + 7 < n_blk) ldB(bo0 + 7, p1);
                    const uint4 tp = p2; p2 = p1; p1 = p0; p0 = tp;
                }
                else
                {
#pragma unroll 1
                    for (int bi = 0; bi < 4; bi += 2)
                    {
                        ldB(bo0 + bi + 1, p1); doB(bo0 + bi + 0, p0, pacc);
                        ldB(bo0 + bi + 2, p0); doB(bo0 + bi + 1, p1, pacc);
                    }
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1);
                    doB(bo0 + 4, p0, pacc);
                    p0 = p1;
                }
                emitPart(pi, pacc);
            }
        }
        else if constexpr (CB == 15)
        {
            const std::uint8_t *const p_base = p_mat + static_cast<std::size_t>(lin_base) * 8u;
            const std::uint32_t p_step = n * 8u;
            const std::uint8_t *const m_base =
                m_mat + static_cast<std::size_t>(static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint2 &pv) __attribute__((always_inline)) {
                pv = ldG64Nt2(p_base, static_cast<std::uint32_t>(bo) * p_step);
            };
            int cur_sb = sb_u0;
            std::uint16_t cur_db = ldG64L1_16(m_base, 0u);
            std::uint16_t nxt_db = (sb_u0 + 1 <= sb_max) ? ldG64L1_16(m_base, m_step) : cur_db;
            uint2 p0{}, p1{}, p2{};
            ldB(0, p0);
            if constexpr (Pipe == 3) { ldB(1, p1); ldB(2, p2); }
            bool cur_d_non_nan = (__ballot((cur_db & 0x7FFFu) > 0x7C00u) == 0ull);
            float cur_d = __half2float(__ushort_as_half(cur_db));
            auto doB = [&](int bo, const uint2 &pv, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    cur_db = nxt_db;
                    if (sb + 1 <= sb_max)
                        nxt_db = ldG64L1_16(m_base, static_cast<std::uint32_t>(sb + 1 - sb_u0) * m_step);
                    cur_d_non_nan = (__ballot((cur_db & 0x7FFFu) > 0x7C00u) == 0ull);
                    cur_d = __half2float(__ushort_as_half(cur_db));
                }
                const std::uint32_t idx_w = pv.x, raw_signs = pv.y;
                const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<15u>(raw_signs);
                const std::uint32_t code = fast_cb::fastCode4FromSigns(raw_signs);
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code)), 0.25f);
                const float s_lo = fast_cb::fastPreparedHalfScale(raw_sc, cur_d_non_nan);
                const std::uint64_t g0 = iq2_lds_grid[idx_w & 0xFFu];
                const std::uint64_t g1 = iq2_lds_grid[(idx_w >> 8u) & 0xFFu];
                const std::uint64_t g2 = iq2_lds_grid[(idx_w >> 16u) & 0xFFu];
                const std::uint64_t g3 = iq2_lds_grid[(idx_w >> 24u) & 0xFFu];
                const std::uint32_t w0 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu);
                const std::uint32_t w1 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu);
                const std::uint32_t w2 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu);
                const std::uint32_t w3 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu);
                const std::uint32_t w4 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu);
                const std::uint32_t w5 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu);
                const std::uint32_t w6 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu);
                const std::uint32_t w7 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu);
                const std::uint32_t q8_boff = static_cast<std::uint32_t>(b) * 32u;
                const std::uint32_t mt_boff = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_base + sr * 2560u + q8_boff);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_base + sr * 640u + mt_boff);
                        int dv = prefixSignedDot4SV(xq[0], w0, 0);
                        dv = prefixSignedDot4SV(xq[1], w1, dv);
                        dv = prefixSignedDot4SV(xq[2], w2, dv);
                        dv = prefixSignedDot4SV(xq[3], w3, dv);
                        dv = prefixSignedDot4SV(xq[4], w4, dv);
                        dv = prefixSignedDot4SV(xq[5], w5, dv);
                        dv = prefixSignedDot4SV(xq[6], w6, dv);
                        dv = prefixSignedDot4SV(xq[7], w7, dv);
                        const float mtx = __uint_as_float(xm[0]);
                        pacc[r] = device_fp32_contract::add(
                            pacc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mtx));
                    }
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < n_parts_u; ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
                if constexpr (Pipe == 3)
                {
                    doB(bo0 + 0, p0, pacc); ldB(bo0 + 3, p0);
                    doB(bo0 + 1, p1, pacc); ldB(bo0 + 4, p1);
                    doB(bo0 + 2, p2, pacc); if (bo0 + 5 < n_blk) ldB(bo0 + 5, p2);
                    doB(bo0 + 3, p0, pacc); if (bo0 + 6 < n_blk) ldB(bo0 + 6, p0);
                    doB(bo0 + 4, p1, pacc); if (bo0 + 7 < n_blk) ldB(bo0 + 7, p1);
                    const uint2 tp = p2; p2 = p1; p1 = p0; p0 = tp;
                }
                else
                {
#pragma unroll 1
                    for (int bi = 0; bi < 4; bi += 2)
                    {
                        ldB(bo0 + bi + 1, p1); doB(bo0 + bi + 0, p0, pacc);
                        ldB(bo0 + bi + 2, p0); doB(bo0 + bi + 1, p1, pacc);
                    }
                    if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1);
                    doB(bo0 + 4, p0, pacc);
                    p0 = p1;
                }
                emitPart(pi, pacc);
            }
        }
        else if constexpr (CB == 13 || CB == 14)
        {
            const std::uint8_t *const p_base = p_mat + static_cast<std::size_t>(lin_base) * 9u;
            const std::uint32_t p_step = n * 9u;
            const std::uint8_t *const s_base = s_mat + static_cast<std::size_t>(lin_base);
            const std::uint32_t s_step = n;
            const std::uint8_t *const m_base =
                m_mat + static_cast<std::size_t>(static_cast<std::uint32_t>(sb_u0) * n + col_u) * 2u;
            const std::uint32_t m_step = n * 2u;
            auto ldB = [&](int bo, uint2 &pv, std::uint32_t &b8, std::uint32_t &sc) __attribute__((always_inline)) {
                const std::uint32_t uo = static_cast<std::uint32_t>(bo);
                const std::uint32_t poff = uo * p_step;
                pv = ldG64A1_2(p_base, poff);
                b8 = ldG64L1_8(p_base + 8u, poff);
                if constexpr (CB == 13)
                    sc = ldG64L1_8(s_base, uo * s_step);
                else
                    sc = 0u;
            };
            int cur_sb = sb_u0;
            std::uint16_t cur_db = ldG64L1_16(m_base, 0u);
            std::uint16_t nxt_db = (sb_u0 + 1 <= sb_max) ? ldG64L1_16(m_base, m_step) : cur_db;
            uint2 p0{}, p1{};
            std::uint32_t b8_0 = 0u, b8_1 = 0u, sc0 = 0u, sc1 = 0u;
            ldB(0, p0, b8_0, sc0);
            bool cur_d_non_nan = (CB == 14) ? (__ballot((cur_db & 0x7FFFu) > 0x7C00u) == 0ull) : true;
            float cur_d = __half2float(__ushort_as_half(cur_db));
            auto doB = [&](int bo, const uint2 &pv, std::uint32_t b8, std::uint32_t sc, float (&pacc)[RMax]) __attribute__((always_inline)) {
                const int b = b_start + bo;
                const int sb = (b + sb_phase_i) >> 3;
                if (sb != cur_sb)
                {
                    cur_sb = sb;
                    cur_db = nxt_db;
                    if (sb + 1 <= sb_max)
                        nxt_db = ldG64L1_16(m_base, static_cast<std::uint32_t>(sb + 1 - sb_u0) * m_step);
                    if constexpr (CB == 14)
                        cur_d_non_nan = (__ballot((cur_db & 0x7FFFu) > 0x7C00u) == 0ull);
                    cur_d = __half2float(__ushort_as_half(cur_db));
                }
                const std::uint32_t idx_w = pv.x;
                const std::uint32_t qh_byte = pv.y & 0xFFu;
                const std::uint32_t raw_signs = (pv.y >> 8u) | (b8 << 24u);
                const std::uint32_t signs32 = (CB == 13)
                    ? raw_signs
                    : ::llaminar2::rocm_native_metadata::restoreSignParityWord<14u>(raw_signs);
                std::uint64_t g0, g1, g2, g3;
                if constexpr (CB == 13)
                {
                    g0 = iq2_lds_grid[(idx_w & 0xFFu) | ((qh_byte & 0x3u) << 8u)];
                    g1 = iq2_lds_grid[((idx_w >> 8u) & 0xFFu) | (((qh_byte >> 2u) & 0x3u) << 8u)];
                    g2 = iq2_lds_grid[((idx_w >> 16u) & 0xFFu) | (((qh_byte >> 4u) & 0x3u) << 8u)];
                    g3 = iq2_lds_grid[((idx_w >> 24u) & 0xFFu) | (((qh_byte >> 6u) & 0x3u) << 8u)];
                }
                else
                {
                    g0 = iq2_lds_grid[(idx_w & 0xFFu) | ((qh_byte & 0x1u) << 8u)];
                    g1 = iq2_lds_grid[((idx_w >> 8u) & 0xFFu) | (((qh_byte >> 1u) & 0x1u) << 8u)];
                    g2 = iq2_lds_grid[((idx_w >> 16u) & 0xFFu) | (((qh_byte >> 2u) & 0x1u) << 8u)];
                    g3 = iq2_lds_grid[((idx_w >> 24u) & 0xFFu) | (((qh_byte >> 3u) & 0x1u) << 8u)];
                }
                const std::uint32_t w0 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu);
                const std::uint32_t w1 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu);
                const std::uint32_t w2 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu);
                const std::uint32_t w3 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu);
                const std::uint32_t w4 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu);
                const std::uint32_t w5 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu);
                const std::uint32_t w6 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu);
                const std::uint32_t w7 = fast_cb::applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu);
                float s_lo = 0.0f, s_hi = 0.0f;
                if constexpr (CB == 13)
                {
                    s_lo = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(sc & 15u)), 0.25f);
                    s_hi = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>((sc >> 4u) & 15u)), 0.25f);
                }
                else
                {
                    const std::uint32_t code_lo = fast_cb::fastCode4FromSigns(raw_signs);
                    const std::uint32_t code_hi = (qh_byte >> 4u) & 15u;
                    const float raw_lo = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code_lo)), 0.25f);
                    const float raw_hi = device_fp32_contract::multiply(device_fp32_contract::multiply(cur_d, 0.5f + static_cast<float>(code_hi)), 0.25f);
                    s_lo = fast_cb::fastPreparedHalfScale(raw_lo, cur_d_non_nan);
                    s_hi = fast_cb::fastPreparedHalfScale(raw_hi, cur_d_non_nan);
                }
                const std::uint32_t q8_boff = static_cast<std::uint32_t>(b) * 32u;
                const std::uint32_t mt_boff = static_cast<std::uint32_t>(b) * 8u;
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                {
                    if (r < r_count)
                    {
                        const std::uint32_t sr = static_cast<std::uint32_t>(src_rows[r]);
                        const U8 xq = *reinterpret_cast<SmemU8>(s_q8_base + sr * 2560u + q8_boff);
                        const U2 xm = *reinterpret_cast<SmemU2>(s_mt_base + sr * 640u + mt_boff);
                        int dlo = prefixSignedDot4SV(xq[0], w0, 0);
                        dlo = prefixSignedDot4SV(xq[1], w1, dlo);
                        dlo = prefixSignedDot4SV(xq[2], w2, dlo);
                        dlo = prefixSignedDot4SV(xq[3], w3, dlo);
                        int dhi = prefixSignedDot4SV(xq[4], w4, 0);
                        dhi = prefixSignedDot4SV(xq[5], w5, dhi);
                        dhi = prefixSignedDot4SV(xq[6], w6, dhi);
                        dhi = prefixSignedDot4SV(xq[7], w7, dhi);
                        const float mtx = __uint_as_float(xm[0]);
                        pacc[r] = device_fp32_contract::add(
                            pacc[r], device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, mtx));
                    }
                }
            };
#pragma unroll 1
            for (int pi = 0; pi < n_parts_u; ++pi)
            {
                const int bo0 = pi * 5;
                float pacc[RMax]{};
#pragma unroll 1
                for (int bi = 0; bi < 4; bi += 2)
                {
                    ldB(bo0 + bi + 1, p1, b8_1, sc1); doB(bo0 + bi + 0, p0, b8_0, sc0, pacc);
                    ldB(bo0 + bi + 2, p0, b8_0, sc0); doB(bo0 + bi + 1, p1, b8_1, sc1, pacc);
                }
                if (bo0 + 5 < n_blk) ldB(bo0 + 5, p1, b8_1, sc1);
                doB(bo0 + 4, p0, b8_0, sc0, pacc);
                p0 = p1; b8_0 = b8_1; sc0 = sc1;
                emitPart(pi, pacc);
            }
        }

        if (store_parts_u && sub_u == 0)
        {
#pragma unroll
            for (int r = 0; r < RMax; ++r)
                if (r < r_count) tile_lds[r * row_stride_u + wlane] = lo_out[r];
        }
    }

    /**
     * @brief L1I-Compact 3-Tier Wave-Autonomous 32-Col Gate+Up Scalar-K$ P5 Engine (`0B` PRIV, `0` VS):
     *        - Tier 1 (`total_tiles <= gdim * 4`, 240 quads): 4-Wave K-Quarter (`20` blks/wave, `1` barrier, `0` atomics!)
     *        - Tier 2 (`total_tiles <= gdim * 8`, 480 pairs): 2-Wave K-Half (`40` blks/wave, `1` barrier, `0` atomics!)
     *        - Tier 3 (`total_tiles > gdim * 8`):             1-Wave Full-K (`80` blks/wave, `0` barriers, `0` LDS!)
     */
    template <int CB, typename ReadEidFn, typename ReadCntLaneFn, typename ReadSlotFn>
    __device__ __forceinline__ bool runP5Hybrid32ColScalarK1024(
        const DeviceMoEPlacementBankView &bank,
        int n_active,
        int Fr,
        int top_k,
        int bid,
        int gdim,
        int tid,
        std::uint32_t *p5_ctr,
        std::uint8_t *raw_lds,
        const std::int8_t *mixed_q8_g,
        const float2 *mixed_meta_g,
        const std::uint32_t *iq3_lds_in,
        const std::uint64_t *iq2_lds_in,
        std::int8_t *routed_q8,
        float2 *routed_meta,
        ReadEidFn readActEid,
        ReadCntLaneFn readActCntLane,
        ReadSlotFn readActSlot) noexcept
    {
        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
        const int wlane = tid & 63;
        const bool is_up = (wlane >= 32);
        const int cl = wlane & 31;
        const int fr_blocks = __builtin_amdgcn_readfirstlane(Fr >> 5);

        constexpr int kMultiRMax = (CB == 8) ? 4 : 3;
        constexpr int kPipeC1 = (CB == 8 || CB == 13 || CB == 14) ? 2 : 3;
        constexpr std::uint32_t kIQReserve = (CB == 13) ? 8192u : ((CB == 14) ? 4096u : ((CB == 15) ? 2048u : ((CB == 12) ? 1024u : 0u)));

        // Fast pre-check for `kQuadOnly`: count total chunks BEFORE clobbering `raw_lds` (`p5_mixed_q8`)!
        auto divR = [](int cnt) __attribute__((always_inline)) -> int {
            if constexpr (kMultiRMax == 4) return cnt >> 2;
            else if constexpr (kMultiRMax == 3) return (cnt * 43) >> 7;
            else return (cnt * 43) >> 8; // kMultiRMax == 6
        };
        const std::uint32_t *iq3_eff = reinterpret_cast<const std::uint32_t *>(raw_lds);
        const std::uint64_t *iq2_eff = reinterpret_cast<const std::uint64_t *>(raw_lds);
        if constexpr (CB == 12)
        {
            const std::uint32_t v = (tid < 256) ? iq3_lds_in[tid] : 0u;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 256) reinterpret_cast<std::uint32_t *>(raw_lds)[tid] = v;
        }
        else if constexpr (CB == 13)
        {
            const std::uint64_t v = iq2_lds_in[tid];
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            reinterpret_cast<std::uint64_t *>(raw_lds)[tid] = v;
        }
        else if constexpr (CB == 14)
        {
            const std::uint64_t v = (tid < 512) ? iq2_lds_in[tid] : 0ull;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 512) reinterpret_cast<std::uint64_t *>(raw_lds)[tid] = v;
        }
        else if constexpr (CB == 15)
        {
            const std::uint64_t v = (tid < 256) ? iq2_lds_in[tid] : 0ull;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < 256) reinterpret_cast<std::uint64_t *>(raw_lds)[tid] = v;
        }

        auto *ec_u = raw_lds + kIQReserve;                                          // [160]
        auto *ec_r0rc = raw_lds + kIQReserve + 160u;                                // [160] (r0 << 4) | rc
        auto *n_ec_lds = reinterpret_cast<std::uint32_t *>(raw_lds + kIQReserve + 320u);
        auto *grp_row_off = reinterpret_cast<std::uint32_t *>(raw_lds + kIQReserve + 384u); // [16]
        auto *fold_base = reinterpret_cast<float *>(raw_lds + kIQReserve + 448u);
        constexpr int kMaxFoldRowsQuad = static_cast<int>((64000u - kIQReserve - 448u) / (832u * 4u)); // 15..18
        constexpr int kMaxFoldRowsPair = static_cast<int>((64000u - kIQReserve - 448u) / (576u * 4u)); // 23..27

        if (wave == 0)
        {
            auto *tmp_off = reinterpret_cast<std::uint8_t *>(fold_base); // 576 B
            int totH = 0, totM = 0, tot1 = 0;
#pragma unroll 1
            for (int seg = 0; seg < 3; ++seg)
            {
                const int u = (seg << 6) + wlane;
                const int cnt = (u < n_active) ? readActCntLane(u) : 0;
                const int full = divR(cnt);
                const int rem = cnt - full * kMultiRMax;
                const int fH = full;
                const int fM = (rem >= 2) ? 1 : 0;
                const int f1 = (rem == 1) ? 1 : 0;
                int sH = fH, sM = fM, s1 = f1;
#pragma unroll
                for (int d = 1; d < 64; d <<= 1)
                {
                    const int uH = __shfl_up(sH, d, 64);
                    const int uM = __shfl_up(sM, d, 64);
                    const int u1 = __shfl_up(s1, d, 64);
                    if (wlane >= d) { sH += uH; sM += uM; s1 += u1; }
                }
                tmp_off[u] = static_cast<std::uint8_t>(totH + (sH - fH));
                tmp_off[192 + u] = static_cast<std::uint8_t>(totM + (sM - fM));
                tmp_off[384 + u] = static_cast<std::uint8_t>(tot1 + (s1 - f1));
                totH += __shfl(sH, 63, 64);
                totM += __shfl(sM, 63, 64);
                tot1 += __shfl(s1, 63, 64);
            }
#pragma unroll 1
            for (int seg = 0; seg < 3; ++seg)
            {
                const int u = (seg << 6) + wlane;
                if (u < n_active)
                {
                    const int cnt = readActCntLane(u);
                    const int full = divR(cnt);
                    const int rem = cnt - full * kMultiRMax;
                    const int oH = static_cast<int>(tmp_off[u]);
                    for (int k = 0; k < full; ++k)
                    {
                        const int idx = oH + k;
                        ec_u[idx] = static_cast<std::uint8_t>(u);
                        ec_r0rc[idx] = static_cast<std::uint8_t>(((k * kMultiRMax) << 4) | kMultiRMax);
                    }
                    const int r0_rem = full * kMultiRMax;
                    if (rem >= 2)
                    {
                        const int idx = totH + static_cast<int>(tmp_off[192 + u]);
                        ec_u[idx] = static_cast<std::uint8_t>(u);
                        ec_r0rc[idx] = static_cast<std::uint8_t>((r0_rem << 4) | rem);
                    }
                    else if (rem == 1)
                    {
                        const int idx = totH + totM + static_cast<int>(tmp_off[384 + u]);
                        ec_u[idx] = static_cast<std::uint8_t>(u);
                        ec_r0rc[idx] = static_cast<std::uint8_t>((r0_rem << 4) | 1);
                    }
                }
            }
            if (wlane == 0)
                *n_ec_lds = static_cast<std::uint32_t>(totH + totM + tot1);
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        const int n_ec = __builtin_amdgcn_readfirstlane(static_cast<int>(*n_ec_lds));
        const int total_tiles = n_ec * fr_blocks;
        const int quad_cap = gdim << 2; // 240 on MI50
        const int pair_cap = gdim << 3; // 480 on MI50

        // Select tier: 2 = 4-Wave Quad (`<= 240`), 1 = 2-Wave Pair (`<= 480`), 0 = 1-Wave Full-K (`> 480`)
        int tier = (total_tiles <= quad_cap) ? 2 : ((total_tiles <= pair_cap) ? 1 : 0);
        if (tier > 0)
        {
            const int n_grp = (tier == 2) ? 4 : 8;
            const int max_rows = (tier == 2) ? kMaxFoldRowsQuad : kMaxFoldRowsPair;
            const int last_g = (total_tiles - 1) / gdim;
            if (wave == 0 && wlane < n_grp)
            {
                const int g_bid = (wlane == last_g && (wlane & 1)) ? bid
                                : ((wlane & 1) ? (gdim - 1 - bid) : bid);
                const int tile = wlane * gdim + g_bid;
                int prc = 0;
                if (tile < total_tiles)
                {
                    const int ec = (fr_blocks == 5) ? (tile / 5) : (tile / fr_blocks);
                    prc = static_cast<int>(ec_r0rc[ec]) & 15;
                }
                int inc = prc;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1)
                {
                    const int up_v = __shfl_up(inc, d, 8);
                    if (wlane >= d) inc += up_v;
                }
                grp_row_off[wlane] = static_cast<std::uint32_t>(inc - prc);
                if (wlane == n_grp - 1) grp_row_off[8] = static_cast<std::uint32_t>(inc);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            const int cta_tot_rows = __builtin_amdgcn_readfirstlane(static_cast<int>(grp_row_off[8]));
            if (cta_tot_rows > max_rows)
                tier = 0;
        }

        // Unified core dispatcher (ONE call site for rc == 1 and ONE for rc >= 2 -> tiny `.text`!)
        auto execTile = [&](int rt_tile, int n_parts_u, int sub_u, bool store_parts_u, int row_stride_u,
                            float *tile_lds, int &blk_o, int &col_base_o, int &u_o, int &r0_o, int &rc_o) __attribute__((always_inline)) {
            const int ec = (fr_blocks == 5) ? (rt_tile / 5) : (rt_tile / fr_blocks);
            blk_o = rt_tile - ec * fr_blocks;
            col_base_o = blk_o << 5;
            u_o = __builtin_amdgcn_readfirstlane(static_cast<int>(ec_u[ec]));
            const int pk = __builtin_amdgcn_readfirstlane(static_cast<int>(ec_r0rc[ec]));
            r0_o = pk >> 4;
            rc_o = pk & 15;
            const int eid = readActEid(u_o);
            const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
            const auto up_g = fast_cb::hoistUniformPlanes(ed.gate, static_cast<std::uint32_t>(Fr));
            const auto up_u = fast_cb::hoistUniformPlanes(ed.up, static_cast<std::uint32_t>(Fr));

            if (rc_o == 1)
            {
                const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u_o, r0_o));
                int srows1[1] = {(top_k == 10) ? (sl / 10) : (sl / top_k)};
                float lo1[1]{};
                wave32ColGUScalarKCoreCompact<CB, 1, kPipeC1>(
                    is_up, wlane, n_parts_u, sub_u, store_parts_u, row_stride_u,
                    up_g, up_u,
                    col_base_o + cl, Fr, 1, srows1,
                    mixed_q8_g, mixed_meta_g, iq3_eff, iq2_eff, lo1, tile_lds);
                if (!store_parts_u)
                {
                    const float up_v = __shfl_xor(lo1[0], 32, 64);
                    if (!is_up)
                    {
                        const float sw = rocm::decode_equivalent::swigluValue(lo1[0], up_v);
                        const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + static_cast<std::size_t>(col_base_o + cl);
                        const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + static_cast<std::size_t>(blk_o);
                        quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                    }
                }
            }
            else
            {
                int srowsM[kMultiRMax]{};
#pragma unroll
                for (int r = 0; r < kMultiRMax; ++r)
                {
                    if (r < rc_o)
                    {
                        const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u_o, r0_o + r));
                        srowsM[r] = (top_k == 10) ? (sl / 10) : (sl / top_k);
                    }
                }
                float loM[kMultiRMax]{};
                wave32ColGUScalarKCoreCompact<CB, kMultiRMax, 2>(
                    is_up, wlane, n_parts_u, sub_u, store_parts_u, row_stride_u,
                    up_g, up_u,
                    col_base_o + cl, Fr, rc_o, srowsM,
                    mixed_q8_g, mixed_meta_g, iq3_eff, iq2_eff, loM, tile_lds);
                if (!store_parts_u)
                {
#pragma unroll
                    for (int r = 0; r < kMultiRMax; ++r)
                    {
                        if (r < rc_o)
                        {
                            const float up_v = __shfl_xor(loM[r], 32, 64);
                            if (!is_up)
                            {
                                const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u_o, r0_o + r));
                                const float sw = rocm::decode_equivalent::swigluValue(loM[r], up_v);
                                const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + static_cast<std::size_t>(col_base_o + cl);
                                const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + static_cast<std::size_t>(blk_o);
                                quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                            }
                        }
                    }
                }
            }
        };

        // Unified single-loop driver (ONE call site to `execTile` -> ZERO duplicated instantiations!)
        const bool is_split = (tier > 0);
        const int n_parts_u = (tier == 2) ? 4 : ((tier == 1) ? 8 : 16);
        const int row_stride_u = (tier == 2) ? 832 : 576;
        const int sub_u = (tier == 2) ? __builtin_amdgcn_readfirstlane(wave & 3)
                        : ((tier == 1) ? __builtin_amdgcn_readfirstlane(wave & 1) : 0);
        const int grp_id = (tier == 2) ? __builtin_amdgcn_readfirstlane(wave >> 2)
                         : ((tier == 1) ? __builtin_amdgcn_readfirstlane(wave >> 1) : wave);
        const int total_waves = gdim << 4;
        const bool has_dyn = (!is_split) && (total_tiles > total_waves);
        const int last_g = (is_split || total_tiles <= total_waves) ? ((total_tiles - 1) / gdim) : -1;
        const int g_bid = (grp_id == last_g && (grp_id & 1)) ? bid
                        : ((grp_id & 1) ? (gdim - 1 - bid) : bid);
        int rt_tile = grp_id * gdim + g_bid;
        if (rt_tile >= total_tiles)
            rt_tile = -1;

        float *my_tile_lds = is_split
            ? (fold_base + __builtin_amdgcn_readfirstlane(static_cast<int>(grp_row_off[grp_id])) * row_stride_u)
            : nullptr;

        int blk_s = 0, col_base_s = 0, u_s = 0, r0_s = 0, rc_s = 0;
        const bool split_active = is_split && (rt_tile >= 0);
#pragma unroll 1
        while (rt_tile >= 0)
        {
            execTile(rt_tile, n_parts_u, sub_u, is_split, row_stride_u, my_tile_lds,
                     blk_s, col_base_s, u_s, r0_s, rc_s);
            if (!has_dyn)
            {
                rt_tile = -1;
            }
            else
            {
                std::uint32_t nxt = 0u;
                if (wlane == 0)
                    nxt = atomicAdd(p5_ctr, 1u);
                const int nxt_u = static_cast<int>(__builtin_amdgcn_readfirstlane(nxt));
                rt_tile = (total_waves + nxt_u < total_tiles) ? (total_waves + nxt_u) : -1;
            }
        }

        if (is_split)
        {
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (split_active)
            {
                const int step_r = (tier == 2) ? 4 : 2;
                const int n_tail = (tier == 2) ? 12 : 8; // exact 4..15 (Quad) or 8..15 (Pair)
#pragma unroll 1
                for (int r = sub_u; r < rc_s; r += step_r)
                {
                    const float *rp = my_tile_lds + r * row_stride_u + wlane;
                    float v = rp[0];
#pragma unroll 1
                    for (int k = 1; k <= n_tail; k += 4)
                    {
                        float a0 = rp[(k + 0) << 6], a1 = rp[(k + 1) << 6];
                        float a2 = rp[(k + 2) << 6], a3 = rp[(k + 3) << 6];
                        asm volatile("" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3));
                        v = rocm_native_quantised_accumulate_rn(v, a0);
                        v = rocm_native_quantised_accumulate_rn(v, a1);
                        v = rocm_native_quantised_accumulate_rn(v, a2);
                        v = rocm_native_quantised_accumulate_rn(v, a3);
                    }
                    const float up_v = __shfl_xor(v, 32, 64);
                    if (!is_up)
                    {
                        const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u_s, r0_s + r));
                        const float sw = rocm::decode_equivalent::swigluValue(v, up_v);
                        const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + static_cast<std::size_t>(col_base_s + cl);
                        const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + static_cast<std::size_t>(blk_s);
                        quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                    }
                }
            }
        }
        return true;
    }
#endif

    template <int HcCB, int ShGuCB, int ShDnCB, int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNKernel(GroupedVerifierHCFFNInvocation inv)
    {
        static_assert(HcCB == 19 || HcCB == 4, "1024-thread fast HCFFN shards require Q8_0 or IQ4_NL HC prefix");
        static_assert(fast_cb::kHasFastPath<ShGuCB> && fast_cb::kHasFastPath<ShDnCB> &&
                      (fast_cb::kHasFastPath<RoutedGuCB> || RoutedGuCB == kMixedIQ2S_IQ2XXS) &&
                      fast_cb::kHasFastPath<RoutedDnCB>,
                      "1024-thread fast HCFFN shards require fast codebooks");

        __shared__ VerifierHCFFN1024Shared shared;
#if defined(__GFX9__)
        // Separate 1040 B AS3 LDS compact CSR ActiveDir (`[eid:320, cnt:160, off:160, slots:320, mask_all:64, n_act:4]`)
        // kept outside VerifierHCFFN1024Shared so Compact8 LDS stays 64,016 B byte-identical;
        // 64,016 + 1,040 = 65,056 B <= 65,536 B hardware LDS, preserved across both P5 and P6!
        static_assert(sizeof(VerifierHCFFN1024Shared) + 1040u <= 65536u,
                      "HCFFN1024 shared + lds_csr must fit in 64 KiB GFX9 LDS");
        __shared__ alignas(16) std::uint8_t lds_csr[1040];
#endif

        const int live = readLiveRows(inv.live_rows, inv.row_capacity);
        const int cap = __builtin_amdgcn_readfirstlane(inv.row_capacity);
        const int H = __builtin_amdgcn_readfirstlane(inv.hc.hidden);
        const int R = __builtin_amdgcn_readfirstlane(inv.hc.low_rank);
        const int E = __builtin_amdgcn_readfirstlane(inv.num_experts);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const int Fr = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int Fs = __builtin_amdgcn_readfirstlane(inv.shared_intermediate);
        const int tid = static_cast<int>(threadIdx.x);
        const int bid = static_cast<int>(blockIdx.x);
        const int gdim = static_cast<int>(gridDim.x);
        const unsigned grid_size = gridDim.x;

        // Validate live placement-epoch execution bank on all launches (even live == 0).
        const auto *rt = fast_cb::uniformPtr(reinterpret_cast<const DeviceMoELayerRuntimeView *>(inv.runtime_layer));
        const std::uint32_t exec_bank_idx = __builtin_amdgcn_readfirstlane(
            router_native::runtime_require_decode_execution_bank(rt));
        const DeviceMoEPlacementBankView *banks = fast_cb::uniformPtr(router_native::runtime_placement_banks(rt));
        if (!banks)
            __builtin_trap();
        const DeviceMoEPlacementBankView &bank = *fast_cb::uniformPtr(&banks[exec_bank_idx]);

        if (live == 0)
        {
            const std::size_t total = static_cast<std::size_t>(cap) * static_cast<std::size_t>(H);
            for (std::size_t idx = static_cast<std::size_t>(bid) * kThreads1024 + static_cast<std::size_t>(tid);
                 idx < total;
                 idx += static_cast<std::size_t>(gdim) * kThreads1024)
            {
                if (inv.routed_out) inv.routed_out[idx] = 0.0f;
                if (inv.shared_output) inv.shared_output[idx] = 0.0f;
                inv.combined_out[idx] = 0.0f;
            }
            return;
        }

        std::size_t hc_tail = 0;
        const VerifierHCScratch hc_sc = bindHCScratch(inv.scratch, cap, H, R, hc_tail);
        const HCFFN1024ScratchLayout sc{hc_sc, hc_tail, cap, H, E, top_k, Fr, Fs};
        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
        unsigned barrier_phase = 0u;

        // Phases 1..3: 60x1024 HC Prefix (Q8_0 or IQ4_NL; ZERO global mixed_q8!)
        if constexpr (HcCB == 19)
            executeVerifierHCPrefix1024Q8<false, true>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);
        else
            executeVerifierHCPrefix1024IQ4NL<false, true>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);

        // =====================================================================
        // Phase 4a: 1-Pass LDS `slc`-Only Router + Free-Wave (`12..15`) Overlapped
        //           `mixed_q8` & `SharedGateDot` (ZERO serial post-Router pass on H=2560!)
        // =====================================================================
        {
            const bool router_overlapped = computeRouterLogits1024(
                inv.router_weights, inv.hc.mixed_out, sc.routerLogits(),
                live, E, H, reinterpret_cast<float *>(shared.u.raw),
                inv.shared_gate_inp, sc.sharedGateVals(), sc.hc.mixed_q8, sc.hc.mixed_meta);

            if (__builtin_expect(!router_overlapped, 0))
            {
                const int h_bpr_q = __builtin_amdgcn_readfirstlane(H >> 5);
                const int total_h_blks = live * h_bpr_q;
                const int sg = tid >> 5;
                const int wl = tid & 31;
                const float *mixed_in = fast_cb::uniformPtr(inv.hc.mixed_out);
                for (int b = bid * 32 + sg; b < total_h_blks; b += gdim * 32)
                {
                    const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                    const float mv = __uint_as_float(fast_cb::loadG32<false>(mixed_in + eoff));
                    quantizeBlock32MoE1024(mv, sc.hc.mixed_q8, sc.hc.mixed_meta, eoff, static_cast<std::size_t>(b));
                }
                float *shared_gate_vals = sc.sharedGateVals();
                for (int row = bid; row < live; row += gdim)
                {
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const float *hx = fast_cb::uniformPtr(
                        inv.hc.mixed_out + static_cast<std::size_t>(row) * static_cast<std::size_t>(H));
                    const float *gw = fast_cb::uniformPtr(inv.shared_gate_inp);
                    float sum = 0.0f;
                    if (tid < 256)
                    {
                        if ((H & 3) == 0)
                        {
                            const int d4 = H >> 2;
                            const auto *x4 = reinterpret_cast<const float4 *>(hx);
                            const auto *g4 = reinterpret_cast<const float4 *>(gw);
                            for (int i = tid; i < d4; i += 256)
                            {
                                const float4 xv = x4[i];
                                const float4 gv = g4[i];
                                sum += xv.x * gv.x + xv.y * gv.y + xv.z * gv.z + xv.w * gv.w;
                            }
                        }
                        else
                        {
                            for (int i = tid; i < H; i += 256)
                                sum += hx[i] * gw[i];
                        }
                    }
#if defined(__GFX9__)
                    const int w = tid >> 6;
                    const int wl_s = tid & 63;
                    if (tid < 256)
                    {
                        sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
                        if (wl_s == 0) shared.u.prefix[w] = sum;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < 64)
                    {
                        float tot = (tid < 4) ? shared.u.prefix[tid] : 0.0f;
                        tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                        if (tid == 0)
                            shared_gate_vals[row] = 1.0f / (1.0f + expf(-tot));
                    }
#else
                    const int ww = tid / warpSize;
                    const int wlane = tid % warpSize;
                    if (tid < 256)
                    {
                        sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
                        if (wlane == 0) shared.u.prefix[ww] = sum;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < warpSize)
                    {
                        const int num_warps = (256 + warpSize - 1) / warpSize;
                        float tot = (tid < num_warps) ? shared.u.prefix[tid] : 0.0f;
                        tot = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(tot);
                        if (tid == 0)
                            shared_gate_vals[row] = 1.0f / (1.0f + expf(-tot));
                    }
#endif
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
        gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Prepare Persistent 64 KB AS3 LDS Layout for Phase 5 (100% ds_read, ZERO flat_load!)
        // Host admission guarantees `lds_fixed_bytes + 4096 <= kHCFFN1024ArenaBytes` for fast shards.
        // =====================================================================
        const int h_bpr = __builtin_amdgcn_readfirstlane(H >> 5);
        constexpr std::size_t kIQGridBytes =
            (RoutedGuCB == 12) ? (256u * sizeof(std::uint32_t)) :
            (RoutedGuCB == 13 || RoutedGuCB == kMixedIQ2S_IQ2XXS) ? (1024u * sizeof(std::uint64_t)) :
            (RoutedGuCB == 14) ? (512u * sizeof(std::uint64_t)) :
            (RoutedGuCB == 15) ? (256u * sizeof(std::uint64_t)) : 0u;
        const std::size_t mixed_q8_bytes = align64(static_cast<std::size_t>(live) * static_cast<std::size_t>(H));
        const std::size_t mixed_meta_bytes = align64(static_cast<std::size_t>(live) * static_cast<std::size_t>(h_bpr) * sizeof(float2));
        const std::size_t lds_fixed_bytes = mixed_q8_bytes + mixed_meta_bytes + align64(kIQGridBytes);
        if (__builtin_expect(lds_fixed_bytes + 4096u > kHCFFN1024ArenaBytes, 0))
            __builtin_trap();

        auto *p5_mixed_q8 = reinterpret_cast<std::int8_t *>(shared.u.raw);
        auto *p5_mixed_meta = reinterpret_cast<float2 *>(shared.u.raw + mixed_q8_bytes);
        const std::size_t iq_off = mixed_q8_bytes + mixed_meta_bytes;
        const std::size_t fold_off = lds_fixed_bytes;
        float *p5_fold = reinterpret_cast<float *>(shared.u.raw + fold_off);
        const std::size_t avail_fold_bytes = kHCFFN1024ArenaBytes - fold_off;
        const int fold_cap_rows = __builtin_amdgcn_readfirstlane(
            (avail_fold_bytes >= 32768u) ? 8 :
            ((avail_fold_bytes >= 16384u) ? 4 :
            ((avail_fold_bytes >= 8192u) ? 2 : 1)));
        const std::uint32_t *iq3_lds =
            (RoutedGuCB == 12) ? reinterpret_cast<const std::uint32_t *>(shared.u.raw + iq_off) : nullptr;
        const std::uint64_t *iq2_lds =
            (RoutedGuCB == 13 || RoutedGuCB == 14 || RoutedGuCB == 15 || RoutedGuCB == kMixedIQ2S_IQ2XXS)
                ? reinterpret_cast<const std::uint64_t *>(shared.u.raw + iq_off)
                : nullptr;

        auto stageMixedAndIQToLds = [&]() __attribute__((always_inline)) {
            // Pure 16B vectorized L2->LDS copy of pre-quantized mixed_q8 (20 KB) & mixed_meta (5 KB) = 0.5 us!
            const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
            auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
            const int q8_u4_cnt = (live * H) >> 4;
            for (int i = tid; i < q8_u4_cnt; i += kThreads1024)
                dst_q8_u4[i] = fast_cb::loadG4<false>(src_q8_u4 + i);
            const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
            auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
            const int meta_u4_cnt = (live * h_bpr) >> 1;
            for (int i = tid; i < meta_u4_cnt; i += kThreads1024)
                dst_meta_u4[i] = fast_cb::loadG4<false>(src_meta_u4 + i);
            if constexpr (RoutedGuCB == 12)
            {
                auto *dst = reinterpret_cast<std::uint32_t *>(shared.u.raw + iq_off);
                if (tid < 256)
                    dst[tid] = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + tid);
            }
            else if constexpr (RoutedGuCB == 13 || RoutedGuCB == kMixedIQ2S_IQ2XXS)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                dst[tid] = decoder.d_iq2s_grid[tid];
            }
            else if constexpr (RoutedGuCB == 14)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                if (tid < 512)
                    dst[tid] = decoder.d_iq2xs_grid[tid];
            }
            else if constexpr (RoutedGuCB == 15)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                if (tid < 256)
                    dst[tid] = decoder.d_iq2xxs_grid[tid];
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        };

        // =====================================================================
        // Phase 4bc + Overlapped 4-Col 40-CTA 1.00x-Weight Shared GU:
        //   - GFX9 canonical (`gdim>=56, E=512, top_k=10, Fs=160, H=2560, live<=16`):
        //       * CTAs 0..39: stageMixed + single-pass 1.000x-weight 16-row Shared GU (`acc[2]`).
        //       * CTAs (gdim-live)..(gdim-1): wave 0 zero-barrier exact 512-expert Top-K || waves 4..15 stageMixed.
        //       * Remaining CTAs: stageMixed. (ZERO CTA-0 post-barrier staging cliff!)
        //   - General / RDNA3: CTA 0 runs Top-K + 2-bucket ActiveDir; CTAs 1..gdim-1 run Shared GU.
        // =====================================================================
        const int fs_blocks = __builtin_amdgcn_readfirstlane(Fs >> 5);
        const int fs_quarters = __builtin_amdgcn_readfirstlane(Fs >> 2);
        const int sh_r_step = 8; // 4-col fold takes ONLY 4 KB <= avail_fold_bytes for ALL M = 1..16!
        const int sh_row_groups = __builtin_amdgcn_readfirstlane((live + sh_r_step - 1) / sh_r_step);
        const int sh_tiles = fs_quarters * sh_row_groups;
        std::int8_t *shared_q8 = sc.sharedQ8();
        float2 *shared_meta = sc.sharedMeta();
        float *shared_sw_tmp = sc.sharedRaw(); // unused until P6; holds live*Fs <= cap*H floats!
        if (__builtin_expect(Fs > H, 0))
            __builtin_trap();

        auto runShared4Tile = [&](int tile) __attribute__((always_inline)) {
            const int rg = tile / fs_quarters;
            const int qt = tile - rg * fs_quarters;
            const int col_base = qt << 2;
            const int r0 = rg * sh_r_step;
            const int rc = (live - r0 < sh_r_step) ? (live - r0) : sh_r_step;
            fusedSharedGateUp4Col1024<ShGuCB>(
                inv.shared_gate.quantised, inv.shared_up.quantised, inv.shared_gate.k_partitions,
                col_base, Fs, H, r0, rc, p5_mixed_q8, p5_mixed_meta,
                decoder, p5_fold, shared_sw_tmp, inv.shared_gate_scratch, inv.shared_up_scratch);
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        };

#if defined(__GFX9__)
        const bool sh_sb_ok = !fast_cb::kHasSuperblockLayout<ShGuCB> ||
            (((inv.shared_gate.quantised.metadata_layout & 0x80u) != 0u) &&
             ((inv.shared_up.quantised.metadata_layout & 0x80u) != 0u) &&
             (inv.shared_gate.k_partitions >= 10));
        const bool fast_p4bc =
            (gdim >= 56) && (E == 512) && (top_k == 10) && (Fs == 160) &&
            (H == 2560) && (live <= 16) && ((gdim - live) >= 40) && sh_sb_ok;
        auto *csr_eid = reinterpret_cast<std::uint16_t *>(lds_csr);              // [160] 320 B
        auto *csr_cnt = reinterpret_cast<std::uint8_t *>(lds_csr + 320u);        // [160] 160 B
        auto *csr_off = reinterpret_cast<std::uint8_t *>(lds_csr + 480u);        // [160] 160 B
        auto *csr_slots = reinterpret_cast<std::uint16_t *>(lds_csr + 640u);     // [160] 320 B
        auto *csr_mask_all = reinterpret_cast<std::uint32_t *>(lds_csr + 960u);  // [16]   64 B
        if (__builtin_expect(fast_p4bc, 1))
        {
            const int tk_base = gdim - live;
            bool p4bc_wrote = false;
            if (bid < 40)
            {
                p4bc_wrote = true;
                if (bid == 0 && tid == 0)
                {
                    *sc.phase5TileCounter() = 0u;
                    *sc.phase6TileCounter() = 0u;
                }
                stageMixedAndIQToLds();
                fusedSharedGateUp4Col16RowFast<ShGuCB>(
                    inv.shared_gate.quantised, inv.shared_up.quantised, inv.shared_gate.k_partitions,
                    bid << 2, Fs, H, live, p5_mixed_q8, p5_mixed_meta,
                    decoder, p5_fold, avail_fold_bytes >= 8192u,
                    shared_sw_tmp, inv.shared_gate_scratch, inv.shared_up_scratch);
            }
            else if (bid >= tk_base)
            {
                p4bc_wrote = true;
                const int wave_p4 = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int my_row = bid - tk_base;
                if (wave_p4 == 0)
                {
                    const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
                    selectExact512Wave1PerRow(
                        sc.routerLogits() + static_cast<std::size_t>(my_row) * 512u,
                        my_row, 10, inv.norm_topk_prob, local_mask_ptr,
                        inv.routing_indices_out, inv.routing_weights_out,
                        sc.slotExpertId(), sc.slotWeight(), sc.slotIsLocal(),
                        reinterpret_cast<std::uint32_t *>(p5_fold),
                        reinterpret_cast<std::uint16_t *>(p5_fold + 64));
                }
                else if (wave_p4 >= 4)
                {
                    const int t768 = tid - 256;
                    const auto *src_q8_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_q8));
                    auto *dst_q8_u4 = reinterpret_cast<uint4 *>(p5_mixed_q8);
                    const int q8_u4_cnt = live * 160;
                    for (int i = t768; i < q8_u4_cnt; i += 768)
                        dst_q8_u4[i] = fast_cb::loadG4<false>(src_q8_u4 + i);
                    const auto *src_meta_u4 = reinterpret_cast<const uint4 *>(fast_cb::uniformPtr(sc.hc.mixed_meta));
                    auto *dst_meta_u4 = reinterpret_cast<uint4 *>(p5_mixed_meta);
                    const int meta_u4_cnt = live * 40;
                    if (t768 < meta_u4_cnt)
                        dst_meta_u4[t768] = fast_cb::loadG4<false>(src_meta_u4 + t768);
                    if constexpr (RoutedGuCB == 12)
                    {
                        auto *dst = reinterpret_cast<std::uint32_t *>(shared.u.raw + iq_off);
                        if (t768 < 256)
                            dst[t768] = fast_cb::loadG32<false>(decoder.d_iq3xxs_grid + t768);
                    }
                    else if constexpr (RoutedGuCB == 13 || RoutedGuCB == kMixedIQ2S_IQ2XXS)
                    {
                        auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                        for (int i = t768; i < 1024; i += 768)
                            dst[i] = decoder.d_iq2s_grid[i];
                    }
                    else if constexpr (RoutedGuCB == 14)
                    {
                        auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                        if (t768 < 512)
                            dst[t768] = decoder.d_iq2xs_grid[t768];
                    }
                    else if constexpr (RoutedGuCB == 15)
                    {
                        auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                        if (t768 < 256)
                            dst[t768] = decoder.d_iq2xxs_grid[t768];
                    }
                }
            }
            else
            {
                stageMixedAndIQToLds();
            }
            gridBarrier1024<false>(sc.hc.bar, grid_size, barrier_phase, p4bc_wrote);
        }
        else
#endif
        {
        if (bid == 0)
        {
            const float *router_logits = sc.routerLogits();
            std::int32_t *g_slot_eid = sc.slotExpertId();
            float *g_slot_wt = sc.slotWeight();
            std::uint8_t *g_slot_loc = sc.slotIsLocal();

            // Pre-clear 16-word bitmasks BEFORE Top-K so Top-K's single workgroupJoin publishes them (saves 1 barrier!).
            if (tid < 16)
            {
                shared.u.dir.mask_all[tid] = 0u;
                shared.u.dir.mask[tid] = 0u;
                shared.u.dir.mask_heavy[tid] = 0u;
            }

#if defined(__GFX9__)
            if (__builtin_expect(E == 512 && top_k >= 1 && top_k <= 16, 1))
            {
                const int row = tid >> 6; // 0..15 (1 wave64 per row -> ALL live <= 16 rows in parallel!)
                if (row < live)
                {
                    constexpr std::size_t kRowPBase = (sizeof(shared.u.dir) + 63u) & ~std::size_t{63u};
                    static_assert(kRowPBase + 16u * 512u * sizeof(float) <= kHCFFN1024ArenaBytes,
                                  "Per-row Top-K LDS table must fit disjointly past shared.u.dir for M<=16");
                    float *lds_row_p = reinterpret_cast<float *>(shared.u.raw + kRowPBase) + row * 512;
                    selectExact512Wave1PerRow(
                        router_logits + static_cast<std::size_t>(row) * 512u,
                        row, top_k, inv.norm_topk_prob, rt, bank,
                        inv.routing_indices_out, inv.routing_weights_out,
                        g_slot_eid, g_slot_wt, g_slot_loc,
                        shared.u.dir.slot_eid, shared.u.dir.slot_loc, lds_row_p);
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            else
#endif
            {
                for (int row = 0; row < live; ++row)
                {
                    selectExactPortable1024(
                        router_logits + static_cast<std::size_t>(row) * static_cast<std::size_t>(E),
                        row, E, top_k, inv.norm_topk_prob, rt, bank, shared,
                        inv.routing_indices_out, inv.routing_weights_out,
                        g_slot_eid, g_slot_wt, g_slot_loc);
                }
            }

            const int total_slots = live * top_k;
            std::int32_t *g_act_eid = sc.activeExpertIds();
            std::int32_t *g_act_cnt = sc.activeSlotCounts();
            std::int16_t *g_act_slots = sc.activeSlots();
            const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);

            if (tid < total_slots)
            {
                const int eid = shared.u.dir.slot_eid[tid];
                const std::uint32_t bit = 1u << (eid & 31);
                atomicOr(&shared.u.dir.mask_all[eid >> 5], bit);
                const std::uint8_t is_loc = (local_mask_ptr[eid] != 0u) ? std::uint8_t{1} : std::uint8_t{0};
                g_slot_loc[tid] = is_loc;
                shared.u.dir.slot_loc[tid] = is_loc;
                if (is_loc)
                {
                    const std::uint32_t old = atomicOr(&shared.u.dir.mask[eid >> 5], bit);
                    if (old & bit)
                        atomicOr(&shared.u.dir.mask_heavy[eid >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < 16)
                reinterpret_cast<std::uint32_t *>(sc.routerLogits())[tid] = shared.u.dir.mask_all[tid];

            if (tid < 16)
            {
                const std::uint32_t mh = shared.u.dir.mask_heavy[tid];
                const std::uint32_t ms = shared.u.dir.mask[tid] & ~mh;
                const std::uint32_t ch = __popc(mh);
                const std::uint32_t cs = __popc(ms);
                std::uint32_t inc_h = ch;
                std::uint32_t inc_s = cs;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t up_h = __shfl_up(inc_h, d, 16);
                    const std::uint32_t up_s = __shfl_up(inc_s, d, 16);
                    if (tid >= d) { inc_h += up_h; inc_s += up_s; }
                }
                const std::uint32_t n_heavy = __shfl(inc_h, 15, 16);
                shared.u.dir.word_off_heavy[tid] = inc_h - ch;
                shared.u.dir.word_off_single[tid] = n_heavy + (inc_s - cs);
                if (tid == 15) shared.u.dir.n_active = static_cast<int>(n_heavy + inc_s);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < E)
            {
                const int w_idx = tid >> 5;
                const std::uint32_t mh = shared.u.dir.mask_heavy[w_idx];
                const std::uint32_t ms = shared.u.dir.mask[w_idx] & ~mh;
                const int bit = tid & 31;
                const std::uint32_t below_mask = (1u << bit) - 1u;
                if ((mh >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.dir.word_off_heavy[w_idx]) + __popc(mh & below_mask);
                    shared.u.dir.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    shared.u.dir.act_cnt[b] = 0u;
                }
                else if ((ms >> bit) & 1u)
                {
                    const int b = static_cast<int>(shared.u.dir.word_off_single[w_idx]) + __popc(ms & below_mask);
                    shared.u.dir.expert_to_bucket[tid] = static_cast<std::int16_t>(b);
                    g_act_eid[b] = tid;
                    shared.u.dir.act_cnt[b] = 0u;
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots && shared.u.dir.slot_loc[tid])
            {
                const int b = static_cast<int>(shared.u.dir.expert_to_bucket[shared.u.dir.slot_eid[tid]]);
                const std::uint32_t pos = atomicAdd(&shared.u.dir.act_cnt[b], 1u);
                g_act_slots[b * cap + static_cast<int>(pos)] = static_cast<std::int16_t>(tid);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const int na = shared.u.dir.n_active;
            if (tid < na)
                g_act_cnt[tid] = static_cast<std::int32_t>(shared.u.dir.act_cnt[tid]);
            if (tid == 0)
            {
                *sc.numActiveExperts() = static_cast<std::uint32_t>(na);
                *sc.phase5TileCounter() = 0u;
                *sc.phase6TileCounter() = 0u;
            }
            if (__builtin_expect(gdim == 1, 0))
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        if (bid > 0 || gdim == 1)
        {
            stageMixedAndIQToLds();
            const int sh_gdim = (gdim > 1) ? (gdim - 1) : 1;
            const int sh_start = (gdim > 1) ? (bid - 1) : 0;
#pragma unroll 1
            for (int tile = sh_start; tile < sh_tiles; tile += sh_gdim)
                runShared4Tile(tile);
        }
        gridBarrier1024<false>(sc.hc.bar, grid_size, barrier_phase, (bid == 0) || ((bid - 1) < sh_tiles));
        }

        const auto *scratch_origin = fast_cb::uniformPtr(static_cast<const std::uint8_t *>(inv.scratch));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const auto r_scratch = fast_cb::makeSlcBufferRsrc(scratch_origin);
#endif
        auto scLoad32 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint32_t {
            const std::uint32_t boff =
                static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + (idx << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            return fast_cb::loadBufL1D32(r_scratch, boff);
#else
            return fast_cb::loadG32<false>(scratch_origin + boff);
#endif
        };
        auto scLoad16 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint16_t {
            const std::uint32_t boff =
                static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + (idx << 1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            return fast_cb::loadBufL1D16(r_scratch, boff);
#else
            return fast_cb::loadG16<false>(scratch_origin + boff);
#endif
        };
        auto scLoad8 = [&](const void *ptr, std::uint32_t idx) __attribute__((always_inline)) -> std::uint8_t {
            const std::uint32_t boff =
                static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(ptr) - scratch_origin) + idx;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            return fast_cb::loadBufL1D8(r_scratch, boff);
#else
            return *reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(scratch_origin + boff));
#endif
        };

        int n_active = 0;
#if defined(__GFX9__)
        if (__builtin_expect(fast_p4bc, 1))
        {
            // All 60 CTAs already have `mixed_q8 + mixed_meta + IQ` staged in LDS!
            // Parallel 5-barrier deterministic 3-bucket LPT CSR ActiveDir (`cnt >= 5`, `2..4`, `1`)
            // in `lds_csr[1040]` using `1,792 B <= 4,096 B` of `p5_fold` (fits ALL codebooks incl. IQ2_S!),
            // overlapping `shared_q8` quant (`bid < 3`) and `selectMoEIntermediateShardRow` (`tid 512..575`).
            auto *tb = reinterpret_cast<std::uint8_t *>(p5_fold);
            auto *cnt32 = reinterpret_cast<std::uint32_t *>(tb);              // [256] 1,024 B (2 x 16-bit row masks/word)
            auto *m_all = reinterpret_cast<std::uint32_t *>(tb + 1024u);      // [16]
            auto *m_any = reinterpret_cast<std::uint32_t *>(tb + 1088u);      // [16]
            auto *m_2p = reinterpret_cast<std::uint32_t *>(tb + 1152u);       // [16] cnt >= 2
            auto *m_5p = reinterpret_cast<std::uint32_t *>(tb + 1216u);       // [16] cnt >= 5
            auto *off_5p = reinterpret_cast<std::uint32_t *>(tb + 1280u);     // [16]
            auto *off_24 = reinterpret_cast<std::uint32_t *>(tb + 1344u);     // [16]
            auto *off_1 = reinterpret_cast<std::uint32_t *>(tb + 1408u);      // [16]
            auto *s_pack = reinterpret_cast<std::uint16_t *>(tb + 1472u);     // [160] 320 B: (sl<<15)|se
            auto *csr_n_act = reinterpret_cast<std::uint32_t *>(lds_csr + 1024u);
            const int total_slots = live * 10;

            if (tid < 256)
                cnt32[tid] = 0u;
            if (tid < 16)
            {
                m_all[tid] = 0u; m_any[tid] = 0u; m_2p[tid] = 0u; m_5p[tid] = 0u;
            }
            int se_l = 0;
            std::uint8_t sl_l = 0u;
            if (tid < total_slots)
            {
                se_l = static_cast<int>(scLoad32(sc.slotExpertId(), static_cast<std::uint32_t>(tid)));
                sl_l = scLoad8(sc.slotIsLocal(), static_cast<std::uint32_t>(tid));
            }
            if (bid < 3)
            {
                const int sh_q8_blks = live * 5;
                const int sb_idx = bid * 32 + (tid >> 5);
                if (sb_idx < sh_q8_blks)
                {
                    const std::size_t eoff =
                        static_cast<std::size_t>(sb_idx) * 32u + static_cast<std::size_t>(tid & 31);
                    quantizeBlock32MoE1024(
                        __uint_as_float(fast_cb::loadG32<false>(shared_sw_tmp + eoff)),
                        shared_q8, shared_meta, eoff, static_cast<std::size_t>(sb_idx));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots)
            {
                s_pack[tid] = static_cast<std::uint16_t>((se_l & 0x7FFF) | ((sl_l != 0u) ? 0x8000 : 0));
                const std::uint32_t bit = 1u << (se_l & 31);
                atomicOr(&m_all[se_l >> 5], bit);
                if (sl_l != 0u)
                {
                    const int r = (tid * 6554) >> 16; // exact tid / 10 for tid < 160
                    const int sh = (se_l & 1) << 4;
                    const std::uint32_t prev_w = atomicOr(&cnt32[se_l >> 1], 1u << (sh + r));
                    const int prev_c = __popc((prev_w >> sh) & 0xFFFFu);
                    if (prev_c == 0) atomicOr(&m_any[se_l >> 5], bit);
                    else if (prev_c == 1) atomicOr(&m_2p[se_l >> 5], bit);
                    else if (prev_c == 4) atomicOr(&m_5p[se_l >> 5], bit);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < 16)
            {
                csr_mask_all[tid] = m_all[tid];
                const std::uint32_t w5 = m_5p[tid];
                const std::uint32_t w24 = m_2p[tid] & ~w5;
                const std::uint32_t w1 = m_any[tid] & ~m_2p[tid];
                const std::uint32_t c5 = __popc(w5), c24 = __popc(w24), c1 = __popc(w1);
                std::uint32_t s5 = c5, s24 = c24, s1 = c1;
#pragma unroll
                for (int d = 1; d < 16; d <<= 1)
                {
                    const std::uint32_t u5 = __shfl_up(s5, d, 16);
                    const std::uint32_t u24 = __shfl_up(s24, d, 16);
                    const std::uint32_t u1 = __shfl_up(s1, d, 16);
                    if (tid >= d) { s5 += u5; s24 += u24; s1 += u1; }
                }
                const std::uint32_t n5 = __shfl(s5, 15, 16);
                const std::uint32_t n24 = __shfl(s24, 15, 16);
                off_5p[tid] = s5 - c5;
                off_24[tid] = n5 + (s24 - c24);
                off_1[tid] = n5 + n24 + (s1 - c1);
                if (tid == 15) *csr_n_act = n5 + n24 + s1;
            }
            else if (tid >= 512 && tid < 576)
            {
                const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                const int participant_id = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
#pragma unroll 1
                for (int eid_v = bid + (tid - 512) * gdim; eid_v < 512; eid_v += 64 * gdim)
                {
                    if ((m_all[eid_v >> 5] >> (eid_v & 31)) & 1u)
                    {
                        const auto sel = selectMoEIntermediateShardRow(binding, bank, eid_v, participant_id);
                        const bool expect_loc = (local_mask_ptr[eid_v] != 0u);
                        if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                            (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                            __builtin_trap();
                    }
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            n_active = __builtin_amdgcn_readfirstlane(static_cast<int>(*csr_n_act));
            auto bucketOf = [&](int e) __attribute__((always_inline)) -> int {
                const int wi = e >> 5;
                const int bit = e & 31;
                const std::uint32_t bm = (1u << bit) - 1u;
                const std::uint32_t w5 = m_5p[wi];
                if ((w5 >> bit) & 1u)
                    return static_cast<int>(off_5p[wi]) + __popc(w5 & bm);
                const std::uint32_t w24 = m_2p[wi] & ~w5;
                if ((w24 >> bit) & 1u)
                    return static_cast<int>(off_24[wi]) + __popc(w24 & bm);
                return static_cast<int>(off_1[wi]) + __popc((m_any[wi] & ~m_2p[wi]) & bm);
            };

            if (tid < 512)
            {
                const std::uint32_t rm = (cnt32[tid >> 1] >> ((tid & 1) << 4)) & 0xFFFFu;
                if (rm != 0u)
                {
                    const int b = bucketOf(tid);
                    csr_eid[b] = static_cast<std::uint16_t>(tid);
                    csr_cnt[b] = static_cast<std::uint8_t>(__popc(rm));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < 64)
            {
                int carry = 0;
#pragma unroll 1
                for (int base = 0; base < n_active; base += 64)
                {
                    const int idx = base + tid;
                    const int cv = (idx < n_active) ? static_cast<int>(csr_cnt[idx]) : 0;
                    int inc = cv;
#pragma unroll
                    for (int d = 1; d < 64; d <<= 1)
                    {
                        const int up_v = __shfl_up(inc, d, 64);
                        if (tid >= d) inc += up_v;
                    }
                    if (idx < n_active) csr_off[idx] = static_cast<std::uint8_t>(carry + (inc - cv));
                    carry += __shfl(inc, 63, 64);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            if (tid < total_slots)
            {
                const std::uint16_t pk = s_pack[tid];
                if ((pk & 0x8000u) != 0u)
                {
                    const int se = static_cast<int>(pk & 0x7FFFu);
                    const int b = bucketOf(se);
                    const int r = (tid * 6554) >> 16;
                    const std::uint32_t rm = (cnt32[se >> 1] >> ((se & 1) << 4)) & 0xFFFFu;
                    const int pos = __popc(rm & ((1u << r) - 1u));
                    csr_slots[static_cast<int>(csr_off[b]) + pos] = static_cast<std::uint16_t>(tid);
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        else
#endif
        {
            const auto *g_mask_all = fast_cb::uniformPtr(reinterpret_cast<const std::uint32_t *>(sc.routerLogits()));
            if (tid < 64)
            {
                const auto &binding = *fast_cb::uniformPtr(&rt->intermediate_shard);
                const int participant_id = __builtin_amdgcn_readfirstlane(
                    static_cast<int>(*fast_cb::uniformPtr(&rt->participant_id)));
                const std::uint8_t *local_mask_ptr = fast_cb::uniformPtr(bank.local_compute_mask);
                for (int eid = bid + tid * gdim; eid < E; eid += 64 * gdim)
                {
                    const std::uint32_t mw = scLoad32(g_mask_all, static_cast<std::uint32_t>(eid >> 5));
                    if ((mw >> (eid & 31)) & 1u)
                    {
                        const auto sel = selectMoEIntermediateShardRow(binding, bank, eid, participant_id);
                        const bool expect_loc = (local_mask_ptr[eid] != 0u);
                        if (sel.disposition == MoEIntermediateShardRowDisposition::Invalid ||
                            (sel.disposition == MoEIntermediateShardRowDisposition::Local) != expect_loc)
                            __builtin_trap();
                    }
                }
            }
            const int sh_q8_blks = live * fs_blocks;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            if (bid == 0)
            {
                if (__builtin_expect(gdim > 1, 1))
                {
                    stageMixedAndIQToLds();
                }
                else
                {
                    for (int b = sg; b < sh_q8_blks; b += 32)
                    {
                        const std::size_t eoff = static_cast<std::size_t>(b) * 32u + static_cast<std::size_t>(wl);
                        const float sw = __uint_as_float(fast_cb::loadG32<false>(shared_sw_tmp + eoff));
                        quantizeBlock32MoE1024(sw, shared_q8, shared_meta, eoff, static_cast<std::size_t>(b));
                    }
                }
            }
            else
            {
                const int b = (bid - 1) * 32 + sg;
                if (b < sh_q8_blks)
                {
                    for (int bi = b; bi < sh_q8_blks; bi += (gdim - 1) * 32)
                    {
                        const std::size_t eoff = static_cast<std::size_t>(bi) * 32u + static_cast<std::size_t>(wl);
                        const float sw = __uint_as_float(fast_cb::loadG32<false>(shared_sw_tmp + eoff));
                        quantizeBlock32MoE1024(sw, shared_q8, shared_meta, eoff, static_cast<std::size_t>(bi));
                    }
                }
            }
            n_active = static_cast<int>(__builtin_amdgcn_readfirstlane(
                scLoad32(fast_cb::uniformPtr(sc.numActiveExperts()), 0u)));
        }

        const std::int32_t *g_act_eid_ptr = fast_cb::uniformPtr(sc.activeExpertIds());
        const std::int32_t *g_act_cnt_ptr = fast_cb::uniformPtr(sc.activeSlotCounts());
        const std::int16_t *g_act_slots_ptr = fast_cb::uniformPtr(sc.activeSlots());
        auto readActEid = [&](int u) __attribute__((always_inline)) -> int {
#if defined(__GFX9__)
            if (__builtin_expect(fast_p4bc, 1))
                return __builtin_amdgcn_readfirstlane(static_cast<int>(csr_eid[u]));
#endif
            return static_cast<int>(__builtin_amdgcn_readfirstlane(
                scLoad32(g_act_eid_ptr, static_cast<std::uint32_t>(u))));
        };
        auto readActCnt = [&](int u) __attribute__((always_inline)) -> int {
#if defined(__GFX9__)
            if (__builtin_expect(fast_p4bc, 1))
                return __builtin_amdgcn_readfirstlane(static_cast<int>(csr_cnt[u]));
#endif
            return static_cast<int>(__builtin_amdgcn_readfirstlane(
                scLoad32(g_act_cnt_ptr, static_cast<std::uint32_t>(u))));
        };
        auto readActSlot = [&](int u, int ri) __attribute__((always_inline)) -> int {
#if defined(__GFX9__)
            if (__builtin_expect(fast_p4bc, 1))
                return static_cast<int>(csr_slots[static_cast<int>(csr_off[u]) + ri]);
#endif
            return static_cast<int>(static_cast<std::int16_t>(
                scLoad16(g_act_slots_ptr, static_cast<std::uint32_t>(u * cap + ri))));
        };

        // =====================================================================
        // Phase 5: 1-Pass 1024-Thread (`32 cols x 16 K-parts x 2 mats`) Persistent-LDS Routed GU!
        //   - GFX9: `RMax = 8` (`NoD8 Pipe = 2`, 0 row-splits up to `c <= 8`!), `Pipe = 5` burst on `c == 1`,
        //     double-buffered `fold[2]` (`1` barrier/tile on consecutive `c == 1`!), overlapped `atomicAdd`
        //     inside the final fold barrier (0 extra `claimNextTile` barriers!), AS3 `lds_csr` ActiveDir!
        // =====================================================================
        {
            std::int8_t *routed_q8 = sc.routedQ8();
            float2 *routed_meta = sc.routedMeta();
            const int fr_blocks = __builtin_amdgcn_readfirstlane(Fr >> 5);
            const int routed_tiles = n_active * fr_blocks;
            std::uint32_t *p5_ctr = sc.phase5TileCounter();
            bool used_hybrid32_p5 = false;
#if defined(__GFX9__)
            constexpr bool kHasHybrid32P5 =
                (RoutedGuCB == 5 || RoutedGuCB == 8 || RoutedGuCB == 24 || RoutedGuCB == 4 ||
                 RoutedGuCB == 12 || RoutedGuCB == 13 || RoutedGuCB == 14 || RoutedGuCB == 15);
#else
            constexpr bool kHasHybrid32P5 = false;
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (kHasHybrid32P5)
            {
                if (__builtin_expect(
                        n_active > 0 && n_active <= 160 && H == 2560 && (Fr & 31) == 0 && Fr > 0 &&
                        inv.routed_gate_k_partitions == 16 && live <= 16 && top_k <= 10, 1))
                {
                    bool sb_layout_ok = true;
                    if constexpr (RoutedGuCB != 4)
                    {
                        if (tid == 0) shared.dyn_tile = 1u;
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (tid < n_active)
                        {
                            const int eid_chk = fast_p4bc
                                ? static_cast<int>(csr_eid[tid])
                                : static_cast<int>(scLoad32(g_act_eid_ptr, static_cast<std::uint32_t>(tid)));
                            const auto &ex = bank.experts[eid_chk];
                            const bool ok =
                                ((ex.gate.metadata_layout & 0x80u) != 0u) && ((ex.up.metadata_layout & 0x80u) != 0u);
                            if (!ok) atomicAnd(&shared.dyn_tile, 0u);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        sb_layout_ok = (__builtin_amdgcn_readfirstlane(shared.dyn_tile) != 0u);
                    }
                    if (__builtin_expect(sb_layout_ok, 1))
                    {
                        auto readActCntLane = [&](int u) __attribute__((always_inline)) -> int {
                            if (__builtin_expect(fast_p4bc, 1))
                                return static_cast<int>(csr_cnt[u]);
                            return static_cast<int>(scLoad32(g_act_cnt_ptr, static_cast<std::uint32_t>(u)));
                        };
                        used_hybrid32_p5 = runP5Hybrid32ColScalarK1024<RoutedGuCB>(
                            bank, n_active, Fr, top_k, bid, gdim, tid, p5_ctr,
                            shared.u.raw, sc.hc.mixed_q8, sc.hc.mixed_meta, iq3_lds, iq2_lds,
                            routed_q8, routed_meta, readActEid, readActCntLane, readActSlot);
                    }
                }
            }
#endif
            if (!used_hybrid32_p5)
            {
#if defined(__GFX9__)
            constexpr int kP5MultiRMax =
                kHasHybrid32P5 ? 1 : ((RoutedGuCB == 8 || RoutedGuCB == kMixedIQ2S_IQ2XXS) ? 4 : 8);
#else
            constexpr int kP5MultiRMax = 4;
#endif
            const bool can_dbuf_c1 = (avail_fold_bytes >= 8192u);
            const bool has_dyn = (routed_tiles > gdim);
            int rt_tile = (bid < routed_tiles) ? bid : -1;
            int bsel = 0;
            int prev_c = 0;
#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int u = (fr_blocks == 5) ? (rt_tile / 5) : (rt_tile / fr_blocks);
                const int blk = rt_tile - u * fr_blocks;
                const int col_base = blk << 5;
                const int eid = readActEid(u);
                const int count = readActCnt(u);
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);

                if constexpr (RoutedGuCB == kMixedIQ2S_IQ2XXS)
                {
                    if (prev_c > 0)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#pragma unroll 1
                    for (int r0 = 0; r0 < count; r0 += kP5MultiRMax)
                    {
                        const int rc = (count - r0 < kP5MultiRMax) ? (count - r0) : kP5MultiRMax;
                        int src_rows[kP5MultiRMax]{};
#pragma unroll
                        for (int r = 0; r < kP5MultiRMax; ++r)
                        {
                            if (r < rc)
                            {
                                const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u, r0 + r));
                                src_rows[r] = (top_k == 10) ? (sl / 10) : (sl / top_k);
                            }
                        }
                        fusedGateUpMixedIQ2_1024<kP5MultiRMax>(
                            ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr, H,
                            rc, src_rows, p5_mixed_q8, p5_mixed_meta,
                            decoder, iq2_lds, nullptr, p5_fold, fold_cap_rows,
                            [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                const int sl = readActSlot(u, r0 + lane_r);
                                const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                                const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                                quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                            });
                        if (r0 + kP5MultiRMax < count)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (!has_dyn)
                    {
                        rt_tile = -1;
                    }
                    else
                    {
                        const int nxt = claimNextTile1024<1u>(p5_ctr, routed_tiles - gdim, shared.dyn_tile);
                        rt_tile = (nxt >= 0) ? (gdim + nxt) : -1;
                        prev_c = 0; // claimNextTile1024 already synchronized LDS
                    }
                }
                else
                {
                    bool did_c1_fast = false;
                    if constexpr (!kHasHybrid32P5)
                    {
                        if (count == 1)
                        {
                            did_c1_fast = true;
                    if (prev_c > 1 || (prev_c == 1 && !can_dbuf_c1))
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u, 0));
                    const int srow = (top_k == 10) ? (sl / 10) : (sl / top_k);
                    float *cur_fold = can_dbuf_c1 ? (p5_fold + bsel * 1024) : p5_fold;
                    fusedGateUpSingleRow1024<RoutedGuCB>(
                        ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr, H,
                        srow, sl, blk, fr_blocks, p5_mixed_q8, p5_mixed_meta,
                        routed_q8, routed_meta, decoder, iq3_lds, iq2_lds, cur_fold,
                        [&]() __attribute__((always_inline)) {
                            if (has_dyn && tid == 0)
                                shared.dyn_tile_pair[bsel] = atomicAdd(p5_ctr, 1u);
                        });
                    if (!has_dyn)
                    {
                        rt_tile = -1;
                    }
                    else
                    {
                        const int nxt = static_cast<int>(__builtin_amdgcn_readfirstlane(shared.dyn_tile_pair[bsel]));
                        rt_tile = (gdim + nxt < routed_tiles) ? (gdim + nxt) : -1;
                    }
                    if (can_dbuf_c1)
                        bsel ^= 1;
                    prev_c = 1;
                        }
                    }
                    if (!did_c1_fast)
                    {
                    if (prev_c > 0)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#pragma unroll 1
                    for (int r0 = 0; r0 < count; r0 += kP5MultiRMax)
                    {
                        const int rc = (count - r0 < kP5MultiRMax) ? (count - r0) : kP5MultiRMax;
                        const bool is_last_chunk = (r0 + kP5MultiRMax >= count);
                        int src_rows[kP5MultiRMax]{};
#pragma unroll
                        for (int r = 0; r < kP5MultiRMax; ++r)
                        {
                            if (r < rc)
                            {
                                const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u, r0 + r));
                                src_rows[r] = (top_k == 10) ? (sl / 10) : (sl / top_k);
                            }
                        }
                        fusedGateUpMultiRow1024<RoutedGuCB, kP5MultiRMax>(
                            ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr, H,
                            rc, src_rows, p5_mixed_q8, p5_mixed_meta,
                            decoder, iq3_lds, iq2_lds, p5_fold, fold_cap_rows,
                            [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                const int sl = readActSlot(u, r0 + lane_r);
                                const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                                const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                                quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                            },
                            [&]() __attribute__((always_inline)) {
                                if (is_last_chunk && has_dyn && tid == 0)
                                    shared.dyn_tile = atomicAdd(p5_ctr, 1u);
                            });
                        if (!is_last_chunk)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                    if (!has_dyn)
                    {
                        rt_tile = -1;
                    }
                    else
                    {
                        const int nxt = static_cast<int>(__builtin_amdgcn_readfirstlane(shared.dyn_tile));
                        rt_tile = (gdim + nxt < routed_tiles) ? (gdim + nxt) : -1;
                    }
                    prev_c = count;
                    }
                }
            }
            }
        }
        gridBarrier1024<true>(sc.hc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Phase 6: Zero-Atomic 4-Wave Sub-CTA Serpentine Wave64 Direct Down!
        //   - GFX9: `kP6RtRMax = 8` (4 for Q6_K/IQ2_S/IQ2_XS), 4-wave Sub-CTA grouping for
        //     adjacent-column L1D + DRAM row-buffer locality, 0 global atomics (serpentine
        //     reverses every odd round AND the final partial round so heaviest waves skip tail!),
        //     late `slot_wt` read inside epilogue (saves 8 VGPRs), AS3 `lds_csr` preserved!
        // =====================================================================
        {
            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            const std::int8_t *routed_q8 = fast_cb::uniformPtr(sc.routedQ8());
            const float2 *routed_meta = fast_cb::uniformPtr(sc.routedMeta());
            float *shared_raw = sc.sharedRaw();

#if defined(__GFX9__)
            constexpr int kP6WaveW = 64;
            constexpr int kP6Waves = 16;
            constexpr std::size_t kP6WaveLdsBytes = 3840u; // 16 * 3840 = 61,440 B <= 64,000 B (lds_csr separate!)
            constexpr int kP6ShRMax = (ShDnCB == 19) ? 8 : 4;
            constexpr int kP6RtRMax = (RoutedDnCB == 8 || RoutedDnCB == 13 || RoutedDnCB == 14) ? 4 : 8;
            const int wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
#elif defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
            constexpr int kP6WaveW = 64;
            constexpr int kP6Waves = 16;
            constexpr std::size_t kP6WaveLdsBytes = 3840u;
            constexpr int kP6ShRMax = (ShDnCB == 19) ? 8 : 4;
            constexpr int kP6RtRMax = 4;
            const int wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
#else
            constexpr int kP6WaveW = 32;
            constexpr int kP6Waves = 32;
            constexpr std::size_t kP6WaveLdsBytes = 1920u; // 32 * 1920 = 61,440 B <= 64,000 B
            constexpr int kP6ShRMax = 4;
            constexpr int kP6RtRMax = 4;
            const int wave_id = __builtin_amdgcn_readfirstlane(tid >> 5);
#endif
            if (wave_id < kP6Waves)
            {
                std::uint8_t *my_wave_lds = shared.u.raw + static_cast<std::size_t>(wave_id) * kP6WaveLdsBytes;
                const int lane_w = tid & (kP6WaveW - 1);
                const int fr_bpr = Fr >> 5;
                const int fs_bpr = Fs >> 5;
                const bool direct_ok =
                    (fr_bpr <= 32) && (fs_bpr <= 32) &&
                    (inv.routed_down_k_partitions >= fr_bpr) &&
                    (inv.shared_down.k_partitions >= fs_bpr);
                const int h_tiles = (H + kP6WaveW - 1) / kP6WaveW; // 40 on wave64 (H=2560)
                const int sh_dn_rg = (live + kP6ShRMax - 1) / kP6ShRMax;
                const int sh_dn_tiles = h_tiles * sh_dn_rg;
                const int routed_tiles = n_active * h_tiles;
                const int total_waves = gdim * kP6Waves;
#if defined(__GFX9__)
                const int wave_gid = (gdim >= 15)
                    ? ((wave_id >> 2) * (gdim * 4) + bid * 4 + (wave_id & 3))
                    : (wave_id * gdim + bid);
#else
                const int wave_gid = wave_id * gdim + bid;
#endif

                if (__builtin_expect(direct_ok, 1))
                {
#if defined(__GFX9__)
                    // Separate ShDn and RoutedDn loops with anti-LICM fence on `lw` (0B spills!).
                    // 4-wave Sub-CTA grouped initial dispatch (zero atomics for first total_waves tiles,
                    // keeping adjacent 256 cols on the same CU for L1D/DRAM row-buffer locality) + dynamic
                    // per-wave `atomicAdd(p6_ctr, 1u)` over 3-bucket LPT CSR (`cnt>=5, 2..4, 1`) -> minimal Bar6!
                    std::uint32_t *p6_ctr = sc.phase6TileCounter();
                    const int init_routed = (total_waves > sh_dn_tiles) ? (total_waves - sh_dn_tiles) : 0;
                    auto claimP6Tile = [&]() __attribute__((always_inline)) -> int {
                        if (init_routed >= routed_tiles)
                            return -1;
                        std::uint32_t tok = 0u;
                        if (lane_w == 0)
                            tok = atomicAdd(p6_ctr, 1u);
                        const int nxt = init_routed + static_cast<int>(__builtin_amdgcn_readfirstlane(tok));
                        return (nxt < routed_tiles) ? nxt : -1;
                    };
                    int rt_tile = -1;
                    if (wave_gid < sh_dn_tiles)
                    {
#pragma unroll 1
                        for (int tile = wave_gid; tile < sh_dn_tiles; tile += total_waves)
                        {
                            int lw = lane_w;
                            asm volatile("" : "+v"(lw));
                            const int rh = (h_tiles == 40) ? (tile / 40) : (tile / h_tiles);
                            const int ht = tile - rh * h_tiles;
                            const int col = ht * kP6WaveW + lw;
                            const int r0 = rh * kP6ShRMax;
                            const int rc = (live - r0 < kP6ShRMax) ? (live - r0) : kP6ShRMax;
                            int rows_sh[kP6ShRMax]{};
#pragma unroll
                            for (int r = 0; r < kP6ShRMax; ++r)
                                rows_sh[r] = r0 + r;
                            directDownProj256Fast<ShDnCB, true, kP6ShRMax>(
                                inv.shared_down.quantised, col, H, Fs, rc, rows_sh, shared_q8, shared_meta,
                                lw, kP6WaveW, my_wave_lds, decoder,
                                [&](int r, int c, float raw) __attribute__((always_inline)) {
                                    const float val = rocm_native_quantised_accumulate_rn(
                                        0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                                    shared_raw[static_cast<std::size_t>(r0 + r) * static_cast<std::size_t>(H) + c] = val;
                                });
                        }
                        rt_tile = claimP6Tile();
                    }
                    else
                    {
                        const int first_rt = wave_gid - sh_dn_tiles;
                        rt_tile = (first_rt < routed_tiles) ? first_rt : -1;
                    }
#pragma unroll 1
                    while (rt_tile >= 0)
                    {
                        const int u = (h_tiles == 40) ? (rt_tile / 40) : (rt_tile / h_tiles);
                        const int ht = rt_tile - u * h_tiles;
                        const int eid = readActEid(u);
                        const int count = readActCnt(u);
                        const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
#pragma unroll 1
                        for (int r0 = 0; r0 < count; r0 += kP6RtRMax)
                        {
                            int lw = lane_w;
                            asm volatile("" : "+v"(lw));
                            const int col = ht * kP6WaveW + lw;
                            const int rc = (count - r0 < kP6RtRMax) ? (count - r0) : kP6RtRMax;
                            int slots_k[kP6RtRMax]{};
                            auto *slots_lds = reinterpret_cast<int *>(my_wave_lds + kP6WaveLdsBytes - 32u);
#pragma unroll
                            for (int r = 0; r < kP6RtRMax; ++r)
                            {
                                if (r < rc)
                                {
                                    const int sl_r = __builtin_amdgcn_readfirstlane(readActSlot(u, r0 + r));
                                    slots_k[r] = sl_r;
                                    if (lw == r)
                                        slots_lds[r] = sl_r;
                                }
                            }
                            __builtin_amdgcn_wave_barrier();
                            directDownProj256Fast<RoutedDnCB, true, kP6RtRMax>(
                                ed.down, col, H, Fr, rc, slots_k, routed_q8, routed_meta,
                                lw, kP6WaveW, my_wave_lds, decoder,
                                [&](int r, int c, float raw) __attribute__((always_inline)) {
                                    const int sl = __builtin_amdgcn_readfirstlane(slots_lds[r]);
                                    const float wt = __uint_as_float(__builtin_amdgcn_readfirstlane(
                                        scLoad32(slot_wt, static_cast<std::uint32_t>(sl))));
                                    inv.route_partials[static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) + c] =
                                        rocm_native_quantised_weight_route_rn(wt, raw);
                                });
                        }
                        rt_tile = claimP6Tile();
                    }
#else
                    std::uint32_t *p6_ctr = sc.phase6TileCounter();
                    const int initial_routed = (total_waves > sh_dn_tiles) ? (total_waves - sh_dn_tiles) : 0;
                    int rt_tile = -1;
                    if (wave_gid < sh_dn_tiles)
                    {
#pragma unroll 1
                        for (int tile = wave_gid; tile < sh_dn_tiles; tile += total_waves)
                        {
                            const int rh = (h_tiles == 40) ? (tile / 40) : (tile / h_tiles);
                            const int ht = tile - rh * h_tiles;
                            const int col = ht * kP6WaveW + lane_w;
                            const int r0 = rh * kP6ShRMax;
                            const int rc = (live - r0 < kP6ShRMax) ? (live - r0) : kP6ShRMax;
                            int rows_sh[kP6ShRMax]{};
#pragma unroll
                            for (int r = 0; r < kP6ShRMax; ++r)
                                rows_sh[r] = r0 + r;
                            directDownProj256Fast<ShDnCB, true, kP6ShRMax>(
                                inv.shared_down.quantised, col, H, Fs, rc, rows_sh, shared_q8, shared_meta,
                                lane_w, kP6WaveW, my_wave_lds, decoder,
                                [&](int r, int c, float raw) __attribute__((always_inline)) {
                                    const float val = rocm_native_quantised_accumulate_rn(
                                        0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                                    shared_raw[static_cast<std::size_t>(r0 + r) * static_cast<std::size_t>(H) + c] = val;
                                });
                        }
                        if (initial_routed < routed_tiles)
                        {
                            int nxt = 0;
                            if (lane_w == 0)
                                nxt = initial_routed + static_cast<int>(atomicAdd(p6_ctr, 1u));
                            nxt = __builtin_amdgcn_readfirstlane(nxt);
                            if (nxt < routed_tiles)
                                rt_tile = nxt;
                        }
                    }
                    else
                    {
                        const int init_t = wave_gid - sh_dn_tiles;
                        if (init_t < routed_tiles)
                            rt_tile = init_t;
                    }
#pragma unroll 1
                    while (rt_tile >= 0)
                    {
                        const int u = (h_tiles == 40) ? (rt_tile / 40) : (rt_tile / h_tiles);
                        const int ht = rt_tile - u * h_tiles;
                        const int col = ht * kP6WaveW + lane_w;
                        const int eid = readActEid(u);
                        const int count = readActCnt(u);
                        const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
#pragma unroll 1
                        for (int r0 = 0; r0 < count; r0 += kP6RtRMax)
                        {
                            const int rc = (count - r0 < kP6RtRMax) ? (count - r0) : kP6RtRMax;
                            int slots_k[kP6RtRMax]{};
                            float wts_k[kP6RtRMax]{};
#pragma unroll
                            for (int r = 0; r < kP6RtRMax; ++r)
                            {
                                if (r < rc)
                                {
                                    const int sl = __builtin_amdgcn_readfirstlane(readActSlot(u, r0 + r));
                                    slots_k[r] = sl;
                                    wts_k[r] = __uint_as_float(__builtin_amdgcn_readfirstlane(
                                        scLoad32(slot_wt, static_cast<std::uint32_t>(sl))));
                                }
                            }
                            directDownProj256Fast<RoutedDnCB, true, kP6RtRMax>(
                                ed.down, col, H, Fr, rc, slots_k, routed_q8, routed_meta,
                                lane_w, kP6WaveW, my_wave_lds, decoder,
                                [&](int r, int c, float raw) __attribute__((always_inline)) {
                                    inv.route_partials[static_cast<std::size_t>(slots_k[r]) * static_cast<std::size_t>(H) + c] =
                                        rocm_native_quantised_weight_route_rn(wts_k[r], raw);
                                });
                        }
                        if (initial_routed >= routed_tiles)
                        {
                            rt_tile = -1;
                        }
                        else
                        {
                            int nxt = 0;
                            if (lane_w == 0)
                                nxt = initial_routed + static_cast<int>(atomicAdd(p6_ctr, 1u));
                            nxt = __builtin_amdgcn_readfirstlane(nxt);
                            rt_tile = (nxt < routed_tiles) ? nxt : -1;
                        }
                    }
#endif
                }
                else
                {
                    for (int tile = wave_gid; tile < sh_dn_tiles; tile += total_waves)
                    {
                        const int rh = tile / h_tiles;
                        const int ht = tile - rh * h_tiles;
                        const int col = ht * kP6WaveW + lane_w;
                        if (col < H)
                        {
                            const int r0 = rh * kP6ShRMax;
                            const int rc = (live - r0 < kP6ShRMax) ? (live - r0) : kP6ShRMax;
                            for (int r = 0; r < rc; ++r)
                            {
                                const float raw = fallbackDownProjRow1024<ShDnCB>(
                                    inv.shared_down.quantised, inv.shared_down.k_partitions, col, H, Fs,
                                    r0 + r, shared_q8, shared_meta, decoder);
                                shared_raw[static_cast<std::size_t>(r0 + r) * static_cast<std::size_t>(H) + col] =
                                    rocm_native_quantised_accumulate_rn(
                                        0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                            }
                        }
                    }
                    for (int rt_tile = wave_gid; rt_tile < routed_tiles; rt_tile += total_waves)
                    {
                        const int u = rt_tile / h_tiles;
                        const int ht = rt_tile - u * h_tiles;
                        const int col = ht * kP6WaveW + lane_w;
                        if (col < H)
                        {
                            const int eid = readActEid(u);
                            const int count = readActCnt(u);
                            const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                            for (int ri = 0; ri < count; ++ri)
                            {
                                const int sl = readActSlot(u, ri);
                                const float raw = fallbackDownProjRow1024<RoutedDnCB>(
                                    ed.down, inv.routed_down_k_partitions, col, H, Fr,
                                    sl, routed_q8, routed_meta, decoder);
                                const float wv = __uint_as_float(
                                    scLoad32(slot_wt, static_cast<std::uint32_t>(sl)));
                                inv.route_partials[static_cast<std::size_t>(sl) * static_cast<std::size_t>(H) + col] =
                                    rocm_native_quantised_weight_route_rn(wv, raw);
                            }
                        }
                    }
                }
            }
        }
        gridBarrier1024<false>(sc.hc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Phase 7: Balanced All-60-CU Wave-Uniform 10-Wide-Prefetched RouteFold + SharedGateAdd
        // =====================================================================
        {
            const std::uint8_t *slot_loc = fast_cb::uniformPtr(sc.slotIsLocal());
            const float *shared_gate_vals = fast_cb::uniformPtr(sc.sharedGateVals());
            const float *shared_raw = fast_cb::uniformPtr(sc.sharedRaw());
#if defined(__GFX9__)
            if (__builtin_expect(H == 2560 && top_k <= 32, 1))
            {
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int lane = tid & 63;
                const int total_w = cap * 40;
                const int w_stride = gdim * 16;
                // Wave-major stripe activates ALL 60 CUs evenly (10..11 waves/CTA for cap=16 vs 40 idle/busy skew!).
                for (int w_gid = wave * gdim + bid; w_gid < total_w; w_gid += w_stride)
                {
                    const int row = static_cast<int>(static_cast<unsigned>(w_gid) / 40u);
                    const int col = (w_gid - row * 40) * 64 + lane;
                    const int idx = row * 2560 + col;
                    if (row < live)
                    {
                        const int slot_base = row * top_k;
                        const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(shared_raw + idx));
                        const float sh_gate_v = __uint_as_float(__builtin_amdgcn_readfirstlane(
                            scLoad32(shared_gate_vals, static_cast<std::uint32_t>(row))));
                        std::uint32_t loc_mask = 0u;
#pragma unroll 1
                        for (int route = 0; route < top_k; ++route)
                        {
                            if (__builtin_amdgcn_readfirstlane(
                                    scLoad8(slot_loc, static_cast<std::uint32_t>(slot_base + route))) != 0u)
                                loc_mask |= (1u << static_cast<unsigned>(route));
                        }
                        const float *rp_base = inv.route_partials +
                            static_cast<std::size_t>(slot_base) * 2560u +
                            static_cast<std::size_t>(col);
                        float routed = 0.0f;
                        if (__builtin_expect(top_k == 10 && loc_mask == 0x3FFu, 1))
                        {
                            float c0 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 0u * 2560u));
                            float c1 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 1u * 2560u));
                            float c2 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 2u * 2560u));
                            float c3 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 3u * 2560u));
                            float c4 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 4u * 2560u));
                            float c5 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 5u * 2560u));
                            float c6 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 6u * 2560u));
                            float c7 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 7u * 2560u));
                            float c8 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 8u * 2560u));
                            float c9 = __uint_as_float(fast_cb::loadG32<false>(rp_base + 9u * 2560u));
                            asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3), "+v"(c4),
                                              "+v"(c5), "+v"(c6), "+v"(c7), "+v"(c8), "+v"(c9));
                            routed = rocm_native_quantised_accumulate_rn(routed, c0);
                            routed = rocm_native_quantised_accumulate_rn(routed, c1);
                            routed = rocm_native_quantised_accumulate_rn(routed, c2);
                            routed = rocm_native_quantised_accumulate_rn(routed, c3);
                            routed = rocm_native_quantised_accumulate_rn(routed, c4);
                            routed = rocm_native_quantised_accumulate_rn(routed, c5);
                            routed = rocm_native_quantised_accumulate_rn(routed, c6);
                            routed = rocm_native_quantised_accumulate_rn(routed, c7);
                            routed = rocm_native_quantised_accumulate_rn(routed, c8);
                            routed = rocm_native_quantised_accumulate_rn(routed, c9);
                        }
                        else
                        {
                            int route = 0;
                            for (; route + 4 <= top_k; route += 4)
                            {
                                float c0 = ((loc_mask >> static_cast<unsigned>(route + 0)) & 1u)
                                    ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 0) * 2560u))
                                    : 0.0f;
                                float c1 = ((loc_mask >> static_cast<unsigned>(route + 1)) & 1u)
                                    ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 1) * 2560u))
                                    : 0.0f;
                                float c2 = ((loc_mask >> static_cast<unsigned>(route + 2)) & 1u)
                                    ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 2) * 2560u))
                                    : 0.0f;
                                float c3 = ((loc_mask >> static_cast<unsigned>(route + 3)) & 1u)
                                    ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route + 3) * 2560u))
                                    : 0.0f;
                                asm volatile("" : "+v"(c0), "+v"(c1), "+v"(c2), "+v"(c3));
                                routed = rocm_native_quantised_accumulate_rn(routed, c0);
                                routed = rocm_native_quantised_accumulate_rn(routed, c1);
                                routed = rocm_native_quantised_accumulate_rn(routed, c2);
                                routed = rocm_native_quantised_accumulate_rn(routed, c3);
                            }
                            for (; route < top_k; ++route)
                            {
                                const float c = ((loc_mask >> static_cast<unsigned>(route)) & 1u)
                                    ? __uint_as_float(fast_cb::loadG32<false>(rp_base + static_cast<std::size_t>(route) * 2560u))
                                    : 0.0f;
                                routed = rocm_native_quantised_accumulate_rn(routed, c);
                            }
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
            else
#endif
            {
                const int total_elems = cap * H;
                for (int idx = bid * kThreads1024 + tid; idx < total_elems; idx += gdim * kThreads1024)
                {
                    const int row = (H == 2560) ? (idx / 2560) : (idx / H);
                    const int col = idx - row * H;
                    if (row < live)
                    {
                        const int slot_base = row * top_k;
                        const float sh_raw_v = __uint_as_float(fast_cb::loadG32<false>(shared_raw + idx));
                        const float sh_gate_v = __uint_as_float(scLoad32(shared_gate_vals, static_cast<std::uint32_t>(row)));
                        std::uint32_t loc_mask = 0u;
#pragma unroll 1
                        for (int route = 0; route < top_k; ++route)
                        {
                            if (scLoad8(slot_loc, static_cast<std::uint32_t>(slot_base + route)) != 0u)
                                loc_mask |= (1u << static_cast<unsigned>(route));
                        }
                        const float *rp_base = inv.route_partials +
                            static_cast<std::size_t>(slot_base) * static_cast<std::size_t>(H) +
                            static_cast<std::size_t>(col);
                        float routed = 0.0f;
                        for (int route = 0; route < top_k; ++route)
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
    }

} // namespace llaminar2::rocm::grouped_verifier_hc_ffn::detail
