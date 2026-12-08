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
                        uint4 w0_0{}, w1_0{};
                        if (w_act)
                        {
                            w0_0 = fast_cb::loadBufSlc4(r_w, voff_w, 0u);
                            w1_0 = fast_cb::loadBufSlc4(r_w, voff_w, 1024u);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (w_act)
                        {
                            // Half-interleaved Ping-Pong (max 8 VGPRs for weights + 4 for x -> saves 20 VGPRs, true vmcnt(1)!).
                            auto accumHalf0 = [&](float (&dst)[8], int off, const uint4 &w) __attribute__((always_inline)) {
                                const float wx = __uint_as_float(w.x), wy = __uint_as_float(w.y);
                                const float wz = __uint_as_float(w.z), ww = __uint_as_float(w.w);
                                if (__builtin_expect(tile_rows == 8, 1))
                                {
#pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                    {
                                        const float4 xv = lds_x4[r * 384 + off];
                                        dst[r] += xv.x * wx + xv.y * wy + xv.z * wz + xv.w * ww;
                                    }
                                }
                                else
                                {
#pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                    {
                                        if (r < tile_rows)
                                        {
                                            const float4 xv = lds_x4[r * 384 + off];
                                            dst[r] += xv.x * wx + xv.y * wy + xv.z * wz + xv.w * ww;
                                        }
                                    }
                                }
                            };
                            accumHalf0(sum0, wlane, w0_0);
                            const uint4 w0_1 = fast_cb::loadBufSlc4(r_w, voff_w, 2048u);
                            accumHalf0(sum1, 64 + wlane, w1_0);
                            const uint4 w1_1 = fast_cb::loadBufSlc4(r_w, voff_w, 3072u);
                            accumHalf0(sum0, 128 + wlane, w0_1);
                            const uint4 w0_2 = fast_cb::loadBufSlc4(r_w, voff_w, 4096u);
                            accumHalf0(sum1, 192 + wlane, w1_1);
                            const uint4 w1_2 = fast_cb::loadBufSlc4(r_w, voff_w, 5120u);
                            accumHalf0(sum0, 256 + wlane, w0_2);
                            accumHalf0(sum1, 320 + wlane, w1_2);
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
                        uint4 w0_3{}, w1_3{};
                        if (w_act)
                        {
                            w0_3 = fast_cb::loadBufSlc4(r_w, voff_w, 6144u);
                            w1_3 = fast_cb::loadBufSlc4(r_w, voff_w, 7168u);
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        if (w_act)
                        {
                            auto accumHalf1 = [&](float (&dst)[8], int off, const uint4 &w) __attribute__((always_inline)) {
                                const float wx = __uint_as_float(w.x), wy = __uint_as_float(w.y);
                                const float wz = __uint_as_float(w.z), ww = __uint_as_float(w.w);
                                if (__builtin_expect(tile_rows == 8, 1))
                                {
#pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                    {
                                        const float4 xv = lds_x4[r * 256 + off];
                                        dst[r] += xv.x * wx + xv.y * wy + xv.z * wz + xv.w * ww;
                                    }
                                }
                                else
                                {
#pragma unroll
                                    for (int r = 0; r < 8; ++r)
                                    {
                                        if (r < tile_rows)
                                        {
                                            const float4 xv = lds_x4[r * 256 + off];
                                            dst[r] += xv.x * wx + xv.y * wy + xv.z * wz + xv.w * ww;
                                        }
                                    }
                                }
                            };
                            accumHalf1(sum0, wlane, w0_3);
                            const uint4 w0_4 = fast_cb::loadBufSlc4(r_w, voff_w, 8192u);
                            accumHalf1(sum1, 64 + wlane, w1_3);
                            const uint4 w1_4 = fast_cb::loadBufSlc4(r_w, voff_w, 9216u);
                            accumHalf1(sum0, 128 + wlane, w0_4);
                            accumHalf1(sum1, 192 + wlane, w1_4);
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
                (pair_count == 1280) && (part_pairs == 160) && (nl > 0) && (nl <= 12);
            if (__builtin_expect(lds_fast, 1))
            {
                // 41,984 B `lds_h2[8 rows * 8 parts * 41 uint4s]` + 32 B `SharedGateDot` scratch above it!
                constexpr int kPartStride = 41;
                auto *lds_h2 = reinterpret_cast<uint4 *>(lds_red);
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int wlane = tid & 63;
                const int r_loc = wlane >> 3; // 0..7
                const int p_loc = wlane & 7;  // 0..7

#pragma unroll 1
                for (int r_base = 0; r_base < live; r_base += 8)
                {
                    const int chunk_rows = __builtin_amdgcn_readfirstlane(
                        (live - r_base < 8) ? (live - r_base) : 8);
                    const int total_h_u4 = chunk_rows * 320;
#pragma unroll 1
                    for (int u = tid; u < total_h_u4; u += kThreads1024)
                    {
                        // Exact `u / 40` for all `u < 2560`: `(u * 3277) >> 17`.
                        const unsigned rp = (static_cast<unsigned>(u) * 3277u) >> 17u;
                        const unsigned jh = static_cast<unsigned>(u) - rp * 40u;
                        const std::size_t foff =
                            static_cast<std::size_t>(r_base) * 2560u + static_cast<std::size_t>(u) * 8u;
                        const uint4 a = fast_cb::loadG4<false>(mixed_base + foff);
                        const uint4 b = fast_cb::loadG4<false>(mixed_base + foff + 4u);
                        lds_h2[rp * kPartStride + jh] = make_uint4(
                            packHalf2BitsExact(__uint_as_float(a.x), __uint_as_float(a.y)),
                            packHalf2BitsExact(__uint_as_float(a.z), __uint_as_float(a.w)),
                            packHalf2BitsExact(__uint_as_float(b.x), __uint_as_float(b.y)),
                            packHalf2BitsExact(__uint_as_float(b.z), __uint_as_float(b.w)));
                    }
                    if (r_base == 0 && tid == 0)
                        reinterpret_cast<std::uint32_t *>(lds_red + 10504)[0] = 0u;
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    if (wave < nl)
                    {
                        const auto r_w = fast_cb::makeSlcBufferRsrc(
                            gate_base + static_cast<std::size_t>(e_begin + wave) * 1280u);
                        const std::uint32_t w_part_b = static_cast<std::uint32_t>(p_loc * 40) * 16u;
                        const unsigned hb_i = static_cast<unsigned>(wlane) * kPartStride;
                        float acc = 0.0f;
                        if (r_loc < chunk_rows)
                        {
                            // Pre-primed 2-in-flight `slc`-only Ping-Pong A/B: all 8 rows share identical
                            // `voff` -> hardware L1D wave-dedup = 1.000x HBM2, ZERO `lds_w`, ZERO inner barriers!
                            uint4 wA = fast_cb::loadBufSlc4(r_w, w_part_b + 0u);
                            uint4 wB = fast_cb::loadBufSlc4(r_w, w_part_b + 16u);
#pragma unroll 1
                            for (unsigned j = 0u; j < 38u; j += 2u)
                            {
                                const uint4 xA = lds_h2[hb_i + j + 0u];
                                acc = router_native::router_fp16_fdot2_pair(xA.x, wA.x, acc);
                                acc = router_native::router_fp16_fdot2_pair(xA.y, wA.y, acc);
                                acc = router_native::router_fp16_fdot2_pair(xA.z, wA.z, acc);
                                acc = router_native::router_fp16_fdot2_pair(xA.w, wA.w, acc);
                                wA = fast_cb::loadBufSlc4(r_w, w_part_b + (j + 2u) * 16u);

                                const uint4 xB = lds_h2[hb_i + j + 1u];
                                acc = router_native::router_fp16_fdot2_pair(xB.x, wB.x, acc);
                                acc = router_native::router_fp16_fdot2_pair(xB.y, wB.y, acc);
                                acc = router_native::router_fp16_fdot2_pair(xB.z, wB.z, acc);
                                acc = router_native::router_fp16_fdot2_pair(xB.w, wB.w, acc);
                                wB = fast_cb::loadBufSlc4(r_w, w_part_b + (j + 3u) * 16u);
                            }
                            {
                                const uint4 xA = lds_h2[hb_i + 38u];
                                acc = router_native::router_fp16_fdot2_pair(xA.x, wA.x, acc);
                                acc = router_native::router_fp16_fdot2_pair(xA.y, wA.y, acc);
                                acc = router_native::router_fp16_fdot2_pair(xA.z, wA.z, acc);
                                acc = router_native::router_fp16_fdot2_pair(xA.w, wA.w, acc);
                                const uint4 xB = lds_h2[hb_i + 39u];
                                acc = router_native::router_fp16_fdot2_pair(xB.x, wB.x, acc);
                                acc = router_native::router_fp16_fdot2_pair(xB.y, wB.y, acc);
                                acc = router_native::router_fp16_fdot2_pair(xB.z, wB.z, acc);
                                acc = router_native::router_fp16_fdot2_pair(xB.w, wB.w, acc);
                            }
                        }
                        const float val = router_native::router_fp16_reduce_kparts8(acc);
                        if (p_loc == 0 && r_loc < chunk_rows)
                        {
                            logits_out[static_cast<std::size_t>(r_base + r_loc) * static_cast<std::size_t>(E) +
                                       static_cast<std::size_t>(e_begin + wave)] = val;
                        }
                    }
                    else if (r_base == 0 && wave >= 12 && overlap_aux)
                    {
                        runRouterOverlapAux1024(
                            bid, gdim, live, mixed_base, shared_gate_inp,
                            shared_gate_vals, mixed_q8_out, mixed_meta_out, lds_red + 10500);
                    }
                    if (r_base + 8 < live)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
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
                        for (int i = tid128; i < H; i += 128)
                            s += xr[i] * __uint_as_float(fast_cb::loadG32<true>(w + i));
                    }
                    else if (router_w.encoding == WeightEncoding::BF16)
                    {
                        const auto *w = static_cast<const std::uint16_t *>(router_w.floating_weights) +
                                        static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
                        for (int i = tid128; i < H; i += 128)
                            s += xr[i] * __uint_as_float(static_cast<std::uint32_t>(fast_cb::loadG16<true>(w + i)) << 16u);
                    }
                    else
                    {
                        const auto *w = static_cast<const std::uint16_t *>(router_w.floating_weights) +
                                        static_cast<std::size_t>(e) * static_cast<std::size_t>(H);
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

    /**
     * @brief 1-pass 1024-thread (`32 cols x 16 K-parts x 2 mats`) single-row Gate+Up+SwiGLU+Q8!
     *
     * True 3-in-flight unrolled 5-block pipeline for hot superblock codebooks (`Q4_K`/`IQ4_XS`/`IQ3_XXS`)
     * + true 2-in-flight (`nxt = prefetch(b+1)` BEFORE `decode(cur)`) for ALL 12 fast codebooks!
     */
    template <int FixedCB>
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
        float *lds_fold) noexcept    // >= 1024 floats (4 KB): [0..511]=gate, [512..1023]=up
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
                        if constexpr (FixedCB == 5 || FixedCB == 24 || FixedCB == 12)
                        {
                            if (__builtin_expect((b1 - b0) == 5, 1))
                            {
                                // 3-in-flight unrolled 5-block HBM2 pipeline (vmcnt(4), saturates MI50 HBM2!).
                                auto r0 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 0), static_cast<std::uint32_t>(col));
                                auto r1 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 1), static_cast<std::uint32_t>(col));
                                auto r2 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 2), static_cast<std::uint32_t>(col));
                                consumeSb(b0 + 0, r0);
                                r0 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 3), static_cast<std::uint32_t>(col));
                                consumeSb(b0 + 1, r1);
                                r1 = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0 + 4), static_cast<std::uint32_t>(col));
                                consumeSb(b0 + 2, r2);
                                consumeSb(b0 + 3, r0);
                                consumeSb(b0 + 4, r1);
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
     * Supports `RMax = 8` on hot Gate/Up codebooks (`Q4_K`/`Q8_0`/`IQ4_XS`/`IQ3_XXS`) so `count <= 8`
     * experts read HBM2 weights ONLY ONCE, with `HoistedSuperblock` (`SbMode = 2`), TRUE 2-in-flight
     * prefetch (`nxt` BEFORE `decode(cur)`), and adaptive LDS fold chunking across ALL `M = 1..16`!
     */
    template <int FixedCB, int RMax, typename EpilogueFn>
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
        EpilogueFn epilogue_fn) noexcept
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
                constexpr bool kUseOneInFlight = (FixedCB == 7 || FixedCB == 8 || FixedCB == 13);
#if defined(__GFX9__)
                if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                            static_cast<std::uint32_t>(col));
                        auto consumeSb = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, 2>(
                                raw, up, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi,
                                static_cast<std::uint32_t>(bk), hsb);
                            accumBlk(bk, w, s_lo, s_hi);
                        };
                        if constexpr (kUseOneInFlight)
                        {
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                                consumeSb(b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                        }
                        else
                        {
                            // Ping-Pong A/B (ZERO `cur = nxt` PHI -> true vmcnt(2) HBM2 overlap!).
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
                            accumBlk(b, w, s_lo, s_hi);
                        }
                    }
                }
                else
#endif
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
            }

            // Fast 1-barrier fold when `fold_cap_rows >= r_count` (ALL M<=8!), or adaptive chunked fold for M=9..16!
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
        {
            int t_ep = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(t_ep));
#endif
            epilogue_fn(t_ep >> 5, t_ep & 31, run_g, run_u);
        }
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
                if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
                {
                    if (__builtin_expect(up.is_sb != 0u && (b1 - b0) <= 8, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(b1),
                            static_cast<std::uint32_t>(col));
                        auto consumeShSb = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                            const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                            acc = fast_cb::accumulateFastBlockRawSingleRowLazy<FixedCB, 2>(
                                acc, raw, up, lin, decoder, nullptr, nullptr,
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2]; },
                                [&]() __attribute__((always_inline)) { return rx_q8_i4[bk * 2 + 1]; },
                                [&]() __attribute__((always_inline)) { return rx_meta[bk]; },
                                static_cast<std::uint32_t>(bk), hsb);
                        };
                        if constexpr (FixedCB == 7 || FixedCB == 8 || FixedCB == 13)
                        {
#pragma unroll 1
                            for (int b = b0; b < b1; ++b)
                                consumeShSb(b, fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                        }
                        else
                        {
                            auto rA = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b0), static_cast<std::uint32_t>(col));
                            int b = b0;
#pragma unroll 1
                            for (; b + 1 < b1; b += 2)
                            {
                                const auto rB = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                                consumeShSb(b, rA);
                                if (b + 2 < b1)
                                    rA = fast_cb::prefetchFastBlock<FixedCB, true, 2>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                                consumeShSb(b + 1, rB);
                            }
                            if (b < b1)
                                consumeShSb(b, rA);
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int b = b0; b < b1; ++b)
                        {
                            const auto raw = fast_cb::prefetchFastBlock<FixedCB, true, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                            std::int32_t w[8];
                            float s_lo = 0.0f, s_hi = 0.0f;
                            const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                            fast_cb::decodeFastBlock<FixedCB, -1>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                            acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                                acc, w, s_lo, s_hi, rx_q8_i4[b * 2], rx_q8_i4[b * 2 + 1], rx_meta[b]);
                        }
                    }
                }
                else
#endif
                {
                    auto consumeSh = [&](int bk, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(bk) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                        acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                            acc, w, s_lo, s_hi, rx_q8_i4[bk * 2], rx_q8_i4[bk * 2 + 1], rx_meta[bk]);
                    };
                    if constexpr (FixedCB == 7 || FixedCB == 8 || FixedCB == 13)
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

        // Wave-private LDS activation staging (ZERO s_barrier! Eliminates activation vmcnt pollution!).
        const bool use_lds = (wave_lds != nullptr) && (bpr <= 10);
        auto *lds_q8_u4 = reinterpret_cast<uint4 *>(wave_lds);
        const auto *lds_q8_i4 = reinterpret_cast<const int4 *>(wave_lds);
        auto *lds_meta_u2 = reinterpret_cast<uint2 *>(wave_lds + static_cast<std::size_t>(r_count * bpr) * 32u);
        const auto *lds_meta_f2 = reinterpret_cast<const float2 *>(lds_meta_u2);
        if (use_lds)
        {
            const int total_u4 = r_count * bpr * 2;
            const int i4_row = bpr << 1;
            for (int idx = lane_w; idx < total_u4; idx += wave_w)
            {
                const int rr = (bpr == 5) ? (idx / 10) : (idx / i4_row);
                const int j = idx - rr * i4_row;
                const std::size_t off =
                    static_cast<std::size_t>(src_rows[rr]) * static_cast<std::size_t>(K) +
                    static_cast<std::size_t>(j) * 16u;
                lds_q8_u4[idx] = fast_cb::loadG4<false>(x_q8 + off);
            }
            const int total_m = r_count * bpr;
            for (int idx = lane_w; idx < total_m; idx += wave_w)
            {
                const int rr = (bpr == 5) ? (idx / 5) : (idx / bpr);
                const int b = idx - rr * bpr;
                lds_meta_u2[idx] = fast_cb::loadG2<false>(
                    x_meta + static_cast<std::size_t>(src_rows[rr]) * static_cast<std::size_t>(bpr) + b);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_wave_barrier();
#endif
        }

        if (col >= N)
            return;

        const auto up = fast_cb::hoistUniformPlanes(desc, static_cast<std::uint32_t>(N));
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
            if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
            {
                if (__builtin_expect(up.is_sb != 0u && bpr <= 8, 1))
                {
                    if (__builtin_expect(use_lds, 1))
                    {
                        const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                            up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
                        // Hot AS3 LDS path: ZERO global_load in consumeSb -> ZERO vmcnt(0) stalls on rB!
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
                                // 3-in-flight unrolled 5-block Down pipeline (saturates MI50 HBM2!).
                                auto r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 0u, static_cast<std::uint32_t>(col));
                                auto r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 1u, static_cast<std::uint32_t>(col));
                                auto r2 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 2u, static_cast<std::uint32_t>(col));
                                consumeSbLds(0, r0);
                                r0 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 3u, static_cast<std::uint32_t>(col));
                                consumeSbLds(1, r1);
                                r1 = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, 4u, static_cast<std::uint32_t>(col));
                                consumeSbLds(2, r2);
                                consumeSbLds(3, r0);
                                consumeSbLds(4, r1);
                                store_fn(0, col, acc);
                                return;
                            }
                        }
                        // Ping-Pong A/B (ZERO `cur = nxt` PHI & ZERO global_load in consumeSbLds -> true vmcnt(3) HBM2 overlap!).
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
#endif
            if constexpr (FixedCB == 7)
            {
                if (__builtin_expect(up.is_sb == 0u && use_lds, 1))
                {
                    // First-class Q5_1 (`is_sb == 0`, SbMode=-1) 1-in-flight slc-only + Lazy SingleRow:
                    // At 8 active waves/CU (480 waves/GPU), 1-in-flight keeps L1D working set at 12.3 KB < 16 KB
                    // so every 20B-straddling `buffer_load_dword(off+16)` hits 100% in L1D (1.00x HBM2!).
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<7, NT, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        acc = fast_cb::accumulateFastBlockRawSingleRowLazy<7, -1>(
                            acc, raw, up, lin, decoder, nullptr, nullptr,
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2]; },
                            [&]() __attribute__((always_inline)) { return lds_q8_i4[b * 2 + 1]; },
                            [&]() __attribute__((always_inline)) { return lds_meta_f2[b]; });
                    }
                    store_fn(0, col, acc);
                    return;
                }
            }
            if constexpr (FixedCB == 7 || FixedCB == 8 || FixedCB == 13)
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
            else if (__builtin_expect(use_lds, 1))
            {
                auto consumeLds = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                    std::int32_t w[8];
                    float s_lo = 0.0f, s_hi = 0.0f;
                    const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                    fast_cb::decodeFastBlock<FixedCB>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                    acc = fast_cb::accumulateFastBlockSingleRow<FixedCB>(
                        acc, w, s_lo, s_hi, lds_q8_i4[b * 2], lds_q8_i4[b * 2 + 1], lds_meta_f2[b]);
                };
                auto rA = fast_cb::prefetchFastBlock<FixedCB, NT>(up, 0u, static_cast<std::uint32_t>(col));
                int b = 0;
#pragma unroll 1
                for (; b + 1 < bpr; b += 2)
                {
                    const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    consumeLds(b, rA);
                    if (b + 2 < bpr)
                        rA = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                    consumeLds(b + 1, rB);
                }
                if (b < bpr)
                    consumeLds(b, rA);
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
        auto accumDownLds = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
            auto readA0 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2]; };
            auto readA1 = [&](int r) __attribute__((always_inline)) { return lds_q8_i4[r * i4_row + b * 2 + 1]; };
            auto readMeta = [&](int r) __attribute__((always_inline)) { return lds_meta_f2[r * bpr + b]; };
            fast_cb::accumulateFastBlockRows<FixedCB, RMax>(acc, r_count, w, s_lo, s_hi, readA0, readA1, readMeta);
        };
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
#if defined(__GFX9__)
        if constexpr (fast_cb::kHasSuperblockLayout<FixedCB>)
        {
            if (__builtin_expect(up.is_sb != 0u && bpr <= 8, 1))
            {
                constexpr bool kDownMultiOneInFlight = (FixedCB == 7 || FixedCB == 8 || FixedCB == 13);
                if (__builtin_expect(use_lds && up.sb_phase == 0u, 1))
                {
                    // Single-superblock (SbMode=3) + AS3 LDS hot path: 100% of down projections (Fr<=256, sb_phase==0)!
                    // Frees hsb.w1 + sb_idx0 + global x_q8/x_meta pointers -> 0B spills & ZERO per-block SB branch!
                    fast_cb::HoistedSuperblock hsb{};
                    if constexpr (FixedCB == 5 || FixedCB == 7)
                        hsb.w0 = fast_cb::loadG32<false>(static_cast<const std::uint32_t *>(up.mins) + col);
                    else
                        hsb.w0 = fast_cb::loadG16<false>(static_cast<const std::uint16_t *>(up.mins) + col);
                    auto consumeSbLds = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 3>(
                            raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        accumDownLds(b, w, s_lo, s_hi);
                    };
                    if constexpr (kDownMultiOneInFlight)
                    {
#pragma unroll 1
                        for (int b = 0; b < bpr; ++b)
                            consumeSbLds(b, fast_cb::prefetchFastBlock<FixedCB, NT, 3>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col)));
                    }
                    else
                    {
                        // Ping-Pong A/B (ZERO `cur = nxt` PHI -> true vmcnt(2) HBM2 overlap!).
                        auto rA = fast_cb::prefetchFastBlock<FixedCB, NT, 3>(up, 0u, static_cast<std::uint32_t>(col));
                        int b = 0;
#pragma unroll 1
                        for (; b + 1 < bpr; b += 2)
                        {
                            const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT, 3>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                            consumeSbLds(b, rA);
                            if (b + 2 < bpr)
                                rA = fast_cb::prefetchFastBlock<FixedCB, NT, 3>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                            consumeSbLds(b + 1, rB);
                        }
                        if (b < bpr)
                            consumeSbLds(b, rA);
                    }
                }
                else
                {
                    const auto hsb = fast_cb::hoistSuperblockWords<FixedCB>(
                        up, 0u, static_cast<std::uint32_t>(bpr), static_cast<std::uint32_t>(col));
#pragma unroll 1
                    for (int b = 0; b < bpr; ++b)
                    {
                        const auto raw = fast_cb::prefetchFastBlock<FixedCB, NT, 2>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                        std::int32_t w[8];
                        float s_lo = 0.0f, s_hi = 0.0f;
                        const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                        fast_cb::decodeFastBlock<FixedCB, 2>(
                            raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi, static_cast<std::uint32_t>(b), hsb);
                        if (use_lds) accumDownLds(b, w, s_lo, s_hi);
                        else accumDownGmem(b, w, s_lo, s_hi);
                    }
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return;
            }
        }
#endif
        auto accumDown = [&](int b, std::int32_t (&w)[8], float s_lo, float s_hi) __attribute__((always_inline)) {
            if (use_lds) accumDownLds(b, w, s_lo, s_hi);
            else accumDownGmem(b, w, s_lo, s_hi);
        };
        if constexpr (FixedCB == 7)
        {
            if (__builtin_expect(up.is_sb == 0u && use_lds, 1))
            {
                // First-class Q5_1 (`is_sb == 0`, SbMode=-1) slc-only Ping-Pong A/B MultiRow (43/48L of UD-Q4_K_XL!).
                // Split 4+4 unpack reuses 4 weight VGPRs -> 0B spills with full 2-in-flight slc-only Ping-Pong!
                auto consumeQ51Lds = [&](int b, const fast_cb::FastBlockRaw<7> &raw) __attribute__((always_inline)) {
                    std::int32_t d[RMax]{};
                    {
                        std::int32_t w0 = static_cast<std::int32_t>((raw.p0.x & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 0) & 0xFu));
                        std::int32_t w1 = static_cast<std::int32_t>((raw.p0.y & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 4) & 0xFu));
                        std::int32_t w2 = static_cast<std::int32_t>((raw.p0.z & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 8) & 0xFu));
                        std::int32_t w3 = static_cast<std::int32_t>((raw.p0.w & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 12) & 0xFu));
                        prefill_universal::staticFor<RMax>([&](auto R) {
                            constexpr int r = R.value;
                            if (r < r_count)
                            {
                                const int4 a0 = lds_q8_i4[r * i4_row + b * 2];
                                std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                                dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                                dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                                d[r] = rocm_integer_contract::signedDot4(a0.w, w3, dv);
                            }
                        });
                    }
                    {
                        std::int32_t w4 = static_cast<std::int32_t>(((raw.p0.x >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 16) & 0xFu));
                        std::int32_t w5 = static_cast<std::int32_t>(((raw.p0.y >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 20) & 0xFu));
                        std::int32_t w6 = static_cast<std::int32_t>(((raw.p0.z >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 24) & 0xFu));
                        std::int32_t w7 = static_cast<std::int32_t>(((raw.p0.w >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 28) & 0xFu));
                        const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                        const float s_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
                        prefill_universal::staticFor<RMax>([&](auto R) {
                            constexpr int r = R.value;
                            if (r < r_count)
                            {
                                const int4 a1 = lds_q8_i4[r * i4_row + b * 2 + 1];
                                std::int32_t dv = rocm_integer_contract::signedDot4(a1.x, w4, d[r]);
                                dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                                dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                                dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                                const float2 mt = lds_meta_f2[r * bpr + b];
                                const float c = device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x);
                                const float corr = device_native_quantised_contract::singleScaleCorrection(
                                    static_cast<std::int32_t>(mt.y), s_mn, mt.x);
                                acc[r] = device_fp32_contract::add(
                                    acc[r], device_native_quantised_contract::accumulate(c, corr));
                            }
                        });
                    }
                };
                // First-class Q5_1 (`is_sb == 0`, SbMode=-1) 1-in-flight slc-only MultiRow (proven -0.414 ms vs 2-in-flight at 16 waves/CU!).
#pragma unroll 1
                for (int b = 0; b < bpr; ++b)
                {
                    const auto raw = fast_cb::prefetchFastBlock<7, NT, -1>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                    consumeQ51Lds(b, raw);
                }
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return;
            }
        }
        if constexpr (FixedCB == 6)
        {
            if (__builtin_expect(use_lds, 1))
            {
                // First-class Q5_0 (20B straddling, 33/48L of UD-IQ4_XS!) 1-in-flight slc-only split-4+4 MultiRow:
                // At 8 active waves/CU (480 waves/GPU), 1-in-flight keeps L1D at 10.2 KB < 16 KB (1.00x HBM2!).
                auto consumeQ50Lds = [&](int b, const fast_cb::FastBlockRaw<6> &raw) __attribute__((always_inline)) {
                    std::int32_t d[RMax]{};
                    {
                        std::int32_t w0 = static_cast<std::int32_t>((((raw.p0.x & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 0) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        std::int32_t w1 = static_cast<std::int32_t>((((raw.p0.y & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 4) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        std::int32_t w2 = static_cast<std::int32_t>((((raw.p0.z & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 8) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        std::int32_t w3 = static_cast<std::int32_t>((((raw.p0.w & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 12) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        prefill_universal::staticFor<RMax>([&](auto R) {
                            constexpr int r = R.value;
                            if (r < r_count)
                            {
                                const int4 a0 = lds_q8_i4[r * i4_row + b * 2];
                                std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                                dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                                dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                                d[r] = rocm_integer_contract::signedDot4(a0.w, w3, dv);
                            }
                        });
                    }
                    {
                        std::int32_t w4 = static_cast<std::int32_t>(((((raw.p0.x >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 16) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        std::int32_t w5 = static_cast<std::int32_t>(((((raw.p0.y >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 20) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        std::int32_t w6 = static_cast<std::int32_t>(((((raw.p0.z >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 24) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        std::int32_t w7 = static_cast<std::int32_t>(((((raw.p0.w >> 4u) & 0x0F0F0F0Fu) | native_quantised::q5HighBitsToPackedBytes((raw.qh >> 28) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                        const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                        prefill_universal::staticFor<RMax>([&](auto R) {
                            constexpr int r = R.value;
                            if (r < r_count)
                            {
                                const int4 a1 = lds_q8_i4[r * i4_row + b * 2 + 1];
                                std::int32_t dv = rocm_integer_contract::signedDot4(a1.x, w4, d[r]);
                                dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                                dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                                dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                                const float2 mt = lds_meta_f2[r * bpr + b];
                                acc[r] = device_fp32_contract::add(
                                    acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x));
                            }
                        });
                    }
                };
                // First-class Q5_0 (33/48L of UD-IQ4_XS!) 2-in-flight Ping-Pong A/B slc-only split-4+4 MultiRow!
                auto rA = fast_cb::prefetchFastBlock<6, NT>(up, 0u, static_cast<std::uint32_t>(col));
                int b = 0;
#pragma unroll 1
                for (; b + 1 < bpr; b += 2)
                {
                    const auto rB = fast_cb::prefetchFastBlock<6, NT>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                    consumeQ50Lds(b, rA);
                    if (b + 2 < bpr)
                        rA = fast_cb::prefetchFastBlock<6, NT>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                    consumeQ50Lds(b + 1, rB);
                }
                if (b < bpr)
                    consumeQ50Lds(b, rA);
#pragma unroll
                for (int r = 0; r < RMax; ++r)
                    if (r < r_count) store_fn(r, col, acc[r]);
                return;
            }
        }
        constexpr bool kDownMultiOneInFlight = (FixedCB == 7 || FixedCB == 8 || FixedCB == 13);
        if constexpr (kDownMultiOneInFlight)
        {
#pragma unroll 1
            for (int b = 0; b < bpr; ++b)
            {
                const auto cur = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(col));
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(cur, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                accumDown(b, w, s_lo, s_hi);
            }
        }
        else if (__builtin_expect(use_lds, 1))
        {
            auto consumeLds = [&](int b, const fast_cb::FastBlockRaw<FixedCB> &raw) __attribute__((always_inline)) {
                std::int32_t w[8];
                float s_lo = 0.0f, s_hi = 0.0f;
                const std::uint32_t lin = static_cast<std::uint32_t>(b) * up.n + static_cast<std::uint32_t>(col);
                fast_cb::decodeFastBlock<FixedCB>(raw, up, lin, decoder, nullptr, nullptr, w, s_lo, s_hi);
                accumDownLds(b, w, s_lo, s_hi);
            };
            auto rA = fast_cb::prefetchFastBlock<FixedCB, NT>(up, 0u, static_cast<std::uint32_t>(col));
            int b = 0;
#pragma unroll 1
            for (; b + 1 < bpr; b += 2)
            {
                const auto rB = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col));
                consumeLds(b, rA);
                if (b + 2 < bpr)
                    rA = fast_cb::prefetchFastBlock<FixedCB, NT>(up, static_cast<std::uint32_t>(b + 2), static_cast<std::uint32_t>(col));
                consumeLds(b + 1, rB);
            }
            if (b < bpr)
                consumeLds(b, rA);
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
     * @brief Single-launch 1024-thread (60 CTAs on MI50) persistent cooperative HCFFN megakernel.
     */
    template <int HcCB, int ShGuCB, int ShDnCB, int RoutedGuCB, int RoutedDnCB>
    __global__ __launch_bounds__(kThreads1024, 1)
    void groupedVerifierHCFFNKernel(GroupedVerifierHCFFNInvocation inv)
    {
        static_assert(HcCB == 19, "1024-thread fast HCFFN shards require Q8_0 HC prefix");
        static_assert(fast_cb::kHasFastPath<ShGuCB> && fast_cb::kHasFastPath<ShDnCB> &&
                      fast_cb::kHasFastPath<RoutedGuCB> && fast_cb::kHasFastPath<RoutedDnCB>,
                      "1024-thread fast HCFFN shards require fast codebooks");

        __shared__ VerifierHCFFN1024Shared shared;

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

        // Phases 1..3: 60x1024 HC Prefix (3 grid barriers, ZERO P2c, ZERO global mixed_q8!)
        executeVerifierHCPrefix1024Q8<false, true>(inv.hc, sc.hc, live, shared.u.prefix, barrier_phase);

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
        gridBarrier1024(sc.hc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Prepare Persistent 64 KB AS3 LDS Layout for Phase 5 (100% ds_read, ZERO flat_load!)
        // Host admission guarantees `lds_fixed_bytes + 4096 <= kHCFFN1024ArenaBytes` for fast shards.
        // =====================================================================
        const int h_bpr = __builtin_amdgcn_readfirstlane(H >> 5);
        constexpr std::size_t kIQGridBytes =
            (RoutedGuCB == 12) ? (256u * sizeof(std::uint32_t)) :
            (RoutedGuCB == 13) ? (1024u * sizeof(std::uint64_t)) : 0u;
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
            (RoutedGuCB == 13) ? reinterpret_cast<const std::uint64_t *>(shared.u.raw + iq_off) : nullptr;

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
            else if constexpr (RoutedGuCB == 13)
            {
                auto *dst = reinterpret_cast<std::uint64_t *>(shared.u.raw + iq_off);
                dst[tid] = decoder.d_iq2s_grid[tid];
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        };

        // =====================================================================
        // Phase 4bc + Overlapped 4-Col 40-CTA 1.00x-Weight Shared GU:
        //   - CTA 0: 16-wave parallel DPP Top-K + 1-shot parallel ActiveDir validation (ZERO flat_loads in TopK & P5!)
        //   - CTAs 1..40 (M<=8): 4-col 8-row acc[1] Shared GU -> sc.sharedRaw() (5 KB), hidden behind CTA 0!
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

            // Build 2-bucket Active-Expert Directory (Heavy FIRST, Single LAST!) on CTA 0 using L1-hot
            // `bank.local_compute_mask` (512 B = 0.05 us!), and publish `mask_all[0..15]` into dead
            // `sc.routerLogits()` so ALL 60 CUs validate `selectMoEIntermediateShardRow` in parallel right after Bar5!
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
            {
                reinterpret_cast<std::uint32_t *>(sc.routerLogits())[tid] = shared.u.dir.mask_all[tid];
            }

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
                    if (tid >= d)
                    {
                        inc_h += up_h;
                        inc_s += up_s;
                    }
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
        }
        else
        {
            // CTAs 1..59: stage persistent 64 KB LDS mixed_q8 + IQ grid, then overlap ALL Shared GU!
            stageMixedAndIQToLds();
            const int sh_gdim = gdim - 1;
#pragma unroll 1
            for (int tile = bid - 1; tile < sh_tiles; tile += sh_gdim)
                runShared4Tile(tile);
        }
        // ZERO `s_dcache_inv`! All CTA-0-written scratch is read via ONE shared VMEM L1D buffer_rsrc
        // (`r_scratch`, 4 SGPRs total, ZERO vmcnt(0) stalls!), keeping immutable `bank`/`rt`/`inv` hot in K$!
        gridBarrier1024<false>(sc.hc.bar, grid_size, barrier_phase, (bid == 0) || ((bid - 1) < sh_tiles));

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

        // Right after Bar5:
        //   - ALL 60 CUs validate `selectMoEIntermediateShardRow` in parallel (~1 selected expert/CU = 0.3 us!),
        //   - CTA 0 stages its LDS (and handles Shared GU if gdim==1),
        //   - CTAs 1..59 quantize compact 5 KB `shared_sw_tmp` -> `shared_q8/meta` in 0.2 us (ZERO extra barrier!).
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
                        {
                            __builtin_trap();
                        }
                    }
                }
            }
            const int sh_q8_blks = live * fs_blocks;
            const int sg = tid >> 5;
            const int wl = tid & 31;
            if (bid == 0)
            {
                stageMixedAndIQToLds();
                if (__builtin_expect(gdim == 1, 0))
                {
#pragma unroll 1
                    for (int tile = 0; tile < sh_tiles; ++tile)
                        runShared4Tile(tile);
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
        }

        // =====================================================================
        // Phase 5: 1-Pass 1024-Thread (`32 cols x 16 K-parts x 2 mats`) Persistent-LDS Routed GU!
        // =====================================================================
        const int n_active = static_cast<int>(__builtin_amdgcn_readfirstlane(
            scLoad32(fast_cb::uniformPtr(sc.numActiveExperts()), 0u)));
        {
            const std::int32_t *g_act_eid = fast_cb::uniformPtr(sc.activeExpertIds());
            const std::int32_t *g_act_cnt = fast_cb::uniformPtr(sc.activeSlotCounts());
            const std::int16_t *g_act_slots = fast_cb::uniformPtr(sc.activeSlots());
            std::int8_t *routed_q8 = sc.routedQ8();
            float2 *routed_meta = sc.routedMeta();
            const int fr_blocks = __builtin_amdgcn_readfirstlane(Fr >> 5);
            const int routed_tiles = n_active * fr_blocks;
            std::uint32_t *p5_ctr = sc.phase5TileCounter();
            constexpr int kP5MultiRMax = 4;

            // Static zero-atomic first wave (`rt_tile = bid`) eliminates 60-CTA startup atomic contention,
            // followed by 1-tile dynamic steal starting at `gdim` for perfect heavy/light load balance!
            int rt_tile = (bid < routed_tiles) ? bid : -1;
#pragma unroll 1
            while (rt_tile >= 0)
            {
                const int u = (fr_blocks == 5) ? (rt_tile / 5) : (rt_tile / fr_blocks);
                const int blk = rt_tile - u * fr_blocks;
                const int col_base = blk << 5;
                const int eid = static_cast<int>(__builtin_amdgcn_readfirstlane(
                    scLoad32(g_act_eid, static_cast<std::uint32_t>(u))));
                const int count = static_cast<int>(__builtin_amdgcn_readfirstlane(
                    scLoad32(g_act_cnt, static_cast<std::uint32_t>(u))));
                const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);

                if (count == 1)
                {
                    const int sl = static_cast<int>(static_cast<std::int16_t>(__builtin_amdgcn_readfirstlane(
                        scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap)))));
                    const int srow = (top_k == 10) ? (sl / 10) : (sl / top_k);
                    fusedGateUpSingleRow1024<RoutedGuCB>(
                        ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr, H,
                        srow, sl, blk, fr_blocks, p5_mixed_q8, p5_mixed_meta,
                        routed_q8, routed_meta, decoder, iq3_lds, iq2_lds, p5_fold);
                }
                else
                {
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
                                const int sl = static_cast<int>(static_cast<std::int16_t>(__builtin_amdgcn_readfirstlane(
                                    scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap + r0 + r)))));
                                src_rows[r] = (top_k == 10) ? (sl / 10) : (sl / top_k);
                            }
                        }
                        fusedGateUpMultiRow1024<RoutedGuCB, kP5MultiRMax>(
                            ed.gate, ed.up, inv.routed_gate_k_partitions, col_base, Fr, H,
                            rc, src_rows, p5_mixed_q8, p5_mixed_meta,
                            decoder, iq3_lds, iq2_lds, p5_fold, fold_cap_rows,
                            [&](int lane_r, int cl, float gv, float uv) __attribute__((always_inline)) {
                                const float sw = rocm::decode_equivalent::swigluValue(gv, uv);
                                const int sl = static_cast<int>(static_cast<std::int16_t>(
                                    scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap + r0 + lane_r))));
                                const std::size_t elem_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(Fr) + col_base + cl;
                                const std::size_t blk_off = static_cast<std::size_t>(sl) * static_cast<std::size_t>(fr_blocks) + blk;
                                quantizeBlock32MoE1024(sw, routed_q8, routed_meta, elem_off, blk_off);
                            });
                        if (r0 + kP5MultiRMax < count)
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    }
                }
                if (routed_tiles <= gdim)
                {
                    rt_tile = -1;
                }
                else
                {
                    const int nxt = claimNextTile1024<1u>(p5_ctr, routed_tiles - gdim, shared.dyn_tile);
                    rt_tile = (nxt >= 0) ? (gdim + nxt) : -1;
                }
            }
        }
        gridBarrier1024<false>(sc.hc.bar, grid_size, barrier_phase, true);

        // =====================================================================
        // Phase 6: Independent Wave64 Zero-Barrier Dynamic Direct Down!
        //   - Wave-private LDS activation staging (ZERO vmcnt pollution!)
        //   - Full 16 waves/CU (960 waves/GPU) HBM2 concurrency + Disjoint Shared/Routed handoff!
        // =====================================================================
        {
            const std::int32_t *g_act_eid = fast_cb::uniformPtr(sc.activeExpertIds());
            const std::int32_t *g_act_cnt = fast_cb::uniformPtr(sc.activeSlotCounts());
            const std::int16_t *g_act_slots = fast_cb::uniformPtr(sc.activeSlots());
            const float *slot_wt = fast_cb::uniformPtr(sc.slotWeight());
            const std::int8_t *routed_q8 = fast_cb::uniformPtr(sc.routedQ8());
            const float2 *routed_meta = fast_cb::uniformPtr(sc.routedMeta());
            float *shared_raw = sc.sharedRaw();

#if defined(__GFX9__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64))
            constexpr int kP6WaveW = 64;
            constexpr int kP6Waves = 16;
            constexpr std::size_t kP6WaveLdsBytes = 3840u; // 16 * 3840 = 61,440 B <= 64,000 B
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
                std::uint32_t *p6_ctr = sc.phase6TileCounter();

                const int total_waves = gdim * kP6Waves;
                // Stripe across ALL 60 CUs so every CU gets an identical mix of Shared & Routed heavy/light tiles!
                const int wave_gid = wave_id * gdim + bid;

                if (__builtin_expect(direct_ok, 1))
                {
                    const int initial_routed = (total_waves > sh_dn_tiles) ? (total_waves - sh_dn_tiles) : 0;
                    int rt_tile = -1;
                    if (wave_gid < sh_dn_tiles)
                    {
                        // Shared Down on waves 0..sh_dn_tiles-1 (1.00x weight read for M<=8 on Q8_0).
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
                        const int eid = static_cast<int>(__builtin_amdgcn_readfirstlane(
                            scLoad32(g_act_eid, static_cast<std::uint32_t>(u))));
                        const int count = static_cast<int>(__builtin_amdgcn_readfirstlane(
                            scLoad32(g_act_cnt, static_cast<std::uint32_t>(u))));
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
                                    const int sl = static_cast<int>(static_cast<std::int16_t>(__builtin_amdgcn_readfirstlane(
                                        scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap + r0 + r)))));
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
                            const int eid = static_cast<int>(__builtin_amdgcn_readfirstlane(
                                scLoad32(g_act_eid, static_cast<std::uint32_t>(u))));
                            const int count = static_cast<int>(__builtin_amdgcn_readfirstlane(
                                scLoad32(g_act_cnt, static_cast<std::uint32_t>(u))));
                            const auto &ed = *fast_cb::uniformPtr(&bank.experts[eid]);
                            for (int ri = 0; ri < count; ++ri)
                            {
                                const int sl = static_cast<int>(static_cast<std::int16_t>(
                                    scLoad16(g_act_slots, static_cast<std::uint32_t>(u * cap + ri))));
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
        // Phase 7: Wave-Uniform Zero-Division 4-Wide-Prefetched RouteFold + SharedGateAdd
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
                for (int w_gid = bid * 16 + wave; w_gid < total_w; w_gid += w_stride)
                {
                    const int row = static_cast<int>((static_cast<unsigned>(w_gid) * 1639u) >> 16u);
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
