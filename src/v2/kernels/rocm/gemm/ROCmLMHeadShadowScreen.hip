/**
 * @file ROCmLMHeadShadowScreen.hip
 * @brief Track 70 Certified Q4_0_L2opt M=1 LMHead Shadow Screen kernels for ROCm (gfx906 & gfx1100).
 *
 * Implements the three backend-symmetric entry points declared in ROCmQuantisedGemmKernelInternal.h:
 *   1. `rocmLMHeadShadow_buildWeights`      - Cold startup GPU builder: produces coalesced block-major
 *                                             Q4_0_L2opt shadow (`qs`, `ds`, outward FP64->FP16 `radii`)
 *                                             and bit-identical row-major native `Q8_0`/`Q6_K` planes.
 *   2. `rocmLMHeadShadow_screenAndSeed`     - Phase A: fused leader blk32-Q8 quantization + exact norm
 *                                             + SLC 128-bit Q4_0 Pass 1 + grid seed argmax + exact Seed1.
 *   3. `rocmLMHeadShadow_compactAndRefine`  - Phase B: wave-portable ballot Compact(`!(ub < tau_global)`)
 *                                             + bounded persistent row-major Pass 2 in exact canonical
 *                                             `kb`-partitioned 0-ULP arithmetic order.
 *
 * All kernels are wave-size-portable (`warpSize` 64 on gfx906, 32 on gfx1100), capture-safe on exact
 * non-null streams, self-resetting (zero per-token memset/sync), and compile with 0B register spills.
 */

#include "collective/PeerPushReduction.h"
#include "kernels/common/LMHeadShadowScreenContract.h"
#include "kernels/common/NativeTileCompletion.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedDecodeEquivalentMath.h"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"
#include "../../../backends/rocm/HipDeviceGuard.h"
#include "../../../backends/rocm/ROCmHardwareMetadata.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace
{
    constexpr float kShadowArgmaxNegMax = -3.402823466e+38f;
    constexpr int32_t kShadowArgmaxMaxIdx = 2147483647;
    constexpr int kShadowMaxLdsAsumBlocks = 512;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
    struct ShadowSlcView
    {
        __amdgpu_buffer_rsrc_t rsrc;
    };

    __device__ __forceinline__ ShadowSlcView makeShadowSlcView(const void *base) noexcept
    {
        const auto bits = reinterpret_cast<std::uintptr_t>(base);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
        void *ubase = reinterpret_cast<void *>((std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
        return {__builtin_amdgcn_make_buffer_rsrc(ubase, 0, 0x7FFFFFFFu, 0x00020000u)};
    }

    __device__ __forceinline__ uint4 shadowNtLoadU4(ShadowSlcView v, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const u32x4 r = __builtin_amdgcn_raw_buffer_load_b128(
            v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 3);
        return make_uint4(r[0], r[1], r[2], r[3]);
    }

    __device__ __forceinline__ std::uint16_t shadowSlcLoadU16(ShadowSlcView v, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        return static_cast<std::uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(
            v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2));
    }
#else
    struct ShadowSlcView
    {
        const std::uint8_t *base;
    };

    __device__ __forceinline__ ShadowSlcView makeShadowSlcView(const void *base) noexcept
    {
        return {static_cast<const std::uint8_t *>(base)};
    }

    __device__ __forceinline__ uint4 shadowNtLoadU4(ShadowSlcView v, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        return *reinterpret_cast<const uint4 *>(v.base + static_cast<std::size_t>(voff) + static_cast<std::size_t>(soff));
    }

    __device__ __forceinline__ std::uint16_t shadowSlcLoadU16(ShadowSlcView v, std::uint32_t voff, std::uint32_t soff) noexcept
    {
        return *reinterpret_cast<const std::uint16_t *>(v.base + static_cast<std::size_t>(voff) + static_cast<std::size_t>(soff));
    }
#endif

    __device__ __forceinline__ float shadowHalfToFloat(std::uint16_t bits) noexcept
    {
        __half h;
        __builtin_memcpy(&h, &bits, sizeof(bits));
        return __half2float(h);
    }

    __device__ __forceinline__ std::uint16_t shadowFloatToHalfBits(float v) noexcept
    {
        __half h = __float2half(v);
        std::uint16_t bits;
        __builtin_memcpy(&bits, &h, sizeof(bits));
        return bits;
    }

    __device__ __forceinline__ float shadowRoundToHalfFloat(float v) noexcept
    {
        return shadowHalfToFloat(shadowFloatToHalfBits(v));
    }

    __device__ __forceinline__ std::uint16_t shadowOutwardF16FromF64(double target) noexcept
    {
        if (!(target > 0.0))
            return 0u;
        if (target >= 65504.0)
            return 0x7C00u; // +inf guarantees safe upper enclosure even for extreme synthetic rows
        std::uint16_t bits = shadowFloatToHalfBits(static_cast<float>(target));
        if ((bits & 0x7FFFu) >= 0x7C00u)
            return 0x7C00u;
        while (bits > 0u)
        {
            const std::uint16_t prev = static_cast<std::uint16_t>(bits - 1u);
            if (static_cast<double>(shadowHalfToFloat(prev)) >= target)
                bits = prev;
            else
                break;
        }
        while (bits < 0x7C00u)
        {
            if (static_cast<double>(shadowHalfToFloat(bits)) >= target)
                break;
            ++bits;
        }
        return bits;
    }

    __device__ __forceinline__ float shadowOutwardF32FromF64(double target) noexcept
    {
        if (!(target > 0.0))
            return 0.0f;
        float f = static_cast<float>(target);
        if (static_cast<double>(f) < target)
            f = nextafterf(f, 3.402823466e+38f);
        return f;
    }

    __device__ __forceinline__ std::uint32_t shadowQ6ExpandSignedQhValu(std::uint32_t packed_fields) noexcept
    {
        const std::uint32_t sep_nib = (packed_fields | (packed_fields << 12)) & 0x000F000Fu;
        const std::uint32_t sel = (sep_nib * 0x00000041u) & 0x03030303u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
        return __builtin_amdgcn_perm(0u, 0x1000F0E0u, sel);
#else
        std::uint32_t out = 0u;
        for (int i = 0; i < 4; ++i)
        {
            const std::uint32_t p = (packed_fields >> (i * 2)) & 3u;
            const std::uint32_t byte = (p == 0u) ? 0xE0u : (p == 1u) ? 0xF0u : (p == 2u) ? 0x00u : 0x10u;
            out |= (byte << (i * 8));
        }
        return out;
#endif
    }

    __device__ __forceinline__ int4 shadowLoadScalarInt4(const int4 *base, int idx) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
        const int iu = __builtin_amdgcn_readfirstlane(idx);
        const auto bits = reinterpret_cast<std::uintptr_t>(base);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
        using RawI4 = int __attribute__((ext_vector_type(4)));
        const auto *cptr = reinterpret_cast<const RawI4 __attribute__((address_space(4))) *>(
            (std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
        const RawI4 v = cptr[iu];
        return make_int4(v[0], v[1], v[2], v[3]);
#else
        return base[idx];
#endif
    }

    __device__ __forceinline__ float shadowLoadScalarF32(const float *base, int idx) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
        const int iu = __builtin_amdgcn_readfirstlane(idx);
        const auto bits = reinterpret_cast<std::uintptr_t>(base);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
        const auto *cptr = reinterpret_cast<const float __attribute__((address_space(4))) *>(
            (std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
        return cptr[iu];
#else
        return base[idx];
#endif
    }

    struct ShadowInt8Vec
    {
        int4 lo;
        int4 hi;
    };

    __device__ __forceinline__ ShadowInt8Vec shadowLoadScalarInt8(const int8_t *base, int blk) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
        const int iu = __builtin_amdgcn_readfirstlane(blk);
        const auto bits = reinterpret_cast<std::uintptr_t>(base);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
        using RawI8x8 = int __attribute__((ext_vector_type(8)));
        const auto *cptr = reinterpret_cast<const RawI8x8 __attribute__((address_space(4))) *>(
            (std::uintptr_t(hi) << 32) | std::uintptr_t(lo));
        const RawI8x8 v = cptr[iu];
        return {make_int4(v[0], v[1], v[2], v[3]), make_int4(v[4], v[5], v[6], v[7])};
#else
        const auto *p = reinterpret_cast<const int4 *>(base);
        return {p[blk << 1], p[(blk << 1) + 1]};
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
    // Canonical order-preserving float -> uint32 key:
    //   - NaN maps to 0u (never beats any finite/infinite float)
    //   - -0.0f canonicalizes to +0.0f so exact float equality (-0.0f == +0.0f) tie-breaks identically
    //   - Every finite float (including -FLT_MAX -> 0x00800000u) maps strictly > 0u.
    __device__ __forceinline__ std::uint32_t shadowFloatToOrdU32(float v) noexcept
    {
        if (v != v)
            return 0u;
        const std::uint32_t raw = __float_as_uint(v);
        const std::uint32_t u = (raw == 0x80000000u) ? 0u : raw;
        const std::uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
        return u ^ mask;
    }

    __device__ __forceinline__ float shadowOrdU32ToFloat(std::uint32_t k) noexcept
    {
        const std::uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
        return __uint_as_float(k ^ mask);
    }

    // Zero-ds_bpermute DPP wave64 u32 max (~24 cycles vs ~360 cycles for 6x __shfl_down).
    __device__ __forceinline__ std::uint32_t shadowWaveMaxU32Dpp(std::uint32_t x) noexcept
    {
        asm volatile(
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 row_shl:4 row_mask:0xf bank_mask:0x5\n\t"
            "s_nop 1\n\t"
            "v_max_u32_dpp %0, %0, %0 row_shl:8 row_mask:0xf bank_mask:0x1"
            : "+v"(x));
        const std::uint32_t m0 = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 0));
        const std::uint32_t m1 = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 16));
        const std::uint32_t m2 = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 32));
        const std::uint32_t m3 = static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(x), 48));
        return max(max(m0, m1), max(m2, m3));
    }

    __device__ __forceinline__ void shadowWaveArgmaxU32Fast(
        std::uint32_t k, int32_t idx, std::uint32_t &out_k, int32_t &out_i) noexcept
    {
        const std::uint32_t bk = shadowWaveMaxU32Dpp(k);
        const unsigned long long hm = __ballot(k == bk);
        int32_t win_i;
        if (__builtin_expect((hm & (hm - 1ull)) == 0ull, 1))
        {
            const int wl0 = __ffsll(static_cast<long long>(hm)) - 1;
            win_i = __builtin_amdgcn_readlane(idx, wl0);
        }
        else
        {
            const std::uint32_t cand = (k == bk) ? static_cast<std::uint32_t>(idx) : static_cast<std::uint32_t>(kShadowArgmaxMaxIdx);
            win_i = static_cast<int32_t>(~shadowWaveMaxU32Dpp(~cand));
        }
        out_k = bk;
        out_i = win_i;
    }

    __device__ __forceinline__ void shadowWaveArgmaxF32Dpp(
        float v, int32_t idx, float &out_v, int32_t &out_i) noexcept
    {
        const std::uint32_t k = shadowFloatToOrdU32(v);
        const std::uint32_t bk = shadowWaveMaxU32Dpp(k);
        const unsigned long long hm = __ballot(k == bk);
        int win_lane = 0;
        if (__builtin_expect((hm & (hm - 1ull)) == 0ull, 1))
        {
            win_lane = __ffsll(static_cast<long long>(hm)) - 1;
            out_i = __builtin_amdgcn_readlane(idx, win_lane);
        }
        else
        {
            const std::uint32_t cand = (k == bk) ? static_cast<std::uint32_t>(idx) : static_cast<std::uint32_t>(kShadowArgmaxMaxIdx);
            out_i = static_cast<int32_t>(~shadowWaveMaxU32Dpp(~cand));
            const unsigned long long hm_i = __ballot(k == bk && idx == out_i);
            win_lane = __ffsll(static_cast<long long>(hm_i)) - 1;
        }
        out_v = __uint_as_float(static_cast<std::uint32_t>(
            __builtin_amdgcn_readlane(static_cast<int>(__float_as_uint(v)), win_lane)));
    }
#endif

    // =========================================================================
    // 1. Cold Startup Builder: block-major native -> Q4_0_L2opt shadow + radii + row-major native
    // =========================================================================
    template <bool IsQ6K, bool Coded>
    __global__ __launch_bounds__(256, 1) void k_rocm_build_lmhead_shadow_t(
        const std::uint8_t *__restrict__ bm_payload,
        const ::llaminar2::rocm_native_metadata::MetadataPlanes bm_meta,
        llaminar2::LMHeadShadowMutableDeviceView dst)
    {
        const int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (col >= dst.N)
            return;

        const int N = dst.N;
        const int blocks = dst.blocks_per_row;
        const std::size_t col_sz = static_cast<std::size_t>(col);
        const std::size_t n_sz = static_cast<std::size_t>(N);
        const std::uint32_t sb_phase = dst.superblock_phase;

        double e2 = 0.0;
        double w2 = 0.0;
        double q2 = 0.0;

        std::uint32_t cached_sb = 0xFFFFFFFFu;
        std::uint16_t cached_sb_d = 0u;

        auto extract_q8_elem = [](const int4 &w0, const int4 &w1, int j) __attribute__((always_inline)) -> int {
            const int word = (j < 16) ? ((j < 4) ? w0.x : (j < 8) ? w0.y : (j < 12) ? w0.z : w0.w)
                                      : ((j < 20) ? w1.x : (j < 24) ? w1.y : (j < 28) ? w1.z : w1.w);
            return static_cast<int>(static_cast<std::int8_t>((word >> ((j & 3) * 8)) & 0xFF));
        };

        auto extract_q6_elem = [](std::uint32_t ql0, std::uint32_t ql1, std::uint32_t ql2, std::uint32_t ql3,
                                  std::uint32_t qh0, std::uint32_t qh1, int j) __attribute__((always_inline)) -> int {
            const int hi_half = (j >= 16) ? 1 : 0;
            const int idx16 = j & 15;
            const int g = idx16 >> 2;
            const int lane4 = idx16 & 3;
            const std::uint32_t qlw = (g == 0) ? ql0 : (g == 1) ? ql1 : (g == 2) ? ql2 : ql3;
            const std::uint32_t qhw = hi_half ? qh1 : qh0;
            const std::uint32_t lo_nib = ((qlw >> (hi_half * 4 + lane4 * 8)) & 0xFu);
            const std::uint32_t hi_bits = ((qhw >> (g * 8 + lane4 * 2)) & 3u) << 4;
            return static_cast<int>(lo_nib | hi_bits) - 32;
        };

#pragma unroll 1
        for (int b = 0; b < blocks; ++b)
        {
            const std::size_t bm_idx = static_cast<std::size_t>(b) * n_sz + col_sz;

            int4 q8_w0{}, q8_w1{};
            std::uint32_t q6_ql0 = 0u, q6_ql1 = 0u, q6_ql2 = 0u, q6_ql3 = 0u, q6_qh0 = 0u, q6_qh1 = 0u;
            float ws_lo = 0.0f;
            float ws_hi = 0.0f;

            if constexpr (!IsQ6K)
            {
                const auto *src_p = reinterpret_cast<const int4 *>(bm_payload + bm_idx * 32u);
                q8_w0 = src_p[0];
                q8_w1 = src_p[1];
                const std::uint16_t s_u16 = static_cast<const std::uint16_t *>(bm_meta.primary)[bm_idx];
                ws_lo = shadowHalfToFloat(s_u16);
                ws_hi = ws_lo;
            }
            else
            {
                const auto *src_p = reinterpret_cast<const std::uint32_t *>(bm_payload + bm_idx * 24u);
                q6_ql0 = src_p[0];
                q6_ql1 = src_p[1];
                q6_ql2 = src_p[2];
                q6_ql3 = src_p[3];
                q6_qh0 = src_p[4];
                q6_qh1 = src_p[5];

                std::uint16_t d_word = 0u;
                std::uint16_t sc_word = 0u;
                if constexpr (Coded)
                {
                    sc_word = static_cast<const std::uint16_t *>(bm_meta.primary)[bm_idx];
                    const std::uint32_t sb = (static_cast<std::uint32_t>(b) + sb_phase) >> 3;
                    if (sb != cached_sb)
                    {
                        cached_sb = sb;
                        cached_sb_d = static_cast<const std::uint16_t *>(bm_meta.secondary)[static_cast<std::size_t>(sb) * n_sz + col_sz];
                    }
                    d_word = cached_sb_d;
                }
                else
                {
                    d_word = static_cast<const std::uint16_t *>(bm_meta.primary)[bm_idx];
                    sc_word = static_cast<const std::uint16_t *>(bm_meta.secondary)[bm_idx];
                }
                const auto ds = rocm_native_quantised_load_dual_weight_scales<8>(d_word, sc_word);
                ws_lo = ds.low;
                ws_hi = ds.high;
            }

            auto eval_w = [&](int j) __attribute__((always_inline)) -> float {
                if constexpr (!IsQ6K)
                    return ws_lo * static_cast<float>(extract_q8_elem(q8_w0, q8_w1, j));
                else
                    return ((j < 16) ? ws_lo : ws_hi) *
                           static_cast<float>(extract_q6_elem(q6_ql0, q6_ql1, q6_ql2, q6_ql3, q6_qh0, q6_qh1, j));
            };

            float amax = 0.0f;
#pragma unroll 1
            for (int j = 0; j < 32; ++j)
                amax = fmaxf(amax, fabsf(eval_w(j)));

            if (!(amax > 0.0f))
            {
                dst.shadow_q4_ds[bm_idx] = 0u;
                *reinterpret_cast<uint4 *>(dst.shadow_q4_qs + bm_idx * 16u) =
                    make_uint4(0x88888888u, 0x88888888u, 0x88888888u, 0x88888888u);
                continue;
            }

            // 5-iteration L2-optimal FP16 scale refinement for Q4_0_L2opt (zero register arrays -> 0B spills)
            float cand_d = amax / 7.5f;
            float best_d = shadowRoundToHalfFloat(cand_d);
            double best_be = 1e300;
#pragma unroll 1
            for (int it = 0; it < 5; ++it)
            {
                const float df = shadowRoundToHalfFloat(cand_d);
                if (!(df > 0.0f))
                    break;
                const float inv_d = 1.0f / df;
                double num = 0.0;
                double den = 0.0;
                double be = 0.0;
#pragma unroll 1
                for (int j = 0; j < 32; ++j)
                {
                    const float wv = eval_w(j);
                    const int qi = max(-8, min(7, static_cast<int>(rintf(wv * inv_d))));
                    const double qd = static_cast<double>(qi);
                    const double wd = static_cast<double>(wv);
                    num += wd * qd;
                    den += qd * qd;
                    const double diff = wd - static_cast<double>(df) * qd;
                    be += diff * diff;
                }
                if (be < best_be)
                {
                    best_be = be;
                    best_d = df;
                }
                if (den > 0.0)
                    cand_d = static_cast<float>(num / den);
            }

            const std::uint16_t best_d_u16 = shadowFloatToHalfBits(best_d);
            const float df = shadowHalfToFloat(best_d_u16);
            const float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;

            std::uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
#pragma unroll 1
            for (int j = 0; j < 16; ++j)
            {
                const float w0v = eval_w(j);
                const float w1v = eval_w(j + 16);
                const int q0i = max(-8, min(7, static_cast<int>(rintf(w0v * inv_d))));
                const int q1i = max(-8, min(7, static_cast<int>(rintf(w1v * inv_d))));
                const std::uint32_t shifted =
                    (static_cast<std::uint32_t>(q0i + 8) | (static_cast<std::uint32_t>(q1i + 8) << 4))
                    << ((j & 3) * 8);
                const int grp = j >> 2;
                if (grp == 0) p0 |= shifted;
                else if (grp == 1) p1 |= shifted;
                else if (grp == 2) p2 |= shifted;
                else p3 |= shifted;

                const double wd0 = static_cast<double>(w0v);
                const double wd1 = static_cast<double>(w1v);
                const double qd0 = static_cast<double>(df) * static_cast<double>(q0i);
                const double qd1 = static_cast<double>(df) * static_cast<double>(q1i);
                const double d0 = wd0 - qd0;
                const double d1 = wd1 - qd1;
                e2 += d0 * d0 + d1 * d1;
                w2 += wd0 * wd0 + wd1 * wd1;
                q2 += qd0 * qd0 + qd1 * qd1;
            }

            dst.shadow_q4_ds[bm_idx] = best_d_u16;
            *reinterpret_cast<uint4 *>(dst.shadow_q4_qs + bm_idx * 16u) = make_uint4(p0, p1, p2, p3);
        }

        const double target_r =
            sqrt(e2 * (1.0 + 1e-12) + 1e-30) +
            static_cast<double>(blocks + 4) * 1.2e-7 * (sqrt(w2) + sqrt(q2));
        dst.shadow_radii[col] = shadowOutwardF16FromF64(target_r);
    }

    // =========================================================================
    // 2. Shared wave-portable 16-lane exact 0-ULP single-row evaluator (0 LDS! Seed1 & Pass 2)
    // =========================================================================
    template <bool IsQ6K, bool Coded>
    __device__ __forceinline__ float rocm_eval_row_exact_0ulp_16lane_t(
        int row,
        const int8_t *__restrict__ A,
        const float *__restrict__ block_scales,
        const llaminar2::LMHeadShadowDeviceView &shadow,
        int partitions,
        int sg_lane,
        int sg_base_lane) noexcept
    {
        const int blocks = shadow.blocks_per_row;
        const int per = (blocks + partitions - 1) / partitions;
        const std::size_t n_sz = static_cast<std::size_t>(shadow.N);
        const std::size_t row_sz = static_cast<std::size_t>(row);
        const int4 *a4_src = reinterpret_cast<const int4 *>(A);

        float tot = 0.0f;
        float pacc = 0.0f;
        int in_part = 0;
        int completed_parts = 0;

#pragma unroll 1
        for (int c = 0; c < blocks; c += 16)
        {
            const int b = c + sg_lane;
            float blk_term = 0.0f;
            if (b < blocks)
            {
                const std::size_t bm_idx = static_cast<std::size_t>(b) * n_sz + row_sz;
                const int4 alo = a4_src[b << 1];
                const int4 ahi = a4_src[(b << 1) + 1];
                const float as = block_scales[b];

                if constexpr (!IsQ6K)
                {
                    const auto *wp = reinterpret_cast<const int4 *>(shadow.bm_native_pay + bm_idx * 32u);
                    const int4 w0 = wp[0];
                    const int4 w1 = wp[1];
                    int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(alo.x, w0.x, 0);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.y, w0.y, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.z, w0.z, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.w, w0.w, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.x, w1.x, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.y, w1.y, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.z, w1.z, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.w, w1.w, d);
                    const float ws = rocm_native_quantised_load_single_weight_scale<19>(
                        shadow.bm_native_pri[bm_idx], 0u);
                    blk_term = llaminar2::device_native_quantised_contract::singleScaleBlock(d, ws, as);
                }
                else
                {
                    const auto *wp = reinterpret_cast<const std::uint32_t *>(shadow.bm_native_pay + bm_idx * 24u);
                    const std::uint32_t ql0 = wp[0];
                    const std::uint32_t ql1 = wp[1];
                    const std::uint32_t ql2 = wp[2];
                    const std::uint32_t ql3 = wp[3];
                    const std::uint32_t qh0 = wp[4];
                    const std::uint32_t qh1 = wp[5];

                    int32_t dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.x, static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu(qh0 & 0xFFu)), 0);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.y, static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu((qh0 >> 8) & 0xFFu)), dlo);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.z, static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu((qh0 >> 16) & 0xFFu)), dlo);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.w, static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu(qh0 >> 24)), dlo);

                    int32_t dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.x, static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu(qh1 & 0xFFu)), 0);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.y, static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu((qh1 >> 8) & 0xFFu)), dhi);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.z, static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu((qh1 >> 16) & 0xFFu)), dhi);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.w, static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | shadowQ6ExpandSignedQhValu(qh1 >> 24)), dhi);

                    std::uint16_t d_word = 0u;
                    std::uint16_t sc_word = 0u;
                    if constexpr (Coded)
                    {
                        sc_word = shadow.bm_native_pri[bm_idx];
                        const std::uint32_t sb = (static_cast<std::uint32_t>(b) + shadow.superblock_phase) >> 3;
                        d_word = shadow.bm_native_sec[static_cast<std::size_t>(sb) * n_sz + row_sz];
                    }
                    else
                    {
                        d_word = shadow.bm_native_pri[bm_idx];
                        sc_word = shadow.bm_native_sec[bm_idx];
                    }
                    const auto ws = rocm_native_quantised_load_dual_weight_scales<8>(d_word, sc_word);
                    blk_term = llaminar2::device_native_quantised_contract::dualScaleBlock(
                        dlo, dhi, ws.low, ws.high, as);
                }
            }

            const int cnt = min(16, blocks - c);
            if (partitions == 1)
            {
#pragma unroll 1
                for (int j = 0; j < cnt; ++j)
                {
                    const float t = __shfl(blk_term, sg_base_lane + j);
                    if (sg_lane == 0)
                        pacc = llaminar2::device_native_quantised_contract::accumulate(pacc, t);
                }
            }
            else
            {
#pragma unroll 1
                for (int j = 0; j < cnt; ++j)
                {
                    const float t = __shfl(blk_term, sg_base_lane + j);
                    if (sg_lane == 0)
                    {
                        pacc = llaminar2::device_native_quantised_contract::accumulate(pacc, t);
                        ++in_part;
                        if (in_part == per || (c + j + 1) == blocks)
                        {
                            const float pv = llaminar2::device_fp32_contract::multiply(pacc, 1.0f);
                            tot = rocm_native_quantised_accumulate_rn(tot, pv);
                            pacc = 0.0f;
                            in_part = 0;
                            ++completed_parts;
                        }
                    }
                }
            }
        }
        if (sg_lane == 0)
        {
            if (partitions == 1)
                tot = llaminar2::device_fp32_contract::multiply(pacc, 1.0f);
            else if (completed_parts < partitions)
                tot = rocm_native_quantised_accumulate_rn(tot, 0.0f);
        }
        return tot;
    }

    // 2b. Single-burst 64-lane exact 0-ULP single-row evaluator (0 LDS, <= 128 blocks, <= 16 partitions, wave64).
    //     Loads ALL blocks of a candidate row in ONE concurrent HBM2 burst (uint2 for Q6_K, int4 for Q8_0)
    //     instead of 5 serialized 16-lane rounds -> ~7.8 us vs 19.2 us on gfx906!
    template <bool IsQ6K, bool Coded, bool UseLdsFold = false, bool LowReg = false>
    __device__ __forceinline__ float rocm_eval_row_exact_0ulp_64lane_1burst_t(
        int row,
        const int8_t *__restrict__ A,
        const float *__restrict__ block_scales,
        const llaminar2::LMHeadShadowDeviceView &shadow,
        int partitions,
        int wlane,
        float *lds_wave = nullptr,
        const std::uint32_t *s_qh_lut = nullptr) noexcept
    {
        const int blocks = shadow.blocks_per_row;
        const int per = (blocks + partitions - 1) / partitions;
        const std::size_t n_sz = static_cast<std::size_t>(shadow.N);
        const std::size_t row_sz = static_cast<std::size_t>(row);
        const int4 *a4_src = reinterpret_cast<const int4 *>(A);

        const int b0 = wlane;
        const int b1 = wlane + 64;
        const bool has0 = (b0 < blocks);
        const bool has1 = (b1 < blocks);

        float t0_v = 0.0f;
        float t1_v = 0.0f;

        if constexpr (LowReg && UseLdsFold)
        {
            auto qh_expand = [&](std::uint32_t b) __attribute__((always_inline)) -> std::uint32_t {
                return s_qh_lut ? s_qh_lut[b] : shadowQ6ExpandSignedQhValu(b);
            };
#pragma unroll 1
            for (int b = wlane; b < blocks; b += 64)
            {
                const std::size_t bm = static_cast<std::size_t>(b) * n_sz + row_sz;
                const int4 alo = a4_src[b << 1];
                const int4 ahi = a4_src[(b << 1) + 1];
                const float as_b = block_scales[b];
                float term = 0.0f;
                if constexpr (!IsQ6K)
                {
                    const auto *wp = reinterpret_cast<const int4 *>(shadow.bm_native_pay + bm * 32u);
                    const int4 w0 = wp[0];
                    const int4 w1 = wp[1];
                    const std::uint16_t s_u16 = shadow.bm_native_pri[bm];
                    int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(alo.x, w0.x, 0);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.y, w0.y, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.z, w0.z, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.w, w0.w, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.x, w1.x, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.y, w1.y, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.z, w1.z, d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.w, w1.w, d);
                    const float ws = rocm_native_quantised_load_single_weight_scale<19>(s_u16, 0u);
                    term = llaminar2::device_native_quantised_contract::singleScaleBlock(d, ws, as_b);
                }
                else
                {
                    const auto *wp = reinterpret_cast<const uint2 *>(shadow.bm_native_pay + bm * 24u);
                    const uint2 w01 = wp[0];
                    const uint2 w23 = wp[1];
                    const uint2 w45 = wp[2];
                    std::uint16_t dw = 0u, scw = 0u;
                    if constexpr (Coded)
                    {
                        scw = shadow.bm_native_pri[bm];
                        const std::uint32_t sb = (static_cast<std::uint32_t>(b) + shadow.superblock_phase) >> 3;
                        dw = shadow.bm_native_sec[static_cast<std::size_t>(sb) * n_sz + row_sz];
                    }
                    else
                    {
                        dw = shadow.bm_native_pri[bm];
                        scw = shadow.bm_native_sec[bm];
                    }
                    const std::uint32_t ql0 = w01.x, ql1 = w01.y, ql2 = w23.x, ql3 = w23.y, qh0 = w45.x, qh1 = w45.y;
                    int32_t dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.x, static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | qh_expand(qh0 & 0xFFu)), 0);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.y, static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | qh_expand((qh0 >> 8) & 0xFFu)), dlo);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.z, static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | qh_expand((qh0 >> 16) & 0xFFu)), dlo);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.w, static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | qh_expand(qh0 >> 24)), dlo);
                    int32_t dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.x, static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | qh_expand(qh1 & 0xFFu)), 0);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.y, static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | qh_expand((qh1 >> 8) & 0xFFu)), dhi);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.z, static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | qh_expand((qh1 >> 16) & 0xFFu)), dhi);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.w, static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | qh_expand(qh1 >> 24)), dhi);
                    const auto ws = rocm_native_quantised_load_dual_weight_scales<8>(dw, scw);
                    term = llaminar2::device_native_quantised_contract::dualScaleBlock(dlo, dhi, ws.low, ws.high, as_b);
                }
                lds_wave[b] = term;
            }
        }
        else if constexpr (!IsQ6K)
        {
            int4 w0a{}, w1a{}, w0b{}, w1b{};
            std::uint16_t s_a = 0u, s_b = 0u;
            int4 alo_a{}, ahi_a{}, alo_b{}, ahi_b{};
            float as_a = 0.0f, as_b = 0.0f;
            if (has0)
            {
                const std::size_t bm0 = static_cast<std::size_t>(b0) * n_sz + row_sz;
                const auto *wp0 = reinterpret_cast<const int4 *>(shadow.bm_native_pay + bm0 * 32u);
                w0a = wp0[0];
                w1a = wp0[1];
                s_a = shadow.bm_native_pri[bm0];
                alo_a = a4_src[b0 << 1];
                ahi_a = a4_src[(b0 << 1) + 1];
                as_a = block_scales[b0];
            }
            if (has1)
            {
                const std::size_t bm1 = static_cast<std::size_t>(b1) * n_sz + row_sz;
                const auto *wp1 = reinterpret_cast<const int4 *>(shadow.bm_native_pay + bm1 * 32u);
                w0b = wp1[0];
                w1b = wp1[1];
                s_b = shadow.bm_native_pri[bm1];
                alo_b = a4_src[b1 << 1];
                ahi_b = a4_src[(b1 << 1) + 1];
                as_b = block_scales[b1];
            }
            auto eval_q8 = [](const int4 &w0, const int4 &w1, std::uint16_t s_u16,
                              const int4 &alo, const int4 &ahi, float as) __attribute__((always_inline)) -> float {
                int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(alo.x, w0.x, 0);
                d = ::llaminar2::rocm_integer_contract::signedDot4(alo.y, w0.y, d);
                d = ::llaminar2::rocm_integer_contract::signedDot4(alo.z, w0.z, d);
                d = ::llaminar2::rocm_integer_contract::signedDot4(alo.w, w0.w, d);
                d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.x, w1.x, d);
                d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.y, w1.y, d);
                d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.z, w1.z, d);
                d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.w, w1.w, d);
                const float ws = rocm_native_quantised_load_single_weight_scale<19>(s_u16, 0u);
                return llaminar2::device_native_quantised_contract::singleScaleBlock(d, ws, as);
            };
            if (has0) t0_v = eval_q8(w0a, w1a, s_a, alo_a, ahi_a, as_a);
            if (has1) t1_v = eval_q8(w0b, w1b, s_b, alo_b, ahi_b, as_b);
        }
        else
        {
            uint2 a01{}, a23{}, a45{}, b01{}, b23{}, b45{};
            std::uint16_t dw_a = 0u, sc_a = 0u, dw_b = 0u, sc_b = 0u;
            int4 alo_a{}, ahi_a{}, alo_b{}, ahi_b{};
            float as_a = 0.0f, as_b = 0.0f;
            if (has0)
            {
                const std::size_t bm0 = static_cast<std::size_t>(b0) * n_sz + row_sz;
                const auto *wp0 = reinterpret_cast<const uint2 *>(shadow.bm_native_pay + bm0 * 24u);
                a01 = wp0[0];
                a23 = wp0[1];
                a45 = wp0[2];
                if constexpr (Coded)
                {
                    sc_a = shadow.bm_native_pri[bm0];
                    const std::uint32_t sb0 = (static_cast<std::uint32_t>(b0) + shadow.superblock_phase) >> 3;
                    dw_a = shadow.bm_native_sec[static_cast<std::size_t>(sb0) * n_sz + row_sz];
                }
                else
                {
                    dw_a = shadow.bm_native_pri[bm0];
                    sc_a = shadow.bm_native_sec[bm0];
                }
                alo_a = a4_src[b0 << 1];
                ahi_a = a4_src[(b0 << 1) + 1];
                as_a = block_scales[b0];
            }
            if (has1)
            {
                const std::size_t bm1 = static_cast<std::size_t>(b1) * n_sz + row_sz;
                const auto *wp1 = reinterpret_cast<const uint2 *>(shadow.bm_native_pay + bm1 * 24u);
                b01 = wp1[0];
                b23 = wp1[1];
                b45 = wp1[2];
                if constexpr (Coded)
                {
                    sc_b = shadow.bm_native_pri[bm1];
                    const std::uint32_t sb1 = (static_cast<std::uint32_t>(b1) + shadow.superblock_phase) >> 3;
                    dw_b = shadow.bm_native_sec[static_cast<std::size_t>(sb1) * n_sz + row_sz];
                }
                else
                {
                    dw_b = shadow.bm_native_pri[bm1];
                    sc_b = shadow.bm_native_sec[bm1];
                }
                alo_b = a4_src[b1 << 1];
                ahi_b = a4_src[(b1 << 1) + 1];
                as_b = block_scales[b1];
            }
            auto qh_expand = [&](std::uint32_t b) __attribute__((always_inline)) -> std::uint32_t {
                return s_qh_lut ? s_qh_lut[b] : shadowQ6ExpandSignedQhValu(b);
            };
            auto eval_q6 = [&](uint2 w01, uint2 w23, uint2 w45, std::uint16_t dw, std::uint16_t scw,
                               const int4 &alo, const int4 &ahi, float as) __attribute__((always_inline)) -> float {
                const std::uint32_t ql0 = w01.x, ql1 = w01.y, ql2 = w23.x, ql3 = w23.y, qh0 = w45.x, qh1 = w45.y;
                int32_t dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                    alo.x, static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | qh_expand(qh0 & 0xFFu)), 0);
                dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                    alo.y, static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | qh_expand((qh0 >> 8) & 0xFFu)), dlo);
                dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                    alo.z, static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | qh_expand((qh0 >> 16) & 0xFFu)), dlo);
                dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                    alo.w, static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | qh_expand(qh0 >> 24)), dlo);

                int32_t dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                    ahi.x, static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | qh_expand(qh1 & 0xFFu)), 0);
                dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                    ahi.y, static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | qh_expand((qh1 >> 8) & 0xFFu)), dhi);
                dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                    ahi.z, static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | qh_expand((qh1 >> 16) & 0xFFu)), dhi);
                dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                    ahi.w, static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | qh_expand(qh1 >> 24)), dhi);

                const auto ws = rocm_native_quantised_load_dual_weight_scales<8>(dw, scw);
                return llaminar2::device_native_quantised_contract::dualScaleBlock(dlo, dhi, ws.low, ws.high, as);
            };
            if (has0) t0_v = eval_q6(a01, a23, a45, dw_a, sc_a, alo_a, ahi_a, as_a);
            if (has1) t1_v = eval_q6(b01, b23, b45, dw_b, sc_b, alo_b, ahi_b, as_b);
        }

        const int completed_parts = (blocks > 0) ? ((blocks + per - 1) / per) : 0;
        if constexpr (UseLdsFold)
        {
            if constexpr (!LowReg)
            {
                if (has0) lds_wave[b0] = t0_v;
                if (has1) lds_wave[b1] = t1_v;
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
            __builtin_amdgcn_wave_barrier();
#endif
            if (wlane < completed_parts)
            {
                const int my_b0 = wlane * per;
                float part_val = 0.0f;
#pragma unroll 1
                for (int j = 0; j < per; ++j)
                {
                    const int b = my_b0 + j;
                    if (b < blocks)
                        part_val = llaminar2::device_native_quantised_contract::accumulate(part_val, lds_wave[b]);
                }
                lds_wave[wlane] = llaminar2::device_fp32_contract::multiply(part_val, 1.0f);
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
            __builtin_amdgcn_wave_barrier();
#endif
            if (partitions == 1)
                return (wlane == 0) ? lds_wave[0] : 0.0f;
            float tot = 0.0f;
            if (wlane == 0)
            {
#pragma unroll 1
                for (int p = 0; p < completed_parts; ++p)
                    tot = rocm_native_quantised_accumulate_rn(tot, lds_wave[p]);
                if (completed_parts < partitions)
                    tot = rocm_native_quantised_accumulate_rn(tot, 0.0f);
            }
            return tot;
        }
        else
        {
            const int my_p = (wlane < completed_parts) ? wlane : 0;
            const int my_b0 = my_p * per;
            float part_val = 0.0f;
#pragma unroll 1
            for (int j = 0; j < per; ++j)
            {
                const int b = my_b0 + j;
                const int src_l = (b < 64) ? b : (b - 64);
                const float tv0 = __shfl(t0_v, src_l);
                const float tv1 = __shfl(t1_v, src_l);
                if (wlane < completed_parts && b < blocks)
                    part_val = llaminar2::device_native_quantised_contract::accumulate(part_val, (b < 64) ? tv0 : tv1);
            }
            part_val = llaminar2::device_fp32_contract::multiply(part_val, 1.0f);

            if (partitions == 1)
                return part_val;

            float tot = 0.0f;
#pragma unroll 1
            for (int p = 0; p < completed_parts; ++p)
            {
                const float pv = __shfl(part_val, p);
                if (wlane == 0)
                    tot = rocm_native_quantised_accumulate_rn(tot, pv);
            }
            if (wlane == 0 && completed_parts < partitions)
                tot = rocm_native_quantised_accumulate_rn(tot, 0.0f);
            return tot;
        }
    }

    // =========================================================================
    // 2c. Inline 1-Wave64 Adaptive Mode 1/2 P==4 PeerPush Pair AllGather (0 LDS, 0 Barriers)
    //     Protocol-identical to peerPushWave1AllGatherP4FP32Kernel (own_blk0_line + {0,7,1,5,6}),
    //     eliminating separate AG#1 / AG#2 kernel launches and dispatch gaps on 4-GPU ROCm TP.
    // =========================================================================
    __device__ __forceinline__ void rocmShadowWave1AllGatherP4Pair(
        const llaminar2::PeerPushBinding &binding,
        float *__restrict__ d_gathered_out,
        std::uint32_t val_bits,
        std::uint32_t id_bits,
        int wlane) noexcept
    {
        constexpr int P = 4;
        const auto layout = binding.layout;
        if (layout.participants != P || !binding.endpoints || !binding.abort || layout.blocks < 1u || layout.bank_elements < 2u)
            __builtin_trap();
        const int r = binding.rank;
        const auto own = binding.endpoints[r];
        const std::size_t own_blk0_line = std::size_t(r) * layout.blocks * layout.flag_stride;
        const unsigned lane = static_cast<unsigned>(wlane);

        auto loadUncachedU64 = [](const std::uint64_t *ptr) __attribute__((always_inline)) -> std::uint64_t {
#if defined(__gfx906__) && defined(__clang__)
            const auto *gptr = reinterpret_cast<const std::uint64_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            return __builtin_nontemporal_load(gptr);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            return *reinterpret_cast<const volatile std::uint64_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
#else
            return *reinterpret_cast<const volatile std::uint64_t *>(ptr);
#endif
        };
        auto loadUncachedU32 = [](const std::uint32_t *ptr) __attribute__((always_inline)) -> std::uint32_t {
#if defined(__gfx906__) && defined(__clang__)
            const auto *gptr = reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            return __builtin_nontemporal_load(gptr);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            return *reinterpret_cast<const volatile std::uint32_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
#else
            return *reinterpret_cast<const volatile std::uint32_t *>(ptr);
#endif
        };
        auto storeGlobU32 = [](std::uint32_t *ptr, std::uint32_t val) __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            *reinterpret_cast<std::uint32_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr)) = val;
#else
            *ptr = val;
#endif
        };
        auto storeGlobVolU64 = [](std::uint64_t *ptr, std::uint64_t val) __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            *reinterpret_cast<volatile std::uint64_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr)) = val;
#else
            *reinterpret_cast<volatile std::uint64_t *>(ptr) = val;
#endif
        };
        auto releaseEp = [](std::uint64_t *ptr, std::uint64_t ep) __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            auto *gptr = reinterpret_cast<std::uint64_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(ptr));
            __scoped_atomic_store_n(gptr, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
#else
            __hip_atomic_store(ptr, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
        };
        auto waitEp = [](const std::uint64_t *flag_addr, std::uint64_t target,
                         const volatile std::uint32_t *abort_flag) __attribute__((always_inline)) -> bool {
            unsigned spins = 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
            const auto *gflag = reinterpret_cast<const std::uint64_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(flag_addr));
            const auto *gabort = reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(abort_flag));
            while (__scoped_atomic_load_n(gflag, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM) < target)
            {
                if ((spins & 63u) == 63u)
                {
                    if (__scoped_atomic_load_n(gabort, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM))
                        return true;
                }
                ++spins;
            }
#else
            while (__hip_atomic_load(flag_addr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < target)
            {
                if ((spins & 63u) == 63u)
                {
                    if (__atomic_load_n(abort_flag, __ATOMIC_RELAXED))
                        return true;
                }
                ++spins;
            }
#endif
#if defined(__gfx906__)
            asm volatile("" ::: "memory");
#else
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
#endif
            return false;
        };

        std::uint64_t flag_word = 0u;
        if (lane < 5u)
        {
            std::size_t off = own_blk0_line;
            if (lane == 1u) off = own_blk0_line + 7u;
            else if (lane == 2u) off = own_blk0_line + 1u;
            else if (lane == 3u) off = own_blk0_line + 5u;
            else if (lane == 4u) off = own_blk0_line + 6u;
            flag_word = loadUncachedU64(own.flags + off);
        }

        const int p1 = (r + 1) & 3;
        const int p2 = (r + 2) & 3;
        const int p3 = (r + 3) & 3;
        auto *const p1_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p1].inbox);
        auto *const p2_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p2].inbox);
        auto *const p3_inbox = reinterpret_cast<std::uint32_t *>(binding.endpoints[p3].inbox);
        std::uint64_t *const my_release_flag = (lane < 4u) ? binding.endpoints[lane].flags : nullptr;
        const std::size_t bank = layout.bank_elements;

        auto rd64 = [&](int src_lane) __attribute__((always_inline)) -> std::uint64_t {
#if defined(__GFX9__) && defined(__clang__)
            return static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word), src_lane)) |
                   (static_cast<std::uint64_t>(__builtin_amdgcn_readlane(static_cast<std::uint32_t>(flag_word >> 32), src_lane)) << 32);
#else
            return __shfl(flag_word, src_lane);
#endif
        };
        const std::uint64_t m1_ep = rd64(0);
        const std::uint64_t m1_last = rd64(1);
        const std::uint64_t m3_ep = rd64(2);
        const std::uint64_t m2_ep = rd64(3);
        const std::uint64_t m2_last = rd64(4);
        const bool m1_active = (m1_ep >= m2_ep);
        const std::uint64_t prev_ep = m1_active ? m1_ep : m2_ep;
        const std::uint64_t last_other = m1_active ? m1_last : m2_last;
        const std::uint64_t cur_other = m1_active ? (m3_ep + m2_ep) : (m3_ep + m1_ep);
        if (prev_ep + 1u == 0u || prev_ep + 2u == 0u)
            __builtin_trap();
        std::uint64_t epoch = prev_ep + 1u;
        const std::size_t ep_off = m1_active ? 0u : 5u;
        const std::size_t last_other_off = m1_active ? 7u : 6u;
        const bool did_transition = (cur_other != last_other);

        if (__builtin_expect(did_transition, 0))
        {
            const std::uint64_t enter_ep = epoch;
            if (lane < 4u)
                releaseEp(my_release_flag + own_blk0_line + ep_off, enter_ep);
            bool tr_aborted = false;
            if (lane < 4u && static_cast<int>(lane) != r)
            {
                const auto index = std::size_t(lane) * layout.blocks * layout.flag_stride + ep_off;
                tr_aborted = waitEp(own.flags + index, enter_ep, binding.abort);
            }
            if (__ballot(tr_aborted) != 0ull)
                return;
            if (lane == 0u)
                storeGlobVolU64(own.flags + own_blk0_line + last_other_off, cur_other);
            epoch = enter_ep + 1u;
        }

        const std::size_t slot = (epoch & 1u) * std::size_t(P) * bank;
        const std::size_t send_off = slot + std::size_t(r) * bank;
        const bool active = (lane < 2u);
        const std::uint32_t own_val = (lane == 0u) ? val_bits : id_bits;
        if (active)
        {
            storeGlobU32(p1_inbox + send_off + lane, own_val);
            storeGlobU32(p2_inbox + send_off + lane, own_val);
            storeGlobU32(p3_inbox + send_off + lane, own_val);
        }
#if defined(__GFX9__) && defined(__clang__)
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#else
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "");
#endif
        if (lane < 4u)
            releaseEp(my_release_flag + own_blk0_line + ep_off, epoch);
        auto *const out_u32 = reinterpret_cast<std::uint32_t *>(d_gathered_out);
        if (active)
            storeGlobU32(out_u32 + std::size_t(r) * 2u + lane, own_val);

        bool aborted = false;
        if (lane < 4u && static_cast<int>(lane) != r)
        {
            const auto index = std::size_t(lane) * layout.blocks * layout.flag_stride + ep_off;
            aborted = waitEp(own.flags + index, epoch, binding.abort);
        }
        if (__ballot(aborted) != 0ull)
            return;

        if (active)
        {
            const auto *own_in = reinterpret_cast<const std::uint32_t *>(own.inbox) + slot;
            const std::uint32_t v1 = loadUncachedU32(own_in + std::size_t(p1) * bank + lane);
            const std::uint32_t v2 = loadUncachedU32(own_in + std::size_t(p2) * bank + lane);
            const std::uint32_t v3 = loadUncachedU32(own_in + std::size_t(p3) * bank + lane);
            storeGlobU32(out_u32 + std::size_t(p1) * 2u + lane, v1);
            storeGlobU32(out_u32 + std::size_t(p2) * 2u + lane, v2);
            storeGlobU32(out_u32 + std::size_t(p3) * 2u + lane, v3);
        }
    }

    // =========================================================================
    // 3. Shared wave-portable CTA + Grid argmax publisher (self-resetting retire_ctr)
    // =========================================================================
    template <bool PackedLeaderQuant, bool WritePairOutput>
    __device__ __forceinline__ void shadow_grid_argmax_publish(
        float best_v,
        int32_t best_i,
        float *__restrict__ partial_vals,
        int32_t *__restrict__ partial_idxs,
        std::uint32_t *__restrict__ retire_ctr,
        float *__restrict__ out_pairs,
        std::uint32_t *__restrict__ out_idx_u32,
        std::uint32_t *__restrict__ survivor_ctr_to_reset = nullptr,
        const llaminar2::PeerPushBinding *pp_binding = nullptr,
        int fused_ag_offset_floats = 0) noexcept
    {
        const unsigned tid = threadIdx.x;
        const int wsize = warpSize;
        const int wlane = static_cast<int>(tid) & (wsize - 1);
        const int widx = static_cast<int>(tid) / wsize;
        const int wcount = static_cast<int>(blockDim.x) / wsize;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
        shadowWaveArgmaxF32Dpp(best_v, best_i, best_v, best_i);
#else
        for (int off = wsize >> 1; off > 0; off >>= 1)
        {
            const float cv = __shfl_down(best_v, off);
            const int32_t ci = __shfl_down(best_i, off);
            if (cv > best_v || (cv == best_v && ci < best_i))
            {
                best_v = cv;
                best_i = ci;
            }
        }
#endif
        __shared__ float sv_r[32];
        __shared__ int32_t si_r[32];
        __shared__ llaminar2::NativeTileCompletionDecision s_decision;
        if (wlane == 0)
        {
            sv_r[widx] = best_v;
            si_r[widx] = best_i;
        }
        __syncthreads();

        if (widx == 0)
        {
            float v = (wlane < wcount) ? sv_r[wlane] : kShadowArgmaxNegMax;
            int32_t id = (wlane < wcount) ? si_r[wlane] : kShadowArgmaxMaxIdx;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
            shadowWaveArgmaxF32Dpp(v, id, v, id);
#else
            for (int off = wsize >> 1; off > 0; off >>= 1)
            {
                const float cv = __shfl_down(v, off);
                const int32_t ci = __shfl_down(id, off);
                if (cv > v || (cv == v && ci < id))
                {
                    v = cv;
                    id = ci;
                }
            }
#endif
            if (wlane == 0)
            {
                partial_vals[blockIdx.x] = v;
                partial_idxs[blockIdx.x] = id;
                if constexpr (PackedLeaderQuant)
                {
                    const std::uint32_t prev =
                        __hip_atomic_fetch_add(retire_ctr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    if ((prev & 0xC0000000u) != 0x80000000u)
                        __builtin_trap();
                    const std::uint32_t ticket = prev & 0x3FFFFFFFu;
                    s_decision = llaminar2::nativeTileCompletionDecision(
                        ticket, static_cast<std::uint32_t>(gridDim.x));
                    if (s_decision == llaminar2::NativeTileCompletionDecision::Publish)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
                    }
                }
                else
                {
                    s_decision = llaminar2::native_tile_completion::arriveForPublication(
                        retire_ctr, static_cast<std::uint32_t>(gridDim.x));
                }
                if (s_decision == llaminar2::NativeTileCompletionDecision::Invalid)
                    __builtin_trap();
            }
        }
        __syncthreads();

        if (s_decision == llaminar2::NativeTileCompletionDecision::Publish && widx == 0)
        {
            float fv = kShadowArgmaxNegMax;
            int32_t fi = kShadowArgmaxMaxIdx;
            for (unsigned i = static_cast<unsigned>(wlane); i < gridDim.x; i += static_cast<unsigned>(wsize))
            {
                const float cv = partial_vals[i];
                const int32_t ci = partial_idxs[i];
                if (cv > fv || (cv == fv && ci < fi))
                {
                    fv = cv;
                    fi = ci;
                }
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
            shadowWaveArgmaxF32Dpp(fv, fi, fv, fi);
#else
            for (int off = wsize >> 1; off > 0; off >>= 1)
            {
                const float cv = __shfl_down(fv, off);
                const int32_t ci = __shfl_down(fi, off);
                if (cv > fv || (cv == fv && ci < fi))
                {
                    fv = cv;
                    fi = ci;
                }
            }
#endif
            if (wlane == 0)
            {
                if constexpr (WritePairOutput)
                {
                    out_pairs[0] = fv;
                    out_pairs[1] = __int_as_float(fi);
                }
                else
                {
                    *out_idx_u32 = static_cast<std::uint32_t>(fi >= 0 && fi < kShadowArgmaxMaxIdx ? fi : 0);
                }
                if (survivor_ctr_to_reset)
                    *survivor_ctr_to_reset = 0u;
                llaminar2::native_tile_completion::reset(retire_ctr);
            }
            if constexpr (WritePairOutput)
            {
                if (pp_binding && pp_binding->endpoints != nullptr && pp_binding->layout.participants == 4)
                {
                    const std::uint32_t val_bits = __shfl(__float_as_uint(fv), 0);
                    const std::uint32_t id_bits = __shfl(static_cast<std::uint32_t>(fi), 0);
                    rocmShadowWave1AllGatherP4Pair(
                        *pp_binding, out_pairs + fused_ag_offset_floats, val_bits, id_bits, wlane);
                }
            }
        }
    }

    // =========================================================================
    // 4. Phase A Single Fused Kernel: LeaderQuant+Norm + Q4_0_L2opt Pass 1 + Seed1 Exact 0-ULP
    // =========================================================================
    template <bool LeaderQuant, bool IsQ6K, bool Coded>
    __global__ __launch_bounds__(576, 1) void k_rocm_shadow_pass1_q4_t(
        const float *__restrict__ d_input_fp32,
        int8_t *__restrict__ d_A_int8,
        float *__restrict__ d_scales_A,
        llaminar2::LMHeadShadowDeviceView shadow,
        int partitions,
        int vocab_offset,
        float *__restrict__ d_ub,
        std::uint32_t *__restrict__ d_control,
        float *__restrict__ partial_vals,
        int32_t *__restrict__ partial_idxs,
        float *__restrict__ d_seed_pair_out,
        llaminar2::PeerPushBinding pp_binding,
        int fused_ag_offset_floats)
    {
        const int blocks = shadow.blocks_per_row;
        const int N = shadow.N;
        const unsigned tid = threadIdx.x;
        const int wsize = warpSize;
        const int wlane = static_cast<int>(tid) & (wsize - 1);
        const int widx = static_cast<int>(tid) / wsize;
        const int wcount = static_cast<int>(blockDim.x) / wsize;

        __shared__ std::uint32_t s_role;
        __shared__ double s_n2[32];
        __shared__ float s_anorm;
        __shared__ union
        {
            int32_t asum[kShadowMaxLdsAsumBlocks];
            struct
            {
                int32_t d0[64];
                int32_t d1[64];
                float w0[64];
                float w1[64];
            } seed;
        } s_buf;

        if constexpr (LeaderQuant)
        {
            std::uint32_t *const ctr = d_control + llaminar2::kLMHeadShadowCtrlPass1RetireCtr;
            if (tid == 0u)
            {
                const std::uint32_t state =
                    __hip_atomic_load(ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((state & 0x80000000u) != 0u)
                {
                    s_role = 0u;
                }
                else
                {
                    std::uint32_t expected = 0u;
                    if (__hip_atomic_compare_exchange_strong(
                            ctr, &expected, 0x40000000u,
                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT))
                    {
                        s_role = 1u;
                    }
                    else
                    {
                        while ((__hip_atomic_load(ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & 0x80000000u) == 0u)
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                            __builtin_amdgcn_s_sleep(1);
#endif
                        }
                        s_role = 0u;
                    }
                }
            }
            __syncthreads();

            if (s_role == 1u)
            {
                const unsigned sub = tid & 7u;
                const unsigned grp = tid >> 3;
                const unsigned ngrp = blockDim.x >> 3;
                auto *dst_u32 = reinterpret_cast<std::uint32_t *>(d_A_int8);
                double local_n2 = 0.0;
                for (int b = static_cast<int>(grp); b < blocks; b += static_cast<int>(ngrp))
                {
                    const float4 f = reinterpret_cast<const float4 *>(d_input_fp32 + (b << 5))[sub];
                    float m = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
                    m = fmaxf(m, __shfl_xor(m, 1));
                    m = fmaxf(m, __shfl_xor(m, 2));
                    m = fmaxf(m, __shfl_xor(m, 4));
                    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(m);
                    const float inv_scale = 1.0f / scale;
                    const int q0 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.x, inv_scale)));
                    const int q1 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.y, inv_scale)));
                    const int q2 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.z, inv_scale)));
                    const int q3 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.w, inv_scale)));
                    dst_u32[(b << 3) + static_cast<int>(sub)] =
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24);
                    if (sub == 0u)
                        d_scales_A[b] = scale;
                    const int qsq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                    const double sd = static_cast<double>(scale);
                    local_n2 += (sd * sd) * static_cast<double>(qsq);
                }
                // Reduce local_n2 across CTA via shared memory
                for (int off = wsize >> 1; off > 0; off >>= 1)
                    local_n2 += __shfl_down(local_n2, off);
                if (wlane == 0)
                    s_n2[widx] = local_n2;
                __syncthreads();
                if (tid == 0u)
                {
                    double tot_n2 = 0.0;
                    for (int w = 0; w < wcount; ++w)
                        tot_n2 += s_n2[w];
                    const float anorm = shadowOutwardF32FromF64(sqrt(tot_n2) * (1.0 + 1e-6));
                    d_control[llaminar2::kLMHeadShadowCtrlActNormBits] = __float_as_uint(anorm);
                    d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                    __hip_atomic_store(ctr, 0x80000000u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
#if defined(__GFX9__)
            asm volatile("s_waitcnt vmcnt(0)\n\ts_dcache_inv" ::: "memory");
#elif defined(__GFX11__)
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            asm volatile("s_gl1_inv" ::: "memory");
#endif
#endif
            __syncthreads();
            if (tid == 0u)
                s_anorm = __uint_as_float(__hip_atomic_load(
                    d_control + llaminar2::kLMHeadShadowCtrlActNormBits,
                    __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
        }
        else
        {
            const int4 *a4_norm = reinterpret_cast<const int4 *>(d_A_int8);
            double local_n2 = 0.0;
            for (int b = static_cast<int>(tid); b < blocks; b += static_cast<int>(blockDim.x))
            {
                const int4 x0 = a4_norm[b << 1];
                const int4 x1 = a4_norm[(b << 1) + 1];
                int32_t qsq = ::llaminar2::rocm_integer_contract::signedDot4(x0.x, x0.x, 0);
                qsq = ::llaminar2::rocm_integer_contract::signedDot4(x0.y, x0.y, qsq);
                qsq = ::llaminar2::rocm_integer_contract::signedDot4(x0.z, x0.z, qsq);
                qsq = ::llaminar2::rocm_integer_contract::signedDot4(x0.w, x0.w, qsq);
                qsq = ::llaminar2::rocm_integer_contract::signedDot4(x1.x, x1.x, qsq);
                qsq = ::llaminar2::rocm_integer_contract::signedDot4(x1.y, x1.y, qsq);
                qsq = ::llaminar2::rocm_integer_contract::signedDot4(x1.z, x1.z, qsq);
                qsq = ::llaminar2::rocm_integer_contract::signedDot4(x1.w, x1.w, qsq);
                const double sd = static_cast<double>(d_scales_A[b]);
                local_n2 += (sd * sd) * static_cast<double>(qsq);
            }
            for (int off = wsize >> 1; off > 0; off >>= 1)
                local_n2 += __shfl_down(local_n2, off);
            if (wlane == 0)
                s_n2[widx] = local_n2;
            __syncthreads();
            if (tid == 0u)
            {
                double tot_n2 = 0.0;
                for (int w = 0; w < wcount; ++w)
                    tot_n2 += s_n2[w];
                const float anorm = shadowOutwardF32FromF64(sqrt(tot_n2) * (1.0 + 1e-6));
                s_anorm = anorm;
                if (blockIdx.x == 0u)
                {
                    d_control[llaminar2::kLMHeadShadowCtrlActNormBits] = __float_as_uint(anorm);
                    d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                }
            }
        }

        // Precompute -8 * per-block activation sums in 2 KB LDS so subtraction fuses for free into dot4 #0.
        const int4 *a4_src = reinterpret_cast<const int4 *>(d_A_int8);
        const int asum_limit = min(blocks, kShadowMaxLdsAsumBlocks);
        for (int b = static_cast<int>(tid); b < asum_limit; b += static_cast<int>(blockDim.x))
        {
            const int4 x0 = a4_src[b << 1];
            const int4 x1 = a4_src[(b << 1) + 1];
            int32_t sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.x, 0x01010101, 0);
            sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.y, 0x01010101, sm);
            sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.z, 0x01010101, sm);
            sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.w, 0x01010101, sm);
            sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.x, 0x01010101, sm);
            sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.y, 0x01010101, sm);
            sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.z, 0x01010101, sm);
            sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.w, 0x01010101, sm);
            s_buf.asum[b] = -(sm << 3);
        }
        __syncthreads();

        const float a_norm = s_anorm;
        const ShadowSlcView qs_view = makeShadowSlcView(shadow.shadow_q4_qs);
        const ShadowSlcView ds_view = makeShadowSlcView(shadow.shadow_q4_ds);
        const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 4;
        const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;

        const int waves_per_cta = static_cast<int>(blockDim.x) / wsize;
        const int total_waves = static_cast<int>(gridDim.x) * waves_per_cta;
        const int wave_global = widx * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        const int total_tiles = (N + wsize - 1) / wsize;

        float best_v = kShadowArgmaxNegMax;
        int32_t best_i = kShadowArgmaxMaxIdx;

        auto commit_q4_with_neg_asum = [&](int b, const uint4 &p, std::uint16_t s_u16, int32_t neg_asum8, float &acc)
            __attribute__((always_inline)) {
            const ShadowInt8Vec av = shadowLoadScalarInt8(d_A_int8, b);
            const int4 a0 = av.lo;
            const int4 a1 = av.hi;
            const float as_b = shadowLoadScalarF32(d_scales_A, b);
            int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.x & 0x0F0F0F0Fu), a0.x, neg_asum8);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.y & 0x0F0F0F0Fu), a0.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.z & 0x0F0F0F0Fu), a0.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.w & 0x0F0F0F0Fu), a0.w, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.x >> 4) & 0x0F0F0F0Fu), a1.x, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.y >> 4) & 0x0F0F0F0Fu), a1.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.z >> 4) & 0x0F0F0F0Fu), a1.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.w >> 4) & 0x0F0F0F0Fu), a1.w, d);
            acc = __builtin_fmaf(static_cast<float>(d), shadowHalfToFloat(s_u16) * as_b, acc);
        };

        if (blocks <= kShadowMaxLdsAsumBlocks)
        {
#pragma unroll 1
            for (int tile = wave_global; tile < total_tiles; tile += total_waves)
            {
                const int col = tile * wsize + wlane;
                const int col_safe = (col < N) ? col : (N - 1);
                const std::uint32_t pv0 = static_cast<std::uint32_t>(col_safe) << 4;
                const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;

                float acc = 0.0f;
                if (blocks >= 3)
                {
                    std::uint32_t pw = 0u;
                    std::uint32_t ps = 0u;
                    uint4 p0 = shadowNtLoadU4(qs_view, pv0, pw);
                    std::uint16_t s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    uint4 p1 = shadowNtLoadU4(qs_view, pv0, pw);
                    std::uint16_t s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    uint4 p2 = shadowNtLoadU4(qs_view, pv0, pw);
                    std::uint16_t s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;

                    // 3-deep HBM2 prefetch ring (Pipe=3) + s_load_dwordx8 activation loads.
                    int b = 0;
#pragma unroll 1
                    for (; b + 5 < blocks; b += 3)
                    {
                        commit_q4_with_neg_asum(b + 0, p0, s0, s_buf.asum[b + 0], acc);
                        p0 = shadowNtLoadU4(qs_view, pv0, pw); s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(b + 1, p1, s1, s_buf.asum[b + 1], acc);
                        p1 = shadowNtLoadU4(qs_view, pv0, pw); s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(b + 2, p2, s2, s_buf.asum[b + 2], acc);
                        p2 = shadowNtLoadU4(qs_view, pv0, pw); s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                    }
                    commit_q4_with_neg_asum(b + 0, p0, s0, s_buf.asum[b + 0], acc);
                    commit_q4_with_neg_asum(b + 1, p1, s1, s_buf.asum[b + 1], acc);
                    commit_q4_with_neg_asum(b + 2, p2, s2, s_buf.asum[b + 2], acc);
                    for (int bb = b + 3; bb < blocks; ++bb)
                    {
                        const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                        const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(bb, px, sx, s_buf.asum[bb], acc);
                    }
                }
                else
                {
                    std::uint32_t pw = 0u;
                    std::uint32_t ps = 0u;
                    for (int b = 0; b < blocks; ++b)
                    {
                        const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                        const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(b, px, sx, s_buf.asum[b], acc);
                    }
                }

                if (col < N)
                {
                    const float r = shadowHalfToFloat(shadow.shadow_radii[col]);
                    d_ub[col] = acc + r * a_norm;
                    if (acc > best_v || (acc == best_v && col < best_i))
                    {
                        best_v = acc;
                        best_i = col;
                    }
                }
            }
        }
        else
        {
            // General fallback for ultra-wide K > 16384 (> 512 blocks): hoisted outside hot loop.
#pragma unroll 1
            for (int tile = wave_global; tile < total_tiles; tile += total_waves)
            {
                const int col = tile * wsize + wlane;
                const int col_safe = (col < N) ? col : (N - 1);
                const std::uint32_t pv0 = static_cast<std::uint32_t>(col_safe) << 4;
                const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;

                float acc = 0.0f;
                std::uint32_t pw = 0u;
                std::uint32_t ps = 0u;
#pragma unroll 1
                for (int b = 0; b < blocks; ++b)
                {
                    const uint4 p = shadowNtLoadU4(qs_view, pv0, pw);
                    const std::uint16_t s = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w;
                    ps += stride_s;
                    int32_t neg_asum8 = 0;
                    if (b < kShadowMaxLdsAsumBlocks)
                    {
                        neg_asum8 = s_buf.asum[b];
                    }
                    else
                    {
                        const int4 x0 = shadowLoadScalarInt4(a4_src, b << 1);
                        const int4 x1 = shadowLoadScalarInt4(a4_src, (b << 1) + 1);
                        int32_t sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.x, 0x01010101, 0);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.y, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.z, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.w, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.x, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.y, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.z, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.w, 0x01010101, sm);
                        neg_asum8 = -(sm << 3);
                    }
                    commit_q4_with_neg_asum(b, p, s, neg_asum8, acc);
                }

                if (col < N)
                {
                    const float r = shadowHalfToFloat(shadow.shadow_radii[col]);
                    d_ub[col] = acc + r * a_norm;
                    if (acc > best_v || (acc == best_v && col < best_i))
                    {
                        best_v = acc;
                        best_i = col;
                    }
                }
            }
        }

        // CTA-level argmax reduction + last-CTA fused exact 0-ULP Seed1 evaluation (zero second launch!).
        for (int off = wsize >> 1; off > 0; off >>= 1)
        {
            const float cv = __shfl_down(best_v, off);
            const int32_t ci = __shfl_down(best_i, off);
            if (cv > best_v || (cv == best_v && ci < best_i))
            {
                best_v = cv;
                best_i = ci;
            }
        }
        __shared__ float sv_r[32];
        __shared__ int32_t si_r[32];
        __shared__ llaminar2::NativeTileCompletionDecision s_decision;
        if (wlane == 0)
        {
            sv_r[widx] = best_v;
            si_r[widx] = best_i;
        }
        __syncthreads();

        std::uint32_t *const retire_ctr = d_control + llaminar2::kLMHeadShadowCtrlPass1RetireCtr;
        if (widx == 0)
        {
            float v = (wlane < wcount) ? sv_r[wlane] : kShadowArgmaxNegMax;
            int32_t id = (wlane < wcount) ? si_r[wlane] : kShadowArgmaxMaxIdx;
            for (int off = wsize >> 1; off > 0; off >>= 1)
            {
                const float cv = __shfl_down(v, off);
                const int32_t ci = __shfl_down(id, off);
                if (cv > v || (cv == v && ci < id))
                {
                    v = cv;
                    id = ci;
                }
            }
            if (wlane == 0)
            {
                partial_vals[blockIdx.x] = v;
                partial_idxs[blockIdx.x] = id;
                if constexpr (LeaderQuant)
                {
                    const std::uint32_t prev =
                        __hip_atomic_fetch_add(retire_ctr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    if ((prev & 0xC0000000u) != 0x80000000u)
                        __builtin_trap();
                    const std::uint32_t ticket = prev & 0x3FFFFFFFu;
                    s_decision = llaminar2::nativeTileCompletionDecision(
                        ticket, static_cast<std::uint32_t>(gridDim.x));
                    if (s_decision == llaminar2::NativeTileCompletionDecision::Publish)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
                    }
                }
                else
                {
                    s_decision = llaminar2::native_tile_completion::arriveForPublication(
                        retire_ctr, static_cast<std::uint32_t>(gridDim.x));
                }
                if (s_decision == llaminar2::NativeTileCompletionDecision::Invalid)
                    __builtin_trap();
            }
        }
        __syncthreads();

        if (s_decision == llaminar2::NativeTileCompletionDecision::Publish && widx == 0)
        {
            float fv = kShadowArgmaxNegMax;
            int32_t fi = kShadowArgmaxMaxIdx;
            for (unsigned i = static_cast<unsigned>(wlane); i < gridDim.x; i += static_cast<unsigned>(wsize))
            {
                const float cv = partial_vals[i];
                const int32_t ci = partial_idxs[i];
                if (cv > fv || (cv == fv && ci < fi))
                {
                    fv = cv;
                    fi = ci;
                }
            }
            for (int off = wsize >> 1; off > 0; off >>= 1)
            {
                const float cv = __shfl_down(fv, off);
                const int32_t ci = __shfl_down(fi, off);
                if (cv > fv || (cv == fv && ci < fi))
                {
                    fv = cv;
                    fi = ci;
                }
            }
            // Broadcast winning seed_local_idx to all lanes of wave 0 and run exact 0-ULP Seed1
            // (1-burst 64-lane path when wave64 & blocks <= 128, 16-lane fallback otherwise).
            int seed_row = __shfl(fi, 0);
            if (seed_row < 0 || seed_row >= N)
                seed_row = 0;

            const float tau = (wsize == 64 && blocks <= 128 && partitions <= 16)
                                  ? rocm_eval_row_exact_0ulp_64lane_1burst_t<IsQ6K, Coded>(
                                        seed_row, d_A_int8, d_scales_A, shadow, partitions, wlane)
                                  : rocm_eval_row_exact_0ulp_16lane_t<IsQ6K, Coded>(
                                        seed_row, d_A_int8, d_scales_A, shadow, partitions,
                                        wlane & 15, wlane & ~15);
            const int32_t gid = static_cast<int32_t>(vocab_offset + seed_row);
            if (wlane == 0)
            {
                d_seed_pair_out[0] = tau;
                d_seed_pair_out[1] = __int_as_float(gid);
                d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx] = static_cast<std::uint32_t>(seed_row);
                d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits] = __float_as_uint(tau);
                d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx] = static_cast<std::uint32_t>(gid);
                d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                llaminar2::native_tile_completion::reset(retire_ctr);
            }
            if (pp_binding.endpoints != nullptr && pp_binding.layout.participants == 4)
            {
                const std::uint32_t tau_bits = __shfl(__float_as_uint(tau), 0);
                const std::uint32_t gid_bits = __shfl(static_cast<std::uint32_t>(gid), 0);
                rocmShadowWave1AllGatherP4Pair(
                    pp_binding, d_seed_pair_out + fused_ag_offset_floats, tau_bits, gid_bits, wlane);
            }
        }
    }

    // =========================================================================
    // 4a. GFX9 Wave64 6-Wave Local-Quant LDS Pass 1 (blocks <= 80, 0-ULP exact, 0B spills):
    //     Eliminates LeaderQuant 59-CU spin-wait, atomicCAS, and s_dcache_inv by quantizing
    //     the 10 KB L2-hot FP32 input locally into 3.2 KB LDS per CTA (blockIdx.x == 0 mirrors
    //     d_A_int8 / d_scales_A for Pass 2), prefetches radii before the tail blocks, and runs
    //     LDS-fold 1-burst Seed1 directly from LDS (-4.8 us/hop on MI50!).
    // =========================================================================
    template <bool IsQ6K, bool Coded>
    __global__ __launch_bounds__(384, 1) void k_rocm_shadow_pass1_q4_localq_gfx9_t(
        const float *__restrict__ d_input_fp32,
        int8_t *__restrict__ d_A_int8,
        float *__restrict__ d_scales_A,
        llaminar2::LMHeadShadowDeviceView shadow,
        int partitions,
        int vocab_offset,
        float *__restrict__ d_ub,
        std::uint32_t *__restrict__ d_control,
        float *__restrict__ partial_vals,
        int32_t *__restrict__ partial_idxs,
        float *__restrict__ d_seed_pair_out,
        llaminar2::PeerPushBinding pp_binding,
        int fused_ag_offset_floats)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kMaxLocalBlocks = 80;
        constexpr int kWpc = 6;
        const int blocks = shadow.blocks_per_row;
        const int N = shadow.N;
        const unsigned tid = threadIdx.x;
        const int wlane = static_cast<int>(tid) & 63;
        const int widx = static_cast<int>(tid) >> 6;

        __shared__ int4 s_a[kMaxLocalBlocks * 2];      // 2,560 B
        __shared__ float s_sa[kMaxLocalBlocks];        //   320 B
        __shared__ int32_t s_asum[kMaxLocalBlocks];    //   320 B
        __shared__ std::uint32_t s_qh_lut[IsQ6K ? 256 : 1]; // 1,024 B (Q6_K Seed1 LUT)
        __shared__ double s_n2[kWpc];
        __shared__ float s_anorm;
        __shared__ float sv_r[kWpc];
        __shared__ int32_t si_r[kWpc];
        __shared__ float s_seed80[kMaxLocalBlocks];
        __shared__ llaminar2::NativeTileCompletionDecision s_decision;

        if constexpr (IsQ6K)
        {
            if (tid < 256u)
                s_qh_lut[tid] = shadowQ6ExpandSignedQhValu(tid);
        }

        {
            const unsigned sub = tid & 7u;
            const unsigned grp = tid >> 3;
            const unsigned ngrp = blockDim.x >> 3;
            auto *lds_u32 = reinterpret_cast<std::uint32_t *>(s_a);
            auto *dst_u32 = reinterpret_cast<std::uint32_t *>(d_A_int8);
            const bool is_b0 = (blockIdx.x == 0u);
            double local_n2 = 0.0;
            for (int b = static_cast<int>(grp); b < blocks; b += static_cast<int>(ngrp))
            {
                const float4 f = reinterpret_cast<const float4 *>(d_input_fp32 + (b << 5))[sub];
                float m = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
                m = fmaxf(m, __shfl_xor(m, 1));
                m = fmaxf(m, __shfl_xor(m, 2));
                m = fmaxf(m, __shfl_xor(m, 4));
                const float scale = llaminar2::rocm::decode_equivalent::q8Scale(m);
                const float inv_scale = 1.0f / scale;
                const int q0 = static_cast<int>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.x, inv_scale)));
                const int q1 = static_cast<int>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.y, inv_scale)));
                const int q2 = static_cast<int>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.z, inv_scale)));
                const int q3 = static_cast<int>(static_cast<int8_t>(
                    llaminar2::rocm::decode_equivalent::quantizeQ8(f.w, inv_scale)));
                const std::uint32_t pk =
                    (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                    (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8) |
                    (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16) |
                    (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24);
                lds_u32[(b << 3) + static_cast<int>(sub)] = pk;
                if (is_b0)
                    dst_u32[(b << 3) + static_cast<int>(sub)] = pk;
                int sm = (q0 + q1) + (q2 + q3);
                sm += __shfl_xor(sm, 1);
                sm += __shfl_xor(sm, 2);
                sm += __shfl_xor(sm, 4);
                if (sub == 0u)
                {
                    s_sa[b] = scale;
                    s_asum[b] = -(sm << 3);
                    if (is_b0)
                        d_scales_A[b] = scale;
                }
                const int qsq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                const double sd = static_cast<double>(scale);
                local_n2 += (sd * sd) * static_cast<double>(qsq);
            }
            for (int off = 32; off > 0; off >>= 1)
                local_n2 += __shfl_down(local_n2, off);
            if (wlane == 0)
                s_n2[widx] = local_n2;
            __syncthreads();
            if (tid == 0u)
            {
                double tot_n2 = 0.0;
#pragma unroll
                for (int w = 0; w < kWpc; ++w)
                    tot_n2 += s_n2[w];
                const float anorm = shadowOutwardF32FromF64(sqrt(tot_n2) * (1.0 + 1e-6));
                s_anorm = anorm;
                if (is_b0)
                {
                    d_control[llaminar2::kLMHeadShadowCtrlActNormBits] = __float_as_uint(anorm);
                    d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                }
            }
            __syncthreads();
        }

        const float a_norm = s_anorm;
        const ShadowSlcView qs_view = makeShadowSlcView(shadow.shadow_q4_qs);
        const ShadowSlcView ds_view = makeShadowSlcView(shadow.shadow_q4_ds);
        const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 4;
        const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;

        const int total_waves = static_cast<int>(gridDim.x) * kWpc;
        const int wave_global = widx * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        const int total_tiles = (N + 63) >> 6;

        float best_v = kShadowArgmaxNegMax;
        int32_t best_i = kShadowArgmaxMaxIdx;

        auto commit_q4 = [&](int b, const uint4 &p, std::uint16_t s_u16, float &acc)
            __attribute__((always_inline)) {
            const int4 a0 = s_a[b << 1];
            const int4 a1 = s_a[(b << 1) + 1];
            const float as_b = s_sa[b];
            int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.x & 0x0F0F0F0Fu), a0.x, s_asum[b]);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.y & 0x0F0F0F0Fu), a0.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.z & 0x0F0F0F0Fu), a0.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.w & 0x0F0F0F0Fu), a0.w, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.x >> 4) & 0x0F0F0F0Fu), a1.x, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.y >> 4) & 0x0F0F0F0Fu), a1.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.z >> 4) & 0x0F0F0F0Fu), a1.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.w >> 4) & 0x0F0F0F0Fu), a1.w, d);
            acc = __builtin_fmaf(static_cast<float>(d), shadowHalfToFloat(s_u16) * as_b, acc);
        };

#pragma unroll 1
        for (int tile = wave_global; tile < total_tiles; tile += total_waves)
        {
            const int col = (tile << 6) + wlane;
            const int col_safe = (col < N) ? col : (N - 1);
            const std::uint32_t pv0 = static_cast<std::uint32_t>(col_safe) << 4;
            const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;

            float acc = 0.0f;
            std::uint16_t rad16 = 0u;
            if (blocks >= 3)
            {
                std::uint32_t pw = 0u, ps = 0u;
                uint4 p0 = shadowNtLoadU4(qs_view, pv0, pw);
                std::uint16_t s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                pw += stride_w; ps += stride_s;
                uint4 p1 = shadowNtLoadU4(qs_view, pv0, pw);
                std::uint16_t s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                pw += stride_w; ps += stride_s;
                uint4 p2 = shadowNtLoadU4(qs_view, pv0, pw);
                std::uint16_t s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                pw += stride_w; ps += stride_s;

                int b = 0;
#pragma unroll 1
                for (; b + 5 < blocks; b += 3)
                {
                    commit_q4(b + 0, p0, s0, acc);
                    p0 = shadowNtLoadU4(qs_view, pv0, pw); s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(b + 1, p1, s1, acc);
                    p1 = shadowNtLoadU4(qs_view, pv0, pw); s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(b + 2, p2, s2, acc);
                    p2 = shadowNtLoadU4(qs_view, pv0, pw); s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                }
                rad16 = shadow.shadow_radii[col_safe];
                commit_q4(b + 0, p0, s0, acc);
                commit_q4(b + 1, p1, s1, acc);
                commit_q4(b + 2, p2, s2, acc);
                for (int bb = b + 3; bb < blocks; ++bb)
                {
                    const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                    const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(bb, px, sx, acc);
                }
            }
            else
            {
                rad16 = shadow.shadow_radii[col_safe];
                std::uint32_t pw = 0u, ps = 0u;
                for (int b = 0; b < blocks; ++b)
                {
                    const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                    const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(b, px, sx, acc);
                }
            }

            if (col < N)
            {
                d_ub[col] = acc + shadowHalfToFloat(rad16) * a_norm;
                if (acc > best_v || (acc == best_v && col < best_i))
                {
                    best_v = acc;
                    best_i = col;
                }
            }
        }

        shadowWaveArgmaxF32Dpp(best_v, best_i, best_v, best_i);
        if (wlane == 0)
        {
            sv_r[widx] = best_v;
            si_r[widx] = best_i;
        }
        __syncthreads();

        std::uint32_t *const retire_ctr = d_control + llaminar2::kLMHeadShadowCtrlPass1RetireCtr;
        if (widx == 0)
        {
            float v = (wlane < kWpc) ? sv_r[wlane] : kShadowArgmaxNegMax;
            int32_t id = (wlane < kWpc) ? si_r[wlane] : kShadowArgmaxMaxIdx;
            shadowWaveArgmaxF32Dpp(v, id, v, id);
            if (wlane == 0)
            {
                partial_vals[blockIdx.x] = v;
                partial_idxs[blockIdx.x] = id;
                s_decision = llaminar2::native_tile_completion::arriveForPublication(
                    retire_ctr, static_cast<std::uint32_t>(gridDim.x));
                if (s_decision == llaminar2::NativeTileCompletionDecision::Invalid)
                    __builtin_trap();
            }
        }
        __syncthreads();

        if (s_decision == llaminar2::NativeTileCompletionDecision::Publish && widx == 0)
        {
            float fv = kShadowArgmaxNegMax;
            int32_t fi = kShadowArgmaxMaxIdx;
            for (unsigned i = static_cast<unsigned>(wlane); i < gridDim.x; i += 64u)
            {
                const float cv = partial_vals[i];
                const int32_t ci = partial_idxs[i];
                if (cv > fv || (cv == fv && ci < fi))
                {
                    fv = cv;
                    fi = ci;
                }
            }
            shadowWaveArgmaxF32Dpp(fv, fi, fv, fi);
            int seed_row = fi;
            if (seed_row < 0 || seed_row >= N)
                seed_row = 0;

            const float tau = rocm_eval_row_exact_0ulp_64lane_1burst_t<IsQ6K, Coded, true>(
                seed_row, reinterpret_cast<const int8_t *>(s_a), s_sa, shadow, partitions, wlane,
                s_seed80, IsQ6K ? s_qh_lut : nullptr);
            const int32_t gid = static_cast<int32_t>(vocab_offset + seed_row);
            if (wlane == 0)
            {
                d_seed_pair_out[0] = tau;
                d_seed_pair_out[1] = __int_as_float(gid);
                d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx] = static_cast<std::uint32_t>(seed_row);
                d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits] = __float_as_uint(tau);
                d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx] = static_cast<std::uint32_t>(gid);
                d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                llaminar2::native_tile_completion::reset(retire_ctr);
            }
            if (pp_binding.endpoints != nullptr && pp_binding.layout.participants == 4)
            {
                const std::uint32_t tau_bits = __shfl(__float_as_uint(tau), 0);
                const std::uint32_t gid_bits = __shfl(static_cast<std::uint32_t>(gid), 0);
                rocmShadowWave1AllGatherP4Pair(
                    pp_binding, d_seed_pair_out + fused_ag_offset_floats, tau_bits, gid_bits, wlane);
            }
        }
#else
        (void)d_input_fp32; (void)d_A_int8; (void)d_scales_A; (void)shadow;
        (void)partitions; (void)vocab_offset; (void)d_ub; (void)d_control;
        (void)partial_vals; (void)partial_idxs; (void)d_seed_pair_out;
        (void)pp_binding; (void)fused_ag_offset_floats;
        __builtin_trap();
#endif
    }

    // =========================================================================
    // 4b-gfx9. GFX9 Wave64 8-Wave (512T) Scalar-K$ Pass 1 + 1-Pass Fused Top-8
    //          Exact Native Seed8 + Optional Inline P==4 Wave1 PeerPush AllGather
    //          Symmetric 2-2-2-2 waves/SIMD (480 waves -> 2.02 tiles/wave on N=62080),
    //          s_load_dwordx8 Scalar-K$ activation streaming (zero LDS reads in inner loop),
    //          LowReg 1-pass 8-wave seed8 (V <= 56 even on Q6_K Coded).
    // =========================================================================
    template <bool IsQ6K, bool Coded, bool Shortlist>
    __global__ __launch_bounds__(640, 1) void k_rocm_shadow_draft_pass1_localq_gfx9_t(
        const float *__restrict__ d_input_fp32,
        int8_t *__restrict__ d_A_int8,
        float *__restrict__ d_scales_A,
        llaminar2::LMHeadShadowDeviceView shadow,
        llaminar2::LMHeadDraftShortlistView shortlist,
        int partitions,
        int vocab_offset,
        float *__restrict__ d_cand_vals,
        int32_t *__restrict__ d_cand_idxs,
        std::uint32_t *__restrict__ d_control,
        float *__restrict__ partial_vals,
        int32_t *__restrict__ partial_idxs,
        float *__restrict__ d_seed_pair_out,
        llaminar2::PeerPushBinding pp_binding,
        int fused_ag_offset_floats)
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        constexpr int kMaxLocalBlocks = 80;
        constexpr int kWpc = 10;
        const int blocks = shadow.blocks_per_row;
        const int N = shadow.N;
        const unsigned tid = threadIdx.x;
        const int wlane = static_cast<int>(tid) & 63;
        const int widx = static_cast<int>(tid) >> 6;

        __shared__ std::uint32_t s_role;
        __shared__ int32_t s_asum[kMaxLocalBlocks];         //   320 B
        __shared__ std::uint32_t s_qh_lut[IsQ6K ? 256 : 1]; // 1,024 B
        __shared__ std::uint32_t s_wtop_k[kWpc * 8];        //   256 B
        __shared__ int32_t s_wtop_i[kWpc * 8];              //   256 B
        __shared__ float s_seed80[kWpc][kMaxLocalBlocks];   // 2,560 B
        __shared__ int32_t s_top8_rows[8];
        __shared__ float s_exact_vals[8];
        __shared__ int32_t s_exact_rows[8];
        __shared__ int s_top8_cnt;
        __shared__ llaminar2::NativeTileCompletionDecision s_decision;

        if constexpr (IsQ6K)
        {
            if (tid < 256u)
                s_qh_lut[tid] = shadowQ6ExpandSignedQhValu(tid);
        }

        // LeaderQuant on Pass2RetireCtr (unused by Draft modes, reset to 0 in Publish).
        // Feeds Scalar-K$ s_load_dwordx8 in Pass 1 (zero LDS reads, zero VGPRs for activations!).
        std::uint32_t *const lq_ctr = d_control + llaminar2::kLMHeadShadowCtrlPass2RetireCtr;
        {
            if (tid == 0u)
            {
                const std::uint32_t state =
                    __hip_atomic_load(lq_ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((state & 0x80000000u) != 0u)
                {
                    s_role = 0u;
                }
                else
                {
                    std::uint32_t expected = 0u;
                    if (__hip_atomic_compare_exchange_strong(
                            lq_ctr, &expected, 0x40000000u,
                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT))
                    {
                        s_role = 1u;
                    }
                    else
                    {
                        while ((__hip_atomic_load(lq_ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & 0x80000000u) == 0u)
                            __builtin_amdgcn_s_sleep(1);
                        s_role = 0u;
                    }
                }
            }
            __syncthreads();

            if (s_role == 1u)
            {
                const unsigned sub = tid & 7u;
                const unsigned grp = tid >> 3;
                const unsigned ngrp = blockDim.x >> 3;
                auto *dst_u32 = reinterpret_cast<std::uint32_t *>(d_A_int8);
                for (int b = static_cast<int>(grp); b < blocks; b += static_cast<int>(ngrp))
                {
                    const float4 f = reinterpret_cast<const float4 *>(d_input_fp32 + (b << 5))[sub];
                    float m = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
                    m = fmaxf(m, __shfl_xor(m, 1));
                    m = fmaxf(m, __shfl_xor(m, 2));
                    m = fmaxf(m, __shfl_xor(m, 4));
                    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(m);
                    const float inv_scale = 1.0f / scale;
                    const int q0 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.x, inv_scale)));
                    const int q1 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.y, inv_scale)));
                    const int q2 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.z, inv_scale)));
                    const int q3 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.w, inv_scale)));
                    dst_u32[(b << 3) + static_cast<int>(sub)] =
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24);
                    if (sub == 0u)
                        d_scales_A[b] = scale;
                }
                __syncthreads();
                if (tid == 0u)
                    __hip_atomic_store(lq_ctr, 0x80000000u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            asm volatile("s_waitcnt vmcnt(0)\n\ts_dcache_inv" ::: "memory");
            __syncthreads();
        }

        int prefix = N;
        int total_cols = N;
        const int32_t *extra_cols = nullptr;
        if constexpr (Shortlist)
        {
            prefix = shortlist.prefix_cols;
            const int raw_extra = shortlist.d_shortlist_buf[0];
            const int live_extra = (raw_extra > 0) ? min(raw_extra, shortlist.extra_capacity) : 0;
            total_cols = prefix + live_extra;
            extra_cols = shortlist.d_shortlist_buf + 1;
        }

        if (total_cols > 0)
        {
            const int4 *a4_src = reinterpret_cast<const int4 *>(d_A_int8);
            for (int b = static_cast<int>(tid); b < blocks; b += static_cast<int>(blockDim.x))
            {
                const int4 x0 = a4_src[b << 1];
                const int4 x1 = a4_src[(b << 1) + 1];
                int32_t sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.x, 0x01010101, 0);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.y, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.z, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.w, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.x, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.y, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.z, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.w, 0x01010101, sm);
                s_asum[b] = -(sm << 3);
            }
            __syncthreads();
        }

        const ShadowSlcView qs_view = makeShadowSlcView(shadow.shadow_q4_qs);
        const ShadowSlcView ds_view = makeShadowSlcView(shadow.shadow_q4_ds);
        const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 4;
        const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;

        const int total_waves = static_cast<int>(gridDim.x) * kWpc;
        const int wave_global = widx * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        const int total_tiles = (total_cols > 0) ? ((total_cols + 63) >> 6) : 0;

        float best_v = kShadowArgmaxNegMax;
        int32_t best_i = kShadowArgmaxMaxIdx;
        float best2_v = kShadowArgmaxNegMax;
        int32_t best2_i = kShadowArgmaxMaxIdx;

        auto commit_q4 = [&](int b, const uint4 &p, std::uint16_t s_u16, float &acc)
            __attribute__((always_inline)) {
            const ShadowInt8Vec av = shadowLoadScalarInt8(d_A_int8, b);
            const int4 a0 = av.lo;
            const int4 a1 = av.hi;
            const float as_b = shadowLoadScalarF32(d_scales_A, b);
            int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.x & 0x0F0F0F0Fu), a0.x, s_asum[b]);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.y & 0x0F0F0F0Fu), a0.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.z & 0x0F0F0F0Fu), a0.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.w & 0x0F0F0F0Fu), a0.w, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.x >> 4) & 0x0F0F0F0Fu), a1.x, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.y >> 4) & 0x0F0F0F0Fu), a1.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.z >> 4) & 0x0F0F0F0Fu), a1.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.w >> 4) & 0x0F0F0F0Fu), a1.w, d);
            acc = __builtin_fmaf(static_cast<float>(d), shadowHalfToFloat(s_u16) * as_b, acc);
        };

#pragma unroll 1
        for (int tile = wave_global; tile < total_tiles; tile += total_waves)
        {
            const int idx = (tile << 6) + wlane;
            int col = idx;
            if constexpr (Shortlist)
            {
                if (idx < total_cols && idx >= prefix)
                    col = extra_cols[idx - prefix];
            }
            const bool valid_col = (idx < total_cols) && (col >= 0) && (col < N);
            const int col_safe = valid_col ? col : 0;
            const std::uint32_t pv0 = static_cast<std::uint32_t>(col_safe) << 4;
            const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;

            float acc = 0.0f;
            if (blocks >= 3)
            {
                std::uint32_t pw = 0u, ps = 0u;
                uint4 p0 = shadowNtLoadU4(qs_view, pv0, pw);
                std::uint16_t s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                pw += stride_w; ps += stride_s;
                uint4 p1 = shadowNtLoadU4(qs_view, pv0, pw);
                std::uint16_t s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                pw += stride_w; ps += stride_s;
                uint4 p2 = shadowNtLoadU4(qs_view, pv0, pw);
                std::uint16_t s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                pw += stride_w; ps += stride_s;
                int b = 0;
#pragma unroll 1
                for (; b + 5 < blocks; b += 3)
                {
                    commit_q4(b + 0, p0, s0, acc);
                    p0 = shadowNtLoadU4(qs_view, pv0, pw); s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(b + 1, p1, s1, acc);
                    p1 = shadowNtLoadU4(qs_view, pv0, pw); s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(b + 2, p2, s2, acc);
                    p2 = shadowNtLoadU4(qs_view, pv0, pw); s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                }
                commit_q4(b + 0, p0, s0, acc);
                commit_q4(b + 1, p1, s1, acc);
                commit_q4(b + 2, p2, s2, acc);
                for (int bb = b + 3; bb < blocks; ++bb)
                {
                    const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                    const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(bb, px, sx, acc);
                }
            }
            else
            {
                std::uint32_t pw = 0u, ps = 0u;
                for (int b = 0; b < blocks; ++b)
                {
                    const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                    const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    commit_q4(b, px, sx, acc);
                }
            }

            if (valid_col)
            {
                if (acc > best_v || (acc == best_v && col < best_i))
                {
                    best2_v = best_v; best2_i = best_i;
                    best_v = acc; best_i = col;
                }
                else if (acc > best2_v || (acc == best2_v && col < best2_i))
                {
                    best2_v = acc; best2_i = col;
                }
            }
        }

        const unsigned k_pub = (static_cast<unsigned>(N) >= gridDim.x * 8u) ? 8u : 1u;
        float *const pub_vals = (k_pub == 8u) ? d_cand_vals : partial_vals;
        int32_t *const pub_idxs = (k_pub == 8u) ? d_cand_idxs : partial_idxs;
        std::uint32_t *const retire_ctr = d_control + llaminar2::kLMHeadShadowCtrlPass1RetireCtr;

        std::uint32_t cur_k = (best_i >= 0 && best_i < N) ? shadowFloatToOrdU32(best_v) : 0u;
        int32_t cur_i = best_i;
        std::uint32_t alt_k = (best2_i >= 0 && best2_i < N) ? shadowFloatToOrdU32(best2_v) : 0u;
        int32_t alt_i = best2_i;
#pragma unroll 1
        for (int r = 0; r < 8; ++r)
        {
            std::uint32_t wk = 0u;
            int32_t wi = kShadowArgmaxMaxIdx;
            shadowWaveArgmaxU32Fast(cur_k, cur_i, wk, wi);
            if (wlane == 0)
            {
                s_wtop_k[widx * 8 + r] = wk;
                s_wtop_i[widx * 8 + r] = wi;
            }
            if (cur_i == wi && wi != kShadowArgmaxMaxIdx)
            {
                cur_k = alt_k; cur_i = alt_i;
                alt_k = 0u; alt_i = kShadowArgmaxMaxIdx;
            }
        }
        __syncthreads();

        if (widx == 0)
        {
            constexpr int wg_cands = kWpc * 8; // 80 <= 128: 2-slot wave64 Top-8 merge (zero dropped cands!).
            std::uint32_t c1_k = (wlane < wg_cands) ? s_wtop_k[wlane] : 0u;
            int32_t c1_i = (wlane < wg_cands) ? s_wtop_i[wlane] : kShadowArgmaxMaxIdx;
            std::uint32_t c2_k = (wlane + 64 < wg_cands) ? s_wtop_k[wlane + 64] : 0u;
            int32_t c2_i = (wlane + 64 < wg_cands) ? s_wtop_i[wlane + 64] : kShadowArgmaxMaxIdx;
            std::uint32_t my_out_k = 0u;
            int32_t my_out_i = kShadowArgmaxMaxIdx;
#pragma unroll 1
            for (unsigned r = 0u; r < k_pub; ++r)
            {
                const bool use2 = (c2_k > c1_k) || (c2_k == c1_k && c2_i < c1_i);
                const std::uint32_t bk = use2 ? c2_k : c1_k;
                const int32_t bi = use2 ? c2_i : c1_i;
                std::uint32_t wk = 0u;
                int32_t wi = kShadowArgmaxMaxIdx;
                shadowWaveArgmaxU32Fast(bk, bi, wk, wi);
                if (static_cast<unsigned>(wlane) == r)
                {
                    my_out_k = wk;
                    my_out_i = wi;
                }
                if (wi != kShadowArgmaxMaxIdx)
                {
                    if (c1_i == wi) { c1_k = 0u; c1_i = kShadowArgmaxMaxIdx; }
                    if (c2_i == wi) { c2_k = 0u; c2_i = kShadowArgmaxMaxIdx; }
                }
            }
            if (static_cast<unsigned>(wlane) < k_pub)
            {
                const unsigned pos = static_cast<unsigned>(wlane) * gridDim.x + blockIdx.x;
                pub_vals[pos] = (my_out_i >= 0 && my_out_i < N) ? shadowOrdU32ToFloat(my_out_k) : kShadowArgmaxNegMax;
                pub_idxs[pos] = my_out_i;
            }
            if (wlane == 0)
            {
                s_decision = llaminar2::native_tile_completion::arriveForPublication(
                    retire_ctr, static_cast<std::uint32_t>(gridDim.x));
                if (s_decision == llaminar2::NativeTileCompletionDecision::Invalid)
                    __builtin_trap();
            }
        }
        __syncthreads();

        if (s_decision == llaminar2::NativeTileCompletionDecision::Publish)
        {
            const unsigned num_cands = gridDim.x * k_pub;
            const unsigned per_w = (num_cands + static_cast<unsigned>(kWpc) - 1u) / static_cast<unsigned>(kWpc);
            const unsigned w_start = static_cast<unsigned>(widx) * per_w;
            const unsigned w_end = min(num_cands, w_start + per_w);
            {
                std::uint32_t t1_k = 0u, t2_k = 0u;
                int32_t t1_i = kShadowArgmaxMaxIdx, t2_i = kShadowArgmaxMaxIdx;
                for (unsigned i = w_start + static_cast<unsigned>(wlane); i < w_end; i += 64u)
                {
                    const int32_t ci = pub_idxs[i];
                    if (ci < 0 || ci >= N)
                        continue;
                    const std::uint32_t ck = shadowFloatToOrdU32(pub_vals[i]);
                    if (ck > t1_k || (ck == t1_k && ci < t1_i))
                    {
                        if (ci != t1_i) { t2_k = t1_k; t2_i = t1_i; }
                        t1_k = ck; t1_i = ci;
                    }
                    else if (ci != t1_i && (ck > t2_k || (ck == t2_k && ci < t2_i)))
                    {
                        t2_k = ck; t2_i = ci;
                    }
                }
#pragma unroll 1
                for (int r = 0; r < 8; ++r)
                {
                    std::uint32_t wk = 0u;
                    int32_t wi = kShadowArgmaxMaxIdx;
                    shadowWaveArgmaxU32Fast(t1_k, t1_i, wk, wi);
                    if (wlane == 0)
                    {
                        s_wtop_k[widx * 8 + r] = wk;
                        s_wtop_i[widx * 8 + r] = wi;
                    }
                    if (t1_i == wi && wi != kShadowArgmaxMaxIdx)
                    {
                        t1_k = t2_k; t1_i = t2_i;
                        t2_k = 0u; t2_i = kShadowArgmaxMaxIdx;
                    }
                }
            }
            __syncthreads();

            if (widx == 0)
            {
                constexpr int pub_cands = kWpc * 8; // 80 <= 128
                std::uint32_t c1_k = (wlane < pub_cands) ? s_wtop_k[wlane] : 0u;
                int32_t c1_i = (wlane < pub_cands) ? s_wtop_i[wlane] : kShadowArgmaxMaxIdx;
                std::uint32_t c2_k = (wlane + 64 < pub_cands) ? s_wtop_k[wlane + 64] : 0u;
                int32_t c2_i = (wlane + 64 < pub_cands) ? s_wtop_i[wlane + 64] : kShadowArgmaxMaxIdx;
                int32_t my_win = kShadowArgmaxMaxIdx;
                int cnt = 0;
#pragma unroll 1
                for (int k = 0; k < 8; ++k)
                {
                    const bool use2 = (c2_k > c1_k) || (c2_k == c1_k && c2_i < c1_i);
                    const std::uint32_t bk = use2 ? c2_k : c1_k;
                    const int32_t bi = use2 ? c2_i : c1_i;
                    std::uint32_t wk = 0u;
                    int32_t wi = kShadowArgmaxMaxIdx;
                    shadowWaveArgmaxU32Fast(bk, bi, wk, wi);
                    if (wi >= 0 && wi < N && cnt < N)
                    {
                        if (wlane == cnt)
                            my_win = wi;
                        ++cnt;
                    }
                    if (wi != kShadowArgmaxMaxIdx)
                    {
                        if (c1_i == wi) { c1_k = 0u; c1_i = kShadowArgmaxMaxIdx; }
                        if (c2_i == wi) { c2_k = 0u; c2_i = kShadowArgmaxMaxIdx; }
                    }
                }
                if (wlane < cnt)
                    s_top8_rows[wlane] = my_win;
                if (wlane == 0)
                    s_top8_cnt = (total_cols == 0) ? 0 : cnt;
            }
            __syncthreads();

            // Fused 8-wave parallel 1-pass exact 0-ULP native Seed8 (LowReg=true -> V <= 56 even on Q6_K Coded!).
            const int top_cnt = s_top8_cnt;
#pragma unroll 1
            for (int c = widx; c < top_cnt; c += kWpc)
            {
                const int raw_row = s_top8_rows[c];
                const int safe_row = (raw_row >= 0 && raw_row < N) ? raw_row : 0;
                const float exact_val = rocm_eval_row_exact_0ulp_64lane_1burst_t<IsQ6K, Coded, true, true>(
                    safe_row, d_A_int8, d_scales_A, shadow, partitions, wlane,
                    s_seed80[widx], IsQ6K ? s_qh_lut : nullptr);
                if (wlane == 0)
                {
                    s_exact_vals[c] = exact_val;
                    s_exact_rows[c] = safe_row;
                }
            }
            __syncthreads();

            if (widx == 0)
            {
                float best_exact = kShadowArgmaxNegMax;
                int32_t gid = static_cast<int32_t>(vocab_offset);
                if (wlane == 0)
                {
                    if (top_cnt <= 0)
                    {
                        d_seed_pair_out[0] = kShadowArgmaxNegMax;
                        d_seed_pair_out[1] = __int_as_float(gid);
                        d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx] =
                            llaminar2::kLMHeadShadowEmptyShardSentinel;
                        d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits] =
                            __float_as_uint(kShadowArgmaxNegMax);
                        d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx] = static_cast<std::uint32_t>(gid);
                        d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                    }
                    else
                    {
                        int32_t best_row = kShadowArgmaxMaxIdx;
                        for (int k = 0; k < top_cnt; ++k)
                        {
                            const float ev = s_exact_vals[k];
                            const int32_t er = s_exact_rows[k];
                            if (ev > best_exact || (ev == best_exact && er < best_row))
                            {
                                best_exact = ev;
                                best_row = er;
                            }
                        }
                        if (best_row < 0 || best_row >= N)
                            best_row = 0;
                        gid = static_cast<int32_t>(vocab_offset + best_row);
                        d_seed_pair_out[0] = best_exact;
                        d_seed_pair_out[1] = __int_as_float(gid);
                        d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx] = static_cast<std::uint32_t>(best_row);
                        d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits] = __float_as_uint(best_exact);
                        d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx] = static_cast<std::uint32_t>(gid);
                        d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                    }
                    __hip_atomic_store(lq_ctr, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    llaminar2::native_tile_completion::reset(retire_ctr);
                }
                if (pp_binding.endpoints != nullptr && pp_binding.layout.participants == 4)
                {
                    const std::uint32_t val_bits = __shfl(__float_as_uint(best_exact), 0);
                    const std::uint32_t gid_bits = __shfl(static_cast<std::uint32_t>(gid), 0);
                    rocmShadowWave1AllGatherP4Pair(
                        pp_binding, d_seed_pair_out + fused_ag_offset_floats, val_bits, gid_bits, wlane);
                }
            }
        }
#else
        (void)d_input_fp32; (void)d_A_int8; (void)d_scales_A; (void)shadow; (void)shortlist;
        (void)partitions; (void)vocab_offset; (void)d_cand_vals; (void)d_cand_idxs;
        (void)d_control; (void)partial_vals; (void)partial_idxs; (void)d_seed_pair_out;
        (void)pp_binding; (void)fused_ag_offset_floats;
        __builtin_trap();
#endif
    }

    // =========================================================================
    // 4b. Track 77 Draft-Only Pass 1: LeaderQuant + Unrefined/Shortlisted Q4_0_L2opt + 1-Pass Global Top-8
    // =========================================================================
    template <bool LeaderQuant, bool Shortlist>
    __global__ __launch_bounds__(576, 1) void k_rocm_shadow_draft_pass1_q4_t(
        const float *__restrict__ d_input_fp32,
        int8_t *__restrict__ d_A_int8,
        float *__restrict__ d_scales_A,
        llaminar2::LMHeadShadowDeviceView shadow,
        llaminar2::LMHeadDraftShortlistView shortlist,
        float *__restrict__ d_cand_vals,
        int32_t *__restrict__ d_cand_idxs,
        std::uint32_t *__restrict__ d_control,
        float *__restrict__ partial_vals,
        int32_t *__restrict__ partial_idxs)
    {
        const int blocks = shadow.blocks_per_row;
        const int N = shadow.N;
        const unsigned tid = threadIdx.x;
        const int wsize = warpSize;
        const int wlane = static_cast<int>(tid) & (wsize - 1);
        const int widx = static_cast<int>(tid) / wsize;
        const int wcount = static_cast<int>(blockDim.x) / wsize;

        __shared__ std::uint32_t s_role;
        __shared__ int32_t s_asum[kShadowMaxLdsAsumBlocks];

        if constexpr (LeaderQuant)
        {
            std::uint32_t *const ctr = d_control + llaminar2::kLMHeadShadowCtrlPass1RetireCtr;
            if (tid == 0u)
            {
                const std::uint32_t state =
                    __hip_atomic_load(ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if ((state & 0x80000000u) != 0u)
                {
                    s_role = 0u;
                }
                else
                {
                    std::uint32_t expected = 0u;
                    if (__hip_atomic_compare_exchange_strong(
                            ctr, &expected, 0x40000000u,
                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT))
                    {
                        s_role = 1u;
                    }
                    else
                    {
                        while ((__hip_atomic_load(ctr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & 0x80000000u) == 0u)
                        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                            __builtin_amdgcn_s_sleep(1);
#endif
                        }
                        s_role = 0u;
                    }
                }
            }
            __syncthreads();

            if (s_role == 1u)
            {
                const unsigned sub = tid & 7u;
                const unsigned grp = tid >> 3;
                const unsigned ngrp = blockDim.x >> 3;
                auto *dst_u32 = reinterpret_cast<std::uint32_t *>(d_A_int8);
                for (int b = static_cast<int>(grp); b < blocks; b += static_cast<int>(ngrp))
                {
                    const float4 f = reinterpret_cast<const float4 *>(d_input_fp32 + (b << 5))[sub];
                    float m = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
                    m = fmaxf(m, __shfl_xor(m, 1));
                    m = fmaxf(m, __shfl_xor(m, 2));
                    m = fmaxf(m, __shfl_xor(m, 4));
                    const float scale = llaminar2::rocm::decode_equivalent::q8Scale(m);
                    const float inv_scale = 1.0f / scale;
                    const int q0 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.x, inv_scale)));
                    const int q1 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.y, inv_scale)));
                    const int q2 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.z, inv_scale)));
                    const int q3 = static_cast<int>(static_cast<int8_t>(
                        llaminar2::rocm::decode_equivalent::quantizeQ8(f.w, inv_scale)));
                    dst_u32[(b << 3) + static_cast<int>(sub)] =
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24);
                    if (sub == 0u)
                        d_scales_A[b] = scale;
                }
                __syncthreads();
                if (tid == 0u)
                {
                    d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                    __hip_atomic_store(ctr, 0x80000000u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
#if defined(__GFX9__)
            asm volatile("s_waitcnt vmcnt(0)\n\ts_dcache_inv" ::: "memory");
#elif defined(__GFX11__)
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            asm volatile("s_gl1_inv" ::: "memory");
#endif
#endif
            __syncthreads();
        }

        int prefix = N;
        int total_cols = N;
        const int32_t *extra_cols = nullptr;
        if constexpr (Shortlist)
        {
            prefix = shortlist.prefix_cols;
            const int raw_extra = shortlist.d_shortlist_buf[0];
            const int live_extra = (raw_extra > 0) ? min(raw_extra, shortlist.extra_capacity) : 0;
            total_cols = prefix + live_extra;
            extra_cols = shortlist.d_shortlist_buf + 1;
        }

        const int4 *a4_src = reinterpret_cast<const int4 *>(d_A_int8);
        if (total_cols > 0)
        {
            const int asum_limit = min(blocks, kShadowMaxLdsAsumBlocks);
            for (int b = static_cast<int>(tid); b < asum_limit; b += static_cast<int>(blockDim.x))
            {
                const int4 x0 = a4_src[b << 1];
                const int4 x1 = a4_src[(b << 1) + 1];
                int32_t sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.x, 0x01010101, 0);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.y, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.z, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.w, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.x, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.y, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.z, 0x01010101, sm);
                sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.w, 0x01010101, sm);
                s_asum[b] = -(sm << 3);
            }
            __syncthreads();
        }

        const ShadowSlcView qs_view = makeShadowSlcView(shadow.shadow_q4_qs);
        const ShadowSlcView ds_view = makeShadowSlcView(shadow.shadow_q4_ds);
        const std::uint32_t stride_w = static_cast<std::uint32_t>(N) << 4;
        const std::uint32_t stride_s = static_cast<std::uint32_t>(N) << 1;

        const int waves_per_cta = static_cast<int>(blockDim.x) / wsize;
        const int total_waves = static_cast<int>(gridDim.x) * waves_per_cta;
        const int wave_global = widx * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        const int total_tiles = (total_cols > 0) ? ((total_cols + wsize - 1) / wsize) : 0;

        float best_v = kShadowArgmaxNegMax;
        int32_t best_i = kShadowArgmaxMaxIdx;
        float best2_v = kShadowArgmaxNegMax;
        int32_t best2_i = kShadowArgmaxMaxIdx;

        auto commit_q4_with_neg_asum = [&](int b, const uint4 &p, std::uint16_t s_u16, int32_t neg_asum8, float &acc)
            __attribute__((always_inline)) {
            const ShadowInt8Vec av = shadowLoadScalarInt8(d_A_int8, b);
            const int4 a0 = av.lo;
            const int4 a1 = av.hi;
            const float as_b = shadowLoadScalarF32(d_scales_A, b);
            int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.x & 0x0F0F0F0Fu), a0.x, neg_asum8);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.y & 0x0F0F0F0Fu), a0.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.z & 0x0F0F0F0Fu), a0.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>(p.w & 0x0F0F0F0Fu), a0.w, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.x >> 4) & 0x0F0F0F0Fu), a1.x, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.y >> 4) & 0x0F0F0F0Fu), a1.y, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.z >> 4) & 0x0F0F0F0Fu), a1.z, d);
            d = ::llaminar2::rocm_integer_contract::signedDot4(
                static_cast<int32_t>((p.w >> 4) & 0x0F0F0F0Fu), a1.w, d);
            acc = __builtin_fmaf(static_cast<float>(d), shadowHalfToFloat(s_u16) * as_b, acc);
        };

#pragma unroll 1
        for (int tile = wave_global; tile < total_tiles; tile += total_waves)
        {
            const int idx = tile * wsize + wlane;
            int col = idx;
            if constexpr (Shortlist)
            {
                if (idx < total_cols && idx >= prefix)
                    col = extra_cols[idx - prefix];
            }
            const bool valid_col = (idx < total_cols) && (col >= 0) && (col < N);
            const int col_safe = valid_col ? col : 0;
            const std::uint32_t pv0 = static_cast<std::uint32_t>(col_safe) << 4;
            const std::uint32_t sv0 = static_cast<std::uint32_t>(col_safe) << 1;

            float acc = 0.0f;
            if (blocks <= kShadowMaxLdsAsumBlocks)
            {
                if (blocks >= 3)
                {
                    std::uint32_t pw = 0u;
                    std::uint32_t ps = 0u;
                    uint4 p0 = shadowNtLoadU4(qs_view, pv0, pw);
                    std::uint16_t s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    uint4 p1 = shadowNtLoadU4(qs_view, pv0, pw);
                    std::uint16_t s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    uint4 p2 = shadowNtLoadU4(qs_view, pv0, pw);
                    std::uint16_t s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w; ps += stride_s;
                    int b = 0;
#pragma unroll 1
                    for (; b + 5 < blocks; b += 3)
                    {
                        commit_q4_with_neg_asum(b + 0, p0, s0, s_asum[b + 0], acc);
                        p0 = shadowNtLoadU4(qs_view, pv0, pw); s0 = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(b + 1, p1, s1, s_asum[b + 1], acc);
                        p1 = shadowNtLoadU4(qs_view, pv0, pw); s1 = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(b + 2, p2, s2, s_asum[b + 2], acc);
                        p2 = shadowNtLoadU4(qs_view, pv0, pw); s2 = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                    }
                    commit_q4_with_neg_asum(b + 0, p0, s0, s_asum[b + 0], acc);
                    commit_q4_with_neg_asum(b + 1, p1, s1, s_asum[b + 1], acc);
                    commit_q4_with_neg_asum(b + 2, p2, s2, s_asum[b + 2], acc);
                    for (int bb = b + 3; bb < blocks; ++bb)
                    {
                        const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                        const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(bb, px, sx, s_asum[bb], acc);
                    }
                }
                else
                {
                    std::uint32_t pw = 0u;
                    std::uint32_t ps = 0u;
                    for (int b = 0; b < blocks; ++b)
                    {
                        const uint4 px = shadowNtLoadU4(qs_view, pv0, pw);
                        const std::uint16_t sx = shadowSlcLoadU16(ds_view, sv0, ps);
                        pw += stride_w; ps += stride_s;
                        commit_q4_with_neg_asum(b, px, sx, s_asum[b], acc);
                    }
                }
            }
            else
            {
                std::uint32_t pw = 0u;
                std::uint32_t ps = 0u;
#pragma unroll 1
                for (int b = 0; b < blocks; ++b)
                {
                    const uint4 p = shadowNtLoadU4(qs_view, pv0, pw);
                    const std::uint16_t s = shadowSlcLoadU16(ds_view, sv0, ps);
                    pw += stride_w;
                    ps += stride_s;
                    int32_t neg_asum8 = 0;
                    if (b < kShadowMaxLdsAsumBlocks)
                    {
                        neg_asum8 = s_asum[b];
                    }
                    else
                    {
                        const int4 x0 = shadowLoadScalarInt4(a4_src, b << 1);
                        const int4 x1 = shadowLoadScalarInt4(a4_src, (b << 1) + 1);
                        int32_t sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.x, 0x01010101, 0);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.y, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.z, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x0.w, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.x, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.y, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.z, 0x01010101, sm);
                        sm = ::llaminar2::rocm_integer_contract::signedDot4(x1.w, 0x01010101, sm);
                        neg_asum8 = -(sm << 3);
                    }
                    commit_q4_with_neg_asum(b, p, s, neg_asum8, acc);
                }
            }

            if (valid_col)
            {
                if (acc > best_v || (acc == best_v && col < best_i))
                {
                    best2_v = best_v;
                    best2_i = best_i;
                    best_v = acc;
                    best_i = col;
                }
                else if (acc > best2_v || (acc == best2_v && col < best2_i))
                {
                    best2_v = acc;
                    best2_i = col;
                }
            }
        }

        // Extract exact Top-8 distinct lanes per wave so consecutive token clusters (e.g. digits '0'..'9')
        // occupying the same wave never evict each other before parallel exact 0-ULP native refinement.
        const unsigned k_pub = (static_cast<unsigned>(N) >= gridDim.x * 8u) ? 8u : 1u;
        float *const pub_vals = (k_pub == 8u) ? d_cand_vals : partial_vals;
        int32_t *const pub_idxs = (k_pub == 8u) ? d_cand_idxs : partial_idxs;
        std::uint32_t *const retire_ctr = d_control + llaminar2::kLMHeadShadowCtrlPass1RetireCtr;
        __shared__ llaminar2::NativeTileCompletionDecision s_decision;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__) && defined(__GFX9__)
        // GFX9 Wave64 fast path: ZERO-ds_bpermute DPP waveArgmaxU32Fast + r*gridDim.x+bid (zero lane collision!)
        // + multi-wave exact global Top-8 Publish (cuts retire latency from 28.7 us -> ~10 us!).
        __shared__ std::uint32_t s_wtop_k[18 * 8];
        __shared__ int32_t s_wtop_i[18 * 8];

        std::uint32_t cur_k = (best_i >= 0 && best_i < N) ? shadowFloatToOrdU32(best_v) : 0u;
        int32_t cur_i = best_i;
        std::uint32_t alt_k = (best2_i >= 0 && best2_i < N) ? shadowFloatToOrdU32(best2_v) : 0u;
        int32_t alt_i = best2_i;
#pragma unroll 1
        for (int r = 0; r < 8; ++r)
        {
            std::uint32_t wk = 0u;
            int32_t wi = kShadowArgmaxMaxIdx;
            shadowWaveArgmaxU32Fast(cur_k, cur_i, wk, wi);
            if (wlane == 0 && widx < 18)
            {
                s_wtop_k[widx * 8 + r] = wk;
                s_wtop_i[widx * 8 + r] = wi;
            }
            if (cur_i == wi && wi != kShadowArgmaxMaxIdx)
            {
                cur_k = alt_k;
                cur_i = alt_i;
                alt_k = 0u;
                alt_i = kShadowArgmaxMaxIdx;
            }
        }
        __syncthreads();

        const int wg_cands = min(wcount, 16) * 8; // <= 128 on wave64 (blockDim.x <= 576 -> wcount <= 9 -> <= 72!)
        if (widx == 0)
        {
            std::uint32_t c1_k = (wlane < wg_cands) ? s_wtop_k[wlane] : 0u;
            int32_t c1_i = (wlane < wg_cands) ? s_wtop_i[wlane] : kShadowArgmaxMaxIdx;
            std::uint32_t c2_k = (wlane + 64 < wg_cands) ? s_wtop_k[wlane + 64] : 0u;
            int32_t c2_i = (wlane + 64 < wg_cands) ? s_wtop_i[wlane + 64] : kShadowArgmaxMaxIdx;
            if (c2_k > c1_k || (c2_k == c1_k && c2_i < c1_i))
            {
                std::uint32_t tk = c1_k; c1_k = c2_k; c2_k = tk;
                int32_t ti = c1_i; c1_i = c2_i; c2_i = ti;
            }
            std::uint32_t my_out_k = 0u;
            int32_t my_out_i = kShadowArgmaxMaxIdx;
#pragma unroll 1
            for (unsigned r = 0u; r < k_pub; ++r)
            {
                std::uint32_t wk = 0u;
                int32_t wi = kShadowArgmaxMaxIdx;
                shadowWaveArgmaxU32Fast(c1_k, c1_i, wk, wi);
                if (static_cast<unsigned>(wlane) == r)
                {
                    my_out_k = wk;
                    my_out_i = wi;
                }
                if (c1_i == wi && wi != kShadowArgmaxMaxIdx)
                {
                    c1_k = c2_k;
                    c1_i = c2_i;
                    c2_k = 0u;
                    c2_i = kShadowArgmaxMaxIdx;
                }
            }
            if (static_cast<unsigned>(wlane) < k_pub)
            {
                const unsigned pos = static_cast<unsigned>(wlane) * gridDim.x + blockIdx.x;
                pub_vals[pos] = (my_out_i >= 0 && my_out_i < N) ? shadowOrdU32ToFloat(my_out_k) : kShadowArgmaxNegMax;
                pub_idxs[pos] = my_out_i;
            }
            if (wlane == 0)
            {
                if constexpr (LeaderQuant)
                {
                    const std::uint32_t prev =
                        __hip_atomic_fetch_add(retire_ctr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    if ((prev & 0xC0000000u) != 0x80000000u)
                        __builtin_trap();
                    const std::uint32_t ticket = prev & 0x3FFFFFFFu;
                    s_decision = llaminar2::nativeTileCompletionDecision(
                        ticket, static_cast<std::uint32_t>(gridDim.x));
                    if (s_decision == llaminar2::NativeTileCompletionDecision::Publish)
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                }
                else
                {
                    s_decision = llaminar2::native_tile_completion::arriveForPublication(
                        retire_ctr, static_cast<std::uint32_t>(gridDim.x));
                }
                if (s_decision == llaminar2::NativeTileCompletionDecision::Invalid)
                    __builtin_trap();
            }
        }
        __syncthreads();

        if (s_decision == llaminar2::NativeTileCompletionDecision::Publish)
        {
            const unsigned num_cands = gridDim.x * k_pub;
            const unsigned active_waves = static_cast<unsigned>(min(wcount, 16));
            const unsigned per_w = (num_cands + active_waves - 1u) / active_waves;
            const unsigned w_start = static_cast<unsigned>(widx) * per_w;
            const unsigned w_end = min(num_cands, w_start + per_w);
            if (static_cast<unsigned>(widx) < active_waves)
            {
                std::uint32_t t1_k = 0u, t2_k = 0u;
                int32_t t1_i = kShadowArgmaxMaxIdx, t2_i = kShadowArgmaxMaxIdx;
                for (unsigned i = w_start + static_cast<unsigned>(wlane); i < w_end; i += 64u)
                {
                    const int32_t ci = pub_idxs[i];
                    if (ci < 0 || ci >= N)
                        continue;
                    const std::uint32_t ck = shadowFloatToOrdU32(pub_vals[i]);
                    if (ck > t1_k || (ck == t1_k && ci < t1_i))
                    {
                        if (ci != t1_i) { t2_k = t1_k; t2_i = t1_i; }
                        t1_k = ck; t1_i = ci;
                    }
                    else if (ci != t1_i && (ck > t2_k || (ck == t2_k && ci < t2_i)))
                    {
                        t2_k = ck; t2_i = ci;
                    }
                }
#pragma unroll 1
                for (int r = 0; r < 8; ++r)
                {
                    std::uint32_t wk = 0u;
                    int32_t wi = kShadowArgmaxMaxIdx;
                    shadowWaveArgmaxU32Fast(t1_k, t1_i, wk, wi);
                    if (wlane == 0)
                    {
                        s_wtop_k[widx * 8 + r] = wk;
                        s_wtop_i[widx * 8 + r] = wi;
                    }
                    if (t1_i == wi && wi != kShadowArgmaxMaxIdx)
                    {
                        t1_k = t2_k; t1_i = t2_i;
                        t2_k = 0u; t2_i = kShadowArgmaxMaxIdx;
                    }
                }
            }
            __syncthreads();
            if (widx == 0)
            {
                const int pub_cands = static_cast<int>(active_waves * 8u);
                std::uint32_t c1_k = (wlane < pub_cands) ? s_wtop_k[wlane] : 0u;
                int32_t c1_i = (wlane < pub_cands) ? s_wtop_i[wlane] : kShadowArgmaxMaxIdx;
                std::uint32_t c2_k = (wlane + 64 < pub_cands) ? s_wtop_k[wlane + 64] : 0u;
                int32_t c2_i = (wlane + 64 < pub_cands) ? s_wtop_i[wlane + 64] : kShadowArgmaxMaxIdx;
                if (c2_k > c1_k || (c2_k == c1_k && c2_i < c1_i))
                {
                    std::uint32_t tk = c1_k; c1_k = c2_k; c2_k = tk;
                    int32_t ti = c1_i; c1_i = c2_i; c2_i = ti;
                }
                int32_t my_win = kShadowArgmaxMaxIdx;
                int cnt = 0;
                int32_t first_id = kShadowArgmaxMaxIdx;
#pragma unroll 1
                for (int k = 0; k < 8; ++k)
                {
                    std::uint32_t wk = 0u;
                    int32_t wi = kShadowArgmaxMaxIdx;
                    shadowWaveArgmaxU32Fast(c1_k, c1_i, wk, wi);
                    if (wi >= 0 && wi < N && cnt < N)
                    {
                        if (wlane == cnt)
                            my_win = wi;
                        if (cnt == 0)
                            first_id = wi;
                        ++cnt;
                    }
                    if (c1_i == wi && wi != kShadowArgmaxMaxIdx)
                    {
                        c1_k = c2_k; c1_i = c2_i;
                        c2_k = 0u; c2_i = kShadowArgmaxMaxIdx;
                    }
                }
                if (wlane < cnt)
                    d_cand_idxs[wlane] = my_win;
                if (wlane == 0)
                {
                    const std::uint32_t final_cnt = (total_cols == 0) ? 0u : static_cast<std::uint32_t>(cnt);
                    const std::uint32_t published =
                        (final_cnt == 0u)
                            ? llaminar2::kLMHeadShadowEmptyShardSentinel
                            : static_cast<std::uint32_t>(first_id);
                    d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = final_cnt;
                    d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx] = published;
                    llaminar2::native_tile_completion::reset(retire_ctr);
                }
            }
        }
#else
        __shared__ float s_wtop_v[18 * 8];
        __shared__ int32_t s_wtop_i[18 * 8];

        float cur_v = best_v;
        int32_t cur_i = best_i;
        float alt_v = best2_v;
        int32_t alt_i = best2_i;
#pragma unroll 1
        for (int r = 0; r < 8; ++r)
        {
            float rv = cur_v;
            int32_t ri = cur_i;
            for (int off = wsize >> 1; off > 0; off >>= 1)
            {
                const float cv = __shfl_down(rv, off);
                const int32_t ci = __shfl_down(ri, off);
                if (cv > rv || (cv == rv && ci < ri))
                {
                    rv = cv;
                    ri = ci;
                }
            }
            const float win_v = __shfl(rv, 0);
            const int32_t win_i = __shfl(ri, 0);
            if (wlane == 0 && widx < 18)
            {
                s_wtop_v[widx * 8 + r] = win_v;
                s_wtop_i[widx * 8 + r] = win_i;
            }
            if (cur_i == win_i && win_i != kShadowArgmaxMaxIdx)
            {
                cur_v = alt_v;
                cur_i = alt_i;
                alt_v = kShadowArgmaxNegMax;
                alt_i = kShadowArgmaxMaxIdx;
            }
        }
        __syncthreads();

        const int wg_cands = min(wcount, 18) * 8;
        if (widx == 0)
        {
            // Keep picked IDs in uniform scalar registers (zero dynamic array indexing -> 0B spills).
            int32_t p0 = -1, p1 = -1, p2 = -1, p3 = -1;
            int32_t p4 = -1, p5 = -1, p6 = -1, p7 = -1;
#pragma unroll 1
            for (unsigned r = 0u; r < k_pub; ++r)
            {
                float bv = kShadowArgmaxNegMax;
                int32_t bi = kShadowArgmaxMaxIdx;
                for (int p = wlane; p < wg_cands; p += wsize)
                {
                    const int32_t ci = s_wtop_i[p];
                    if (ci < 0 || ci >= N)
                        continue;
                    const bool dup =
                        (ci == p0 || ci == p1 || ci == p2 || ci == p3 ||
                         ci == p4 || ci == p5 || ci == p6 || ci == p7);
                    if (!dup)
                    {
                        const float cv = s_wtop_v[p];
                        if (cv > bv || (cv == bv && ci < bi))
                        {
                            bv = cv;
                            bi = ci;
                        }
                    }
                }
                for (int off = wsize >> 1; off > 0; off >>= 1)
                {
                    const float cv = __shfl_down(bv, off);
                    const int32_t ci = __shfl_down(bi, off);
                    if (cv > bv || (cv == bv && ci < bi))
                    {
                        bv = cv;
                        bi = ci;
                    }
                }
                const float win_v = __shfl(bv, 0);
                const int32_t win_i = __shfl(bi, 0);
                if (wlane == 0)
                {
                    pub_vals[r * gridDim.x + blockIdx.x] = win_v;
                    pub_idxs[r * gridDim.x + blockIdx.x] = win_i;
                }
                if (r == 0u) p0 = win_i;
                else if (r == 1u) p1 = win_i;
                else if (r == 2u) p2 = win_i;
                else if (r == 3u) p3 = win_i;
                else if (r == 4u) p4 = win_i;
                else if (r == 5u) p5 = win_i;
                else if (r == 6u) p6 = win_i;
                else p7 = win_i;
            }
            if (wlane == 0)
            {
                if constexpr (LeaderQuant)
                {
                    const std::uint32_t prev =
                        __hip_atomic_fetch_add(retire_ctr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    if ((prev & 0xC0000000u) != 0x80000000u)
                        __builtin_trap();
                    const std::uint32_t ticket = prev & 0x3FFFFFFFu;
                    s_decision = llaminar2::nativeTileCompletionDecision(
                        ticket, static_cast<std::uint32_t>(gridDim.x));
                    if (s_decision == llaminar2::NativeTileCompletionDecision::Publish)
                    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__clang__)
                        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
                    }
                }
                else
                {
                    s_decision = llaminar2::native_tile_completion::arriveForPublication(
                        retire_ctr, static_cast<std::uint32_t>(gridDim.x));
                }
                if (s_decision == llaminar2::NativeTileCompletionDecision::Invalid)
                    __builtin_trap();
            }
        }
        __syncthreads();

        if (s_decision == llaminar2::NativeTileCompletionDecision::Publish && widx == 0)
        {
            const unsigned num_cands = gridDim.x * k_pub;
            float t1_v = kShadowArgmaxNegMax;
            int32_t t1_i = kShadowArgmaxMaxIdx;
            float t2_v = kShadowArgmaxNegMax;
            int32_t t2_i = kShadowArgmaxMaxIdx;
            for (unsigned i = static_cast<unsigned>(wlane); i < num_cands; i += static_cast<unsigned>(wsize))
            {
                const int32_t ci = pub_idxs[i];
                if (ci < 0 || ci >= N)
                    continue;
                const float cv = pub_vals[i];
                if (cv > t1_v || (cv == t1_v && ci < t1_i))
                {
                    if (ci != t1_i)
                    {
                        t2_v = t1_v;
                        t2_i = t1_i;
                    }
                    t1_v = cv;
                    t1_i = ci;
                }
                else if (ci != t1_i && (cv > t2_v || (cv == t2_v && ci < t2_i)))
                {
                    t2_v = cv;
                    t2_i = ci;
                }
            }

            float gcur_v = t1_v;
            int32_t gcur_i = t1_i;
            float galt_v = t2_v;
            int32_t galt_i = t2_i;
            int cnt = 0;
            int32_t first_id = kShadowArgmaxMaxIdx;
#pragma unroll 1
            for (int k = 0; k < 8; ++k)
            {
                float rv = gcur_v;
                int32_t ri = gcur_i;
                for (int off = wsize >> 1; off > 0; off >>= 1)
                {
                    const float cv = __shfl_down(rv, off);
                    const int32_t ci = __shfl_down(ri, off);
                    if (cv > rv || (cv == rv && ci < ri))
                    {
                        rv = cv;
                        ri = ci;
                    }
                }
                const int32_t win_i = __shfl(ri, 0);
                if (win_i >= 0 && win_i < N && cnt < N)
                {
                    if (wlane == 0)
                    {
                        d_cand_idxs[cnt] = win_i;
                        if (cnt == 0)
                            first_id = win_i;
                    }
                    ++cnt;
                }
                if (gcur_i == win_i && win_i != kShadowArgmaxMaxIdx)
                {
                    gcur_v = galt_v;
                    gcur_i = galt_i;
                    galt_v = kShadowArgmaxNegMax;
                    galt_i = kShadowArgmaxMaxIdx;
                }
            }

            if (wlane == 0)
            {
                const std::uint32_t final_cnt = (total_cols == 0) ? 0u : static_cast<std::uint32_t>(cnt);
                const std::uint32_t published =
                    (final_cnt == 0u)
                        ? llaminar2::kLMHeadShadowEmptyShardSentinel
                        : static_cast<std::uint32_t>(first_id);
                d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = final_cnt;
                d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx] = published;
                llaminar2::native_tile_completion::reset(retire_ctr);
            }
        }
#endif
    }

    // =========================================================================
    // 4c. Track 77 8-CU Multi-WG Parallel Top-8 Exact 0-ULP Native Draft Refinement
    // =========================================================================
    // Launches 8 independent 1-wave WGs across 8 separate CUs so all <= 8 non-coalesced
    // block-major native Q8_0/Q6_K candidate rows stream through 8 independent CU L1 caches
    // simultaneously (symmetric with CUDA lmHeadShadowDraftSeed8Kernel<<<8, 32>>>!).
    template <bool IsQ6K, bool Coded>
    __global__ __launch_bounds__(64, 1) void k_rocm_shadow_draft_seed8_t(
        const int8_t *__restrict__ d_A_int8,
        const float *__restrict__ d_scales_A,
        llaminar2::LMHeadShadowDeviceView shadow,
        int partitions,
        int vocab_offset,
        const int32_t *__restrict__ d_survivor_ids,
        std::uint32_t *__restrict__ d_control,
        float *__restrict__ partial_vals,
        int32_t *__restrict__ partial_idxs,
        float *__restrict__ d_seed_pair_out,
        llaminar2::PeerPushBinding pp_binding,
        int fused_ag_offset_floats)
    {
        const unsigned wlane = threadIdx.x;
        const unsigned slot = blockIdx.x;
        const std::uint32_t raw_first = d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx];
        const std::uint32_t count = min(d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount], gridDim.x);
        if (raw_first == llaminar2::kLMHeadShadowEmptyShardSentinel || count == 0u)
        {
            if (slot == 0u)
            {
                const int32_t gid = static_cast<int32_t>(vocab_offset);
                if (wlane == 0u)
                {
                    d_seed_pair_out[0] = kShadowArgmaxNegMax;
                    d_seed_pair_out[1] = __int_as_float(gid);
                    d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                    d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits] = __float_as_uint(kShadowArgmaxNegMax);
                    d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx] = static_cast<std::uint32_t>(gid);
                }
                if (pp_binding.endpoints != nullptr && pp_binding.layout.participants == 4)
                {
                    rocmShadowWave1AllGatherP4Pair(
                        pp_binding, d_seed_pair_out + fused_ag_offset_floats,
                        __float_as_uint(kShadowArgmaxNegMax), static_cast<std::uint32_t>(gid),
                        static_cast<int>(wlane));
                }
            }
            return;
        }

        float exact_val = kShadowArgmaxNegMax;
        int32_t safe_row = kShadowArgmaxMaxIdx;
        if (slot < count)
        {
            const int row = d_survivor_ids[slot];
            safe_row = (row >= 0 && row < shadow.N) ? row : 0;
            exact_val = (warpSize == 64 && shadow.blocks_per_row <= 128 && partitions <= 16)
                            ? rocm_eval_row_exact_0ulp_64lane_1burst_t<IsQ6K, Coded>(
                                  safe_row, d_A_int8, d_scales_A, shadow, partitions, static_cast<int>(wlane))
                            : rocm_eval_row_exact_0ulp_16lane_t<IsQ6K, Coded>(
                                  safe_row, d_A_int8, d_scales_A, shadow, partitions,
                                  static_cast<int>(wlane & 15u), static_cast<int>(wlane & ~15u));
        }

        int publish = 0;
        float best_exact = kShadowArgmaxNegMax;
        int32_t gid = static_cast<int32_t>(vocab_offset);
        if (wlane == 0u)
        {
            partial_vals[slot] = exact_val;
            partial_idxs[slot] = safe_row;
            std::uint32_t *const retire2 = d_control + llaminar2::kLMHeadShadowCtrlPass2RetireCtr;
            const auto dec = llaminar2::native_tile_completion::arriveForPublication(
                retire2, static_cast<std::uint32_t>(gridDim.x));
            if (dec == llaminar2::NativeTileCompletionDecision::Invalid)
                __builtin_trap();
            if (dec == llaminar2::NativeTileCompletionDecision::Publish)
            {
                publish = 1;
                int32_t best_row = kShadowArgmaxMaxIdx;
                for (unsigned k = 0u; k < gridDim.x; ++k)
                {
                    const float ev = partial_vals[k];
                    const int32_t er = partial_idxs[k];
                    if (ev > best_exact || (ev == best_exact && er < best_row))
                    {
                        best_exact = ev;
                        best_row = er;
                    }
                }
                if (best_row < 0 || best_row >= shadow.N)
                    best_row = 0;
                gid = static_cast<int32_t>(vocab_offset + best_row);
                d_seed_pair_out[0] = best_exact;
                d_seed_pair_out[1] = __int_as_float(gid);
                d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx] = static_cast<std::uint32_t>(best_row);
                d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits] = __float_as_uint(best_exact);
                d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx] = static_cast<std::uint32_t>(gid);
                d_control[llaminar2::kLMHeadShadowCtrlSurvivorCount] = 0u;
                llaminar2::native_tile_completion::reset(retire2);
            }
        }
        if (__shfl(publish, 0) != 0 && pp_binding.endpoints != nullptr && pp_binding.layout.participants == 4)
        {
            const std::uint32_t val_bits = __shfl(__float_as_uint(best_exact), 0);
            const std::uint32_t gid_bits = __shfl(static_cast<std::uint32_t>(gid), 0);
            rocmShadowWave1AllGatherP4Pair(
                pp_binding, d_seed_pair_out + fused_ag_offset_floats, val_bits, gid_bits,
                static_cast<int>(wlane));
        }
    }

    // =========================================================================
    // 5. Phase B (1 Cooperative Launch!): Vectorized float4 Wave Compaction +
    //    Adaptive Contiguous-Chunk All-CU Pass 2 (64-Lane 1-Burst for S <= grid*waves,
    //    Partition-Owned 16-Lane LDS-A Pipe=2 for large-S Q8_0, general 16-Lane fallback).
    //
    //    Zero English-cluster skew (flat d_survivor_ids compacted before self-resetting
    //    gridBarrier on reserved zero-initialized d_control[8..9]), zero stride thrashing
    //    (contiguous [bid*S/grid, (bid+1)*S/grid) chunks), full 0-ULP Q8_0 & Q6_K coverage,
    //    and ~2 us fast exit when S == 0!
    // =========================================================================
    template <bool IsQ6K, bool Coded>
    __global__ __launch_bounds__(512, 1) void k_rocm_shadow_compact_and_pass2_coop_t(
        const float *__restrict__ d_ub,
        const float *__restrict__ d_gathered_seed_pairs,
        int gather_offset_floats,
        int seed_participants,
        int32_t *__restrict__ d_survivor_ids,
        const int8_t *__restrict__ A,
        const float *__restrict__ block_scales,
        llaminar2::LMHeadShadowDeviceView shadow,
        int partitions,
        int vocab_offset,
        std::uint32_t *__restrict__ d_control,
        float *__restrict__ partial_vals,
        int32_t *__restrict__ partial_idxs,
        float *__restrict__ d_final_pair_out,
        llaminar2::PeerPushBinding pp_binding,
        int fused_ag_offset_floats)
    {
        constexpr int kCtrlCoopBarArr = 8;
        constexpr int kCtrlCoopBarSense = 9;
        constexpr int kMaxLdsBlocks = 80;
        __shared__ int4 s_a[kMaxLdsBlocks * 2];
        __shared__ float s_sa[kMaxLdsBlocks];
        __shared__ std::uint32_t s_qh_lut[IsQ6K ? 256 : 1];

        const int tid = static_cast<int>(threadIdx.x);
        const int wsize = warpSize;
        const int wlane = tid & (wsize - 1);
        const int widx = tid / wsize;
        const int waves_per_cta = static_cast<int>(blockDim.x) / wsize;
        const int N = shadow.N;
        const int blocks = shadow.blocks_per_row;

        // Read cooperative barrier sense before Phase B1 compaction so wraparound is race-free.
        const std::uint32_t target_sense =
            __hip_atomic_load(d_control + kCtrlCoopBarSense, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;

        // Preload A, block_scales, and Q6_K qh LUT into LDS for Partition-Owned fast path (overlapped with seed read).
        const bool use_ldsa = (blocks == kMaxLdsBlocks && partitions == 16);
        if (use_ldsa && tid < kMaxLdsBlocks)
        {
            const int4 *a4 = reinterpret_cast<const int4 *>(A);
            s_a[tid << 1] = a4[tid << 1];
            s_a[(tid << 1) + 1] = a4[(tid << 1) + 1];
            s_sa[tid] = block_scales[tid];
        }
        if constexpr (IsQ6K)
        {
            for (int i = tid; i < 256; i += static_cast<int>(blockDim.x))
                s_qh_lut[i] = shadowQ6ExpandSignedQhValu(static_cast<std::uint32_t>(i));
        }

        // Phase B1: Vectorized float4 wave compaction into flat d_survivor_ids (zero cluster skew).
        float tau_global = kShadowArgmaxNegMax;
        bool any_nonfinite = false;
        const float *seed_base = d_gathered_seed_pairs + gather_offset_floats;
        for (int r = 0; r < seed_participants; ++r)
        {
            const float tv = seed_base[r * 2];
            if (!isfinite(tv))
                any_nonfinite = true;
            else if (tv > tau_global)
                tau_global = tv;
        }
        const bool keep_all = any_nonfinite || !isfinite(tau_global);
        const int32_t seed_local_idx =
            static_cast<int32_t>(d_control[llaminar2::kLMHeadShadowCtrlSeedLocalIdx]);

        const int wave_global = static_cast<int>(blockIdx.x) * waves_per_cta + widx;
        const int total_waves = static_cast<int>(gridDim.x) * waves_per_cta;
        const int vec_tile_width = wsize << 2;
        const int total_vec_tiles = (N + vec_tile_width - 1) / vec_tile_width;

#pragma unroll 1
        for (int tile = wave_global; tile < total_vec_tiles; tile += total_waves)
        {
            const int base_col = tile * vec_tile_width;
            const int col4 = base_col + (wlane << 2);
            bool k0 = false, k1 = false, k2 = false, k3 = false;
            if (col4 + 3 < N)
            {
                const float4 u = *reinterpret_cast<const float4 *>(d_ub + col4);
                k0 = keep_all || !(u.x < tau_global);
                k1 = keep_all || !(u.y < tau_global);
                k2 = keep_all || !(u.z < tau_global);
                k3 = keep_all || !(u.w < tau_global);
            }
            else if (col4 < N)
            {
                k0 = keep_all || !(d_ub[col4] < tau_global);
                k1 = (col4 + 1 < N) && (keep_all || !(d_ub[col4 + 1] < tau_global));
                k2 = (col4 + 2 < N) && (keep_all || !(d_ub[col4 + 2] < tau_global));
                k3 = (col4 + 3 < N) && (keep_all || !(d_ub[col4 + 3] < tau_global));
            }
            unsigned eval_mask4 =
                (k0 ? 1u : 0u) | (k1 ? 2u : 0u) | (k2 ? 4u : 0u) | (k3 ? 8u : 0u);
            if (!keep_all && seed_local_idx >= col4 && seed_local_idx < col4 + 4)
                eval_mask4 &= ~(1u << (seed_local_idx - col4));

            if (__ballot(eval_mask4 != 0u) != 0ull)
            {
                const int lane_cnt = __popc(eval_mask4);
                int prefix = lane_cnt;
                for (int off = 1; off < wsize; off <<= 1)
                {
                    const int n = __shfl_up(prefix, off);
                    if (wlane >= off)
                        prefix += n;
                }
                const int wave_total = __shfl(prefix, wsize - 1);
                std::uint32_t wave_base = 0u;
                if (wlane == 0)
                {
                    wave_base = atomicAdd(
                        d_control + llaminar2::kLMHeadShadowCtrlSurvivorCount,
                        static_cast<std::uint32_t>(wave_total));
                }
                wave_base = __shfl(wave_base, 0);
                std::uint32_t dst_pos = wave_base + static_cast<std::uint32_t>(prefix - lane_cnt);
                if (eval_mask4 & 1u) d_survivor_ids[dst_pos++] = col4;
                if (eval_mask4 & 2u) d_survivor_ids[dst_pos++] = col4 + 1;
                if (eval_mask4 & 4u) d_survivor_ids[dst_pos++] = col4 + 2;
                if (eval_mask4 & 8u) d_survivor_ids[dst_pos++] = col4 + 3;
            }
        }

        // Self-resetting cooperative grid barrier (gridDim.x <= cu_count, guaranteed resident).
        __syncthreads();
        if (tid == 0)
        {
            const std::uint32_t arr =
                __hip_atomic_fetch_add(d_control + kCtrlCoopBarArr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            if (arr == gridDim.x)
            {
                __hip_atomic_store(d_control + kCtrlCoopBarArr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(d_control + kCtrlCoopBarSense, target_sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            else
            {
                while (__hip_atomic_load(d_control + kCtrlCoopBarSense, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != target_sense)
                {
                }
            }
        }
        __syncthreads();

        const std::uint32_t S_eval =
            __hip_atomic_load(d_control + llaminar2::kLMHeadShadowCtrlSurvivorCount, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (S_eval == 0u)
        {
            if (blockIdx.x == 0u && widx == 0)
            {
                const std::uint32_t seed_tau_bits = d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits];
                const std::uint32_t seed_gid_bits = d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx];
                if (wlane == 0)
                {
                    d_final_pair_out[0] = __uint_as_float(seed_tau_bits);
                    d_final_pair_out[1] = __int_as_float(static_cast<int32_t>(seed_gid_bits));
                }
                if (pp_binding.endpoints != nullptr && pp_binding.layout.participants == 4)
                {
                    rocmShadowWave1AllGatherP4Pair(
                        pp_binding, d_final_pair_out + fused_ag_offset_floats,
                        seed_tau_bits, seed_gid_bits, wlane);
                }
            }
            return;
        }

        float best_v = kShadowArgmaxNegMax;
        int32_t best_i = kShadowArgmaxMaxIdx;

        // Seed CTA 0 tid 0 with exact finite Seed1 pair (never overwritten by NaN).
        if (blockIdx.x == 0u && tid == 0)
        {
            const float seed_tau = __uint_as_float(d_control[llaminar2::kLMHeadShadowCtrlSeedTauBits]);
            if (isfinite(seed_tau))
            {
                best_v = seed_tau;
                best_i = static_cast<int32_t>(d_control[llaminar2::kLMHeadShadowCtrlSeedGlobalIdx]);
            }
        }

        // Phase B2: All-CU contiguous-chunk distribution (100% CU spread at small S, 100% L2 locality at large S).
        const std::uint32_t chunk_start = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(blockIdx.x) * static_cast<std::uint64_t>(S_eval)) /
            static_cast<std::uint64_t>(gridDim.x));
        const std::uint32_t chunk_end = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(blockIdx.x + 1u) * static_cast<std::uint64_t>(S_eval)) /
            static_cast<std::uint64_t>(gridDim.x));

        if (use_ldsa)
        {
            // Partition-owned 16-lane LDS-A (+ s_qh_lut for Q6_K) Pipe=2 evaluator (beats 64lane_1burst by
            // 1.15x-2.04x across ALL S=1..N on MI50, wave32 & wave64 portable, 0-ULP exact!).
            const int sg_lane = wlane & 15;
            const int sg_base_lane = wlane & ~15;
            const int sgs_per_cta = static_cast<int>(blockDim.x) >> 4;
            const std::uint32_t sg_loc = static_cast<std::uint32_t>(tid >> 4);
            const std::size_t n_sz = static_cast<std::size_t>(N);
            const int b_start = sg_lane * 5;

            if constexpr (!IsQ6K)
            {
                auto ld_blk = [&](int b, std::size_t r_sz, uint4 &w0, uint4 &w1, std::uint16_t &s16) __attribute__((always_inline)) {
                    const std::size_t bm = static_cast<std::size_t>(b) * n_sz + r_sz;
                    const auto *wp = reinterpret_cast<const uint4 *>(shadow.bm_native_pay + bm * 32u);
                    w0 = wp[0];
                    w1 = wp[1];
                    s16 = shadow.bm_native_pri[bm];
                };
                auto cs_blk = [&](int b, const uint4 &w0, const uint4 &w1, std::uint16_t s16, float &pacc) __attribute__((always_inline)) {
                    const int4 alo = s_a[b << 1];
                    const int4 ahi = s_a[(b << 1) + 1];
                    int32_t d = ::llaminar2::rocm_integer_contract::signedDot4(alo.x, static_cast<int32_t>(w0.x), 0);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.y, static_cast<int32_t>(w0.y), d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.z, static_cast<int32_t>(w0.z), d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(alo.w, static_cast<int32_t>(w0.w), d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.x, static_cast<int32_t>(w1.x), d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.y, static_cast<int32_t>(w1.y), d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.z, static_cast<int32_t>(w1.z), d);
                    d = ::llaminar2::rocm_integer_contract::signedDot4(ahi.w, static_cast<int32_t>(w1.w), d);
                    const float ws = rocm_native_quantised_load_single_weight_scale<19>(s16, 0u);
                    const float term = llaminar2::device_native_quantised_contract::singleScaleBlock(d, ws, s_sa[b]);
                    pacc = llaminar2::device_native_quantised_contract::accumulate(pacc, term);
                };

#pragma unroll 1
                for (std::uint32_t idx = chunk_start + sg_loc; idx < chunk_end; idx += static_cast<std::uint32_t>(sgs_per_cta))
                {
                    const int row = d_survivor_ids[idx];
                    const std::size_t r_sz = static_cast<std::size_t>(row);
                    float pacc = 0.0f;
                    uint4 w0A{}, w1A{}, w0B{}, w1B{};
                    std::uint16_t sA = 0u, sB = 0u;
                    ld_blk(b_start + 0, r_sz, w0A, w1A, sA);
                    ld_blk(b_start + 1, r_sz, w0B, w1B, sB);
                    cs_blk(b_start + 0, w0A, w1A, sA, pacc); ld_blk(b_start + 2, r_sz, w0A, w1A, sA);
                    cs_blk(b_start + 1, w0B, w1B, sB, pacc); ld_blk(b_start + 3, r_sz, w0B, w1B, sB);
                    cs_blk(b_start + 2, w0A, w1A, sA, pacc); ld_blk(b_start + 4, r_sz, w0A, w1A, sA);
                    cs_blk(b_start + 3, w0B, w1B, sB, pacc);
                    cs_blk(b_start + 4, w0A, w1A, sA, pacc);
                    const float pv = llaminar2::device_fp32_contract::multiply(pacc, 1.0f);
                    float tot = 0.0f;
#pragma unroll
                    for (int p = 0; p < 16; ++p)
                    {
                        const float pp = __shfl(pv, sg_base_lane + p);
                        if (sg_lane == 0)
                            tot = rocm_native_quantised_accumulate_rn(tot, pp);
                    }
                    if (sg_lane == 0)
                    {
                        const int32_t gid = static_cast<int32_t>(vocab_offset + row);
                        if (tot > best_v || (tot == best_v && gid < best_i))
                        {
                            best_v = tot;
                            best_i = gid;
                        }
                    }
                }
            }
            else
            {
                const std::uint32_t sb_phase = shadow.superblock_phase;
                const std::uint32_t sb0 = (static_cast<std::uint32_t>(b_start) + sb_phase) >> 3;
                const std::uint32_t sb4 = (static_cast<std::uint32_t>(b_start + 4) + sb_phase) >> 3;
                const bool crosses_sb = (sb4 != sb0);

                auto ld_q6 = [&](int b, std::size_t r_sz, std::uint16_t d0, std::uint16_t d1,
                                 uint2 &w01, uint2 &w23, uint2 &w45, std::uint16_t &dw, std::uint16_t &scw) __attribute__((always_inline)) {
                    const std::size_t bm = static_cast<std::size_t>(b) * n_sz + r_sz;
                    const auto *wp = reinterpret_cast<const uint2 *>(shadow.bm_native_pay + bm * 24u);
                    w01 = wp[0];
                    w23 = wp[1];
                    w45 = wp[2];
                    if constexpr (Coded)
                    {
                        scw = shadow.bm_native_pri[bm];
                        dw = ((((static_cast<std::uint32_t>(b) + sb_phase) >> 3) == sb0)) ? d0 : d1;
                    }
                    else
                    {
                        dw = shadow.bm_native_pri[bm];
                        scw = shadow.bm_native_sec[bm];
                    }
                };
                auto cs_q6 = [&](int b, uint2 w01, uint2 w23, uint2 w45, std::uint16_t dw, std::uint16_t scw, float &pacc) __attribute__((always_inline)) {
                    const int4 alo = s_a[b << 1];
                    const int4 ahi = s_a[(b << 1) + 1];
                    const std::uint32_t ql0 = w01.x, ql1 = w01.y, ql2 = w23.x, ql3 = w23.y, qh0 = w45.x, qh1 = w45.y;
                    int32_t dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.x, static_cast<int32_t>((ql0 & 0x0F0F0F0Fu) | s_qh_lut[qh0 & 0xFFu]), 0);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.y, static_cast<int32_t>((ql1 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 8) & 0xFFu]), dlo);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.z, static_cast<int32_t>((ql2 & 0x0F0F0F0Fu) | s_qh_lut[(qh0 >> 16) & 0xFFu]), dlo);
                    dlo = ::llaminar2::rocm_integer_contract::signedDot4(
                        alo.w, static_cast<int32_t>((ql3 & 0x0F0F0F0Fu) | s_qh_lut[qh0 >> 24]), dlo);

                    int32_t dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.x, static_cast<int32_t>(((ql0 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 & 0xFFu]), 0);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.y, static_cast<int32_t>(((ql1 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 8) & 0xFFu]), dhi);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.z, static_cast<int32_t>(((ql2 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[(qh1 >> 16) & 0xFFu]), dhi);
                    dhi = ::llaminar2::rocm_integer_contract::signedDot4(
                        ahi.w, static_cast<int32_t>(((ql3 >> 4) & 0x0F0F0F0Fu) | s_qh_lut[qh1 >> 24]), dhi);

                    const auto ws = rocm_native_quantised_load_dual_weight_scales<8>(dw, scw);
                    const float term = llaminar2::device_native_quantised_contract::dualScaleBlock(
                        dlo, dhi, ws.low, ws.high, s_sa[b]);
                    pacc = llaminar2::device_native_quantised_contract::accumulate(pacc, term);
                };

#pragma unroll 1
                for (std::uint32_t idx = chunk_start + sg_loc; idx < chunk_end; idx += static_cast<std::uint32_t>(sgs_per_cta))
                {
                    const int row = d_survivor_ids[idx];
                    const std::size_t r_sz = static_cast<std::size_t>(row);
                    std::uint16_t d0 = 0u, d1 = 0u;
                    if constexpr (Coded)
                    {
                        d0 = shadow.bm_native_sec[static_cast<std::size_t>(sb0) * n_sz + r_sz];
                        d1 = crosses_sb ? shadow.bm_native_sec[static_cast<std::size_t>(sb4) * n_sz + r_sz] : d0;
                    }
                    float pacc = 0.0f;
                    uint2 a01{}, a23{}, a45{}, b01{}, b23{}, b45{};
                    std::uint16_t dwA = 0u, scA = 0u, dwB = 0u, scB = 0u;
                    ld_q6(b_start + 0, r_sz, d0, d1, a01, a23, a45, dwA, scA);
                    ld_q6(b_start + 1, r_sz, d0, d1, b01, b23, b45, dwB, scB);
                    cs_q6(b_start + 0, a01, a23, a45, dwA, scA, pacc); ld_q6(b_start + 2, r_sz, d0, d1, a01, a23, a45, dwA, scA);
                    cs_q6(b_start + 1, b01, b23, b45, dwB, scB, pacc); ld_q6(b_start + 3, r_sz, d0, d1, b01, b23, b45, dwB, scB);
                    cs_q6(b_start + 2, a01, a23, a45, dwA, scA, pacc); ld_q6(b_start + 4, r_sz, d0, d1, a01, a23, a45, dwA, scA);
                    cs_q6(b_start + 3, b01, b23, b45, dwB, scB, pacc);
                    cs_q6(b_start + 4, a01, a23, a45, dwA, scA, pacc);
                    const float pv = llaminar2::device_fp32_contract::multiply(pacc, 1.0f);
                    float tot = 0.0f;
#pragma unroll
                    for (int p = 0; p < 16; ++p)
                    {
                        const float pp = __shfl(pv, sg_base_lane + p);
                        if (sg_lane == 0)
                            tot = rocm_native_quantised_accumulate_rn(tot, pp);
                    }
                    if (sg_lane == 0)
                    {
                        const int32_t gid = static_cast<int32_t>(vocab_offset + row);
                        if (tot > best_v || (tot == best_v && gid < best_i))
                        {
                            best_v = tot;
                            best_i = gid;
                        }
                    }
                }
            }
        }
        else if (S_eval <= static_cast<std::uint32_t>(total_waves) && wsize == 64 && blocks <= 128 && partitions <= 16)
        {
            // Small/medium-S single-burst 64-lane exact 0-ULP evaluator for non-80-block models.
#pragma unroll 1
            for (std::uint32_t idx = chunk_start + static_cast<std::uint32_t>(widx);
                 idx < chunk_end;
                 idx += static_cast<std::uint32_t>(waves_per_cta))
            {
                const int row = d_survivor_ids[idx];
                const float val = rocm_eval_row_exact_0ulp_64lane_1burst_t<IsQ6K, Coded>(
                    row, A, block_scales, shadow, partitions, wlane, nullptr, IsQ6K ? s_qh_lut : nullptr);
                if (wlane == 0)
                {
                    const int32_t gid = static_cast<int32_t>(vocab_offset + row);
                    if (val > best_v || (val == best_v && gid < best_i))
                    {
                        best_v = val;
                        best_i = gid;
                    }
                }
            }
        }
        else
        {
            const int sg_lane = wlane & 15;
            const int sg_base_lane = wlane & ~15;
            const int sgs_per_cta = static_cast<int>(blockDim.x) >> 4;
            const std::uint32_t sg_loc = static_cast<std::uint32_t>(tid >> 4);
#pragma unroll 1
            for (std::uint32_t idx = chunk_start + sg_loc; idx < chunk_end; idx += static_cast<std::uint32_t>(sgs_per_cta))
            {
                const int row = d_survivor_ids[idx];
                const float val = rocm_eval_row_exact_0ulp_16lane_t<IsQ6K, Coded>(
                    row, A, block_scales, shadow, partitions, sg_lane, sg_base_lane);
                if (sg_lane == 0)
                {
                    const int32_t gid = static_cast<int32_t>(vocab_offset + row);
                    if (val > best_v || (val == best_v && gid < best_i))
                    {
                        best_v = val;
                        best_i = gid;
                    }
                }
            }
        }

        shadow_grid_argmax_publish<false, true>(
            best_v, best_i, partial_vals, partial_idxs,
            d_control + llaminar2::kLMHeadShadowCtrlPass2RetireCtr,
            d_final_pair_out,
            nullptr,
            d_control + llaminar2::kLMHeadShadowCtrlSurvivorCount,
            &pp_binding,
            fused_ag_offset_floats);
    }

    struct ShadowGridSchedule
    {
        int grid_ctas = 0;
        int threads = 0;
    };

    inline ShadowGridSchedule pickShadowPass1Grid(
        int N, int cu_count, int max_ctas, int max_threads, int wave_width) noexcept
    {
        const int wsize = (wave_width == 32 || wave_width == 64) ? wave_width : 64;
        const int total_tiles = std::max(1, (N + wsize - 1) / wsize);
        const int cap_threads = std::min(max_threads, 576);

        // On GFX9 wave64 (MI50, 60 CUs), 1 CTA/CU x 6 waves/CTA (384T) with balanced widx*grid+bid
        // hits peak HBM2 bandwidth (635 GB/s vs 437 GB/s at 108x576) by avoiding 18-wave/CU L1 thrashing.
        // For smaller N / shortlists, shrink waves_per_cta and CTAs strictly to live tiles.
        if (wsize == 64 && cu_count > 0 && max_ctas > 0)
        {
            static constexpr int kWave64Pref[] = {6, 4, 3, 2, 1};
            for (const int wpc : kWave64Pref)
            {
                const int t = wpc * wsize;
                if (t > cap_threads)
                    continue;
                if (total_tiles >= cu_count * wpc || wpc == 1)
                {
                    const int live_ctas = (total_tiles + wpc - 1) / wpc;
                    const int g = std::min(std::min(cu_count, max_ctas), live_ctas);
                    if (g > 0)
                        return {g, t};
                }
            }
        }

        // Evaluate balanced persistent grid schedules (wave32 / RDNA3).
        struct Cand { int ctas_per_cu; int waves_per_cta; };
        static constexpr Cand kCands[] = {
            {1, 9}, {2, 9}, {3, 4}, {2, 6}, {1, 8}, {2, 5}, {1, 7}, {1, 6}, {3, 6}, {1, 4}
        };
        ShadowGridSchedule best{};
        double best_fill = -1.0;
        for (const auto &c : kCands)
        {
            const int g_raw = cu_count * c.ctas_per_cu;
            const int t = c.waves_per_cta * wsize;
            if (g_raw <= 0 || g_raw > max_ctas || t > cap_threads)
                continue;
            const int live_ctas = (total_tiles + c.waves_per_cta - 1) / c.waves_per_cta;
            const int g = std::min(g_raw, live_ctas);
            if (g <= 0)
                continue;
            const int total_waves = g * c.waves_per_cta;
            const int rem = total_tiles % total_waves;
            const double fill = (rem == 0) ? 1.0 : static_cast<double>(rem) / static_cast<double>(total_waves);
            if (fill >= 0.85)
                return {g, t};
            if (fill > best_fill)
            {
                best_fill = fill;
                best = {g, t};
            }
        }
        if (best.grid_ctas > 0)
            return best;
        const int fallback_t = std::min(cap_threads, 256);
        const int fallback_g = std::min(std::min(cu_count, max_ctas), std::max(1, (N + fallback_t - 1) / fallback_t));
        return {fallback_g, fallback_t};
    }

    inline bool validExplicitHipStream(void *stream) noexcept
    {
        return stream != nullptr &&
               stream != static_cast<void *>(hipStreamLegacy) &&
               stream != static_cast<void *>(hipStreamPerThread);
    }
} // namespace

extern "C"
{

bool rocmLMHeadShadow_buildWeights(
    const std::uint8_t *d_bm_payload,
    const ::llaminar2::rocm_native_metadata::MetadataPlanes d_bm_meta,
    const ::llaminar2::LMHeadShadowMutableDeviceView *dst_view,
    int device_id,
    void *stream)
{
    if (!validExplicitHipStream(stream) || device_id < 0 || !d_bm_payload || !d_bm_meta.primary || !dst_view)
        return false;
    const auto view = dst_view->asConstView();
    if (!view.valid())
        return false;
    const bool is_q6 = (view.native_codebook_id == llaminar2::kLMHeadShadowCodebookQ6_K);
    const bool is_q8 = (view.native_codebook_id == llaminar2::kLMHeadShadowCodebookQ8_0);
    if ((!is_q6 && !is_q8) || (is_q6 && !d_bm_meta.secondary))
        return false;

    llaminar2::HipDeviceGuard::setDevice(device_id);
    const unsigned grid_x = static_cast<unsigned>((view.N + 255) / 256);
    auto hip_stream = static_cast<hipStream_t>(stream);

    if (is_q8)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_rocm_build_lmhead_shadow_t<false, false>),
            dim3(grid_x, 1, 1), dim3(256, 1, 1), 0, hip_stream,
            d_bm_payload, d_bm_meta, *dst_view);
    }
    else if (view.native_meta_coded)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_rocm_build_lmhead_shadow_t<true, true>),
            dim3(grid_x, 1, 1), dim3(256, 1, 1), 0, hip_stream,
            d_bm_payload, d_bm_meta, *dst_view);
    }
    else
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_rocm_build_lmhead_shadow_t<true, false>),
            dim3(grid_x, 1, 1), dim3(256, 1, 1), 0, hip_stream,
            d_bm_payload, d_bm_meta, *dst_view);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "[rocmLMHeadShadow_buildWeights] Launch failed: %s (N=%d K=%d cb=%u)\n",
                hipGetErrorString(err), view.N, view.K, static_cast<unsigned>(view.native_codebook_id));
        return false;
    }
    return true;
}

int rocmLMHeadShadow_screenAndSeedFusedAllGather(
    const float *d_input_fp32,
    bool fused_leader_quant,
    const ::llaminar2::LMHeadShadowDeviceView *shadow,
    const ::llaminar2::LMHeadShadowLaunchWorkspace *ws,
    int partitions,
    int vocab_offset,
    float *d_seed_pair_out,
    const ::llaminar2::PeerPushBinding *pp_binding,
    int fused_ag_offset_floats,
    int device_id,
    void *stream)
{
    if (!validExplicitHipStream(stream) || device_id < 0 || !shadow || !ws || !d_seed_pair_out ||
        !shadow->valid() || !ws->valid() || partitions < 1 || partitions > 16 || vocab_offset < 0 ||
        (fused_leader_quant && (!d_input_fp32 || ((reinterpret_cast<std::uintptr_t>(d_input_fp32) & 15u) != 0u))))
    {
        return -1;
    }
    ::llaminar2::PeerPushBinding effective_pp{};
    int effective_ag_off = 0;
    if (pp_binding != nullptr)
    {
        if (pp_binding->endpoints == nullptr || pp_binding->abort == nullptr ||
            pp_binding->layout.participants != 4 || pp_binding->layout.blocks < 1u ||
            pp_binding->layout.bank_elements < 2u ||
            pp_binding->rank < 0 || pp_binding->rank >= 4 || fused_ag_offset_floats < 2)
        {
            return -1;
        }
        effective_pp = *pp_binding;
        effective_ag_off = fused_ag_offset_floats;
    }

    const auto &hw = llaminar2::rocmHardwareMetadata().at(device_id);
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
    // cap 1-WG/CU persistent shadow-screen Pass 1 to 56 CTAs (4 x 14, leaving 1 free CU/SE).
    const int cu_count = std::max(1, llaminar2::rocmSafe1WGPerCUPersistentCUs(hw));
    const bool draft_shortlist = ws->draft_shortlist.enabled;
    const bool draft_unrefined = !draft_shortlist && ws->draft_shortlist.skip_upper_bound_write;
    if (draft_shortlist && !ws->draft_shortlist.validForShortlist())
        return -1;
    const int grid_n = draft_shortlist
                           ? std::max(1, ws->draft_shortlist.prefix_cols + ws->draft_shortlist.minimum_live_extra)
                           : shadow->N;
    const auto sched = pickShadowPass1Grid(
        grid_n, cu_count, ws->partial_capacity, hw.maximum_threads_per_block, hw.native_wave_width);
    const int pass1_threads = sched.threads;
    const int pass1_grid = sched.grid_ctas;
    if (pass1_grid <= 0 || pass1_threads <= 0)
        return -1;

    llaminar2::HipDeviceGuard::setDevice(device_id);
    auto hip_stream = static_cast<hipStream_t>(stream);

    const bool is_q8 = (shadow->native_codebook_id == llaminar2::kLMHeadShadowCodebookQ8_0);
    auto launch_phase_a = [&]<bool LQ>() {
        const float *in_ptr = LQ ? d_input_fp32 : nullptr;
        if (draft_shortlist || draft_unrefined)
        {
            if constexpr (LQ)
            {
                if (hw.native_wave_width == 64 && hw.maximum_threads_per_block >= 640 &&
                    shadow->blocks_per_row > 0 && shadow->blocks_per_row <= 80 && partitions <= 16)
                {
                    const int draft_tiles = std::max(1, (grid_n + 63) / 64);
                    const int draft_live_ctas = (draft_tiles + 9) / 10;
                    const int draft_grid = std::max(1, std::min(std::min(cu_count, ws->partial_capacity), draft_live_ctas));
                    auto launch_localq_draft = [&]<bool IsQ6K, bool Coded>() {
                        if (draft_shortlist)
                        {
                            hipLaunchKernelGGL(
                                HIP_KERNEL_NAME(k_rocm_shadow_draft_pass1_localq_gfx9_t<IsQ6K, Coded, true>),
                                dim3(static_cast<unsigned>(draft_grid), 1, 1), dim3(640u, 1, 1), 0, hip_stream,
                                in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow, ws->draft_shortlist,
                                partitions, vocab_offset, ws->d_ub, ws->d_survivor_ids, ws->d_control,
                                ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                                effective_pp, effective_ag_off);
                        }
                        else
                        {
                            hipLaunchKernelGGL(
                                HIP_KERNEL_NAME(k_rocm_shadow_draft_pass1_localq_gfx9_t<IsQ6K, Coded, false>),
                                dim3(static_cast<unsigned>(draft_grid), 1, 1), dim3(640u, 1, 1), 0, hip_stream,
                                in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow, ws->draft_shortlist,
                                partitions, vocab_offset, ws->d_ub, ws->d_survivor_ids, ws->d_control,
                                ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                                effective_pp, effective_ag_off);
                        }
                    };
                    if (is_q8)
                        launch_localq_draft.template operator()<false, false>();
                    else if (shadow->native_meta_coded)
                        launch_localq_draft.template operator()<true, true>();
                    else
                        launch_localq_draft.template operator()<true, false>();
                    return;
                }
            }
            const unsigned seed_grid = std::min(8u, static_cast<unsigned>(std::max(1, ws->partial_capacity)));
            const unsigned seed_threads = static_cast<unsigned>(
                (hw.native_wave_width == 32 || hw.native_wave_width == 64) ? hw.native_wave_width : 64);
            if (draft_shortlist)
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rocm_shadow_draft_pass1_q4_t<LQ, true>),
                    dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(static_cast<unsigned>(pass1_threads), 1, 1), 0, hip_stream,
                    in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow, ws->draft_shortlist,
                    ws->d_ub, ws->d_survivor_ids, ws->d_control,
                    ws->d_partial_vals, ws->d_partial_idxs);
            }
            else
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rocm_shadow_draft_pass1_q4_t<LQ, false>),
                    dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(static_cast<unsigned>(pass1_threads), 1, 1), 0, hip_stream,
                    in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow, ws->draft_shortlist,
                    ws->d_ub, ws->d_survivor_ids, ws->d_control,
                    ws->d_partial_vals, ws->d_partial_idxs);
            }
            if (is_q8)
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rocm_shadow_draft_seed8_t<false, false>),
                    dim3(seed_grid, 1, 1), dim3(seed_threads, 1, 1), 0, hip_stream,
                    ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                    partitions, vocab_offset, ws->d_survivor_ids, ws->d_control,
                    ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                    effective_pp, effective_ag_off);
            }
            else if (shadow->native_meta_coded)
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rocm_shadow_draft_seed8_t<true, true>),
                    dim3(seed_grid, 1, 1), dim3(seed_threads, 1, 1), 0, hip_stream,
                    ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                    partitions, vocab_offset, ws->d_survivor_ids, ws->d_control,
                    ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                    effective_pp, effective_ag_off);
            }
            else
            {
                hipLaunchKernelGGL(
                    HIP_KERNEL_NAME(k_rocm_shadow_draft_seed8_t<true, false>),
                    dim3(seed_grid, 1, 1), dim3(seed_threads, 1, 1), 0, hip_stream,
                    ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                    partitions, vocab_offset, ws->d_survivor_ids, ws->d_control,
                    ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                    effective_pp, effective_ag_off);
            }
            return;
        }
        if constexpr (LQ)
        {
            if (hw.native_wave_width == 64 && pass1_threads == 384 &&
                shadow->blocks_per_row > 0 && shadow->blocks_per_row <= 80 && partitions <= 16)
            {
                if (is_q8)
                {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(k_rocm_shadow_pass1_q4_localq_gfx9_t<false, false>),
                        dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(384u, 1, 1), 0, hip_stream,
                        in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                        partitions, vocab_offset, ws->d_ub, ws->d_control,
                        ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                        effective_pp, effective_ag_off);
                }
                else if (shadow->native_meta_coded)
                {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(k_rocm_shadow_pass1_q4_localq_gfx9_t<true, true>),
                        dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(384u, 1, 1), 0, hip_stream,
                        in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                        partitions, vocab_offset, ws->d_ub, ws->d_control,
                        ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                        effective_pp, effective_ag_off);
                }
                else
                {
                    hipLaunchKernelGGL(
                        HIP_KERNEL_NAME(k_rocm_shadow_pass1_q4_localq_gfx9_t<true, false>),
                        dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(384u, 1, 1), 0, hip_stream,
                        in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                        partitions, vocab_offset, ws->d_ub, ws->d_control,
                        ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                        effective_pp, effective_ag_off);
                }
                return;
            }
        }
        if (is_q8)
        {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_rocm_shadow_pass1_q4_t<LQ, false, false>),
                dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(static_cast<unsigned>(pass1_threads), 1, 1), 0, hip_stream,
                in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                partitions, vocab_offset, ws->d_ub, ws->d_control,
                ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                effective_pp, effective_ag_off);
        }
        else if (shadow->native_meta_coded)
        {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_rocm_shadow_pass1_q4_t<LQ, true, true>),
                dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(static_cast<unsigned>(pass1_threads), 1, 1), 0, hip_stream,
                in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                partitions, vocab_offset, ws->d_ub, ws->d_control,
                ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                effective_pp, effective_ag_off);
        }
        else
        {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(k_rocm_shadow_pass1_q4_t<LQ, true, false>),
                dim3(static_cast<unsigned>(pass1_grid), 1, 1), dim3(static_cast<unsigned>(pass1_threads), 1, 1), 0, hip_stream,
                in_ptr, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
                partitions, vocab_offset, ws->d_ub, ws->d_control,
                ws->d_partial_vals, ws->d_partial_idxs, d_seed_pair_out,
                effective_pp, effective_ag_off);
        }
    };
    if (fused_leader_quant)
        launch_phase_a.template operator()<true>();
    else
        launch_phase_a.template operator()<false>();

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "[rocmLMHeadShadow_screenAndSeed] Launch failed: %s\n", hipGetErrorString(err));
        return -1;
    }
    return 1;
}

int rocmLMHeadShadow_screenAndSeed(
    const float *d_input_fp32,
    bool fused_leader_quant,
    const ::llaminar2::LMHeadShadowDeviceView *shadow,
    const ::llaminar2::LMHeadShadowLaunchWorkspace *ws,
    int partitions,
    int vocab_offset,
    float *d_seed_pair_out,
    int device_id,
    void *stream)
{
    return rocmLMHeadShadow_screenAndSeedFusedAllGather(
        d_input_fp32, fused_leader_quant, shadow, ws, partitions, vocab_offset,
        d_seed_pair_out, nullptr, 0, device_id, stream);
}

int rocmLMHeadShadow_compactAndRefineFusedAllGather(
    const float *d_gathered_seed_pairs,
    int gather_offset_floats,
    int seed_participants,
    const ::llaminar2::LMHeadShadowDeviceView *shadow,
    const ::llaminar2::LMHeadShadowLaunchWorkspace *ws,
    int partitions,
    int vocab_offset,
    float *d_final_pair_out,
    const ::llaminar2::PeerPushBinding *pp_binding,
    int fused_ag_offset_floats,
    int device_id,
    void *stream)
{
    if (!validExplicitHipStream(stream) || device_id < 0 || !d_gathered_seed_pairs ||
        gather_offset_floats < 0 || seed_participants < 1 || !shadow || !ws || !d_final_pair_out ||
        !shadow->valid() || !ws->valid() || partitions < 1 || partitions > 16 || vocab_offset < 0)
    {
        return -1;
    }
    ::llaminar2::PeerPushBinding effective_pp{};
    int effective_ag_off = 0;
    if (pp_binding != nullptr)
    {
        if (pp_binding->endpoints == nullptr || pp_binding->abort == nullptr ||
            pp_binding->layout.participants != 4 || pp_binding->layout.blocks < 1u ||
            pp_binding->layout.bank_elements < 2u ||
            pp_binding->rank < 0 || pp_binding->rank >= 4 || fused_ag_offset_floats < 2)
        {
            return -1;
        }
        effective_pp = *pp_binding;
        effective_ag_off = fused_ag_offset_floats;
    }

    const auto &hw = llaminar2::rocmHardwareMetadata().at(device_id);
    // Vega20 (gfx906 MI50, 4 SE x 15 CUs) MEC/SPI CWSR 59/60 SE-saturation deadlock guard:
    // cap 1-WG/CU persistent shadow-screen Pass 2 to 56 CTAs (4 x 14, leaving 1 free CU/SE).
    const int cu_count = std::max(1, llaminar2::rocmSafe1WGPerCUPersistentCUs(hw));
    const int pass2_threads = (hw.maximum_threads_per_block >= 512) ? 512 : 256;
    const int pass2_sgs_per_cta = pass2_threads >> 4;
    const int pass2_live_ctas = std::max(1, (shadow->N + pass2_sgs_per_cta - 1) / pass2_sgs_per_cta);
    const int pass2_grid = std::min(std::min(cu_count, ws->partial_capacity), pass2_live_ctas);
    if (pass2_grid <= 0)
        return -1;

    llaminar2::HipDeviceGuard::setDevice(device_id);
    auto hip_stream = static_cast<hipStream_t>(stream);

    // Single cooperative launch: float4 wave compaction -> self-resetting gridBarrier ->
    // adaptive all-CU contiguous-chunk exact 0-ULP Pass 2 (+ optional inline P==4 Wave1 AllGather).
    const bool is_q8 = (shadow->native_codebook_id == llaminar2::kLMHeadShadowCodebookQ8_0);
    if (is_q8)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_rocm_shadow_compact_and_pass2_coop_t<false, false>),
            dim3(static_cast<unsigned>(pass2_grid), 1, 1), dim3(static_cast<unsigned>(pass2_threads), 1, 1), 0, hip_stream,
            ws->d_ub, d_gathered_seed_pairs, gather_offset_floats, seed_participants,
            ws->d_survivor_ids, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
            partitions, vocab_offset, ws->d_control,
            ws->d_partial_vals, ws->d_partial_idxs, d_final_pair_out,
            effective_pp, effective_ag_off);
    }
    else if (shadow->native_meta_coded)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_rocm_shadow_compact_and_pass2_coop_t<true, true>),
            dim3(static_cast<unsigned>(pass2_grid), 1, 1), dim3(static_cast<unsigned>(pass2_threads), 1, 1), 0, hip_stream,
            ws->d_ub, d_gathered_seed_pairs, gather_offset_floats, seed_participants,
            ws->d_survivor_ids, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
            partitions, vocab_offset, ws->d_control,
            ws->d_partial_vals, ws->d_partial_idxs, d_final_pair_out,
            effective_pp, effective_ag_off);
    }
    else
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(k_rocm_shadow_compact_and_pass2_coop_t<true, false>),
            dim3(static_cast<unsigned>(pass2_grid), 1, 1), dim3(static_cast<unsigned>(pass2_threads), 1, 1), 0, hip_stream,
            ws->d_ub, d_gathered_seed_pairs, gather_offset_floats, seed_participants,
            ws->d_survivor_ids, ws->d_A_int8, ws->d_scales_A_blockwise, *shadow,
            partitions, vocab_offset, ws->d_control,
            ws->d_partial_vals, ws->d_partial_idxs, d_final_pair_out,
            effective_pp, effective_ag_off);
    }

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "[rocmLMHeadShadow_compactAndRefine] Launch failed: %s\n", hipGetErrorString(err));
        return -1;
    }
    return 1;
}

int rocmLMHeadShadow_compactAndRefine(
    const float *d_gathered_seed_pairs,
    int gather_offset_floats,
    int seed_participants,
    const ::llaminar2::LMHeadShadowDeviceView *shadow,
    const ::llaminar2::LMHeadShadowLaunchWorkspace *ws,
    int partitions,
    int vocab_offset,
    float *d_final_pair_out,
    int device_id,
    void *stream)
{
    return rocmLMHeadShadow_compactAndRefineFusedAllGather(
        d_gathered_seed_pairs, gather_offset_floats, seed_participants,
        shadow, ws, partitions, vocab_offset, d_final_pair_out,
        nullptr, 0, device_id, stream);
}

} // extern "C"
