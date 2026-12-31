/**
 * @file CUDAGroupedVerifierGDNM1.cu
 * @brief Persistent 4-CTA/SM M = 1 Grouped Verifier GDN megakernels (`Q8Only` & `Q5_Q5_HC6`,
 *        <= 8 KB SMEM, in-CTA SMEM partial folds, 0-ULP, 0B spills).
 *
 * Replaces the 2-CTA/SM M=1..16 IMMA/Row8 GDN kernel for ordinary M=1 decode (`row_capacity == 1`,
 * no rollback snapshots) with a 4-CTA/SM (320 CTAs on 82-SM sm_86) streaming `ld.global.cs` DP4A
 * megakernel featuring zero-DRAM-bounce in-CTA SMEM partial folds:
 *   - Phase 1: Optional ResidualWrite + exact 256-lane BranchRMSNorm + SingleQ8 (4 CTAs) || L2 prefetch `hc_down`.
 *   - Phase 2: Flat warp-level `hc_down` (`accQ8SubTile8CsL1`) || `hc_injection` (0 extra barriers!).
 *   - Phase 2b: `r_blocks`-CTA parallel fold of `hc_down` partials -> `/4-SiLU + TwoTermQ8` || L2 prefetch `hc_up`.
 *   - Phase 3: Broadcast TwoTermQ8 -> coalesced `hc_up` (`Q8_0` or `Q6_K`) + `ResidualRead -> mixed_out` (1 wave).
 *   - Phase 4a: `blocks_h/8`-CTA SingleQ8 of `mixed_out` into L1-hot scratch || L2 prefetch `qkv`.
 *   - Phase 4b+5 (FUSED, ZERO DRAM partials!): 16-col/CTA `w_qkv` + `w_z` (`Q8_0` or `Q5_K`) with
 *               in-CTA SMEM ascending fold (`sh.part16[80][17]`) + inline 4-tap `shortConv1d + SiLU + conv_state`
 *               || `alpha_alt`/`beta_alt`.
 *   - Phase 6: 256-CTA (8 v-cols/CTA) exact 0-ULP 1-row GDN recurrence (`KeyMajor` or `ValueMajor`).
 *   - Phase 7a: `n_v/2`-CTA exact `GatedRMSNorm + SingleQ8` into L1-hot scratch || L2 prefetch `ssm_out`.
 *   - Phase 7b (FUSED, ZERO DRAM partials!): 8-col/CTA `ssm_out` (`Q8_0` or `Q5_K`) with in-CTA SMEM
 *               ascending fold (`sh.part8[128][9]`) -> `inv.ssm_out.output` (1 single wave!).
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierGDN.h"

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/OriginalSingleQ8Block32.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_gdn::detail
{
namespace
{
    constexpr unsigned kThreads = 256u;
    constexpr unsigned kMaxM1Hidden = 2560u;
    constexpr unsigned kMaxM1Rank = 320u;
    constexpr unsigned kMaxM1RankBlocks = 10u;

    __device__ __forceinline__ int2 ldCsInt2(const int2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint2 ldCsU2(const uint2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint32_t ldCsU32(const uint32_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint32_t v;
        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ int4 ldCsInt4(const int4 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ float4 ldCsFloat4(const float4 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        float4 v;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ void stCsFloat4(float4 *p, const float4 &v)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
        *p = v;
#endif
    }

    __device__ __forceinline__ uint16_t ldCsU16(const uint16_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ void prefetchGlobalL2(const void *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
        (void)p;
#endif
    }

    __device__ __forceinline__ void quantizeTwoTermBlock32M1(
        float value,
        std::int8_t *__restrict__ p_codes,
        float *__restrict__ p_scale,
        std::int8_t *__restrict__ r_codes,
        float *__restrict__ r_scale,
        unsigned lane)
    {
        float maximum = fabsf(value);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, dist, 32));
        const float stored = hc_down_publication::scale(maximum);
        const int primary = hc_down_publication::quantize(value, stored);
        p_codes[lane] = static_cast<std::int8_t>(primary);
        const float residual = device_fp32_contract::add(
            value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
        if (!isfinite(residual))
            __trap();
        float res_max = fabsf(residual);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1)
            res_max = fmaxf(res_max, __shfl_xor_sync(0xffffffffu, res_max, dist, 32));
        const float res_scale = hc_down_publication::scale(res_max);
        r_codes[lane] = static_cast<std::int8_t>(hc_down_publication::quantize(residual, res_scale));
        if (lane == 0u)
        {
            *p_scale = stored;
            *r_scale = res_scale;
        }
    }

    __device__ __forceinline__ float accQ8SubTile16CsL1(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *__restrict__ w_scales,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col_base,
        unsigned b_begin,
        unsigned b_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col = col_base + (lane >> 1);
        const unsigned q_part = lane & 1u;
        const bool valid_col = (col < n);
        if (b_begin >= b_end)
            return 0.0f;

        unsigned elem = b_begin * n + col;
        int4 w_cur = valid_col
            ? ldCsInt4(reinterpret_cast<const int4 *>(w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
            : make_int4(0, 0, 0, 0);
        uint16_t sc_cur = (q_part == 0u && valid_col) ? ldCsU16(w_scales + elem) : 0u;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            int4 w_nxt = make_int4(0, 0, 0, 0);
            uint16_t sc_nxt = 0u;
            if (b + 1u < b_end && valid_col)
            {
                const unsigned ne = elem + n;
                w_nxt = ldCsInt4(reinterpret_cast<const int4 *>(w.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                if (q_part == 0u)
                    sc_nxt = ldCsU16(w_scales + ne);
            }
            const int4 a4 = reinterpret_cast<const int4 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w_cur.x, a4.x, 0);
            d = __dp4a(w_cur.y, a4.y, d);
            d = __dp4a(w_cur.z, a4.z, d);
            d = __dp4a(w_cur.w, a4.w, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (q_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(sc_cur));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            w_cur = w_nxt;
            sc_cur = sc_nxt;
            elem += n;
        }
        return sum;
    }

    __device__ __forceinline__ float accQ8SubTile8CsL1(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *__restrict__ w_scales,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col_base,
        unsigned b_begin,
        unsigned b_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col = col_base + (lane >> 2);
        const unsigned q_part = lane & 3u;
        const bool valid_col = (col < n);
        if (b_begin >= b_end)
            return 0.0f;

        unsigned elem = b_begin * n + col;
        int2 w_cur = valid_col
            ? ldCsInt2(reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
            : make_int2(0, 0);
        uint16_t sc_cur = (q_part == 0u && valid_col) ? ldCsU16(w_scales + elem) : 0u;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            int2 w_nxt = make_int2(0, 0);
            uint16_t sc_nxt = 0u;
            if (b + 1u < b_end && valid_col)
            {
                const unsigned ne = elem + n;
                w_nxt = ldCsInt2(reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                if (q_part == 0u)
                    sc_nxt = ldCsU16(w_scales + ne);
            }
            const int2 a2 = reinterpret_cast<const int2 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w_cur.y, a2.y, __dp4a(w_cur.x, a2.x, 0));
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (q_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(sc_cur));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            w_cur = w_nxt;
            sc_cur = sc_nxt;
            elem += n;
        }
        return sum;
    }

    /** @brief Exact 0-ULP single-thread Q8_0 (CB=19) column partition accumulator (zero warp shuffles, 1-blk prefetch). */
    [[maybe_unused]] __device__ __forceinline__ float accQ8ColCsL1(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *__restrict__ w_scales,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col,
        unsigned b_begin,
        unsigned b_end)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        if (col >= n || b_begin >= b_end)
            return 0.0f;
        std::size_t elem = static_cast<std::size_t>(b_begin) * n + col;
        const auto *w4p = reinterpret_cast<const int4 *>(w.payload);
        int4 w0_cur = ldCsInt4(w4p + elem * 2u + 0u);
        int4 w1_cur = ldCsInt4(w4p + elem * 2u + 1u);
        uint16_t sc_cur = ldCsU16(w_scales + elem);
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            int4 w0_nxt = make_int4(0, 0, 0, 0);
            int4 w1_nxt = make_int4(0, 0, 0, 0);
            uint16_t sc_nxt = 0u;
            if (b + 1u < b_end)
            {
                const std::size_t ne = elem + n;
                w0_nxt = ldCsInt4(w4p + ne * 2u + 0u);
                w1_nxt = ldCsInt4(w4p + ne * 2u + 1u);
                sc_nxt = ldCsU16(w_scales + ne);
            }
            const int4 *a4p = reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(b) * 32u);
            const int4 a0 = a4p[0];
            const int4 a1 = a4p[1];
            int d = __dp4a(w0_cur.x, a0.x, 0);
            d = __dp4a(w0_cur.y, a0.y, d);
            d = __dp4a(w0_cur.z, a0.z, d);
            d = __dp4a(w0_cur.w, a0.w, d);
            d = __dp4a(w1_cur.x, a1.x, d);
            d = __dp4a(w1_cur.y, a1.y, d);
            d = __dp4a(w1_cur.z, a1.z, d);
            d = __dp4a(w1_cur.w, a1.w, d);
            const float ws = __half2float(__ushort_as_half(sc_cur));
            sum = __fadd_rn(sum, device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            sc_cur = sc_nxt;
            elem += n;
        }
        return sum;
    }

    /** @brief Exact 0-ULP single-thread Q5_K (CB=7, 20B/blk) column partition accumulator with cached superblock metadata. */
    __device__ __forceinline__ float accQ5KColCsL1(
        const DeviceNativeQuantisedMatrixDesc &w,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col,
        unsigned b_begin,
        unsigned b_end)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        const unsigned n = static_cast<unsigned>(w.n);
        if (col >= n || b_begin >= b_end)
            return 0.0f;

        const auto mp = metadataPlanes(w);
        const bool is_coded = mp.coded();
        std::size_t cached_sb_idx = ~std::size_t{0};
        uint32_t cached_sb_raw = 0u;
        std::size_t elem = static_cast<std::size_t>(b_begin) * n + col;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
            const uint32_t r0 = ldCsU32(p32 + 0u);
            const uint32_t r1 = ldCsU32(p32 + 1u);
            const uint32_t r2 = ldCsU32(p32 + 2u);
            const uint32_t r3 = ldCsU32(p32 + 3u);
            const uint32_t qh = ldCsU32(p32 + 4u);

            const int4 *a4p = reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(b) * 32u);
            const int4 alo = a4p[0];
            const int4 ahi = a4p[1];

            int32_t d_lo = 0, d_hi = 0;
            {
                const uint32_t lo0 = (r0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 0u) & 0xFu);
                const uint32_t lo1 = (r1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 4u) & 0xFu);
                const uint32_t lo2 = (r2 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 8u) & 0xFu);
                const uint32_t lo3 = (r3 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 12u) & 0xFu);
                d_lo = __dp4a(static_cast<int32_t>(lo0), alo.x, d_lo);
                d_lo = __dp4a(static_cast<int32_t>(lo1), alo.y, d_lo);
                d_lo = __dp4a(static_cast<int32_t>(lo2), alo.z, d_lo);
                d_lo = __dp4a(static_cast<int32_t>(lo3), alo.w, d_lo);
            }
            {
                const uint32_t hi0 = ((r0 >> 4u) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 16u) & 0xFu);
                const uint32_t hi1 = ((r1 >> 4u) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 20u) & 0xFu);
                const uint32_t hi2 = ((r2 >> 4u) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 24u) & 0xFu);
                const uint32_t hi3 = ((r3 >> 4u) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 28u) & 0xFu);
                d_hi = __dp4a(static_cast<int32_t>(hi0), ahi.x, d_hi);
                d_hi = __dp4a(static_cast<int32_t>(hi1), ahi.y, d_hi);
                d_hi = __dp4a(static_cast<int32_t>(hi2), ahi.z, d_hi);
                d_hi = __dp4a(static_cast<int32_t>(hi3), ahi.w, d_hi);
            }
            const int32_t s0 = __dp4a(alo.y, 0x01010101, __dp4a(alo.x, 0x01010101, 0));
            const int32_t s1 = __dp4a(alo.w, 0x01010101, __dp4a(alo.z, 0x01010101, 0));
            const int32_t s2 = __dp4a(ahi.y, 0x01010101, __dp4a(ahi.x, 0x01010101, 0));
            const int32_t s3 = __dp4a(ahi.w, 0x01010101, __dp4a(ahi.z, 0x01010101, 0));

            const auto addr = blockMajorAddress(mp, static_cast<int>(b), static_cast<int>(col), static_cast<int>(n));
            auto meta = is_coded
                ? [&]() __attribute__((always_inline)) {
                      const uint32_t code = sb::loadCode<7>(mp.primary, addr.linear, mp.code_bit_shift);
                      if (addr.superblock != cached_sb_idx)
                      {
                          cached_sb_idx = addr.superblock;
                          cached_sb_raw = sb::loadSuperblock<7>(mp.secondary, addr.superblock);
                      }
                      return sb::decodeSuperblockMetadata<7>(code, cached_sb_raw);
                  }()
                : loadBlockMetadata<7>(mp, addr);
            const float ws = native_quantised_single_scale_rn<7>(meta.primary, meta.secondary);
            const float wm = fp16_bits_to_float(meta.secondary);
            const float asc = act_scales[b];
            float c = device_native_quantised_contract::singleScaleBlock(d_lo + d_hi, ws, asc);
            c = device_native_quantised_contract::accumulate(
                c, device_native_quantised_contract::singleScaleCorrection((s0 + s1) + (s2 + s3), wm, asc));
            sum = __fadd_rn(sum, c);
            elem += n;
        }
        return sum;
    }

    __device__ __forceinline__ float foldParts(
        const float *__restrict__ base, unsigned stride, unsigned kb, unsigned col)
    {
        const float *p = base + col;
        float acc = 0.0f;
        unsigned k = 0u;
#pragma unroll 1
        for (; k + 3u < kb; k += 4u)
        {
            const float v0 = p[static_cast<std::size_t>(k + 0u) * stride];
            const float v1 = p[static_cast<std::size_t>(k + 1u) * stride];
            const float v2 = p[static_cast<std::size_t>(k + 2u) * stride];
            const float v3 = p[static_cast<std::size_t>(k + 3u) * stride];
            acc = __fadd_rn(acc, v0);
            acc = __fadd_rn(acc, v1);
            acc = __fadd_rn(acc, v2);
            acc = __fadd_rn(acc, v3);
        }
        for (; k < kb; ++k)
            acc = __fadd_rn(acc, p[static_cast<std::size_t>(k) * stride]);
        return acc;
    }

    /** @brief Phase-exclusive SMEM for 4-CTA/SM M=1 GDN (<= 12,288 B, fits 4 CTAs/SM in default 48 KB SMEM!). */
    union GDNM1Shared
    {
        float norm256[256];
        float inj_blk[(4u * kMaxM1Hidden) >> 5]; // 1,280 B
        float part16[80][17];                   // 5,440 B (in-CTA SMEM fold for qkv & z, kb <= 80!)
        float part32[40][33];                   // 5,280 B (in-CTA SMEM fold for 32-col wave-exact z, kb <= 40!)
        float part8[128][9];                    // 4,608 B (in-CTA SMEM fold for ssm_out, kb <= 128!)
        struct
        {
            alignas(16) std::int8_t codes[1024]; // 1,024 B (<= 32 blocks per K-partition)
            alignas(16) float scales[32];        //   128 B
            unsigned done;                       //     4 B
        } hd64; // 1,156 B
        struct
        {
            alignas(16) std::int8_t p_codes[kMaxM1Rank];
            alignas(16) std::int8_t r_codes[kMaxM1Rank];
            alignas(16) float p_scales[kMaxM1RankBlocks];
            alignas(16) float r_scales[kMaxM1RankBlocks];
            float up_p[4][kMaxM1RankBlocks][8];
            float up_r[4][kMaxM1RankBlocks][8];
            unsigned done;
        } hc; // 3,284 B
        struct
        {
            alignas(16) float s_stage[128][17]; // 8,704 B (8 or 16 v-cols/CTA transpose with +1 bank-conflict pad)
            alignas(16) float q_local[128];     //   512 B
            alignas(16) float k_local[128];     //   512 B
            float v_local[16];                  //    64 B
            float red[16][8];                   //   512 B
            float decay;
            float beta_h;
        } rec; // 10,312 B
        struct
        {
            float warp_sums[8];
            unsigned done;
        } gn;
    };
    static_assert(sizeof(GDNM1Shared) <= 12288u);

    template <uint8_t HcUpCb, uint8_t QkvZCb, uint8_t OutCb>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 4)
#endif
    void cudaGroupedVerifierGDNM1Kernel(
        const __grid_constant__ GroupedVerifierGDNInvocation inv)
    {
        static_assert(HcUpCb == 19u || HcUpCb == 8u);
        static_assert(QkvZCb == 19u || QkvZCb == 7u);
        static_assert(OutCb == 19u || OutCb == 7u);

        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > 1)
            __trap();

        __shared__ GDNM1Shared sh;
        __shared__ volatile std::uintptr_t s_conv_state_addr;
        __shared__ volatile std::uintptr_t s_rec_state_addr;
        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        if (tid == 0u)
        {
            s_conv_state_addr = reinterpret_cast<std::uintptr_t>(inv.convStatePtr());
            s_rec_state_addr = reinterpret_cast<std::uintptr_t>(inv.recurrenceStatePtr());
        }
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned blocks_h = H >> 5;
        const unsigned r_dim = static_cast<unsigned>(inv.low_rank);
        const unsigned r_blocks = r_dim >> 5;
        const unsigned r_half_blocks = r_blocks >> 1;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *norm_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_p_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[2]);
        auto *down_p_scales = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
        auto *down_r_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[4]);
        auto *down_r_scales = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
        auto *flat_partials = reinterpret_cast<float *>(sb + inv.scratch_off[9]);

        // ---------------------------------------------------------------------
        // Phase 1: Optional ResidualWrite + exact 256-lane BranchRMSNorm + SingleQ8 (4 CTAs)
        //          || non-blocking L2 prefetch of hc_down + zero atomic completion counters
        // ---------------------------------------------------------------------
        const unsigned down_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
        const unsigned n_v_u_init = static_cast<unsigned>(inv.n_v_heads);
        const std::size_t flat_cap = (inv.scratch_bytes > inv.scratch_off[9])
            ? ((inv.scratch_bytes - inv.scratch_off[9]) / sizeof(float))
            : 0u;
        const std::size_t hd_done_off = static_cast<std::size_t>(down_kb) * r_dim;
        const bool has_hd_done_space = (hd_done_off + 16u <= flat_cap);
        const bool fuse_up_q8 = (hd_done_off + 16u + blocks_h <= flat_cap) && ((H & 31u) == 0u);
        const bool fuse_rec_gn = (hd_done_off + 16u + blocks_h + n_v_u_init <= flat_cap);
        if (bid == 0u && has_hd_done_space)
        {
            const unsigned n_zero = fuse_rec_gn ? (16u + blocks_h + n_v_u_init)
                                                : (fuse_up_q8 ? (16u + blocks_h) : 16u);
            auto *done_base = reinterpret_cast<std::uint32_t *>(flat_partials + hd_done_off);
            for (unsigned i = tid; i < n_zero; i += kThreads)
                done_base[i] = 0u;
        }

        if (bid < 4u)
        {
            for (unsigned br = bid; br < 4u; br += gdim)
            {
                const std::size_t base = static_cast<std::size_t>(br) * H;
                const float *gain = inv.norm_gain + base;
                float *trunk = inv.trunk_out + base;
                float *norm_out = inv.normalized_out + base;
                float partial = 0.0f;
                if (inv.has_previous_write)
                {
                    const float gate = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[br]);
                    const float *res = inv.prev_write_residual + base;
                    const float *blk = inv.prev_write_block;
                    for (unsigned c = tid; c < H; c += kThreads)
                    {
                        const float x = qwen4exp::branch_norm_native::residualValue(res[c], gate, blk[c]);
                        trunk[c] = x;
                        partial = fmaf(x, x, partial);
                    }
                }
                else
                {
                    for (unsigned c = tid; c < H; c += kThreads)
                    {
                        const float x = trunk[c];
                        partial = fmaf(x, x, partial);
                    }
                }
                const float total = qwen4exp::branch_norm_native::squareSum(partial, sh.norm256, tid, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, static_cast<int>(H), inv.hc_eps);
#pragma unroll 1
                for (unsigned b = warp; b < blocks_h; b += 8u)
                {
                    const unsigned c = (b << 5) | lane;
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(trunk[c], inv_rms, gain[c]);
                    norm_out[c] = nv;
                    original_single_q8::publish(
                        nv, true, norm_codes + base + (b << 5), norm_scales + br * blocks_h + b, nullptr, lane);
                }
                if (br + gdim < 4u)
                    __syncthreads();
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 2 (+ fused 2b when SMEM64 fits): hc_down [R, 4*H] (Q8_0) || hc_injection [4, 4*H]
        // ---------------------------------------------------------------------
        bool hd_fused_done = false;
        {
            const auto &wd = inv.hc_down.weights;
            const auto *wd_scales = static_cast<const uint16_t *>(wd.scales);
            const unsigned total_blocks = static_cast<unsigned>(wd.blocks_per_row);
            const unsigned bps = static_cast<unsigned>(inv.hc_down.blocks_per_partition);
            const unsigned sub_tiles = r_dim >> 3;
            const unsigned down_tasks = down_kb * sub_tiles;
            const bool has_q_inj = (inv.injection_out != nullptr &&
                                    inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const bool has_f_inj = (inv.injection_out != nullptr &&
                                    (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                                     inv.hc_injection.encoding == WeightEncoding::FP16 ||
                                     inv.hc_injection.encoding == WeightEncoding::BF16));
            const unsigned groups64 = r_dim >> 6;
            const unsigned hd64_ctas = down_kb * groups64;
            const unsigned down_min_ctas = (down_tasks + 7u) >> 3;
            const bool can_smem64_base = has_hd_done_space &&
                ((r_dim & 63u) == 0u) && (bps <= 32u) && (hd64_ctas > 0u);
            const bool overlap_inj = (has_f_inj || has_q_inj) &&
                (gdim >= max(down_min_ctas, can_smem64_base ? hd64_ctas : 0u) + 4u);
            const unsigned hd_gdim = overlap_inj ? (gdim - 4u) : gdim;
            const bool use_hd_smem64 = can_smem64_base && (hd64_ctas <= hd_gdim);
            hd_fused_done = use_hd_smem64;

            if (use_hd_smem64)
            {
                if (bid < hd64_ctas)
                {
                    const unsigned p = bid / groups64;
                    const unsigned grp = bid - p * groups64;
                    const unsigned b_begin = p * bps;
                    const unsigned b_end = min(total_blocks, b_begin + bps);
                    const unsigned b_cnt = (b_begin < b_end) ? (b_end - b_begin) : 0u;

                    const auto *a_i4 = reinterpret_cast<const int4 *>(norm_codes + static_cast<std::size_t>(b_begin) * 32u);
                    auto *s_i4 = reinterpret_cast<int4 *>(sh.hd64.codes);
                    if (tid < b_cnt * 2u)
                        s_i4[tid] = a_i4[tid];
                    if (tid < b_cnt)
                        sh.hd64.scales[tid] = norm_scales[b_begin + tid];
                    __syncthreads();

                    const unsigned col_in_w = lane >> 2;
                    const unsigned qp = lane & 3u;
                    const unsigned col = grp * 64u + warp * 8u + col_in_w;
                    const auto *sa_i2 = reinterpret_cast<const int2 *>(sh.hd64.codes);
                    float sum = 0.0f;
                    if (b_cnt > 0u)
                    {
                        std::size_t elem = static_cast<std::size_t>(b_begin) * r_dim + col;
                        int2 w_cur = ldCsInt2(reinterpret_cast<const int2 *>(wd.payload + elem * 32u) + qp);
                        uint16_t sc_cur = (qp == 0u) ? ldCsU16(wd_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned bi = 0u; bi < b_cnt; ++bi)
                        {
                            int2 w_nxt = make_int2(0, 0);
                            uint16_t sc_nxt = 0u;
                            if (bi + 1u < b_cnt)
                            {
                                const std::size_t ne = elem + r_dim;
                                w_nxt = ldCsInt2(reinterpret_cast<const int2 *>(wd.payload + ne * 32u) + qp);
                                if (qp == 0u)
                                    sc_nxt = ldCsU16(wd_scales + ne);
                            }
                            const int2 a2 = sa_i2[bi * 4u + qp];
                            int d = __dp4a(w_cur.y, a2.y, __dp4a(w_cur.x, a2.x, 0));
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            if (qp == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(sc_cur));
                                sum = __fadd_rn(sum,
                                    device_native_quantised_contract::singleScaleBlock(d, ws, sh.hd64.scales[bi]));
                            }
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                            elem += r_dim;
                        }
                    }
                    if (qp == 0u)
                        flat_partials[static_cast<std::size_t>(p) * r_dim + col] = sum;
                    __syncthreads();
                    if (tid == 0u)
                    {
                        auto *hd_done = reinterpret_cast<std::uint32_t *>(flat_partials + hd_done_off);
                        std::uint32_t prev = 0u;
                        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                     : "=r"(prev) : "l"(hd_done + grp) : "memory");
                        sh.hd64.done = prev + 1u;
                    }
                    __syncthreads();
                    if (sh.hd64.done == down_kb && warp < 2u)
                    {
                        const unsigned blk = grp * 2u + warp;
                        const unsigned col32 = (blk << 5) | lane;
                        const float *p0 = flat_partials + col32;
                        float raw = 0.0f;
                        unsigned k = 0u;
#pragma unroll 1
                        for (; k + 3u < down_kb; k += 4u)
                        {
                            const float v0 = __ldcg(p0 + static_cast<std::size_t>(k + 0u) * r_dim);
                            const float v1 = __ldcg(p0 + static_cast<std::size_t>(k + 1u) * r_dim);
                            const float v2 = __ldcg(p0 + static_cast<std::size_t>(k + 2u) * r_dim);
                            const float v3 = __ldcg(p0 + static_cast<std::size_t>(k + 3u) * r_dim);
                            raw = __fadd_rn(raw, v0);
                            raw = __fadd_rn(raw, v1);
                            raw = __fadd_rn(raw, v2);
                            raw = __fadd_rn(raw, v3);
                        }
                        for (; k < down_kb; ++k)
                            raw = __fadd_rn(raw, __ldcg(p0 + static_cast<std::size_t>(k) * r_dim));
                        inv.hc_down.output[col32] = raw;
                        const float scaled = raw * 0.25f;
                        const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                        if (!isfinite(val))
                            __trap();
                        if (inv.activated_down_out != nullptr)
                            inv.activated_down_out[col32] = val;
                        quantizeTwoTermBlock32M1(
                            val,
                            down_p_codes + (blk << 5), down_p_scales + blk,
                            down_r_codes + (blk << 5), down_r_scales + blk,
                            lane);
                    }
                }
            }
            else if (bid < hd_gdim)
            {
                const unsigned g_warp = bid * 8u + warp;
                const unsigned total_warps = hd_gdim * 8u;
                const unsigned col_in_sub = lane >> 2;
                const unsigned q_part = lane & 3u;
#pragma unroll 1
                for (unsigned task = g_warp; task < down_tasks; task += total_warps)
                {
                    const unsigned part = task / sub_tiles;
                    const unsigned sub = task - part * sub_tiles;
                    const unsigned col_base = sub << 3;
                    const unsigned b0 = part * bps;
                    const unsigned b1 = min(total_blocks, b0 + bps);
                    const float sum = accQ8SubTile8CsL1(wd, wd_scales, norm_codes, norm_scales, col_base, b0, b1, lane);
                    if (q_part == 0u)
                        flat_partials[part * r_dim + col_base + col_in_sub] = sum;
                }
            }

            if (has_q_inj && (!overlap_inj || bid >= hd_gdim))
            {
                const auto &wi = inv.hc_injection_quant.weights;
                const auto *wi_scales = static_cast<const uint16_t *>(wi.scales);
                const unsigned i_blocks = static_cast<unsigned>(wi.blocks_per_row);
                const unsigned i_kb = static_cast<unsigned>(inv.hc_injection_quant.k_partitions);
                const unsigned i_bps = static_cast<unsigned>(inv.hc_injection_quant.blocks_per_partition);
                const unsigned n_i = static_cast<unsigned>(wi.n);
                const unsigned col_start = overlap_inj ? (bid - hd_gdim) : bid;
                const unsigned col_step = overlap_inj ? 4u : gdim;
                const unsigned pair_id = tid >> 1;
                const unsigned pair_part = tid & 1u;

                for (unsigned inj_col = col_start; inj_col < n_i; inj_col += col_step)
                {
#pragma unroll 1
                    for (unsigned b_base = 0u; b_base < i_blocks; b_base += 128u)
                    {
                        const unsigned b = b_base + pair_id;
                        int d = 0;
                        if (b < i_blocks)
                        {
                            const unsigned elem = b * n_i + inj_col;
                            const int4 w4 = ldCsInt4(
                                reinterpret_cast<const int4 *>(wi.payload + static_cast<std::size_t>(elem) * 32u) + pair_part);
                            const int4 a4 =
                                reinterpret_cast<const int4 *>(norm_codes + static_cast<std::size_t>(b) * 32u)[pair_part];
                            d = __dp4a(w4.x, a4.x, 0);
                            d = __dp4a(w4.y, a4.y, d);
                            d = __dp4a(w4.z, a4.z, d);
                            d = __dp4a(w4.w, a4.w, d);
                        }
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        if (pair_part == 0u && b < i_blocks)
                        {
                            const unsigned elem = b * n_i + inj_col;
                            const float ws = __half2float(__ushort_as_half(ldCsU16(wi_scales + elem)));
                            sh.inj_blk[b] =
                                device_native_quantised_contract::singleScaleBlock(d, ws, norm_scales[b]);
                        }
                    }
                    __syncthreads();
                    if (warp == 0u)
                    {
                        float total = 0.0f;
#pragma unroll 1
                        for (unsigned p_base = 0u; p_base < i_kb; p_base += 32u)
                        {
                            const unsigned p = p_base + lane;
                            float psum = 0.0f;
                            if (p < i_kb)
                            {
                                const unsigned b0 = p * i_bps;
                                const unsigned b1 = min(i_blocks, b0 + i_bps);
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                    psum = __fadd_rn(psum, sh.inj_blk[b]);
                            }
                            const unsigned chunk = min(32u, i_kb - p_base);
#pragma unroll 1
                            for (unsigned k = 0u; k < chunk; ++k)
                            {
                                const float pv = __shfl_sync(0xffffffffu, psum, static_cast<int>(k));
                                if (lane == 0u)
                                    total = __fadd_rn(total, pv);
                            }
                        }
                        if (lane == 0u)
                            inv.injection_out[inj_col] = total;
                    }
                    if (inj_col + col_step < n_i)
                        __syncthreads();
                }
            }

            if (has_f_inj && (!overlap_inj || bid >= hd_gdim))
            {
                const unsigned col_start = overlap_inj ? (bid - hd_gdim) : bid;
                const unsigned col_step = overlap_inj ? 4u : gdim;
                const int K4 = static_cast<int>(H * 4u);
                const float *x0 = inv.normalized_out;
                const WeightEncoding enc = inv.hc_injection.encoding;
                const void *w_ptr = inv.hc_injection.floating_weights;
                for (unsigned col = col_start; col < 4u; col += col_step)
                {
                    const std::size_t w_row_off = static_cast<std::size_t>(col) * static_cast<std::size_t>(K4);
                    float a0 = 0.0f;
                    if (enc == WeightEncoding::BF16)
                    {
                        const auto *wb = static_cast<const std::uint16_t *>(w_ptr) + w_row_off;
                        for (int k = static_cast<int>(tid); k < K4; k += 256)
                            a0 = fmaf(x0[k], __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16), a0);
                    }
                    else
                    {
                        for (int k = static_cast<int>(tid); k < K4; k += 256)
                        {
                            const float wv = (enc == WeightEncoding::FP16)
                                ? __half2float(__ushort_as_half(__ldg(static_cast<const std::uint16_t *>(w_ptr) + w_row_off + k)))
                                : __ldg(static_cast<const float *>(w_ptr) + w_row_off + k);
                            a0 = fmaf(x0[k], wv, a0);
                        }
                    }
                    sh.norm256[tid] = a0;
                    __syncthreads();
                    if (warp == 0u)
                    {
                        const float low = (sh.norm256[lane] + sh.norm256[lane + 128u]) +
                                          (sh.norm256[lane + 64u] + sh.norm256[lane + 192u]);
                        const float high = (sh.norm256[lane + 32u] + sh.norm256[lane + 160u]) +
                                           (sh.norm256[lane + 96u] + sh.norm256[lane + 224u]);
                        float res = low + high;
#pragma unroll
                        for (int stride = 16; stride > 0; stride >>= 1)
                            res += __shfl_down_sync(0xffffffffu, res, stride);
                        if (lane == 0u)
                            inv.injection_out[col] = res;
                    }
                    __syncthreads();
                }
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 2b: r_blocks-CTA fold of hc_down -> /4-SiLU + TwoTermQ8 || L2 prefetch hc_up
        //           (skipped completely when SMEM64 atomic fold already completed in Phase 2!)
        // ---------------------------------------------------------------------
        if (!hd_fused_done)
        {
            if (bid < r_blocks)
            {
                if (warp == 0u)
                {
                    for (unsigned blk = bid; blk < r_blocks; blk += gdim)
                    {
                        const unsigned col = (blk << 5) | lane;
                        const float raw = foldParts(flat_partials, r_dim, down_kb, col);
                        inv.hc_down.output[col] = raw;
                        const float scaled = raw * 0.25f;
                        const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                        if (!isfinite(val))
                            __trap();
                        if (inv.activated_down_out != nullptr)
                            inv.activated_down_out[col] = val;
                        quantizeTwoTermBlock32M1(
                            val,
                            down_p_codes + (blk << 5), down_p_scales + blk,
                            down_r_codes + (blk << 5), down_r_scales + blk,
                            lane);
                    }
                }
            }
            else if (gdim > r_blocks)
            {
                const std::size_t u_elems = static_cast<std::size_t>(r_blocks) * static_cast<std::size_t>(H) * 4u;
                constexpr std::size_t kUpPayBytes = (HcUpCb == 19u) ? 32u : 24u;
                const std::size_t p_lines = (u_elems * kUpPayBytes) >> 7;
                const std::size_t cl = static_cast<std::size_t>(bid - r_blocks) * kThreads + tid;
                if (cl < p_lines)
                    prefetchGlobalL2(inv.hc_up_weights.payload + (cl << 7));
                else if constexpr (HcUpCb == 19u)
                {
                    const std::size_t s_lines = (u_elems * 2u) >> 7;
                    if (cl - p_lines < s_lines)
                        prefetchGlobalL2(static_cast<const unsigned char *>(inv.hc_up_weights.scales) + ((cl - p_lines) << 7));
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3: Broadcast TwoTermQ8 -> coalesced hc_up (Q8_0 or Q6_K) + ResidualRead -> mixed_out
        // ---------------------------------------------------------------------
        {
            if (tid < (r_dim >> 4))
            {
                reinterpret_cast<uint4 *>(sh.hc.p_codes)[tid] =
                    reinterpret_cast<const uint4 *>(down_p_codes)[tid];
                reinterpret_cast<uint4 *>(sh.hc.r_codes)[tid] =
                    reinterpret_cast<const uint4 *>(down_r_codes)[tid];
            }
            if (tid < r_blocks)
            {
                sh.hc.p_scales[tid] = down_p_scales[tid];
                sh.hc.r_scales[tid] = down_r_scales[tid];
            }
            __syncthreads();

            const auto &wu = inv.hc_up_weights;
            const unsigned n_up = H * 4u;
            const unsigned ch_tiles = H >> 3;
            const unsigned br_w = warp >> 1;
            const unsigned bk0 = (warp & 1u) * r_half_blocks;
#pragma unroll 1
            for (unsigned tile = bid; tile < ch_tiles; tile += gdim)
            {
                const unsigned ch_base = tile << 3;
                if constexpr (HcUpCb == 19u)
                {
                    const auto *wu_scales = static_cast<const uint16_t *>(wu.scales);
                    const unsigned ch_in_tile = lane >> 2;
                    const unsigned q_part = lane & 3u;
                    const unsigned col = br_w * H + ch_base + ch_in_tile;
                    unsigned elem = bk0 * n_up + col;
                    int2 w_cur = ldCsInt2(
                        reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
                    uint16_t sc_cur = (q_part == 0u) ? ldCsU16(wu_scales + elem) : 0u;
#pragma unroll 1
                    for (unsigned j = 0u; j < r_half_blocks; ++j)
                    {
                        const unsigned bk = bk0 + j;
                        int2 w_nxt = make_int2(0, 0);
                        uint16_t sc_nxt = 0u;
                        if (j + 1u < r_half_blocks)
                        {
                            const unsigned ne = elem + n_up;
                            w_nxt = ldCsInt2(
                                reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                            if (q_part == 0u)
                                sc_nxt = ldCsU16(wu_scales + ne);
                        }
                        const int2 p2 = reinterpret_cast<const int2 *>(sh.hc.p_codes + bk * 32u)[q_part];
                        const int2 r2 = reinterpret_cast<const int2 *>(sh.hc.r_codes + bk * 32u)[q_part];
                        int dp = __dp4a(w_cur.y, p2.y, __dp4a(w_cur.x, p2.x, 0));
                        int dr = __dp4a(w_cur.y, r2.y, __dp4a(w_cur.x, r2.x, 0));
                        dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                        dp += __shfl_xor_sync(0xffffffffu, dp, 2);
                        dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                        dr += __shfl_xor_sync(0xffffffffu, dr, 2);
                        if (q_part == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(sc_cur));
                            sh.hc.up_p[br_w][bk][ch_in_tile] =
                                device_native_quantised_contract::singleScaleBlock(dp, ws, sh.hc.p_scales[bk]);
                            sh.hc.up_r[br_w][bk][ch_in_tile] =
                                device_native_quantised_contract::singleScaleBlock(dr, ws, sh.hc.r_scales[bk]);
                        }
                        w_cur = w_nxt;
                        sc_cur = sc_nxt;
                        elem += n_up;
                    }
                }
                else
                {
                    // Q6_K (24B/blk): 32 lanes = 4 blocks x 8 channels -> 1 single pass for R=256 (r_half_blocks=4)!
                    using namespace ::llaminar2::cuda_native_quantised;
                    using namespace ::llaminar2::native_quantised_scale;
                    const auto mp = metadataPlanes(wu);
                    const unsigned ch_in_tile = lane & 7u;
                    const unsigned col = br_w * H + ch_base + ch_in_tile;
#pragma unroll 1
                    for (unsigned j = (lane >> 3); j < r_half_blocks; j += 4u)
                    {
                        const unsigned bk = bk0 + j;
                        const std::size_t elem = static_cast<std::size_t>(bk) * n_up + col;
                        const uint2 *p2 = reinterpret_cast<const uint2 *>(wu.payload + elem * 24u);
                        const uint2 q0 = ldCsU2(p2 + 0u);
                        const uint2 q1 = ldCsU2(p2 + 1u);
                        const uint2 qh = ldCsU2(p2 + 2u);
                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                        const int4 *pp = reinterpret_cast<const int4 *>(sh.hc.p_codes + bk * 32u);
                        const int4 *rp = reinterpret_cast<const int4 *>(sh.hc.r_codes + bk * 32u);
                        const int4 plo = pp[0], phi = pp[1];
                        const int4 rlo = rp[0], rhi = rp[1];
                        const int32_t plo_a[4] = {plo.x, plo.y, plo.z, plo.w};
                        const int32_t phi_a[4] = {phi.x, phi.y, phi.z, phi.w};
                        const int32_t rlo_a[4] = {rlo.x, rlo.y, rlo.z, rlo.w};
                        const int32_t rhi_a[4] = {rhi.x, rhi.y, rhi.z, rhi.w};
                        int32_t dp_lo = 0, dp_hi = 0, dr_lo = 0, dr_hi = 0;
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int32_t wl = static_cast<int32_t>(q6k_decode_4_signed(raw[g] & 0x0F0F0F0Fu, (qh.x >> (g * 8)) & 0xFFu));
                            const int32_t wh = static_cast<int32_t>(q6k_decode_4_signed((raw[g] >> 4) & 0x0F0F0F0Fu, (qh.y >> (g * 8)) & 0xFFu));
                            dp_lo = __dp4a(wl, plo_a[g], dp_lo);
                            dp_hi = __dp4a(wh, phi_a[g], dp_hi);
                            dr_lo = __dp4a(wl, rlo_a[g], dr_lo);
                            dr_hi = __dp4a(wh, rhi_a[g], dr_hi);
                        }
                        const auto meta = loadBlockMetadata<8>(mp, blockMajorAddress(mp, static_cast<int>(bk), static_cast<int>(col), static_cast<int>(n_up)));
                        const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        sh.hc.up_p[br_w][bk][ch_in_tile] =
                            device_native_quantised_contract::dualScaleBlock(dp_lo, dp_hi, ds.low, ds.high, sh.hc.p_scales[bk]);
                        sh.hc.up_r[br_w][bk][ch_in_tile] =
                            device_native_quantised_contract::dualScaleBlock(dr_lo, dr_hi, ds.low, ds.high, sh.hc.r_scales[bk]);
                    }
                }
                __syncthreads();
                if (tid < 32u)
                {
                    const unsigned br = tid >> 3;
                    const unsigned ch = tid & 7u;
                    float sp = 0.0f, sr = 0.0f;
#pragma unroll 1
                    for (unsigned bk = 0u; bk < r_blocks; ++bk)
                    {
                        sp = __fadd_rn(sp, sh.hc.up_p[br][bk][ch]);
                        sr = __fadd_rn(sr, sh.hc.up_r[br][bk][ch]);
                    }
                    const float logit = __fadd_rn(sp, sr);
                    inv.read_logits_out[br * H + ch_base + ch] = logit;
                    const float l0 = __shfl_sync(0xffffffffu, logit, ch);
                    const float l1 = __shfl_sync(0xffffffffu, logit, 8u + ch);
                    const float l2 = __shfl_sync(0xffffffffu, logit, 16u + ch);
                    const float l3 = __shfl_sync(0xffffffffu, logit, 24u + ch);
                    if (tid < 8u)
                    {
                        const unsigned gc = ch_base + tid;
                        float mixed = 0.0f;
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l0, inv.normalized_out[0u * H + gc]);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l1, inv.normalized_out[1u * H + gc]);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l2, inv.normalized_out[2u * H + gc]);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l3, inv.normalized_out[3u * H + gc]);
                        inv.mixed_out[gc] = mixed * 0.25f;
                    }
                }
                if (fuse_up_q8)
                {
                    __syncthreads();
                    const unsigned blk32 = tile >> 2;
                    if (tid == 0u)
                    {
                        auto *up_done = reinterpret_cast<std::uint32_t *>(flat_partials + hd_done_off + 16u);
                        std::uint32_t prev = 0u;
                        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                     : "=r"(prev) : "l"(up_done + blk32) : "memory");
                        sh.hc.done = prev + 1u;
                    }
                    __syncthreads();
                    if (sh.hc.done == 4u && warp == 0u)
                    {
                        const float v = __ldcg(inv.mixed_out + ((blk32 << 5) | lane));
                        original_single_q8::publish(
                            v, true, norm_codes + (blk32 << 5), norm_scales + blk32, nullptr, lane);
                    }
                }
                if (tile + gdim < ch_tiles)
                    __syncthreads();
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 4a: SingleQ8 of mixed_out into L1-hot norm_codes/norm_scales
        //           (skipped completely when fused via 4-CTA atomic in Phase 3!)
        // ---------------------------------------------------------------------
        const unsigned qkv_n = static_cast<unsigned>(inv.qkv.weights.n);
        const unsigned z_n = static_cast<unsigned>(inv.z.weights.n);
        const unsigned qkv_kb = static_cast<unsigned>(inv.qkv.k_partitions);
        const unsigned z_kb = static_cast<unsigned>(inv.z.k_partitions);
        if (!fuse_up_q8)
        {
            const unsigned q_ctas = (blocks_h + 7u) >> 3;
            if (bid < q_ctas)
            {
                for (unsigned b = bid * 8u + warp; b < blocks_h; b += gdim * 8u)
                {
                    const float v = inv.mixed_out[(b << 5) | lane];
                    original_single_q8::publish(v, true, norm_codes + (b << 5), norm_scales + b, nullptr, lane);
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 4b+5 (FUSED): Uniform 1-Wave 32-col (2x16-col 512B-coalesced) on 2xCUDA Q8_0
        // (128 qkv + 64 z = 192 CTAs <= 320, ZERO Wave-2 tail & ZERO asymmetric straggler!)
        // or 16-col w_qkv + w_z elsewhere, with in-CTA SMEM ascending fold + inline
        // 4-tap shortConv1d + SiLU + conv_state || alpha/beta on free wave-tail CTAs.
        // ---------------------------------------------------------------------
        {
            const unsigned qkv_bps = static_cast<unsigned>(inv.qkv.blocks_per_partition);
            const unsigned z_bps = static_cast<unsigned>(inv.z.blocks_per_partition);
            const bool use_bal32 = ((qkv_n & 31u) == 0u) && ((z_n & 31u) == 0u) &&
                (qkv_kb <= 40u) && (z_kb <= 40u) &&
                (((qkv_n >> 4) + (z_n >> 4)) > gdim) &&
                ((QkvZCb == 7u) || (((qkv_n >> 5) + (z_n >> 5)) <= gdim));
            const unsigned qkv_tiles = use_bal32 ? (qkv_n >> 5) : (qkv_n >> 4);
            const unsigned z_tiles = use_bal32 ? (z_n >> 5) : (z_n >> 4);
            const unsigned tot_tiles = qkv_tiles + z_tiles;
            const bool has_bias = (inv.conv_bias != nullptr);

#pragma unroll 1
            for (unsigned tile = bid; tile < tot_tiles; tile += gdim)
            {
                const bool is_qkv = (tile < qkv_tiles);
                const unsigned kb = is_qkv ? qkv_kb : z_kb;
                const unsigned bps = is_qkv ? qkv_bps : z_bps;
                const auto &w_mat = is_qkv ? inv.qkv.weights : inv.z.weights;

                if (use_bal32)
                {
                    const unsigned col_base = (is_qkv ? tile : (tile - qkv_tiles)) << 5;
                    if constexpr (QkvZCb == 19u)
                    {
                        const auto *w_sc = static_cast<const uint16_t *>(w_mat.scales);
                        const unsigned sub = warp >> 2;
                        const unsigned w4 = warp & 3u;
                        const unsigned col_in_sub = lane >> 1;
                        const unsigned q_part = lane & 1u;
                        const unsigned sub_col_base = col_base + (sub << 4);
#pragma unroll 1
                        for (unsigned p = w4; p < kb; p += 4u)
                        {
                            const unsigned b0 = p * bps;
                            const unsigned b1 = min(blocks_h, b0 + bps);
                            const float sum = accQ8SubTile16CsL1(
                                w_mat, w_sc, norm_codes, norm_scales, sub_col_base, b0, b1, lane);
                            if (q_part == 0u)
                                sh.part32[p][(sub << 4) + col_in_sub] = sum;
                        }
                    }
                    else
                    {
                        // Q5_K 32-col warp-coalesced (32 cols x 20B = 640B = 5 exact 128B cache lines!)
#pragma unroll 1
                        for (unsigned p = warp; p < kb; p += 8u)
                        {
                            const unsigned b0 = p * bps;
                            const unsigned b1 = min(blocks_h, b0 + bps);
                            sh.part32[p][lane] = accQ5KColCsL1(
                                w_mat, norm_codes, norm_scales, col_base + lane, b0, b1);
                        }
                    }
                    __syncthreads();
                    if (tid < 32u)
                    {
                        float x = 0.0f;
                        unsigned p = 0u;
#pragma unroll 1
                        for (; p + 3u < kb; p += 4u)
                        {
                            const float v0 = sh.part32[p + 0u][tid];
                            const float v1 = sh.part32[p + 1u][tid];
                            const float v2 = sh.part32[p + 2u][tid];
                            const float v3 = sh.part32[p + 3u][tid];
                            x = __fadd_rn(x, v0);
                            x = __fadd_rn(x, v1);
                            x = __fadd_rn(x, v2);
                            x = __fadd_rn(x, v3);
                        }
                        for (; p < kb; ++p)
                            x = __fadd_rn(x, sh.part32[p][tid]);

                        const unsigned ch = col_base + tid;
                        if (is_qkv)
                        {
                            inv.qkv.output[ch] = x;
                            const float4 cwv = __ldg(reinterpret_cast<const float4 *>(
                                inv.conv_weight + static_cast<std::size_t>(ch) * 4u));
                            float *cs = reinterpret_cast<float *>(static_cast<std::uintptr_t>(s_conv_state_addr))
                                + static_cast<std::size_t>(ch) * 3u;
                            const float s0 = cs[0], s1 = cs[1], s2 = cs[2];
                            float y = 0.0f;
                            y += s0 * cwv.x;
                            y += s1 * cwv.y;
                            y += s2 * cwv.z;
                            y += x  * cwv.w;
                            if (has_bias)
                                y += __ldg(inv.conv_bias + ch);
                            inv.gdn_recurrence_in[ch] = y / (1.0f + expf(-y));
                            cs[0] = s1;
                            cs[1] = s2;
                            cs[2] = x;
                        }
                        else
                        {
                            inv.z.output[ch] = x;
                        }
                    }
                }
                else
                {
                    const unsigned col_base = (is_qkv ? tile : (tile - qkv_tiles)) << 4;
                    if constexpr (QkvZCb == 19u)
                    {
                        const auto *w_sc = static_cast<const uint16_t *>(w_mat.scales);
                        const unsigned col_in_sub = lane >> 1;
                        const unsigned q_part = lane & 1u;
#pragma unroll 1
                        for (unsigned p = warp; p < kb; p += 8u)
                        {
                            const unsigned b0 = p * bps;
                            const unsigned b1 = min(blocks_h, b0 + bps);
                            const float sum = accQ8SubTile16CsL1(
                                w_mat, w_sc, norm_codes, norm_scales, col_base, b0, b1, lane);
                            if (q_part == 0u)
                                sh.part16[p][col_in_sub] = sum;
                        }
                    }
                    else
                    {
                        const unsigned hw = tid >> 4;
                        const unsigned col_in_sub = tid & 15u;
#pragma unroll 1
                        for (unsigned p = hw; p < kb; p += 16u)
                        {
                            const unsigned b0 = p * bps;
                            const unsigned b1 = min(blocks_h, b0 + bps);
                            sh.part16[p][col_in_sub] = accQ5KColCsL1(
                                w_mat, norm_codes, norm_scales, col_base + col_in_sub, b0, b1);
                        }
                    }
                    __syncthreads();
                    if (tid < 16u)
                    {
                        float x = 0.0f;
                        unsigned p = 0u;
#pragma unroll 1
                        for (; p + 3u < kb; p += 4u)
                        {
                            const float v0 = sh.part16[p + 0u][tid];
                            const float v1 = sh.part16[p + 1u][tid];
                            const float v2 = sh.part16[p + 2u][tid];
                            const float v3 = sh.part16[p + 3u][tid];
                            x = __fadd_rn(x, v0);
                            x = __fadd_rn(x, v1);
                            x = __fadd_rn(x, v2);
                            x = __fadd_rn(x, v3);
                        }
                        for (; p < kb; ++p)
                            x = __fadd_rn(x, sh.part16[p][tid]);

                        const unsigned ch = col_base + tid;
                        if (is_qkv)
                        {
                            inv.qkv.output[ch] = x;
                            const float4 cwv = __ldg(reinterpret_cast<const float4 *>(
                                inv.conv_weight + static_cast<std::size_t>(ch) * 4u));
                            float *cs = reinterpret_cast<float *>(static_cast<std::uintptr_t>(s_conv_state_addr))
                                + static_cast<std::size_t>(ch) * 3u;
                            const float s0 = cs[0], s1 = cs[1], s2 = cs[2];
                            float y = 0.0f;
                            y += s0 * cwv.x;
                            y += s1 * cwv.y;
                            y += s2 * cwv.z;
                            y += x  * cwv.w;
                            if (has_bias)
                                y += __ldg(inv.conv_bias + ch);
                            inv.gdn_recurrence_in[ch] = y / (1.0f + expf(-y));
                            cs[0] = s1;
                            cs[1] = s2;
                            cs[2] = x;
                        }
                        else
                        {
                            inv.z.output[ch] = x;
                        }
                    }
                }
                if (tile + gdim < tot_tiles)
                    __syncthreads();
            }

            // Exact 0-ULP alpha_alt & beta_alt warp-32 projection on wave-tail CTAs (zero extra wave!).
            const unsigned n_v_u = static_cast<unsigned>(inv.n_v_heads);
            const unsigned ab_ctas = (2u * n_v_u + 7u) >> 3;
            const unsigned tail_start = tot_tiles % gdim;
            const unsigned ab_bid = (bid >= tail_start) ? (bid - tail_start) : (bid + gdim - tail_start);
            if (ab_bid < ab_ctas)
            {
                const unsigned kv4 = H >> 2;
                const auto *x4 = reinterpret_cast<const float4 *>(inv.mixed_out);
                const unsigned ci = ab_bid * 8u + warp;
                if (ci < 2u * n_v_u)
                {
                    const bool is_b = (ci >= n_v_u);
                    const unsigned col = is_b ? (ci - n_v_u) : ci;
                    const auto &fd = is_b ? inv.beta_alt : inv.alpha_alt;
                    float *fout = is_b ? inv.beta_output : inv.alpha_output;
                    const std::size_t woff = static_cast<std::size_t>(col) * H;
                    const auto enc = static_cast<std::uint8_t>(fd.encoding);
                    float s = 0.0f;
                    if (enc == 4u)
                    {
                        const auto *wp = reinterpret_cast<const float4 *>(static_cast<const float *>(fd.floating_weights) + woff);
#pragma unroll 1
                        for (unsigned kv = lane; kv < kv4; kv += 32u)
                        {
                            const float4 wf = __ldg(wp + kv);
                            const float4 xf = __ldg(x4 + kv);
                            s = fmaf(xf.x, wf.x, s); s = fmaf(xf.y, wf.y, s);
                            s = fmaf(xf.z, wf.z, s); s = fmaf(xf.w, wf.w, s);
                        }
                    }
                    else if (enc == 3u)
                    {
                        const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fd.floating_weights) + woff);
#pragma unroll 1
                        for (unsigned kv = lane; kv < kv4; kv += 32u)
                        {
                            const uint2 u = __ldg(wp + kv);
                            const float4 xf = __ldg(x4 + kv);
                            s = fmaf(xf.x, __uint_as_float((u.x & 0xFFFFu) << 16), s);
                            s = fmaf(xf.y, __uint_as_float(u.x & 0xFFFF0000u), s);
                            s = fmaf(xf.z, __uint_as_float((u.y & 0xFFFFu) << 16), s);
                            s = fmaf(xf.w, __uint_as_float(u.y & 0xFFFF0000u), s);
                        }
                    }
                    else
                    {
                        const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fd.floating_weights) + woff);
#pragma unroll 1
                        for (unsigned kv = lane; kv < kv4; kv += 32u)
                        {
                            const uint2 u = __ldg(wp + kv);
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                            const float4 xf = __ldg(x4 + kv);
                            s = fmaf(xf.x, f0.x, s); s = fmaf(xf.y, f0.y, s);
                            s = fmaf(xf.z, f1.x, s); s = fmaf(xf.w, f1.y, s);
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        s += __shfl_xor_sync(0xffffffffu, s, off);
                    if (lane == 0u)
                        fout[col] = s;
                }
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 6: Exact 0-ULP 1-row GDN recurrence (8 v-cols/CTA when n_v*16 <= gdim;
        //          16 v-cols/CTA when n_v*16 > gdim so 1xCUDA n_v=32 fits in 1.000 wave = 256 CTAs!)
        // ---------------------------------------------------------------------
        {
            constexpr float kQueryScale = 0x1.6a09e6p-4f;
            const int n_v = inv.n_v_heads;
            const int n_k = inv.n_k_heads;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const bool use_v16 = (static_cast<unsigned>(n_v) * 16u > gdim);
            const unsigned total_chunks = use_v16
                ? (static_cast<unsigned>(n_v) * 8u)
                : (static_cast<unsigned>(n_v) * 16u);
            const unsigned v_per_cta = use_v16 ? 16u : 8u;
            const bool is_key_major = (inv.state_layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous);

            for (unsigned chunk = bid; chunk < total_chunks; chunk += gdim)
            {
                const int h = static_cast<int>(use_v16 ? (chunk >> 3) : (chunk >> 4));
                const int c = static_cast<int>(use_v16 ? (chunk & 7u) : (chunk & 15u));
                const int v_begin = c * static_cast<int>(v_per_cta);
                int source_head = (h + inv.global_v_offset) % n_k;
                if (source_head < 0) source_head += n_k;
                float *S_head = reinterpret_cast<float *>(static_cast<std::uintptr_t>(s_rec_state_addr))
                    + static_cast<std::size_t>(h) * 128u * 128u;

                if (warp == 0u)
                {
                    const float *q_src = inv.gdn_recurrence_in + static_cast<std::size_t>(source_head) * 128u;
                    const float q0 = __ldg(q_src + lane);
                    const float q1 = __ldg(q_src + lane + 32u);
                    const float q2 = __ldg(q_src + lane + 64u);
                    const float q3 = __ldg(q_src + lane + 96u);
                    float qsc = kQueryScale;
                    if (inv.use_qk_l2norm)
                    {
                        float q_sum = 0.0f;
                        q_sum = __fmaf_rn(q0, q0, q_sum);
                        q_sum = __fmaf_rn(q1, q1, q_sum);
                        q_sum = __fmaf_rn(q2, q2, q_sum);
                        q_sum = __fmaf_rn(q3, q3, q_sum);
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
                        qsc = kQueryScale / sqrtf(q_sum + 1e-6f);
                    }
                    sh.rec.q_local[lane]       = q0 * qsc;
                    sh.rec.q_local[lane + 32u] = q1 * qsc;
                    sh.rec.q_local[lane + 64u] = q2 * qsc;
                    sh.rec.q_local[lane + 96u] = q3 * qsc;
                }
                else if (warp == 1u)
                {
                    const float *k_src = inv.gdn_recurrence_in + key_span + static_cast<std::size_t>(source_head) * 128u;
                    const float k0 = __ldg(k_src + lane);
                    const float k1 = __ldg(k_src + lane + 32u);
                    const float k2 = __ldg(k_src + lane + 64u);
                    const float k3 = __ldg(k_src + lane + 96u);
                    float ksc = 1.0f;
                    if (inv.use_qk_l2norm)
                    {
                        float k_sum = 0.0f;
                        k_sum = __fmaf_rn(k0, k0, k_sum);
                        k_sum = __fmaf_rn(k1, k1, k_sum);
                        k_sum = __fmaf_rn(k2, k2, k_sum);
                        k_sum = __fmaf_rn(k3, k3, k_sum);
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            k_sum += __shfl_xor_sync(0xffffffffu, k_sum, off);
                        ksc = 1.0f / sqrtf(k_sum + 1e-6f);
                    }
                    sh.rec.k_local[lane]       = k0 * ksc;
                    sh.rec.k_local[lane + 32u] = k1 * ksc;
                    sh.rec.k_local[lane + 64u] = k2 * ksc;
                    sh.rec.k_local[lane + 96u] = k3 * ksc;
                }
                else if (warp == 2u)
                {
                    if (lane < v_per_cta)
                        sh.rec.v_local[lane] = __ldg(
                            inv.gdn_recurrence_in + 2u * key_span + static_cast<std::size_t>(h) * 128u + v_begin + lane);
                    if (lane == 0u)
                    {
                        const float x = __ldg(inv.alpha_output + h) + __ldg(inv.dt_bias + h);
                        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                        sh.rec.decay = expf(__ldg(inv.A_log + h) * sp);
                        sh.rec.beta_h = 1.0f / (1.0f + expf(-__ldg(inv.beta_output + h)));
                    }
                }

                if (use_v16)
                {
                    if (is_key_major)
                    {
                        const unsigned k0_idx = tid >> 2;
                        const unsigned v4 = (tid & 3u) << 2;
                        const float4 fv0 = ldCsFloat4(
                            reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(k0_idx) * 128u + v_begin + v4));
                        const float4 fv1 = ldCsFloat4(
                            reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(k0_idx + 64u) * 128u + v_begin + v4));
                        sh.rec.s_stage[k0_idx][v4 + 0u] = fv0.x;
                        sh.rec.s_stage[k0_idx][v4 + 1u] = fv0.y;
                        sh.rec.s_stage[k0_idx][v4 + 2u] = fv0.z;
                        sh.rec.s_stage[k0_idx][v4 + 3u] = fv0.w;
                        sh.rec.s_stage[k0_idx + 64u][v4 + 0u] = fv1.x;
                        sh.rec.s_stage[k0_idx + 64u][v4 + 1u] = fv1.y;
                        sh.rec.s_stage[k0_idx + 64u][v4 + 2u] = fv1.z;
                        sh.rec.s_stage[k0_idx + 64u][v4 + 3u] = fv1.w;
                    }
                    else
                    {
                        const unsigned v0_s = tid >> 5;
                        const unsigned k4 = (tid & 31u) << 2;
                        const float4 fv0 = ldCsFloat4(
                            reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(v_begin + v0_s) * 128u + k4));
                        const float4 fv1 = ldCsFloat4(
                            reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(v_begin + v0_s + 8u) * 128u + k4));
                        sh.rec.s_stage[k4 + 0u][v0_s] = fv0.x;
                        sh.rec.s_stage[k4 + 1u][v0_s] = fv0.y;
                        sh.rec.s_stage[k4 + 2u][v0_s] = fv0.z;
                        sh.rec.s_stage[k4 + 3u][v0_s] = fv0.w;
                        sh.rec.s_stage[k4 + 0u][v0_s + 8u] = fv1.x;
                        sh.rec.s_stage[k4 + 1u][v0_s + 8u] = fv1.y;
                        sh.rec.s_stage[k4 + 2u][v0_s + 8u] = fv1.z;
                        sh.rec.s_stage[k4 + 3u][v0_s + 8u] = fv1.w;
                    }
                }
                else if (is_key_major)
                {
                    const unsigned k_idx = tid >> 1;
                    const unsigned v4 = (tid & 1u) << 2;
                    const float4 fv = ldCsFloat4(
                        reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(k_idx) * 128u + v_begin + v4));
                    sh.rec.s_stage[k_idx][v4 + 0u] = fv.x;
                    sh.rec.s_stage[k_idx][v4 + 1u] = fv.y;
                    sh.rec.s_stage[k_idx][v4 + 2u] = fv.z;
                    sh.rec.s_stage[k_idx][v4 + 3u] = fv.w;
                }
                else
                {
                    const unsigned v_s = tid >> 5;
                    const unsigned k4 = (tid & 31u) << 2;
                    const float4 fv = ldCsFloat4(
                        reinterpret_cast<const float4 *>(S_head + static_cast<std::size_t>(v_begin + v_s) * 128u + k4));
                    sh.rec.s_stage[k4 + 0u][v_s] = fv.x;
                    sh.rec.s_stage[k4 + 1u][v_s] = fv.y;
                    sh.rec.s_stage[k4 + 2u][v_s] = fv.z;
                    sh.rec.s_stage[k4 + 3u][v_s] = fv.w;
                }
                __syncthreads();

                if (tid < v_per_cta * 8u)
                {
                    const unsigned v_sub = tid >> 3;
                    const unsigned d_sp = tid & 7u;
                    const unsigned d_rbase = d_sp * 16u;
                    const int my_vi = v_begin + static_cast<int>(v_sub);

                    const float decay = sh.rec.decay;
                    const float beta_h = sh.rec.beta_h;
                    const float4 *k4p = reinterpret_cast<const float4 *>(sh.rec.k_local + d_rbase);
                    const float4 *q4p = reinterpret_cast<const float4 *>(sh.rec.q_local + d_rbase);

                    float pkv = 0.0f;
#pragma unroll 1
                    for (int jg = 0; jg < 4; ++jg)
                    {
                        const float4 kv4 = k4p[jg];
                        const unsigned k0 = d_rbase + static_cast<unsigned>(jg * 4);
                        const float s0 = __fmul_rn(sh.rec.s_stage[k0 + 0u][v_sub], decay); pkv += s0 * kv4.x;
                        const float s1 = __fmul_rn(sh.rec.s_stage[k0 + 1u][v_sub], decay); pkv += s1 * kv4.y;
                        const float s2 = __fmul_rn(sh.rec.s_stage[k0 + 2u][v_sub], decay); pkv += s2 * kv4.z;
                        const float s3 = __fmul_rn(sh.rec.s_stage[k0 + 3u][v_sub], decay); pkv += s3 * kv4.w;
                        sh.rec.s_stage[k0 + 0u][v_sub] = s0;
                        sh.rec.s_stage[k0 + 1u][v_sub] = s1;
                        sh.rec.s_stage[k0 + 2u][v_sub] = s2;
                        sh.rec.s_stage[k0 + 3u][v_sub] = s3;
                    }

                    sh.rec.red[v_sub][d_sp] = pkv;
                    __syncwarp(0xffffffffu);
                    const float4 kp03 = *reinterpret_cast<const float4 *>(&sh.rec.red[v_sub][0]);
                    const float4 kp47 = *reinterpret_cast<const float4 *>(&sh.rec.red[v_sub][4]);
                    const float kv = (((((((__fadd_rn(0.0f, kp03.x) + kp03.y) + kp03.z) + kp03.w) +
                                        kp47.x) + kp47.y) + kp47.z) + kp47.w);
                    const float delta = (sh.rec.v_local[v_sub] - kv) * beta_h;

                    float pout = 0.0f;
#pragma unroll 1
                    for (int jg = 0; jg < 4; ++jg)
                    {
                        const float4 kv4 = k4p[jg];
                        const float4 qv4 = q4p[jg];
                        const unsigned k0 = d_rbase + static_cast<unsigned>(jg * 4);
                        const float s0 = sh.rec.s_stage[k0 + 0u][v_sub] + kv4.x * delta; pout += s0 * qv4.x;
                        const float s1 = sh.rec.s_stage[k0 + 1u][v_sub] + kv4.y * delta; pout += s1 * qv4.y;
                        const float s2 = sh.rec.s_stage[k0 + 2u][v_sub] + kv4.z * delta; pout += s2 * qv4.z;
                        const float s3 = sh.rec.s_stage[k0 + 3u][v_sub] + kv4.w * delta; pout += s3 * qv4.w;
                        sh.rec.s_stage[k0 + 0u][v_sub] = s0;
                        sh.rec.s_stage[k0 + 1u][v_sub] = s1;
                        sh.rec.s_stage[k0 + 2u][v_sub] = s2;
                        sh.rec.s_stage[k0 + 3u][v_sub] = s3;
                    }

                    sh.rec.red[v_sub][d_sp] = pout;
                    __syncwarp(0xffffffffu);
                    if (d_sp == 0u)
                    {
                        const float4 op03 = *reinterpret_cast<const float4 *>(&sh.rec.red[v_sub][0]);
                        const float4 op47 = *reinterpret_cast<const float4 *>(&sh.rec.red[v_sub][4]);
                        const float out_vi = (((((((__fadd_rn(0.0f, op03.x) + op03.y) + op03.z) + op03.w) +
                                                op47.x) + op47.y) + op47.z) + op47.w);
                        inv.attn_output[static_cast<std::size_t>(h) * 128u + my_vi] = out_vi;
                    }
                }
                __syncthreads();
                if (use_v16)
                {
                    if (is_key_major)
                    {
                        const unsigned k0_idx = tid >> 2;
                        const unsigned v4 = (tid & 3u) << 2;
                        const float4 fv0 = make_float4(
                            sh.rec.s_stage[k0_idx][v4 + 0u], sh.rec.s_stage[k0_idx][v4 + 1u],
                            sh.rec.s_stage[k0_idx][v4 + 2u], sh.rec.s_stage[k0_idx][v4 + 3u]);
                        const float4 fv1 = make_float4(
                            sh.rec.s_stage[k0_idx + 64u][v4 + 0u], sh.rec.s_stage[k0_idx + 64u][v4 + 1u],
                            sh.rec.s_stage[k0_idx + 64u][v4 + 2u], sh.rec.s_stage[k0_idx + 64u][v4 + 3u]);
                        stCsFloat4(
                            reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(k0_idx) * 128u + v_begin + v4), fv0);
                        stCsFloat4(
                            reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(k0_idx + 64u) * 128u + v_begin + v4), fv1);
                    }
                    else
                    {
                        const unsigned v0_s = tid >> 5;
                        const unsigned k4 = (tid & 31u) << 2;
                        const float4 fv0 = make_float4(
                            sh.rec.s_stage[k4 + 0u][v0_s], sh.rec.s_stage[k4 + 1u][v0_s],
                            sh.rec.s_stage[k4 + 2u][v0_s], sh.rec.s_stage[k4 + 3u][v0_s]);
                        const float4 fv1 = make_float4(
                            sh.rec.s_stage[k4 + 0u][v0_s + 8u], sh.rec.s_stage[k4 + 1u][v0_s + 8u],
                            sh.rec.s_stage[k4 + 2u][v0_s + 8u], sh.rec.s_stage[k4 + 3u][v0_s + 8u]);
                        stCsFloat4(
                            reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(v_begin + v0_s) * 128u + k4), fv0);
                        stCsFloat4(
                            reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(v_begin + v0_s + 8u) * 128u + k4), fv1);
                    }
                }
                else if (is_key_major)
                {
                    const unsigned k_idx = tid >> 1;
                    const unsigned v4 = (tid & 1u) << 2;
                    const float4 fv = make_float4(
                        sh.rec.s_stage[k_idx][v4 + 0u], sh.rec.s_stage[k_idx][v4 + 1u],
                        sh.rec.s_stage[k_idx][v4 + 2u], sh.rec.s_stage[k_idx][v4 + 3u]);
                    stCsFloat4(
                        reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(k_idx) * 128u + v_begin + v4),
                        fv);
                }
                else
                {
                    const unsigned v_s = tid >> 5;
                    const unsigned k4 = (tid & 31u) << 2;
                    const float4 fv = make_float4(
                        sh.rec.s_stage[k4 + 0u][v_s], sh.rec.s_stage[k4 + 1u][v_s],
                        sh.rec.s_stage[k4 + 2u][v_s], sh.rec.s_stage[k4 + 3u][v_s]);
                    stCsFloat4(
                        reinterpret_cast<float4 *>(S_head + static_cast<std::size_t>(v_begin + v_s) * 128u + k4),
                        fv);
                }
                if (fuse_rec_gn)
                {
                    const unsigned ctas_per_head = use_v16 ? 8u : 16u;
                    __syncthreads();
                    if (tid == 0u)
                    {
                        auto *gn_done = reinterpret_cast<std::uint32_t *>(flat_partials + hd_done_off + 16u + blocks_h);
                        std::uint32_t prev = 0u;
                        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                     : "=r"(prev) : "l"(gn_done + h) : "memory");
                        sh.gn.done = prev + 1u;
                    }
                    __syncthreads();
                    float val = 0.0f;
                    const bool is_gn_finisher = (sh.gn.done == ctas_per_head);
                    if (is_gn_finisher && tid < 128u)
                    {
                        val = __ldcg(inv.attn_output + static_cast<std::size_t>(h) * 128u + tid);
                        float sq = val * val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            sq += __shfl_xor_sync(0xffffffffu, sq, off);
                        if (lane == 0u) sh.gn.warp_sums[warp] = sq;
                    }
                    __syncthreads();
                    if (is_gn_finisher && tid < 128u)
                    {
                        const float tot = ((sh.gn.warp_sums[0u] + sh.gn.warp_sums[1u]) +
                                           sh.gn.warp_sums[2u]) + sh.gn.warp_sums[3u];
                        const float inv_rms = rsqrtf(tot / 128.0f + inv.ssm_norm_eps);
                        const float g_eff = inv.ssm_norm_subtract_one
                            ? (1.0f + __ldg(inv.ssm_norm_gamma + tid))
                            : __ldg(inv.ssm_norm_gamma + tid);
                        const float z = __ldg(inv.z.output + static_cast<std::size_t>(h) * 128u + tid);
                        const float gate = (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                            ? (z / (1.0f + expf(-z)))
                            : (inv.ssm_norm_activation == GatedNormActivation::Sigmoid
                                   ? (1.0f / (1.0f + expf(-z))) : z);
                        const float out_val = (val * inv_rms) * g_eff * gate;
                        inv.attn_output[static_cast<std::size_t>(h) * 128u + tid] = out_val;
                        const unsigned blk = static_cast<unsigned>(h) * 4u + warp;
                        original_single_q8::publish(
                            out_val, true, norm_codes + (blk << 5), norm_scales + blk, nullptr, lane);
                    }
                }
                if (chunk + gdim < total_chunks)
                    __syncthreads();
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 7a: 2-heads/CTA GatedRMSNorm + SingleQ8 into L1-hot norm_codes/norm_scales
        //           (skipped completely when fused via head-atomic in Phase 6!)
        // ---------------------------------------------------------------------
        const unsigned n_v_u = static_cast<unsigned>(inv.n_v_heads);
        const unsigned blocks_z = z_n >> 5;
        if (!fuse_rec_gn)
        {
            const unsigned gn_ctas = (n_v_u + 1u) >> 1;
            if (bid < gn_ctas)
            {
                const unsigned half_cta = tid >> 7;
                const unsigned h_tid = tid & 127u;
                const unsigned h_warp = warp & 3u;
                const unsigned h = bid * 2u + half_cta;
                const bool valid_h = (h < n_v_u);
                float val = 0.0f;
                if (valid_h)
                {
                    val = __ldg(inv.attn_output + static_cast<std::size_t>(h) * 128u + h_tid);
                    float sq = val * val;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        sq += __shfl_xor_sync(0xffffffffu, sq, off);
                    if (lane == 0u) sh.gn.warp_sums[warp] = sq;
                }
                __syncthreads();
                if (valid_h)
                {
                    const unsigned wb = half_cta * 4u;
                    const float tot = ((sh.gn.warp_sums[wb + 0u] + sh.gn.warp_sums[wb + 1u]) +
                                       sh.gn.warp_sums[wb + 2u]) + sh.gn.warp_sums[wb + 3u];
                    const float inv_rms = rsqrtf(tot / 128.0f + inv.ssm_norm_eps);
                    const float g_eff = inv.ssm_norm_subtract_one
                        ? (1.0f + __ldg(inv.ssm_norm_gamma + h_tid))
                        : __ldg(inv.ssm_norm_gamma + h_tid);
                    const float z = __ldg(inv.z.output + static_cast<std::size_t>(h) * 128u + h_tid);
                    const float gate = (inv.ssm_norm_activation == GatedNormActivation::SiLU)
                        ? (z / (1.0f + expf(-z)))
                        : (inv.ssm_norm_activation == GatedNormActivation::Sigmoid
                               ? (1.0f / (1.0f + expf(-z))) : z);
                    const float out_val = (val * inv_rms) * g_eff * gate;
                    inv.attn_output[static_cast<std::size_t>(h) * 128u + h_tid] = out_val;
                    const unsigned blk = h * 4u + h_warp;
                    original_single_q8::publish(
                        out_val, true, norm_codes + (blk << 5), norm_scales + blk, nullptr, lane);
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 7b (FUSED): 8-col/CTA ssm_out with in-CTA SMEM ascending fold
        // (1 single wave = 256 CTAs @ H=2048, ZERO DRAM partials, ZERO grid.sync()!)
        // ---------------------------------------------------------------------
        {
            const unsigned out_kb = static_cast<unsigned>(inv.ssm_out.k_partitions);
            const unsigned out_bps = static_cast<unsigned>(inv.ssm_out.blocks_per_partition);
            const unsigned out_sub8 = H >> 3;
#pragma unroll 1
            for (unsigned tile = bid; tile < out_sub8; tile += gdim)
            {
                const unsigned col_base = tile << 3;
                if constexpr (OutCb == 19u)
                {
                    const auto *out_sc = static_cast<const uint16_t *>(inv.ssm_out.weights.scales);
                    const unsigned col_in_sub = lane >> 2;
                    const unsigned q_part = lane & 3u;
#pragma unroll 1
                    for (unsigned p = warp; p < out_kb; p += 8u)
                    {
                        const unsigned b0 = p * out_bps;
                        const unsigned b1 = min(blocks_z, b0 + out_bps);
                        const float sum = accQ8SubTile8CsL1(
                            inv.ssm_out.weights, out_sc, norm_codes, norm_scales, col_base, b0, b1, lane);
                        if (q_part == 0u)
                            sh.part8[p][col_in_sub] = sum;
                    }
                }
                else
                {
                    // Q5_K: 32 sub-groups x 8 cols -> 32 K-partitions in parallel per step!
                    const unsigned sg = tid >> 3;
                    const unsigned col_in_sub = tid & 7u;
#pragma unroll 1
                    for (unsigned p = sg; p < out_kb; p += 32u)
                    {
                        const unsigned b0 = p * out_bps;
                        const unsigned b1 = min(blocks_z, b0 + out_bps);
                        sh.part8[p][col_in_sub] = accQ5KColCsL1(
                            inv.ssm_out.weights, norm_codes, norm_scales, col_base + col_in_sub, b0, b1);
                    }
                }
                __syncthreads();
                if (tid < 8u)
                {
                    float acc = 0.0f;
                    unsigned p = 0u;
#pragma unroll 1
                    for (; p + 3u < out_kb; p += 4u)
                    {
                        const float v0 = sh.part8[p + 0u][tid];
                        const float v1 = sh.part8[p + 1u][tid];
                        const float v2 = sh.part8[p + 2u][tid];
                        const float v3 = sh.part8[p + 3u][tid];
                        acc = __fadd_rn(acc, v0);
                        acc = __fadd_rn(acc, v1);
                        acc = __fadd_rn(acc, v2);
                        acc = __fadd_rn(acc, v3);
                    }
                    for (; p < out_kb; ++p)
                        acc = __fadd_rn(acc, sh.part8[p][tid]);
                    inv.ssm_out.output[col_base + tid] = acc;
                }
                if (tile + gdim < out_sub8)
                    __syncthreads();
            }
        }
    }
} // namespace

const void *lookupVerifierGDNM1Q8Entry() noexcept
{
    return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNM1Kernel<19u, 19u, 19u>);
}

const void *lookupVerifierGDNM1Q5HC6Entry() noexcept
{
    return reinterpret_cast<const void *>(&cudaGroupedVerifierGDNM1Kernel<8u, 7u, 7u>);
}
} // namespace llaminar2::cuda::grouped_verifier_gdn::detail
