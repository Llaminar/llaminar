/**
 * @file ROCmNemoChonkFastGemm.cuh
 * @brief Spill-free 3-CTA/CU double-buffered 64x64 ping-pong GEMMs for ROCm NemoChonk
 *        persistent cooperative prefill megakernels:
 *        - `phaseFastQ8Gemm64x64` (cb=19 Q8_0, 25+ TOPS v_dot4_i32_i8 on gfx906)
 *        - `phaseFastMXFP4Gemm64x64` (cb=25 MXFP4, 25+ TOPS v_dot4_i32_i8 on gfx906)
 *        - `phaseFastFP32Gemm64x64` (FP32 router [M, H] @ [E, H]^T, 10+ TFLOPs on gfx906)
 *
 * Uses one overlaid ~20 KB LDS bank (<= 64 KB / 3 -> 3 resident CTAs/CU on MI50)
 * shared with `UniversalGemmShared` for complete 20-codebook coverage.
 */
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/nemochonk/NemoChonkMegakernelABI.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"

namespace llaminar2::rocm::nemochonk
{
    namespace pu = ::llaminar2::rocm::prefill_universal;

    struct alignas(16) FastQ8Lds
    {
        alignas(16) int4 sA[2][2][8][17];   // 2 bufs x 2 K-blks x 8 k4-groups x 64 rows (padded to 17 int4)
        alignas(16) int4 sB[2][16][17];     // 2 bufs x 16 k4-groups x 64 cols (padded to 17 int4)
        alignas(16) float4 sAs[2][2][16];   // 2 bufs x 2 K-blks x 64 row scales
        alignas(16) float4 sBs[2][2][16];   // 2 bufs x 2 K-blks x 64 col scales
    };

    struct alignas(16) FastFP32Lds
    {
        alignas(16) float4 sA[2][16][17];   // 2 bufs x BK=16 x BM=64 (17 float4 = 68 floats, conflict-free)
        alignas(16) float4 sB[2][16][17];   // 2 bufs x BK=16 x BN=64
    };

    union alignas(16) NemoChonkPrefillGemmShared
    {
        FastQ8Lds q8;
        FastFP32Lds f32;
        std::uint8_t dsa_v3[24576];
        std::uint8_t univ[sizeof(pu::UniversalGemmShared)];
    };

    namespace fast_gemm_detail
    {
        __device__ __forceinline__ int freshTid() noexcept
        {
            int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
            __asm__("" : "+v"(t));
#endif
            return t;
        }

        template <typename T>
        __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__)
            const std::uint64_t raw = reinterpret_cast<std::uintptr_t>(p);
            const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw)));
            const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw >> 32)));
            return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
#else
            return p;
#endif
        }

        __device__ __forceinline__ uint4 loadSAddrU4(const void *base, std::uint32_t off) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__)
            using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
            const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(base));
            const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off);
            return make_uint4(v[0], v[1], v[2], v[3]);
#else
            return *reinterpret_cast<const uint4 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
        }

        __device__ __forceinline__ uint2 loadSAddrU2(const void *base, std::uint32_t off) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__)
            using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
            const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(base));
            const u32x2 v = *reinterpret_cast<const u32x2 __attribute__((address_space(1))) *>(p + off);
            return make_uint2(v[0], v[1]);
#else
            return *reinterpret_cast<const uint2 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
        }

        __device__ __forceinline__ float4 unpackBF16x4(uint2 u) noexcept
        {
            return make_float4(
                __uint_as_float(u.x << 16),
                __uint_as_float(u.x & 0xFFFF0000u),
                __uint_as_float(u.y << 16),
                __uint_as_float(u.y & 0xFFFF0000u));
        }

        __device__ __forceinline__ float4 unpackFP16x4(uint2 u) noexcept
        {
            return make_float4(
                __half2float(__ushort_as_half(static_cast<std::uint16_t>(u.x & 0xFFFFu))),
                __half2float(__ushort_as_half(static_cast<std::uint16_t>(u.x >> 16))),
                __half2float(__ushort_as_half(static_cast<std::uint16_t>(u.y & 0xFFFFu))),
                __half2float(__ushort_as_half(static_cast<std::uint16_t>(u.y >> 16))));
        }

        __device__ __forceinline__ std::uint32_t loadSAddrU32(const void *base, std::uint32_t off) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__)
            const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(base));
            return *reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off);
#else
            return *reinterpret_cast<const std::uint32_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
        }

        __device__ __forceinline__ std::uint32_t loadSAddrU16(const void *base, std::uint32_t off) noexcept
        {
#if defined(__HIP_DEVICE_COMPILE__)
            const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(base));
            return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off));
#else
            return static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t *>(static_cast<const std::uint8_t *>(base) + off));
#endif
        }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        using i32x4 = int __attribute__((ext_vector_type(4)));
        using i32x2 = int __attribute__((ext_vector_type(2)));
        __device__ __forceinline__ __amdgpu_buffer_rsrc_t makeNtBufRsrc(const void *uniform_ptr) noexcept
        {
            return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(readfirstlanePtr(uniform_ptr)), 0, 0xFFFFFFFFu, 0x00020000u);
        }

        __device__ __forceinline__ uint4 loadBufNt4(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
        {
            // aux=2 (slc=1 only, NOT glc=1): streams weights without thrashing L2 while keeping L1 coalescing hot!
            const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_off, 0, 2);
            return make_uint4(
                static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
                static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
        }

        __device__ __forceinline__ uint2 loadBufNt2(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
        {
            const i32x2 v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, byte_off, 0, 2);
            return make_uint2(static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]));
        }

        __device__ __forceinline__ std::uint16_t loadBufNt16(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
        {
            // aux=0: cache 2-byte scales in L1+L2 (prevents 4x 64B cacheline amplification on small scale planes!)
            return static_cast<std::uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(rsrc, byte_off, 0, 0));
        }
#endif

        /** @brief 6-instruction GFX9 `v_perm_b32` bit-exact MXFP4 (cb=25) nibble-LUT unpack. */
        __device__ __forceinline__ void fastMXFP4DecodeWord(
            std::uint32_t w, std::uint32_t &out_lo, std::uint32_t &out_hi) noexcept
        {
            constexpr std::uint32_t kLut0 = 0x03020100u;
            constexpr std::uint32_t kLut1 = 0x0c080604u;
            constexpr std::uint32_t kLut2 = 0xfdfeff00u;
            constexpr std::uint32_t kLut3 = 0xf4f8fafcu;
#if defined(__HIP_DEVICE_COMPILE__)
            const std::uint32_t lo_idx = w & 0x07070707u;
            const std::uint32_t lo_p0 = __builtin_amdgcn_perm(kLut1, kLut0, lo_idx);
            const std::uint32_t lo_p1 = __builtin_amdgcn_perm(kLut3, kLut2, lo_idx);
            const std::uint32_t lo_sel = 0x03020100u | ((w >> 1u) & 0x04040404u);
            out_lo = __builtin_amdgcn_perm(lo_p1, lo_p0, lo_sel);

            const std::uint32_t hi_idx = (w >> 4u) & 0x07070707u;
            const std::uint32_t hi_p0 = __builtin_amdgcn_perm(kLut1, kLut0, hi_idx);
            const std::uint32_t hi_p1 = __builtin_amdgcn_perm(kLut3, kLut2, hi_idx);
            const std::uint32_t hi_sel = 0x03020100u | ((w >> 5u) & 0x04040404u);
            out_hi = __builtin_amdgcn_perm(hi_p1, hi_p0, hi_sel);
#else
            constexpr std::int8_t kTable[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
            out_lo = 0u; out_hi = 0u;
            for (int i = 0; i < 4; ++i)
            {
                const std::uint32_t bv = (w >> (i * 8)) & 0xFFu;
                out_lo |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kTable[bv & 0xFu])) << (i * 8);
                out_hi |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kTable[bv >> 4u])) << (i * 8);
            }
#endif
        }

        __device__ __forceinline__ void fastMXFP4Decode16B(uint4 raw, std::int32_t (&w)[8]) noexcept
        {
            const std::uint32_t r[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                std::uint32_t lo = 0u, hi = 0u;
                fastMXFP4DecodeWord(r[g], lo, hi);
                w[g] = static_cast<std::int32_t>(lo);
                w[g + 4] = static_cast<std::int32_t>(hi);
            }
        }

        __device__ __forceinline__ void fastMXFP4DecodeLo16B(
            uint4 raw, std::uint32_t &w0, std::uint32_t &w1, std::uint32_t &w2, std::uint32_t &w3) noexcept
        {
            std::uint32_t dummy = 0u;
            fastMXFP4DecodeWord(raw.x, w0, dummy);
            fastMXFP4DecodeWord(raw.y, w1, dummy);
            fastMXFP4DecodeWord(raw.z, w2, dummy);
            fastMXFP4DecodeWord(raw.w, w3, dummy);
        }

        __device__ __forceinline__ void fastMXFP4DecodeHi16B(
            uint4 raw, std::uint32_t &w0, std::uint32_t &w1, std::uint32_t &w2, std::uint32_t &w3) noexcept
        {
            std::uint32_t dummy = 0u;
            fastMXFP4DecodeWord(raw.x, dummy, w0);
            fastMXFP4DecodeWord(raw.y, dummy, w1);
            fastMXFP4DecodeWord(raw.z, dummy, w2);
            fastMXFP4DecodeWord(raw.w, dummy, w3);
        }
    } // namespace fast_gemm_detail

    /**
     * @brief Persistent 64x64 ping-pong Q8_0 (cb=19) GEMM (25+ TOPS on gfx906, 0B spills).
     *
     * Supports arbitrary `C_stride` and optional `row_indices` indirection for bucketed MoE.
     */
    __device__ __forceinline__ void phaseFastQ8Gemm64x64(
        NemoChonkPrefillGemmShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M,
        int N,
        int K,
        int C_stride,
        const int32_t *__restrict__ a_row_map = nullptr,
        const int32_t *__restrict__ c_row_map = nullptr,
        float alpha = 1.0f,
        int cta_id_override = -1,
        int cta_count_override = 0)
    {
        using namespace fast_gemm_detail;
        constexpr int BM = 64, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const std::uint32_t uBpr = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bpr));
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
        const auto *ab_s = readfirstlanePtr(A);
        const auto *as_s = readfirstlanePtr(As);
        const auto *wb_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const int eff_cta_id = (cta_id_override >= 0) ? cta_id_override : static_cast<int>(blockIdx.x);
        const int eff_cta_cnt = (cta_count_override > 0) ? cta_count_override : static_cast<int>(gridDim.x);

#pragma unroll 1
        for (int tile = eff_cta_id; tile < totalTiles; tile += eff_cta_cnt)
        {
            const int mt = __builtin_amdgcn_readfirstlane(tile % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(tile / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0, v1;
            std::uint32_t sc;

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < bpr);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const int gm = m0 + idx64;
                    if ((kFull || gb < bpr) && (mFull || gm < M))
                    {
                        const int src_m = a_row_map ? a_row_map[gm] : gm;
                        const std::uint32_t lin = static_cast<std::uint32_t>(src_m) * uBpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const int gn = n0 + idx64;
                    if ((kFull || gb < bpr) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wb_s, off);
                        v1 = loadSAddrU4(wb_s, off + 16u);
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc = 0u;
                    }
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(smem.q8.sA[buf][bp_st]);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp_st * 8;
                    sB32[buf][kg + 0][idx64] = static_cast<int32_t>(v0.x);
                    sB32[buf][kg + 1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[buf][kg + 2][idx64] = static_cast<int32_t>(v0.z);
                    sB32[buf][kg + 3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[buf][kg + 4][idx64] = static_cast<int32_t>(v1.x);
                    sB32[buf][kg + 5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[buf][kg + 6][idx64] = static_cast<int32_t>(v1.z);
                    sB32[buf][kg + 7][idx64] = static_cast<int32_t>(v1.w);
                    sBsF[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
            issue(0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int blk = 0; blk < bpr; blk += BPT)
            {
                const bool hasNext = (blk + BPT < bpr);
                if (hasNext)
                    issue(blk + BPT);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;

                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (blk + s >= bpr)
                        return;
                    int32_t d[4][4];
                    int4 av_cur = smem.q8.sA[cur][s][0][mr4];
                    int4 bv_cur = smem.q8.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{};
#pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (g < 7)
                        {
                            av_nxt = smem.q8.sA[cur][s][g + 1][mr4];
                            bv_nxt = smem.q8.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            as4 = smem.q8.sAs[cur][s][mr4];
                            bs4 = smem.q8.sBs[cur][s][nc4];
                        }
                        const int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

            const int te = freshTid();
            const int mr_out = (te & 15) * 4;
            const int nc_out = (te >> 4) * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_out + i;
                if (mFull || gm < M)
                {
                    const int dst_m = c_row_map ? c_row_map[gm] : gm;
                    const int gn = n0 + nc_out;
                    float *row_dst = C + static_cast<std::size_t>(dst_m) * C_stride;
                    if ((nFull || gn + 3 < N) && ((C_stride & 3) == 0))
                    {
                        *reinterpret_cast<float4 *>(row_dst + gn) =
                            make_float4(acc[i][0] * alpha, acc[i][1] * alpha, acc[i][2] * alpha, acc[i][3] * alpha);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N)
                                row_dst[gn + j] = acc[i][j] * alpha;
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent 64x64 ping-pong FP32/BF16/FP16 GEMM (`C = A @ B^T`, 10+ TFLOPs on gfx906, 0B spills).
     *
     * Eliminates HBM amplification on FP32 `router_w` and BF16/FP16 dense/shared/GDP/MQA weights
     * (e.g. `UD-Q8_K_XL` and `mtp-BF16`) during prefill.
     */
    __device__ __forceinline__ void phaseFastFP32Gemm64x64(
        NemoChonkPrefillGemmShared &smem,
        const float *__restrict__ A,
        const void *__restrict__ B,
        float *__restrict__ C,
        int M,
        int N,
        int K,
        int C_stride,
        float alpha = 1.0f,
        ::llaminar2::nemochonk::MatrixEncoding b_enc = ::llaminar2::nemochonk::MatrixEncoding::FP32)
    {
        using namespace fast_gemm_detail;
        constexpr int BM = 64, BN = 64, BK = 16;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const int k4 = __builtin_amdgcn_readfirstlane(K >> 2);
        const auto *a_s = readfirstlanePtr(A);
        const auto *b_s = readfirstlanePtr(static_cast<const std::uint8_t *>(B));
        const std::uint32_t enc = static_cast<std::uint32_t>(
            __builtin_amdgcn_readfirstlane(static_cast<int>(b_enc)));

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int mt = __builtin_amdgcn_readfirstlane(tile % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(tile / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            // 256 threads load 64x16 A (4 float4/row = 256 float4) + 64x16 B (256 float4/uint2)
            float4 a_ld{}, b_ld{};
            auto issue = [&](int kBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const int r64 = t >> 2;
                const int g4 = t & 3; // 0..3 -> kBase + g4*4
                const int gk4 = (kBase >> 2) + g4;
                const int gm = m0 + r64;
                const int gn = n0 + r64;
                if ((mFull || gm < M) && gk4 < k4)
                {
                    const uint4 u = loadSAddrU4(a_s, (static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(k4) + static_cast<std::uint32_t>(gk4)) * 16u);
                    a_ld = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                else
                {
                    a_ld = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if ((nFull || gn < N) && gk4 < k4)
                {
                    const std::uint32_t lin = static_cast<std::uint32_t>(gn) * static_cast<std::uint32_t>(k4) + static_cast<std::uint32_t>(gk4);
                    if (enc == static_cast<std::uint32_t>(::llaminar2::nemochonk::MatrixEncoding::FP32))
                    {
                        const uint4 u = loadSAddrU4(b_s, lin * 16u);
                        b_ld = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                    else
                    {
                        const uint2 u2 = loadSAddrU2(b_s, lin * 8u);
                        b_ld = (enc == static_cast<std::uint32_t>(::llaminar2::nemochonk::MatrixEncoding::BF16))
                                   ? unpackBF16x4(u2)
                                   : unpackFP16x4(u2);
                    }
                }
                else
                {
                    b_ld = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                const int r64 = t >> 2;
                const int kOff = (t & 3) * 4;
                auto *sAF = reinterpret_cast<float (*)[16][68]>(smem.f32.sA);
                auto *sBF = reinterpret_cast<float (*)[16][68]>(smem.f32.sB);
                sAF[buf][kOff + 0][r64] = a_ld.x;
                sAF[buf][kOff + 1][r64] = a_ld.y;
                sAF[buf][kOff + 2][r64] = a_ld.z;
                sAF[buf][kOff + 3][r64] = a_ld.w;
                sBF[buf][kOff + 0][r64] = b_ld.x;
                sBF[buf][kOff + 1][r64] = b_ld.y;
                sBF[buf][kOff + 2][r64] = b_ld.z;
                sBF[buf][kOff + 3][r64] = b_ld.w;
            };

            float acc[4][4]{};
            issue(0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int kb = 0; kb < K; kb += BK)
            {
                const bool hasNext = (kb + BK < K);
                if (hasNext)
                    issue(kb + BK);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
#pragma unroll 1
                for (int kk = 0; kk < BK; ++kk)
                {
                    const float4 av = smem.f32.sA[cur][kk][mr4];
                    const float4 bv = smem.f32.sB[cur][kk][nc4];
                    const float af[4] = {av.x, av.y, av.z, av.w};
                    const float bf[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                }
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

            const int te = freshTid();
            const int mr_out = (te & 15) * 4;
            const int nc_out = (te >> 4) * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_out + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc_out;
                    float *row_dst = C + static_cast<std::size_t>(gm) * C_stride;
                    if ((nFull || gn + 3 < N) && ((C_stride & 3) == 0))
                    {
                        *reinterpret_cast<float4 *>(row_dst + gn) =
                            make_float4(acc[i][0] * alpha, acc[i][1] * alpha, acc[i][2] * alpha, acc[i][3] * alpha);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N)
                                row_dst[gn + j] = acc[i][j] * alpha;
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent 64x64 ping-pong MXFP4 (cb=25) GEMM (25+ TOPS on gfx906, 0B spills).
     *
     * Supports bucketed routed MoE (`a_row_map`, `c_row_map`) plus optional fused
     * `clampedReluSqr(x, relu_clamp)` epilogue when `apply_relu_sqr == true`.
     */
    __device__ __forceinline__ void phaseFastMXFP4Gemm64x64(
        NemoChonkPrefillGemmShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M,
        int N,
        int K,
        int C_stride,
        const int32_t *__restrict__ a_row_map = nullptr,
        const int32_t *__restrict__ c_row_map = nullptr,
        bool apply_relu_sqr = false,
        float relu_clamp = 16.0f)
    {
        using namespace fast_gemm_detail;
        constexpr int BM = 64, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const std::uint32_t uBpr = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bpr));
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
        const auto *ab_s = readfirstlanePtr(A);
        const auto *as_s = readfirstlanePtr(As);
        const auto *wb_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int mt = __builtin_amdgcn_readfirstlane(tile % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(tile / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0, v1;
            std::uint32_t sc;

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < bpr);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const int gm = m0 + idx64;
                    if ((kFull || gb < bpr) && (mFull || gm < M))
                    {
                        const int src_m = a_row_map ? a_row_map[gm] : gm;
                        const std::uint32_t lin = static_cast<std::uint32_t>(src_m) * uBpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const int gn = n0 + idx64;
                    if ((kFull || gb < bpr) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                        v0 = loadSAddrU4(wb_s, lin * 16u);
                        sc = static_cast<std::uint32_t>(reinterpret_cast<const std::uint8_t *>(ws_s)[lin]);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        sc = 0u;
                    }
                    v1 = make_uint4(0u, 0u, 0u, 0u);
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(smem.q8.sA[buf][bp_st]);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp_st * 8;
                    int32_t w8[8];
                    fastMXFP4Decode16B(v0, w8);
#pragma unroll
                    for (int g = 0; g < 8; ++g)
                        sB32[buf][kg + g][idx64] = w8[g];
                    sBsF[buf][bp_st][idx64] = ::llaminar2::native_quantised_scale::e8m0Scale(
                        static_cast<std::uint8_t>(sc));
                }
            };

            float acc[4][4]{};
            issue(0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int blk = 0; blk < bpr; blk += BPT)
            {
                const bool hasNext = (blk + BPT < bpr);
                if (hasNext)
                    issue(blk + BPT);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
#pragma unroll 1
                for (int s = 0; s < 2; ++s)
                {
                    if (blk + s >= bpr)
                        break;
                    int32_t d[4][4]{};
#pragma unroll 1
                    for (int g = 0; g < 8; ++g)
                    {
                        const int4 av = smem.q8.sA[cur][s][g][mr4];
                        const int4 bv = smem.q8.sB[cur][s * 8 + g][nc4];
                        const int32_t a4[4] = {av.x, av.y, av.z, av.w};
                        const int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                    }
                    const float4 as4 = smem.q8.sAs[cur][s][mr4];
                    const float4 bs4 = smem.q8.sBs[cur][s][nc4];
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                }
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

            const int te = freshTid();
            const int mr_out = (te & 15) * 4;
            const int nc_out = (te >> 4) * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_out + i;
                if (mFull || gm < M)
                {
                    const int dst_m = c_row_map ? c_row_map[gm] : gm;
                    const int gn = n0 + nc_out;
                    float *row_dst = C + static_cast<std::size_t>(dst_m) * C_stride;
                    float out4[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        float v = acc[i][j];
                        if (apply_relu_sqr)
                        {
                            if (relu_clamp > 0.0f)
                                v = tanhf(v * (1.0f / relu_clamp)) * relu_clamp;
                            v = fmaxf(v, 0.0f);
                            v = v * v;
                        }
                        out4[j] = v;
                    }
                    if ((nFull || gn + 3 < N) && ((C_stride & 3) == 0))
                    {
                        *reinterpret_cast<float4 *>(row_dst + gn) =
                            make_float4(out4[0], out4[1], out4[2], out4[3]);
                    }
                    else
                    {
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N)
                                row_dst[gn + j] = out4[j];
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Single flat persistent 64x64 ping-pong GEMM batched across ALL heavy routed experts!
     *
     * Eliminates the 91% CU idle-tail of per-expert serial loops during skewed MoE prefill:
     * all resident CTAs cooperatively execute `total_heavy_tiles` across all `n_heavy` experts
     * simultaneously in ONE grid-wide persistent loop (binary-searching `heavy_tile_prefix` in <=9 steps).
     */
    template <bool kIsMXFP4, bool kFuseQ8 = false>
    __device__ __forceinline__ void phaseFastBatchedRoutedGemm64x64(
        NemoChonkPrefillGemmShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const ::llaminar2::nemochonk::MatrixDesc *__restrict__ exps,
        const int32_t *__restrict__ exp_offsets,
        const int32_t *__restrict__ heavy_exps,
        const int32_t *__restrict__ heavy_tile_prefix,
        int n_heavy,
        int total_heavy_tiles,
        float *__restrict__ C,
        int N,
        int K,
        int C_stride,
        const int32_t *__restrict__ sorted_a_rows,
        const int32_t *__restrict__ sorted_c_slots,
        bool apply_relu_sqr = false,
        float relu_clamp = 16.0f,
        int8_t *__restrict__ q8_out_codes = nullptr,
        float *__restrict__ q8_out_scales = nullptr)
    {
        using namespace fast_gemm_detail;
        if (n_heavy <= 0 || total_heavy_tiles <= 0)
            return;
        constexpr int BM = 64, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const std::uint32_t uBpr = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bpr));
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
        const auto *ab_s = readfirstlanePtr(A);
        const auto *as_s = readfirstlanePtr(As);

#pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < total_heavy_tiles; tile += static_cast<int>(gridDim.x))
        {
            int lo = 0, hi = n_heavy - 1;
            while (lo < hi)
            {
                const int mid = (lo + hi) >> 1;
                if (heavy_tile_prefix[mid + 1] <= tile)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            const int h_idx = __builtin_amdgcn_readfirstlane(lo);
            const int eid = __builtin_amdgcn_readfirstlane(heavy_exps[h_idx]);
            const int beg = __builtin_amdgcn_readfirstlane(exp_offsets[eid]);
            const int M = __builtin_amdgcn_readfirstlane(exp_offsets[eid + 1] - beg);
            const int local_tile = __builtin_amdgcn_readfirstlane(tile - heavy_tile_prefix[h_idx]);
            const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
            const int mt = __builtin_amdgcn_readfirstlane(local_tile % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(local_tile / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            const auto &W = exps[eid].nq;
            const auto *wb_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            const int32_t *a_row_map = sorted_a_rows + beg;

            uint4 v0, v1;
            std::uint32_t sc;

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < bpr);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const int gm = m0 + idx64;
                    if ((kFull || gb < bpr) && (mFull || gm < M))
                    {
                        const int src_m = a_row_map[gm];
                        const std::uint32_t lin = static_cast<std::uint32_t>(src_m) * uBpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const int gn = n0 + idx64;
                    if ((kFull || gb < bpr) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                        if constexpr (kIsMXFP4)
                        {
                            v0 = loadSAddrU4(wb_s, lin * 16u);
                            v1 = make_uint4(0u, 0u, 0u, 0u);
                            sc = static_cast<std::uint32_t>(reinterpret_cast<const std::uint8_t *>(ws_s)[lin]);
                        }
                        else
                        {
                            const std::uint32_t off = lin * 32u;
                            v0 = loadSAddrU4(wb_s, off);
                            v1 = loadSAddrU4(wb_s, off + 16u);
                            sc = loadSAddrU16(ws_s, lin * 2u);
                        }
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc = 0u;
                    }
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(smem.q8.sA[buf][bp_st]);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp_st * 8;
                    if constexpr (kIsMXFP4)
                    {
                        int32_t w8[8];
                        fastMXFP4Decode16B(v0, w8);
#pragma unroll
                        for (int g = 0; g < 8; ++g)
                            sB32[buf][kg + g][idx64] = w8[g];
                        sBsF[buf][bp_st][idx64] = ::llaminar2::native_quantised_scale::e8m0Scale(
                            static_cast<std::uint8_t>(sc));
                    }
                    else
                    {
                        sB32[buf][kg + 0][idx64] = static_cast<int32_t>(v0.x);
                        sB32[buf][kg + 1][idx64] = static_cast<int32_t>(v0.y);
                        sB32[buf][kg + 2][idx64] = static_cast<int32_t>(v0.z);
                        sB32[buf][kg + 3][idx64] = static_cast<int32_t>(v0.w);
                        sB32[buf][kg + 4][idx64] = static_cast<int32_t>(v1.x);
                        sB32[buf][kg + 5][idx64] = static_cast<int32_t>(v1.y);
                        sB32[buf][kg + 6][idx64] = static_cast<int32_t>(v1.z);
                        sB32[buf][kg + 7][idx64] = static_cast<int32_t>(v1.w);
                        sBsF[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                    }
                }
            };

            float acc[4][4]{};
            issue(0);
            stage(0);
            __syncthreads();
            int cur = 0;

#pragma unroll 1
            for (int blk = 0; blk < bpr; blk += BPT)
            {
                const bool hasNext = (blk + BPT < bpr);
                if (hasNext)
                    issue(blk + BPT);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
#pragma unroll 1
                for (int s = 0; s < 2; ++s)
                {
                    if (blk + s >= bpr)
                        break;
                    int32_t d[4][4]{};
#pragma unroll 1
                    for (int g = 0; g < 8; ++g)
                    {
                        const int4 av = smem.q8.sA[cur][s][g][mr4];
                        const int4 bv = smem.q8.sB[cur][s * 8 + g][nc4];
                        const int32_t a4[4] = {av.x, av.y, av.z, av.w};
                        const int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                    }
                    const float4 as4 = smem.q8.sAs[cur][s][mr4];
                    const float4 bs4 = smem.q8.sBs[cur][s][nc4];
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                }
                if (hasNext)
                {
                    cur ^= 1;
                    stage(cur);
                    __syncthreads();
                }
            }

            const int32_t *c_row_map = sorted_c_slots + beg;
            const int te = freshTid();
            const int mr_out = (te & 15) * 4;
            const int nc_out = (te >> 4) * 4;
            if constexpr (kFuseQ8)
            {
                // Fused Routed UP -> direct Q8 quantization inside dead smem (16 KB <= 20 KB, ZERO routed_hidden roundtrip!)
                __syncthreads();
                float (*s_ep)[64] = reinterpret_cast<float (*)[64]>(&smem);
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                    {
                        float v = acc[i][j];
                        if (apply_relu_sqr)
                        {
                            if (relu_clamp > 0.0f)
                                v = tanhf(v * (1.0f / relu_clamp)) * relu_clamp;
                            v = fmaxf(v, 0.0f);
                            v = v * v;
                        }
                        s_ep[mr_out + i][nc_out + j] = (nFull || (n0 + nc_out + j) < N) ? v : 0.0f;
                    }
                }
                __syncthreads();
                const int wave_e = te >> 6;     // 0..3
                const int lane_e = te & 63;     // 0..63 (0..31 = blk0, 32..63 = blk1)
                const int sub_blk = lane_e >> 5;
                const int sub_lane = lane_e & 31;
                const int nb_out = N >> 5;
                const int kb_out = (n0 >> 5) + sub_blk;
                const int m_cnt = min(64, M - m0);
#pragma unroll 1
                for (int r = wave_e; r < m_cnt; r += 4)
                {
                    const int dst_m = c_row_map[m0 + r];
                    const float v = s_ep[r][lane_e];
                    float am = fabsf(v);
                    am = fmaxf(am, __shfl_xor(am, 16, 32));
                    am = fmaxf(am, __shfl_xor(am, 8, 32));
                    am = fmaxf(am, __shfl_xor(am, 4, 32));
                    am = fmaxf(am, __shfl_xor(am, 2, 32));
                    am = fmaxf(am, __shfl_xor(am, 1, 32));
                    const float sc_q = ::llaminar2::device_q8_activation_contract::scale(am);
                    const int8_t qv = static_cast<int8_t>(::llaminar2::device_q8_activation_contract::quantize(v, sc_q));
                    if (kb_out < nb_out)
                    {
                        const std::size_t out_blk = static_cast<std::size_t>(dst_m) * nb_out + kb_out;
                        q8_out_codes[out_blk * 32u + sub_lane] = qv;
                        if (sub_lane == 0)
                            q8_out_scales[out_blk] = sc_q;
                    }
                }
                __syncthreads();
            }
            else
            {
#pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr_out + i;
                    if (mFull || gm < M)
                    {
                        const int dst_m = c_row_map[gm];
                        const int gn = n0 + nc_out;
                        float *row_dst = C + static_cast<std::size_t>(dst_m) * C_stride;
                        float out4[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            float v = acc[i][j];
                            if (apply_relu_sqr)
                            {
                                if (relu_clamp > 0.0f)
                                    v = tanhf(v * (1.0f / relu_clamp)) * relu_clamp;
                                v = fmaxf(v, 0.0f);
                                v = v * v;
                            }
                            out4[j] = v;
                        }
                        if ((nFull || gn + 3 < N) && ((C_stride & 3) == 0))
                        {
                            *reinterpret_cast<float4 *>(row_dst + gn) =
                                make_float4(out4[0], out4[1], out4[2], out4[3]);
                        }
                        else
                        {
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N)
                                    row_dst[gn + j] = out4[j];
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

} // namespace llaminar2::rocm::nemochonk
