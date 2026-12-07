/**
 * @file ROCmRetainedPrefillFastDense.cuh
 * @brief Spill-free 3-CTA/CU double-buffered ping-pong Q5_K/Q5_1 (7), Q4_K/Q4_1 (5),
 *        and IQ4_NL (4) dense GEMMs for ROCm persistent prefill megakernels (GDN, QSA, HCFFN).
 *
 * Mirrors ROCmRetainedPrefillFastQ6K.cuh with exact 64x64 BPT=2 (M > 128) and
 * 32x64 K2 (M <= 128) bank-conflict-free LDS-staged int4/v_dot4 tile geometry,
 * decoding weights once per 64/32 rows and computing activation block sums once
 * during A staging (for SingleAsym Q5_K/Q4_K).
 *
 * Supports both SuperblockCoded (12-bit packed code plane with arbitrary code
 * bit shift + 32-bit superblock d|dmin plane with arbitrary phase 0..7) and
 * PerBlockPlanes layouts with 0B register spills on gfx906 and gfx1100.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "tensors/NativeQuantisedScalePlane.h"

namespace llaminar2::rocm::prefill_fast_dense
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

    __device__ __forceinline__ uint4 loadSAddrU4Align4(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32x4_a4 = std::uint32_t __attribute__((ext_vector_type(4), aligned(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4_a4 v = *reinterpret_cast<const u32x4_a4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        uint4 v{};
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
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

    __device__ __forceinline__ std::uint32_t loadSAddrU32Unaligned(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32_u = std::uint32_t __attribute__((aligned(1)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const u32_u __attribute__((address_space(1))) *>(p + off);
#else
        std::uint32_t v = 0u;
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint16_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    struct DenseSlcBufferView { __amdgpu_buffer_rsrc_t rsrc; };
    using DenseSlcRawU4 = std::uint32_t __attribute__((ext_vector_type(4)));
    __device__ __forceinline__ DenseSlcBufferView makeDenseSlcBufferView(const void *base) noexcept
    {
        const auto bits = reinterpret_cast<std::uintptr_t>(base);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
        void *uniform_base = reinterpret_cast<void *>((static_cast<std::uintptr_t>(hi) << 32) | static_cast<std::uintptr_t>(lo));
        return {__builtin_amdgcn_make_buffer_rsrc(uniform_base, 0, 0x7FFFFFFFu, 0x00020000u)};
    }
    __device__ __forceinline__ uint4 denseSlcLoadU4(DenseSlcBufferView v, std::uint32_t voff) noexcept
    {
        const DenseSlcRawU4 r = __builtin_amdgcn_raw_buffer_load_b128(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
        return make_uint4(r[0], r[1], r[2], r[3]);
    }
    __device__ __forceinline__ std::uint32_t denseSlcLoadU32(DenseSlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b32(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
    }
#endif

    __device__ __forceinline__ std::uint8_t loadUniformMetadataLayout(
        const DeviceNativeQuantisedMatrixDesc &W) noexcept
    {
        static_assert((offsetof(DeviceNativeQuantisedMatrixDesc, source_codebook_id) % 4u) == 0u);
        static_assert(offsetof(DeviceNativeQuantisedMatrixDesc, metadata_layout) ==
                      offsetof(DeviceNativeQuantisedMatrixDesc, source_codebook_id) + 3u);
        std::uint32_t w = 0u;
        std::memcpy(&w, &W.source_codebook_id, sizeof(w));
        return static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(w)) >> 24u);
    }

    __device__ __forceinline__ void decodeIQ4NLWord(
        std::uint32_t w, std::uint32_t &out_lo, std::uint32_t &out_hi) noexcept
    {
        constexpr std::uint32_t kLut0 = 0xbfad9881u;
        constexpr std::uint32_t kLut1 = 0xf6eaddcfu;
        constexpr std::uint32_t kLut2 = 0x26190d01u;
        constexpr std::uint32_t kLut3 = 0x71594535u;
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
        constexpr std::int8_t kLut[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        out_lo = 0u;
        out_hi = 0u;
        for (int b = 0; b < 4; ++b)
        {
            const std::uint8_t byte = static_cast<std::uint8_t>(w >> (b * 8));
            out_lo |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kLut[byte & 0xFu])) << (b * 8);
            out_hi |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kLut[byte >> 4u])) << (b * 8);
        }
#endif
    }

    template <int CB>
    __device__ __forceinline__ void unpackDenseBlock(
        uint4 v0, std::uint32_t qh_word, std::int32_t out[8]) noexcept
    {
        static_assert(CB == 4 || CB == 5 || CB == 7);
        const std::uint32_t r[4] = {v0.x, v0.y, v0.z, v0.w};
        if constexpr (CB == 5)
        {
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                out[g] = static_cast<std::int32_t>(r[g] & 0x0F0F0F0Fu);
                out[g + 4] = static_cast<std::int32_t>((r[g] >> 4u) & 0x0F0F0F0Fu);
            }
        }
        else if constexpr (CB == 7)
        {
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t lo = r[g] & 0x0F0F0F0Fu;
                const std::uint32_t hi = (r[g] >> 4u) & 0x0F0F0F0Fu;
                const std::uint32_t h_lo = (qh_word >> (g * 4)) & 0xFu;
                const std::uint32_t h_hi = (qh_word >> (g * 4 + 16)) & 0xFu;
#if defined(__GFX9__)
                std::uint32_t m_lo, m_hi;
                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_lo) : "s"(0x00204081u), "v"(h_lo));
                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_hi) : "s"(0x00204081u), "v"(h_hi));
                out[g] = static_cast<std::int32_t>(lo | ((m_lo & 0x01010101u) << 4u));
                out[g + 4] = static_cast<std::int32_t>(hi | ((m_hi & 0x01010101u) << 4u));
#else
                out[g] = static_cast<std::int32_t>(lo | ((h_lo * 0x02040810u) & 0x10101010u));
                out[g + 4] = static_cast<std::int32_t>(hi | ((h_hi * 0x02040810u) & 0x10101010u));
#endif
            }
        }
        else
        {
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                std::uint32_t lo = 0u, hi = 0u;
                decodeIQ4NLWord(r[g], lo, hi);
                out[g] = static_cast<std::int32_t>(lo);
                out[g + 4] = static_cast<std::int32_t>(hi);
            }
        }
    }

    /** @brief Exact 20,992 B <= 21,504 B LDS overlay for 64x64 BPT=2 Q5_K/Q4_K/IQ4_NL GEMM (3 CTAs/CU on gfx906!). */
    struct alignas(16) DenseGemm64x64Shared
    {
        struct SlotA
        {
            alignas(16) int4 rows[8][16];
            alignas(16) int4 pad[4];
        };
        SlotA sA[2][2];                    // 8,448 B
        alignas(16) int4 sB[2][16][16];    // 8,192 B
        alignas(16) float4 sAs[2][2][20];  // 1,280 B
        alignas(16) float4 sAsum[2][2][16];// 1,024 B (sum of 32 int8 activations, computed once during A stage)
        alignas(16) float4 sBs[2][2][16];  // 1,024 B
        alignas(16) float4 sBm[2][2][16];  // 1,024 B
    };
    static_assert(sizeof(DenseGemm64x64Shared) == 20992u && sizeof(DenseGemm64x64Shared) <= 21504u,
                  "DenseGemm64x64Shared must stay <= 21,504 B for 3 CTAs/CU on gfx906");

    /** @brief Exact 15,872 B <= 16,384 B LDS overlay for 32x64 K2 Q5_K/Q4_K/IQ4_NL GEMM (fits 4 CTAs/CU LDS!). */
    struct alignas(16) DenseGemm32x64K2Shared
    {
        alignas(16) int4 sA[2][2][8][9];   // 4,608 B
        alignas(16) int4 sB[2][2][8][16];  // 8,192 B
        alignas(16) float sAs[2][2][32];   //   512 B
        alignas(16) float sAsum[2][2][32]; //   512 B
        alignas(16) float sBs[2][2][64];   // 1,024 B
        alignas(16) float sBm[2][2][64];   // 1,024 B
    };
    static_assert(sizeof(DenseGemm32x64K2Shared) == 15872u && sizeof(DenseGemm32x64K2Shared) <= 16384u,
                  "DenseGemm32x64K2Shared must stay <= 16,384 B");

    /**
     * @brief Persistent double-buffered 64x64 BPT=2 dense GEMM for Q5_K(7), Q4_K(5), or IQ4_NL(4).
     */
    template <int CB, bool SplitQGate = false>
    __device__ __forceinline__ void phaseFastDenseGemm64x64(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride)
    {
        static_assert(CB == 4 || CB == 5 || CB == 7);
        constexpr bool kAsym = (CB == 5 || CB == 7);
        auto &sm = *reinterpret_cast<DenseGemm64x64Shared *>(raw_smem);
        constexpr int BM = 64, BN = 64;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned kBlocks = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + BM - 1u) >> 6);
        const unsigned sk = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(split_k));
        const unsigned qCols = (SplitQGate || dst_gate != nullptr) ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;

        const auto *ap_s = readfirstlanePtr(a_q8);
        const auto *as_s = readfirstlanePtr(a_scales);
        const auto *wp_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const auto *wm_s = readfirstlanePtr(W.mins);
        const std::uint8_t layout = loadUniformMetadataLayout(W);
        const bool coded = kAsym && (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                                     ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
        const std::uint32_t code_bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);

        #pragma unroll 1
        for (int gtile = static_cast<int>(blockIdx.x); gtile < tile_end; gtile += static_cast<int>(gridDim.x))
        {
            if (gtile < tile_begin) continue;
            const unsigned tile = static_cast<unsigned>(gtile - tile_begin);
            const unsigned sk_id = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile % sk) : 0u);
            const unsigned mn = __builtin_amdgcn_readfirstlane(sk > 1u ? (tile / sk) : tile);
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((mn % mTiles) * BM);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((mn / mTiles) * BN);
            const unsigned kBegin = __builtin_amdgcn_readfirstlane((kBlocks * sk_id) / sk);
            const unsigned kEnd   = __builtin_amdgcn_readfirstlane((kBlocks * (sk_id + 1u)) / sk);
            if (kBegin >= kEnd) continue;
            const bool mFull = (rowBase + BM <= uM);
            const bool nFull = (colBase + BN <= nCols);

            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc_or_sb = 0u; // t < 128: FP32 A scale; t >= 128: cached SB word (d16 | dmin16<<16)

            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                const bool kFull = __builtin_amdgcn_readfirstlane((blkBase + 1u < kEnd) ? 1 : 0) != 0;
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    if (__builtin_expect(kFull && mFull, 1))
                    {
                        const std::uint32_t ab = gm * kBlocks + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = loadSAddrU4(ap_s, aoff);
                        v1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = loadSAddrU32(as_s, ab * 4u);
                    }
                    else if (gb < kEnd && gm < uM)
                    {
                        const std::uint32_t ab = gm * kBlocks + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = loadSAddrU4(ap_s, aoff);
                        v1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc_or_sb = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    auto loadW = [&]() __attribute__((always_inline)) {
                        const std::uint32_t wb = gb * nCols + gn;
                        std::uint32_t qh_w = 0u, ws_w = 0u, wm_w = 0u;
                        if constexpr (CB == 7)
                        {
                            const std::uint32_t woff = (wb << 4u) + (wb << 2u);
                            v0 = loadSAddrU4Align4(wp_s, woff);
                            qh_w = loadSAddrU32(wp_s, woff + 16u);
                        }
                        else
                        {
                            v0 = loadSAddrU4(wp_s, wb * 16u);
                        }
                        if constexpr (kAsym)
                        {
                            if (coded)
                            {
                                const std::uint32_t bit_off = code_bshift + wb * 12u;
                                ws_w = loadSAddrU32Unaligned(ws_s, bit_off >> 3u);
                                const bool load_sb = (blkBase == kBegin) || (((gb + sb_phase) & 7u) < 2u);
                                if (load_sb)
                                {
                                    const std::uint32_t cur_sb = (gb + sb_phase) >> 3u;
                                    wm_w = loadSAddrU32(wm_s, (cur_sb * nCols + gn) * 4u);
                                }
                            }
                            else
                            {
                                ws_w = loadSAddrU16(ws_s, wb * 2u);
                                wm_w = loadSAddrU16(wm_s, wb * 2u);
                            }
                        }
                        else
                        {
                            ws_w = loadSAddrU16(ws_s, wb * 2u);
                        }
                        v1 = make_uint4(qh_w, ws_w, wm_w, 1u);
                    };
                    if (__builtin_expect(kFull && nFull, 1))
                        loadW();
                    else if (gb < kEnd && gn < nCols)
                        loadW();
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            auto stage = [&](int buf, unsigned blkBase) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                auto *sB32 = reinterpret_cast<std::int32_t (*)[16][64]>(sm.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(sm.sAs);
                auto *sAsumF = reinterpret_cast<float (*)[2][64]>(sm.sAsum);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(sm.sBs);
                auto *sBmF = reinterpret_cast<float (*)[2][64]>(sm.sBm);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[64]>(sm.sA[buf][bp].rows);
                    sA32[0][idx64] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<std::int32_t>(v1.w);
                    sAsF[buf][bp][idx64] = __uint_as_float(sc_or_sb);
                    if constexpr (kAsym)
                    {
                        constexpr std::int32_t ones = 0x01010101;
                        std::int32_t asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.x), ones, 0);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.w), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.x), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.w), ones, asum);
                        sAsumF[buf][bp][idx64] = static_cast<float>(asum);
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * 8;
                    const bool valid_w = (v1.w != 0u);
                    if constexpr (kAsym)
                    {
                        if (valid_w)
                        {
                            if (coded)
                            {
                                const unsigned gb = blkBase + static_cast<unsigned>(bp);
                                const unsigned gn = colBase + static_cast<unsigned>(idx64);
                                const std::uint32_t wb = gb * nCols + gn;
                                const bool load_sb = (blkBase == kBegin) || (((gb + sb_phase) & 7u) < 2u);
                                if (load_sb) sc_or_sb = v1.z;
                                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb & 0xFFFFu)));
                                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb >> 16u)));
                                const std::uint32_t shift = (code_bshift + wb * 12u) & 7u;
                                const std::uint32_t code = (v1.y >> shift) & 0xFFFu;
                                sBsF[buf][bp][idx64] = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                                sBmF[buf][bp][idx64] = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                            }
                            else
                            {
                                sBsF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)));
                                sBmF[buf][bp][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.z & 0xFFFFu)));
                            }
                        }
                        else
                        {
                            sBsF[buf][bp][idx64] = 0.0f;
                            sBmF[buf][bp][idx64] = 0.0f;
                        }
                    }
                    else
                    {
                        sBsF[buf][bp][idx64] = valid_w
                            ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)))
                            : 0.0f;
                    }
                    std::int32_t w[8];
                    unpackDenseBlock<CB>(v0, v1.x, w);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                        sB32[buf][kg + g][idx64] = w[g];
                }
            };

            float acc[4][4]{};
            issue(kBegin);
            stage(0, kBegin);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (unsigned gb = kBegin; gb < kEnd; gb += 2u)
            {
                const bool hasNext = (gb + 2u < kEnd);
                if (hasNext) issue(gb + 2u);
                const int tc = freshTid();
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (gb + static_cast<unsigned>(s) >= kEnd) return;
#if defined(__GFX9__)
                    int4 av = sm.sA[cur][s].rows[0][mr4];
                    int4 bv = sm.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{}, bm4{}, asum4{};
                    std::int32_t d[4][4];
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 an{}, bn{};
                        if (g < 7)
                        {
                            an = sm.sA[cur][s].rows[g + 1][mr4];
                            bn = sm.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            bs4 = sm.sBs[cur][s][nc4];
                            as4 = sm.sAs[cur][s][mr4];
                            if constexpr (kAsym)
                            {
                                bm4 = sm.sBm[cur][s][nc4];
                                asum4 = sm.sAsum[cur][s][mr4];
                            }
                        }
                        const std::int32_t a4[4] = {av.x, av.y, av.z, av.w};
                        const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av = an;
                        bv = bn;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    if constexpr (kAsym)
                    {
                        const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                        const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i], fmaf(bf[j], static_cast<float>(d[i][j]), mf[j] * sf[i]), acc[i][j]);
                    }
                    else
                    {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
#else
                    const float4 as4 = sm.sAs[cur][s][mr4];
                    const float4 bs4 = sm.sBs[cur][s][nc4];
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    float4 bm4{}, asum4{};
                    if constexpr (kAsym)
                    {
                        bm4 = sm.sBm[cur][s][nc4];
                        asum4 = sm.sAsum[cur][s][mr4];
                    }
                    const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                    const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t d[2][4];
                        #pragma unroll
                        for (int g = 0; g < 8; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&sm.sA[cur][s].rows[g][mr4])[rp];
                            const int4 bv = sm.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 0)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                if constexpr (kAsym)
                                    acc[r0 + i][j] = fmaf(af[r0 + i], fmaf(bf[j], static_cast<float>(d[i][j]), mf[j] * sf[r0 + i]), acc[r0 + i][j]);
                                else
                                    acc[r0 + i][j] = fmaf(af[r0 + i] * bf[j], static_cast<float>(d[i][j]), acc[r0 + i][j]);
                            }
                    }
#endif
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur, gb + 2u); __syncthreads(); }
            }

            {
                const int te = freshTid();
                const int lr = (te & 15) * 4;
                const int lc = (te >> 4) * 4;
                if (SplitQGate || dst_gate != nullptr)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                            *reinterpret_cast<float4 *>(base_dst + static_cast<std::size_t>(gr) * qCols + dst_col) =
                                make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                                *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                            else
                            {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = acc[r][c];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent 32x64 K-parallel (BPT=2) dense GEMM for short chunks (Q5_K(7), Q4_K(5), or IQ4_NL(4)).
     */
    template <int CB, bool SplitQGate = false>
    __device__ __forceinline__ void phaseFastDenseGemm32x64K2(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride)
    {
        static_assert(CB == 4 || CB == 5 || CB == 7);
        constexpr bool kAsym = (CB == 5 || CB == 7);
        auto &sm = *reinterpret_cast<DenseGemm32x64K2Shared *>(raw_smem);
        constexpr int BM = 32, BN = 64, BPT = 2;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N));
        const unsigned bpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(K >> 5));
        const unsigned qCols = (SplitQGate || dst_gate != nullptr) ? __builtin_amdgcn_readfirstlane(nCols >> 1) : nCols;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);

        const auto *ap_s = readfirstlanePtr(a_q8);
        const auto *as_s = readfirstlanePtr(a_scales);
        const auto *wp_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const auto *wm_s = readfirstlanePtr(W.mins);
        const std::uint8_t layout = loadUniformMetadataLayout(W);
        const bool coded = kAsym && (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                                     ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);
        const std::uint32_t code_bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % split_k);
            const int mn = __builtin_amdgcn_readfirstlane(local / split_k);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const unsigned rowBase = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(mt * BM));
            const unsigned colBase = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(nt * BN));
            const int b0 = __builtin_amdgcn_readfirstlane((static_cast<int>(bpr) * sk_id) / split_k);
            const int b1 = __builtin_amdgcn_readfirstlane((static_cast<int>(bpr) * (sk_id + 1)) / split_k);
            if (b0 >= b1) continue;
            const bool mFull = (rowBase + static_cast<unsigned>(BM) <= uM);
            const bool nFull = (colBase + static_cast<unsigned>(BN) <= nCols);

            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc_or_sb = 0u;

            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                const bool kFull = (blkBase + 1 < b1);
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const unsigned gm = rowBase + static_cast<unsigned>(idx32);
                    if (__builtin_expect(kFull && mFull, 1))
                    {
                        const std::uint32_t lin = gm * bpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = lin * 32u;
                        v0 = loadSAddrU4(ap_s, aoff);
                        v1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = loadSAddrU32(as_s, lin * 4u);
                    }
                    else if (gb < b1 && gm < uM)
                    {
                        const std::uint32_t lin = gm * bpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = lin * 32u;
                        v0 = loadSAddrU4(ap_s, aoff);
                        v1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_or_sb = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc_or_sb = 0u;
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    auto loadW = [&]() __attribute__((always_inline)) {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * nCols + gn;
                        std::uint32_t qh_w = 0u, ws_w = 0u, wm_w = 0u;
                        if constexpr (CB == 7)
                        {
                            const std::uint32_t woff = (wb << 4u) + (wb << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                            const auto wpv = makeDenseSlcBufferView(wp_s);
                            v0 = denseSlcLoadU4(wpv, woff);
                            qh_w = denseSlcLoadU32(wpv, woff + 16u);
#else
                            v0 = loadSAddrU4Align4(wp_s, woff);
                            qh_w = loadSAddrU32(wp_s, woff + 16u);
#endif
                        }
                        else
                        {
                            v0 = loadSAddrU4(wp_s, wb * 16u);
                        }
                        if constexpr (kAsym)
                        {
                            if (coded)
                            {
                                const std::uint32_t bit_off = code_bshift + wb * 12u;
                                ws_w = loadSAddrU32Unaligned(ws_s, bit_off >> 3u);
                                const bool load_sb = (blkBase == b0) || (((static_cast<std::uint32_t>(gb) + sb_phase) & 7u) < 2u);
                                if (load_sb)
                                {
                                    const std::uint32_t cur_sb = (static_cast<std::uint32_t>(gb) + sb_phase) >> 3u;
                                    wm_w = loadSAddrU32(wm_s, (cur_sb * nCols + gn) * 4u);
                                }
                            }
                            else
                            {
                                ws_w = loadSAddrU16(ws_s, wb * 2u);
                                wm_w = loadSAddrU16(wm_s, wb * 2u);
                            }
                        }
                        else
                        {
                            ws_w = loadSAddrU16(ws_s, wb * 2u);
                        }
                        v1 = make_uint4(qh_w, ws_w, wm_w, 1u);
                    };
                    if (__builtin_expect(kFull && nFull, 1))
                        loadW();
                    else if (gb < b1 && gn < nCols)
                        loadW();
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            auto stage = [&](int buf, int blkBase) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[36]>(sm.sA[buf][bp_st]);
                    sA32[0][idx32] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<std::int32_t>(v1.w);
                    sm.sAs[buf][bp_st][idx32] = __uint_as_float(sc_or_sb);
                    if constexpr (kAsym)
                    {
                        constexpr std::int32_t ones = 0x01010101;
                        std::int32_t asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.x), ones, 0);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v0.w), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.x), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.y), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.z), ones, asum);
                        asum = rocm_integer_contract::signedDot4(static_cast<std::int32_t>(v1.w), ones, asum);
                        sm.sAsum[buf][bp_st][idx32] = static_cast<float>(asum);
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    auto *sB32 = reinterpret_cast<std::int32_t (*)[64]>(sm.sB[buf][bp_st]);
                    const bool valid_w = (v1.w != 0u);
                    if constexpr (kAsym)
                    {
                        if (valid_w)
                        {
                            if (coded)
                            {
                                const std::uint32_t gb = static_cast<std::uint32_t>(blkBase + bp_st);
                                const unsigned gn = colBase + static_cast<unsigned>(idx64);
                                const std::uint32_t wb = gb * nCols + gn;
                                const bool load_sb = (blkBase == b0) || (((gb + sb_phase) & 7u) < 2u);
                                if (load_sb) sc_or_sb = v1.z;
                                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb & 0xFFFFu)));
                                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc_or_sb >> 16u)));
                                const std::uint32_t shift = (code_bshift + wb * 12u) & 7u;
                                const std::uint32_t code = (v1.y >> shift) & 0xFFFu;
                                sm.sBs[buf][bp_st][idx64] = __fadd_rn(__half2float(__float2half_rn(d * static_cast<float>(code & 63u))), 0.0f);
                                sm.sBm[buf][bp_st][idx64] = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                            }
                            else
                            {
                                sm.sBs[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)));
                                sm.sBm[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.z & 0xFFFFu)));
                            }
                        }
                        else
                        {
                            sm.sBs[buf][bp_st][idx64] = 0.0f;
                            sm.sBm[buf][bp_st][idx64] = 0.0f;
                        }
                    }
                    else
                    {
                        sm.sBs[buf][bp_st][idx64] = valid_w
                            ? __half2float(__ushort_as_half(static_cast<std::uint16_t>(v1.y & 0xFFFFu)))
                            : 0.0f;
                    }
                    std::int32_t w[8];
                    unpackDenseBlock<CB>(v0, v1.x, w);
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                        sB32[g][idx64] = w[g];
                }
            };

            float sum[4][4]{};
            issue(b0);
            stage(0, b0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
#if defined(__GFX9__)
                if (hasNext) issue(blk + BPT);
#endif
                const int tc = freshTid();
                const int ks = tc >> 7;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 15;
                if (blk + ks < b1)
                {
#if defined(__GFX9__)
                    int4 av = sm.sA[cur][ks][0][mr4];
                    int4 bv = sm.sB[cur][ks][0][nc4];
                    float4 as4{}, bs4{}, bm4{}, asum4{};
                    std::int32_t dot[4][4];
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 an{}, bn{};
                        if (kg < 7)
                        {
                            an = sm.sA[cur][ks][kg + 1][mr4];
                            bn = sm.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            bs4 = reinterpret_cast<const float4 *>(sm.sBs[cur][ks])[nc4];
                            as4 = reinterpret_cast<const float4 *>(sm.sAs[cur][ks])[mr4];
                            if constexpr (kAsym)
                            {
                                bm4 = reinterpret_cast<const float4 *>(sm.sBm[cur][ks])[nc4];
                                asum4 = reinterpret_cast<const float4 *>(sm.sAsum[cur][ks])[mr4];
                            }
                        }
                        const std::int32_t ax[4] = {av.x, av.y, av.z, av.w};
                        const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dot[r][c] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                    : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                        av = an;
                        bv = bn;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    if constexpr (kAsym)
                    {
                        const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                        const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r], fmaf(bf[c], static_cast<float>(dot[r][c]), mf[c] * sf[r]), sum[r][c]);
                    }
                    else
                    {
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                    }
#else
                    const float4 as4 = reinterpret_cast<const float4 *>(sm.sAs[cur][ks])[mr4];
                    const float4 bs4 = reinterpret_cast<const float4 *>(sm.sBs[cur][ks])[nc4];
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    float4 bm4{}, asum4{};
                    if constexpr (kAsym)
                    {
                        bm4 = reinterpret_cast<const float4 *>(sm.sBm[cur][ks])[nc4];
                        asum4 = reinterpret_cast<const float4 *>(sm.sAsum[cur][ks])[mr4];
                    }
                    const float mf[4] = {bm4.x, bm4.y, bm4.z, bm4.w};
                    const float sf[4] = {asum4.x, asum4.y, asum4.z, asum4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t dot[2][4];
                        #pragma unroll
                        for (int kg = 0; kg < 8; ++kg)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&sm.sA[cur][ks][kg][mr4])[rp];
                            const int4 bv = sm.sB[cur][ks][kg][nc4];
                            const std::int32_t ax[2] = {av2.x, av2.y};
                            const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    dot[r][c] = (kg == 0)
                                        ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                        : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                        }
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                if constexpr (kAsym)
                                    sum[r0 + r][c] = fmaf(af[r0 + r], fmaf(bf[c], static_cast<float>(dot[r][c]), mf[c] * sf[r0 + r]), sum[r0 + r][c]);
                                else
                                    sum[r0 + r][c] = fmaf(af[r0 + r] * bf[c], static_cast<float>(dot[r][c]), sum[r0 + r][c]);
                            }
                    }
#endif
                }
                if (hasNext)
                {
#if !defined(__GFX9__)
                    issue(blk + BPT);
#endif
                    cur ^= 1;
                    stage(cur, blk + BPT);
                    __syncthreads();
                }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[64]>(&sm);
            const int etid = freshTid();
            const int ks_out = etid >> 7;
            const int lr = (etid & 7) * 4;
            const int lc = ((etid >> 3) & 15) * 4;
            if (ks_out == 1)
            {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<float4 *>(&sRed[lr + r][lc]) =
                        make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                if (SplitQGate || dst_gate != nullptr)
                {
                    const unsigned head = colBase >> 9;
                    const unsigned within = colBase & 511u;
                    const bool is_gate = (within >= 256u);
                    const unsigned dst_col = head * 256u + (is_gate ? (within - 256u) : within) + static_cast<unsigned>(lc);
                    float *base_dst = is_gate ? dst_gate : dst_primary;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                            *reinterpret_cast<float4 *>(base_dst + static_cast<std::size_t>(gr) * qCols + dst_col) =
                                make_float4(sum[r][0] + r1.x, sum[r][1] + r1.y, sum[r][2] + r1.z, sum[r][3] + r1.w);
                        }
                    }
                }
                else
                {
                    const unsigned gc = colBase + static_cast<unsigned>(lc);
                    float *plane = dst_primary + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * nCols;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                        if (mFull || gr < uM)
                        {
                            const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                            const float o0 = sum[r][0] + r1.x;
                            const float o1 = sum[r][1] + r1.y;
                            const float o2 = sum[r][2] + r1.z;
                            const float o3 = sum[r][3] + r1.w;
                            float *row_dst = plane + static_cast<std::size_t>(gr) * nCols;
                            if (nFull || gc + 3u < nCols)
                                *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(o0, o1, o2, o3);
                            else
                            {
                                const float ov[4] = {o0, o1, o2, o3};
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = ov[c];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    /**
     * @brief Persistent 32x64 two-term (p + r) IQ4_NL (codebook 4) HC_Up GEMM for local IQ4_NL mix.
     *
     * Overlays DenseGemm32x64K2Shared (<= 16 KB) so hc_up=IQ4_NL runs at full 3-CTA/CU without ShardGen.
     */
    __device__ __forceinline__ void phaseFastIQ4NLHCUp32x64(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ p_q8,
        const float *__restrict__ p_scales,
        const int8_t *__restrict__ r_q8,
        const float *__restrict__ r_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_logits,
        int M, int N4, int bpr)
    {
        auto &sm = *reinterpret_cast<DenseGemm32x64K2Shared *>(raw_smem);
        constexpr int BM = 32, BN = 64;
        const unsigned uM = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(M));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
        const unsigned mTiles = __builtin_amdgcn_readfirstlane((uM + BM - 1u) >> 5);
        const unsigned nTiles = __builtin_amdgcn_readfirstlane((nCols + BN - 1u) >> 6);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);

        const auto *pp_s = readfirstlanePtr(p_q8);
        const auto *ps_s = readfirstlanePtr(p_scales);
        const auto *rp_s = readfirstlanePtr(r_q8);
        const auto *rs_s = readfirstlanePtr(r_scales);
        const auto *wp_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
        {
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % mTiles) * BM);
            const unsigned colBase = __builtin_amdgcn_readfirstlane((tile / mTiles) * BN);
            const bool mFull = (rowBase + BM <= uM);
            const bool nFull = (colBase + BN <= nCols);
            float acc[4][4]{};

            #pragma unroll 1
            for (unsigned blk = 0u; blk < uBpr; ++blk)
            {
                const int t = freshTid();
                // Threads 0..63 load p (0..31) and r (32..63) into sA[0][0] (p) and sA[0][1] (r).
                if (t < 64)
                {
                    const int term = t >> 5;
                    const int mi = t & 31;
                    const unsigned gm = rowBase + static_cast<unsigned>(mi);
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[36]>(sm.sA[0][term]);
                    if (mFull || gm < uM)
                    {
                        const std::uint32_t lin = gm * uBpr + blk;
                        const uint4 a0 = loadSAddrU4(term ? rp_s : pp_s, lin * 32u);
                        const uint4 a1 = loadSAddrU4(term ? rp_s : pp_s, lin * 32u + 16u);
                        sA32[0][mi] = static_cast<std::int32_t>(a0.x);
                        sA32[1][mi] = static_cast<std::int32_t>(a0.y);
                        sA32[2][mi] = static_cast<std::int32_t>(a0.z);
                        sA32[3][mi] = static_cast<std::int32_t>(a0.w);
                        sA32[4][mi] = static_cast<std::int32_t>(a1.x);
                        sA32[5][mi] = static_cast<std::int32_t>(a1.y);
                        sA32[6][mi] = static_cast<std::int32_t>(a1.z);
                        sA32[7][mi] = static_cast<std::int32_t>(a1.w);
                        sm.sAs[0][term][mi] = __uint_as_float(loadSAddrU32(term ? rs_s : ps_s, lin * 4u));
                    }
                    else
                    {
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) sA32[g][mi] = 0;
                        sm.sAs[0][term][mi] = 0.0f;
                    }
                }
                else if (t < 128)
                {
                    const int ni = t - 64;
                    const unsigned gn = colBase + static_cast<unsigned>(ni);
                    auto *sB32 = reinterpret_cast<std::int32_t (*)[64]>(sm.sB[0][0]);
                    if (nFull || gn < nCols)
                    {
                        const std::uint32_t wb = blk * nCols + gn;
                        const uint4 v0 = loadSAddrU4(wp_s, wb * 16u);
                        std::int32_t w[8];
                        unpackDenseBlock<4>(v0, 0u, w);
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) sB32[g][ni] = w[g];
                        sm.sBs[0][0][ni] = __half2float(__ushort_as_half(loadSAddrU16(ws_s, wb * 2u)));
                    }
                    else
                    {
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) sB32[g][ni] = 0;
                        sm.sBs[0][0][ni] = 0.0f;
                    }
                }
                __syncthreads();

                // 256 threads = 8 mr4 (32 rows / 4) x 16 nc4 (64 cols / 4) x 2? No: 8 * 16 = 128 threads -> 2 terms!
                const int tc = freshTid();
                if (tc < 128)
                {
                    const int mr4 = tc & 7;
                    const int nc4 = tc >> 3;
                    const float4 bs4 = reinterpret_cast<const float4 *>(sm.sBs[0][0])[nc4];
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int term = 0; term < 2; ++term)
                    {
                        const float4 as4 = reinterpret_cast<const float4 *>(sm.sAs[0][term])[mr4];
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
#if defined(__GFX9__)
                        std::int32_t dot[4][4];
                        #pragma unroll
                        for (int kg = 0; kg < 8; ++kg)
                        {
                            const int4 av = sm.sA[0][term][kg][mr4];
                            const int4 bv = sm.sB[0][0][kg][nc4];
                            const std::int32_t ax[4] = {av.x, av.y, av.z, av.w};
                            const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    dot[r][c] = (kg == 0)
                                        ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                        : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                        }
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                acc[r][c] = device_fp32_contract::add(
                                    acc[r][c],
                                    device_native_quantised_contract::singleScaleBlock(dot[r][c], bf[c], af[r]));
#else
                        #pragma unroll
                        for (int rp = 0; rp < 2; ++rp)
                        {
                            const int r0 = rp * 2;
                            std::int32_t dot[2][4];
                            #pragma unroll
                            for (int kg = 0; kg < 8; ++kg)
                            {
                                const int2 av2 = reinterpret_cast<const int2 *>(&sm.sA[0][term][kg][mr4])[rp];
                                const int4 bv = sm.sB[0][0][kg][nc4];
                                const std::int32_t ax[2] = {av2.x, av2.y};
                                const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 4; ++c)
                                        dot[r][c] = (kg == 0)
                                            ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                            : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                            }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    acc[r0 + r][c] = device_fp32_contract::add(
                                        acc[r0 + r][c],
                                        device_native_quantised_contract::singleScaleBlock(dot[r][c], bf[c], af[r0 + r]));
                        }
#endif
                    }
                }
                __syncthreads();
            }

            const int te = freshTid();
            if (te < 128)
            {
                const int lr = (te & 7) * 4;
                const int lc = (te >> 3) * 4;
                const unsigned gc = colBase + static_cast<unsigned>(lc);
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const unsigned gr = rowBase + static_cast<unsigned>(lr + r);
                    if (mFull || gr < uM)
                    {
                        float *row_dst = dst_logits + static_cast<std::size_t>(gr) * nCols;
                        if (nFull || gc + 3u < nCols)
                            *reinterpret_cast<float4 *>(row_dst + gc) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                        else
                        {
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                if (gc + static_cast<unsigned>(c) < nCols) row_dst[gc + c] = acc[r][c];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
} // namespace llaminar2::rocm::prefill_fast_dense
