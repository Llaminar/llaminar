/**
 * @file ROCmRetainedPrefillFastQ6K.cuh
 * @brief Spill-free 3-CTA/CU double-buffered ping-pong Q6_K (codebook 8) dense GEMMs
 *        for ROCm persistent prefill megakernels (GDN, QSA, HCFFN).
 *
 * Reuses the exact 64x64 BPT=2 (M > 128), 32x64 K2 (QSA short chunk), and 32x32 K4
 * (GDN/HCFFN short chunk) LDS-staged int4/v_dot4 tile geometry as the fast Q8_0
 * path while decoding 24-byte Q6_K blocks once per 64/32 rows via branchless SWAR
 * bit-scatter and exact 0-ULP dualScaleBlock FP32 publication.
 *
 * Supports both SuperblockCoded (16-bit aligned code plane + 16-bit superblock d
 * plane with arbitrary superblock phase 0..7) and PerBlockPlanes layouts.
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
#include "tensors/NativeQuantisedQ6Scale.h"
#include "tensors/NativeQuantisedScalePlane.h"

namespace llaminar2::rocm::prefill_fast_q6k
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

    /** @brief 4-byte-aligned global_load_dwordx4 for 24-byte-strided Q6_K ql payloads (single VMEM load instead of 2x U2). */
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

    __device__ __forceinline__ std::uint8_t loadUniformMetadataLayout(
        const DeviceNativeQuantisedMatrixDesc &W) noexcept
    {
        // Copy the 4-byte-aligned [source_codebook_id..metadata_layout] word via std::memcpy
        // (100% UB-free, lowers to s_load_dword into SGPR instead of hoisting global_load_ubyte into a VGPR).
        static_assert((offsetof(DeviceNativeQuantisedMatrixDesc, source_codebook_id) % 4u) == 0u);
        static_assert(offsetof(DeviceNativeQuantisedMatrixDesc, metadata_layout) ==
                      offsetof(DeviceNativeQuantisedMatrixDesc, source_codebook_id) + 3u);
        std::uint32_t w = 0u;
        std::memcpy(&w, &W.source_codebook_id, sizeof(w));
        return static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(w)) >> 24u);
    }

    /**
     * @brief Branchless 4-way SWAR Q6_K int8 word decode (exact `((nibble | (qh2 << 4)) - 32)`).
     *
     * Since each element is in `[0..63]`, `(u + 0x60606060u)` stays in `[0x60..0x9F]` per byte
     * with zero inter-byte carry, and `^ 0x80808080u` maps `[0x60..0x9F]` to exact signed int8 `[-32..+31]`.
     */
    __device__ __forceinline__ std::int32_t decodeQ6Word(
        std::uint32_t raw_nibble_masked,
        std::uint32_t qh_byte) noexcept
    {
        const std::uint32_t qh4 =
            ((qh_byte & 0x03u) << 4u) |
            ((qh_byte & 0x0Cu) << 10u) |
            ((qh_byte & 0x30u) << 16u) |
            ((qh_byte & 0xC0u) << 22u);
        const std::uint32_t u = raw_nibble_masked | qh4;
        return static_cast<std::int32_t>((u + 0x60606060u) ^ 0x80808080u);
    }

    /** @brief GFX9 7-cycle v_perm_b32(0, 0x1000F0E0) + v_and_or_b32 Q6_K word decode (bit-exact with decodeQ6Word). */
    template <int ByteIdx>
    __device__ __forceinline__ std::int32_t decodeQ6WordFromQh(
        std::uint32_t raw_unmasked,
        std::uint32_t qh_word) noexcept
    {
#if defined(__GFX9__)
        // Map 2-bit qh in {0,1,2,3} directly to high nibble {0xE0, 0xF0, 0x00, 0x10} via 1-cycle v_perm_b32:
        // (raw & 0x0F) | {0xE0, 0xF0, 0x00, 0x10} == exact signed int8 [-32..+31] with zero add/xor!
        const std::uint32_t lo4 = __builtin_amdgcn_ubfe(qh_word, ByteIdx * 8, 4);
        const std::uint32_t hi4 = __builtin_amdgcn_ubfe(qh_word, ByteIdx * 8 + 4, 4);
        std::uint32_t m_lo, sel, hi_bits;
        __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_lo) : "s"(0x00000041u), "v"(lo4));
        __asm__("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(sel) : "s"(0x00410000u), "v"(hi4), "v"(m_lo));
        sel &= 0x03030303u;
        __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(hi_bits) : "s"(0x1000F0E0u), "v"(sel));
        return static_cast<std::int32_t>((raw_unmasked & 0x0F0F0F0Fu) | hi_bits);
#else
        return decodeQ6Word(raw_unmasked & 0x0F0F0F0Fu, (qh_word >> (ByteIdx * 8)) & 0xFFu);
#endif
    }

    /** @brief Exact 20,864 B <= 21,504 B LDS overlay for 64x64 BPT=2 Q6_K GEMM (3 CTAs/CU on gfx906!). */
    struct alignas(16) Q6KGemm64x64Shared
    {
        struct
        {
            alignas(16) int4 b0[8][17];
            alignas(16) int4 pad[4];
            alignas(16) int4 b1[8][17];
        } sA[2];                            // 8,832 B
        alignas(16) int4 sB[2][16][17];     // 8,704 B
        alignas(16) float4 sAs[2][2][20];   // 1,280 B
        alignas(16) float4 sBsLo[2][2][16]; // 1,024 B
        alignas(16) float4 sBsHi[2][2][16]; // 1,024 B
    };
    static_assert(sizeof(Q6KGemm64x64Shared) == 20864u && sizeof(Q6KGemm64x64Shared) <= 21504u,
                  "Q6KGemm64x64Shared must stay <= 21,504 B for 3 CTAs/CU on gfx906");

    /** @brief Exact 15,872 B <= 16,384 B LDS overlay for 32x64 K2 Q6_K GEMM (fits 4 CTAs/CU LDS!). */
    struct alignas(16) Q6KGemm32x64K2Shared
    {
        alignas(16) int4 sA[2][2][8][9];    // 4,608 B
        alignas(16) int4 sB[2][2][8][17];   // 8,704 B
        alignas(16) float sAs[2][2][32];    //   512 B
        alignas(16) float sBsLo[2][2][64];  // 1,024 B
        alignas(16) float sBsHi[2][2][64];  // 1,024 B
    };
    static_assert(sizeof(Q6KGemm32x64K2Shared) == 15872u && sizeof(Q6KGemm32x64K2Shared) <= 16384u,
                  "Q6KGemm32x64K2Shared must stay <= 16,384 B");

    /** @brief Exact 21,504 B == 42 * 512 B LDS overlay for 32x32 K4 Q6_K GEMM (3 CTAs/CU on gfx906!). */
    struct alignas(16) Q6KGemm32x32K4Shared
    {
        alignas(16) int4 sA[2][4][8][9];    // 9,216 B
        alignas(16) int4 sB[2][4][8][9];    // 9,216 B
        alignas(16) float sAs[2][4][32];    // 1,024 B
        alignas(16) float sBsLo[2][4][32];  // 1,024 B
        alignas(16) float sBsHi[2][4][32];  // 1,024 B
    };
    static_assert(sizeof(Q6KGemm32x32K4Shared) == 21504u,
                  "Q6KGemm32x32K4Shared must stay <= 21,504 B for 3 CTAs/CU on gfx906");

    /**
     * @brief Persistent double-buffered 64x64 BPT=2 Q6_K GEMM (0-ULP dualScaleBlock, optional SplitQGate).
     */
    template <bool SplitQGate = false>
    __device__ __forceinline__ void phaseQ6KGemm64x64(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride)
    {
        auto &q6 = *reinterpret_cast<Q6KGemm64x64Shared *>(raw_smem);
        constexpr int BM = 64, BN = 64, BPT = 2;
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
        const bool q6_coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                               ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t q6_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);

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

            // In-flight prefetch regs (unconditionally written in both arms -> ZERO loop-carried PHIs, ZERO vmcnt(0) in issue()!):
            //   tf < 128 (A): v0, v1 = 32B Q8, sc_raw = FP32 scale bits.
            //   tf >= 128 (W): v0 = {ql0..3}, v1 = {qh_lo, qh_hi, ws_u16, wm_u16}.
            // XORing threadIdx.x with (blockIdx.x & 1) << 7 balances Q6_K stage(W) 50/50 across SIMDs 0..1 and 2..3!
            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc_raw = 0u;

            auto issue = [&](unsigned blkBase) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                const bool kFull = (blkBase + 1u < kEnd);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gm = rowBase + static_cast<unsigned>(idx64);
                    if ((kFull && mFull) || (gb < kEnd && gm < uM))
                    {
                        const std::uint32_t ab = gm * kBlocks + gb;
                        const std::uint32_t aoff = ab * 32u;
                        v0 = loadSAddrU4(ap_s, aoff);
                        v1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc_raw = loadSAddrU32(as_s, ab * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc_raw = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const unsigned gb = blkBase + static_cast<unsigned>(bp);
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if ((kFull && nFull) || (gb < kEnd && gn < nCols))
                    {
                        const std::uint32_t wb = gb * nCols + gn;
                        const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                        const std::uint32_t m_idx = q6_coded
                            ? (((gb + q6_phase) >> 3u) * nCols + gn)
                            : wb;
                        v0 = loadSAddrU4Align4(wp_s, woff);
                        const uint2 qh01 = loadSAddrU2(wp_s, woff + 16u);
                        const std::uint32_t ws_val = loadSAddrU16(ws_s, wb * 2u);
                        const std::uint32_t wm_val = loadSAddrU16(wm_s, m_idx * 2u);
                        v1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };

            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                auto *sB32 = reinterpret_cast<std::int32_t (*)[16][68]>(q6.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(q6.sAs);
                auto *sBsLoF = reinterpret_cast<float (*)[2][64]>(q6.sBsLo);
                auto *sBsHiF = reinterpret_cast<float (*)[2][64]>(q6.sBsHi);
                if (t < 128)
                {
                    const int bp = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[68]>(bp ? q6.sA[buf].b1 : q6.sA[buf].b0);
                    sA32[0][idx64] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<std::int32_t>(v1.w);
                    sAsF[buf][bp][idx64] = __uint_as_float(sc_raw);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg = bp * 8;
                    const std::uint32_t qh_lo = v1.x;
                    const std::uint32_t qh_hi = v1.y;
                    sB32[buf][kg + 0][idx64] = decodeQ6WordFromQh<0>(v0.x, qh_lo);
                    sB32[buf][kg + 4][idx64] = decodeQ6WordFromQh<0>(v0.x >> 4u, qh_hi);
                    sB32[buf][kg + 1][idx64] = decodeQ6WordFromQh<1>(v0.y, qh_lo);
                    sB32[buf][kg + 5][idx64] = decodeQ6WordFromQh<1>(v0.y >> 4u, qh_hi);
                    sB32[buf][kg + 2][idx64] = decodeQ6WordFromQh<2>(v0.z, qh_lo);
                    sB32[buf][kg + 6][idx64] = decodeQ6WordFromQh<2>(v0.z >> 4u, qh_hi);
                    sB32[buf][kg + 3][idx64] = decodeQ6WordFromQh<3>(v0.w, qh_lo);
                    sB32[buf][kg + 7][idx64] = decodeQ6WordFromQh<3>(v0.w >> 4u, qh_hi);
                    const std::uint16_t d16 = static_cast<std::uint16_t>(q6_coded ? v1.w : v1.z);
                    const std::uint16_t c16 = static_cast<std::uint16_t>(q6_coded ? v1.z : v1.w);
                    const float base = __half2float(__ushort_as_half(d16));
                    sBsLoF[buf][bp][idx64] = base * static_cast<float>(static_cast<std::int8_t>(c16 & 0xFFu));
                    sBsHiF[buf][bp][idx64] = base * static_cast<float>(static_cast<std::int8_t>(c16 >> 8u));
                }
            };

            float acc[4][4]{};
            issue(kBegin);
            stage(0);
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
                    const int4 (*sAsel)[17] = (s == 0) ? q6.sA[cur].b0 : q6.sA[cur].b1;
#if defined(__GFX9__)
                    // Full 4x4 outer product (16 v_dot4 per 2 ds_read_b128) with continuous g=0..7
                    // software-pipelined LDS prefetch and direct half-block FMA (0B spills!).
                    int4 av_cur = sAsel[0][mr4];
                    int4 bv_cur = q6.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs_lo4{}, bs_hi4{};
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int4 av_nxt = sAsel[g + 1][mr4];
                            const int4 bv_nxt = q6.sB[cur][s * 8 + g + 1][nc4];
                            if (g == 3)
                            {
                                bs_lo4 = q6.sBsLo[cur][s][nc4];
                                as4 = q6.sAs[cur][s][mr4];
                            }
                            const std::int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                            const std::int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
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
                        const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_lo[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int g = 4; g < 8; ++g)
                        {
                            int4 av_nxt{}, bv_nxt{};
                            if (g < 7)
                            {
                                av_nxt = sAsel[g + 1][mr4];
                                bv_nxt = q6.sB[cur][s * 8 + g + 1][nc4];
                            }
                            else
                            {
                                bs_hi4 = q6.sBsHi[cur][s][nc4];
                            }
                            const std::int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                            const std::int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 4)
                                        ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                            av_cur = av_nxt;
                            bv_cur = bv_nxt;
                        }
                        const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_hi[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
#else
                    const float4 bs_lo4 = q6.sBsLo[cur][s][nc4];
                    const float4 bs_hi4 = q6.sBsHi[cur][s][nc4];
                    const float4 as4 = q6.sAs[cur][s][mr4];
                    const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                    const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t d[2][4];
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&sAsel[g][mr4])[rp];
                            const int4 bv = q6.sB[cur][s * 8 + g][nc4];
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
                        float lo_f[2][4];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                lo_f[i][j] = device_fp32_contract::multiply(b_lo[j], static_cast<float>(d[i][j]));

                        #pragma unroll
                        for (int g = 4; g < 8; ++g)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&sAsel[g][mr4])[rp];
                            const int4 bv = q6.sB[cur][s * 8 + g][nc4];
                            const std::int32_t a2[2] = {av2.x, av2.y};
                            const std::int32_t b4[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (g == 4)
                                        ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                        : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                const float paired = device_fp32_contract::add(
                                    lo_f[i][j],
                                    device_fp32_contract::multiply(b_hi[j], static_cast<float>(d[i][j])));
                                acc[r0 + i][j] = device_fp32_contract::add(
                                    acc[r0 + i][j], device_fp32_contract::multiply(af[r0 + i], paired));
                            }
                    }
#endif
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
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
     * @brief Persistent 32x64 K-parallel (BPT=2) Q6_K GEMM for short chunks (QSA Pre/Post, optional SplitQGate).
     */
    template <bool SplitQGate = false>
    __device__ __forceinline__ void phaseQ6KGemm32x64K2(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ a_q8,
        const float *__restrict__ a_scales,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ dst_primary,
        float *__restrict__ dst_gate,
        int M, int N, int K,
        int split_k, int tile_begin, int tile_end, int total_m_stride)
    {
        auto &q6 = *reinterpret_cast<Q6KGemm32x64K2Shared *>(raw_smem);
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
        const bool q6_coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                               ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t q6_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);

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
            std::uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                const bool kFull = (blkBase + 1 < b1);
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const unsigned gm = rowBase + static_cast<unsigned>(idx32);
                    if ((kFull && mFull) || (gb < b1 && gm < uM))
                    {
                        const std::uint32_t lin = gm * bpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t aoff = lin * 32u;
                        v0 = loadSAddrU4(ap_s, aoff);
                        v1 = loadSAddrU4(ap_s, aoff + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                        sc = 0u;
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const unsigned gn = colBase + static_cast<unsigned>(idx64);
                    if ((kFull && nFull) || (gb < b1 && gn < nCols))
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * nCols + gn;
                        const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                        const std::uint32_t m_idx = q6_coded
                            ? (((static_cast<std::uint32_t>(gb) + q6_phase) >> 3u) * nCols + gn)
                            : wb;
                        v0 = loadSAddrU4Align4(wp_s, woff);
                        const uint2 qh01 = loadSAddrU2(wp_s, woff + 16u);
                        const std::uint32_t ws_val = loadSAddrU16(ws_s, wb * 2u);
                        const std::uint32_t wm_val = loadSAddrU16(wm_s, m_idx * 2u);
                        v1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[36]>(q6.sA[buf][bp_st]);
                    sA32[0][idx32] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<std::int32_t>(v1.w);
                    q6.sAs[buf][bp_st][idx32] = __uint_as_float(sc);
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    auto *sB32 = reinterpret_cast<std::int32_t (*)[68]>(q6.sB[buf][bp_st]);
                    const std::uint32_t qh_lo = v1.x;
                    const std::uint32_t qh_hi = v1.y;
                    sB32[0][idx64] = decodeQ6WordFromQh<0>(v0.x, qh_lo);
                    sB32[4][idx64] = decodeQ6WordFromQh<0>(v0.x >> 4u, qh_hi);
                    sB32[1][idx64] = decodeQ6WordFromQh<1>(v0.y, qh_lo);
                    sB32[5][idx64] = decodeQ6WordFromQh<1>(v0.y >> 4u, qh_hi);
                    sB32[2][idx64] = decodeQ6WordFromQh<2>(v0.z, qh_lo);
                    sB32[6][idx64] = decodeQ6WordFromQh<2>(v0.z >> 4u, qh_hi);
                    sB32[3][idx64] = decodeQ6WordFromQh<3>(v0.w, qh_lo);
                    sB32[7][idx64] = decodeQ6WordFromQh<3>(v0.w >> 4u, qh_hi);
                    const std::uint16_t d16 = static_cast<std::uint16_t>(q6_coded ? v1.w : v1.z);
                    const std::uint16_t c16 = static_cast<std::uint16_t>(q6_coded ? v1.z : v1.w);
                    const float base = __half2float(__ushort_as_half(d16));
                    q6.sBsLo[buf][bp_st][idx64] = base * static_cast<float>(static_cast<std::int8_t>(c16 & 0xFFu));
                    q6.sBsHi[buf][bp_st][idx64] = base * static_cast<float>(static_cast<std::int8_t>(c16 >> 8u));
                }
            };

            float sum[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int ks = tc >> 7;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 15;
                if (blk + ks < b1)
                {
                    {
                        std::int32_t dot[4][4];
                        #pragma unroll
                        for (int kg = 0; kg < 4; ++kg)
                        {
                            const int4 av = q6.sA[cur][ks][kg][mr4];
                            const int4 bv = q6.sB[cur][ks][kg][nc4];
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
                        const float4 as4 = reinterpret_cast<const float4 *>(q6.sAs[cur][ks])[mr4];
                        const float4 bs_lo4 = reinterpret_cast<const float4 *>(q6.sBsLo[cur][ks])[nc4];
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r] * b_lo[c], static_cast<float>(dot[r][c]), sum[r][c]);
                    }
                    {
                        std::int32_t dot[4][4];
                        #pragma unroll
                        for (int kg = 4; kg < 8; ++kg)
                        {
                            const int4 av = q6.sA[cur][ks][kg][mr4];
                            const int4 bv = q6.sB[cur][ks][kg][nc4];
                            const std::int32_t ax[4] = {av.x, av.y, av.z, av.w};
                            const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                    dot[r][c] = (kg == 4)
                                        ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                        : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                        }
                        const float4 as4 = reinterpret_cast<const float4 *>(q6.sAs[cur][ks])[mr4];
                        const float4 bs_hi4 = reinterpret_cast<const float4 *>(q6.sBsHi[cur][ks])[nc4];
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                sum[r][c] = fmaf(af[r] * b_hi[c], static_cast<float>(dot[r][c]), sum[r][c]);
                    }
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[64]>(&q6);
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
     * @brief Persistent 32x32 K-parallel (BPT=4) Q6_K GEMM for short chunks (GDN & HCFFN).
     */
    __device__ __forceinline__ void phaseQ6KGemm32x32K4(
        void *__restrict__ raw_smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        auto &q6 = *reinterpret_cast<Q6KGemm32x32K4Shared *>(raw_smem);
        constexpr int BM = 32, BN = 32, BPT = 4;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);
        const std::uint32_t uBpr = static_cast<std::uint32_t>(bpr);
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

        const auto *ab_s = readfirstlanePtr(A);
        const auto *as_s = readfirstlanePtr(As);
        const auto *wb_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const auto *wm_s = readfirstlanePtr(W.mins);
        const std::uint8_t layout = loadUniformMetadataLayout(W);
        const bool q6_coded = (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                               ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint32_t q6_phase = ::llaminar2::nativeQuantisedLayoutPhase(layout);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
            const int mn = __builtin_amdgcn_readfirstlane(local / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            const int aw_flip = (__builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x)) & 1) << 7;
            uint4 v0{}, v1{};
            std::uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                const bool kFull = (blkBase + 3 < b1);
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    const int gb = blkBase + bp;
                    const int gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr + static_cast<std::uint32_t>(gb);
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
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    const int gb = blkBase + bp;
                    const int gn = n0 + idx32;
                    if ((kFull && nFull) || (gb < b1 && gn < N))
                    {
                        const std::uint32_t wb = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                        const std::uint32_t woff = (wb << 4u) + (wb << 3u);
                        const std::uint32_t m_idx = q6_coded
                            ? (((static_cast<std::uint32_t>(gb) + q6_phase) >> 3u) * uN + static_cast<std::uint32_t>(gn))
                            : wb;
                        v0 = loadSAddrU4Align4(wb_s, woff);
                        const uint2 qh01 = loadSAddrU2(wb_s, woff + 16u);
                        const std::uint32_t ws_val = loadSAddrU16(ws_s, wb * 2u);
                        const std::uint32_t wm_val = loadSAddrU16(wm_s, m_idx * 2u);
                        v1 = make_uint4(qh01.x, qh01.y, ws_val, wm_val);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u);
                        v1 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid() ^ aw_flip;
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    auto *sA32 = reinterpret_cast<std::int32_t (*)[36]>(q6.sA[buf][bp]);
                    sA32[0][idx32] = static_cast<std::int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<std::int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<std::int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<std::int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<std::int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<std::int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<std::int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<std::int32_t>(v1.w);
                    q6.sAs[buf][bp][idx32] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    auto *sB32 = reinterpret_cast<std::int32_t (*)[36]>(q6.sB[buf][bp]);
                    const std::uint32_t qh_lo = v1.x;
                    const std::uint32_t qh_hi = v1.y;
                    sB32[0][idx32] = decodeQ6WordFromQh<0>(v0.x, qh_lo);
                    sB32[4][idx32] = decodeQ6WordFromQh<0>(v0.x >> 4u, qh_hi);
                    sB32[1][idx32] = decodeQ6WordFromQh<1>(v0.y, qh_lo);
                    sB32[5][idx32] = decodeQ6WordFromQh<1>(v0.y >> 4u, qh_hi);
                    sB32[2][idx32] = decodeQ6WordFromQh<2>(v0.z, qh_lo);
                    sB32[6][idx32] = decodeQ6WordFromQh<2>(v0.z >> 4u, qh_hi);
                    sB32[3][idx32] = decodeQ6WordFromQh<3>(v0.w, qh_lo);
                    sB32[7][idx32] = decodeQ6WordFromQh<3>(v0.w >> 4u, qh_hi);
                    const std::uint16_t d16 = static_cast<std::uint16_t>(q6_coded ? v1.w : v1.z);
                    const std::uint16_t c16 = static_cast<std::uint16_t>(q6_coded ? v1.z : v1.w);
                    const float base = __half2float(__ushort_as_half(d16));
                    q6.sBsLo[buf][bp][idx32] = base * static_cast<float>(static_cast<std::int8_t>(c16 & 0xFFu));
                    q6.sBsHi[buf][bp][idx32] = base * static_cast<float>(static_cast<std::int8_t>(c16 >> 8u));
                }
            };

            float acc[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int ks = tc >> 6;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 7;
                if (blk + ks < b1)
                {
#if defined(__GFX9__)
                    int4 av_cur = q6.sA[cur][ks][0][mr4];
                    int4 bv_cur = q6.sB[cur][ks][0][nc4];
                    float4 as4{}, bs_lo4{}, bs_hi4{};
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int kg = 0; kg < 4; ++kg)
                        {
                            const int4 av_nxt = q6.sA[cur][ks][kg + 1][mr4];
                            const int4 bv_nxt = q6.sB[cur][ks][kg + 1][nc4];
                            if (kg == 3)
                            {
                                bs_lo4 = reinterpret_cast<const float4 *>(q6.sBsLo[cur][ks])[nc4];
                                as4 = reinterpret_cast<const float4 *>(q6.sAs[cur][ks])[mr4];
                            }
                            const std::int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                            const std::int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (kg == 0)
                                        ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                        : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                            av_cur = av_nxt;
                            bv_cur = bv_nxt;
                        }
                        const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_lo[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
                    {
                        std::int32_t d[4][4];
                        #pragma unroll
                        for (int kg = 4; kg < 8; ++kg)
                        {
                            int4 av_nxt{}, bv_nxt{};
                            if (kg < 7)
                            {
                                av_nxt = q6.sA[cur][ks][kg + 1][mr4];
                                bv_nxt = q6.sB[cur][ks][kg + 1][nc4];
                            }
                            else
                            {
                                bs_hi4 = reinterpret_cast<const float4 *>(q6.sBsHi[cur][ks])[nc4];
                            }
                            const std::int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                            const std::int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (kg == 4)
                                        ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                        : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                            av_cur = av_nxt;
                            bv_cur = bv_nxt;
                        }
                        const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                        const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                acc[i][j] = fmaf(af[i] * b_hi[j], static_cast<float>(d[i][j]), acc[i][j]);
                    }
#else
                    const float4 bs_lo4 = reinterpret_cast<const float4 *>(q6.sBsLo[cur][ks])[nc4];
                    const float4 bs_hi4 = reinterpret_cast<const float4 *>(q6.sBsHi[cur][ks])[nc4];
                    const float4 as4 = reinterpret_cast<const float4 *>(q6.sAs[cur][ks])[mr4];
                    const float b_lo[4] = {bs_lo4.x, bs_lo4.y, bs_lo4.z, bs_lo4.w};
                    const float b_hi[4] = {bs_hi4.x, bs_hi4.y, bs_hi4.z, bs_hi4.w};
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    #pragma unroll
                    for (int rp = 0; rp < 2; ++rp)
                    {
                        const int r0 = rp * 2;
                        std::int32_t d[2][4];
                        #pragma unroll
                        for (int kg = 0; kg < 4; ++kg)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&q6.sA[cur][ks][kg][mr4])[rp];
                            const int4 bv = q6.sB[cur][ks][kg][nc4];
                            const std::int32_t ax[2] = {av2.x, av2.y};
                            const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (kg == 0)
                                        ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                        : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                        }
                        float lo_f[2][4];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                lo_f[i][j] = device_fp32_contract::multiply(b_lo[j], static_cast<float>(d[i][j]));

                        #pragma unroll
                        for (int kg = 4; kg < 8; ++kg)
                        {
                            const int2 av2 = reinterpret_cast<const int2 *>(&q6.sA[cur][ks][kg][mr4])[rp];
                            const int4 bv = q6.sB[cur][ks][kg][nc4];
                            const std::int32_t ax[2] = {av2.x, av2.y};
                            const std::int32_t bx[4] = {bv.x, bv.y, bv.z, bv.w};
                            #pragma unroll
                            for (int i = 0; i < 2; ++i)
                                #pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    d[i][j] = (kg == 4)
                                        ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                        : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                        }
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                            {
                                const float paired = device_fp32_contract::add(
                                    lo_f[i][j],
                                    device_fp32_contract::multiply(b_hi[j], static_cast<float>(d[i][j])));
                                acc[r0 + i][j] = device_fp32_contract::add(
                                    acc[r0 + i][j], device_fp32_contract::multiply(af[r0 + i], paired));
                            }
                    }
#endif
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            // Deterministic 4-way Quarter-CTA reduction via overlay sRed[3][32][32] (12,288 B inside q6)
            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[32][32]>(&q6);
            const int te = freshTid();
            const int ks_out = te >> 6;
            const int mr_out = (te & 7) * 4;
            const int nc_out = ((te >> 3) & 7) * 4;
            if (ks_out > 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    *reinterpret_cast<float4 *>(&sRed[ks_out - 1][mr_out + i][nc_out]) =
                        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr_out + i;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[0][mr_out + i][nc_out]);
                        const float4 r2 = *reinterpret_cast<const float4 *>(&sRed[1][mr_out + i][nc_out]);
                        const float4 r3 = *reinterpret_cast<const float4 *>(&sRed[2][mr_out + i][nc_out]);
                        const float o0 = (acc[i][0] + r1.x) + (r2.x + r3.x);
                        const float o1 = (acc[i][1] + r1.y) + (r2.y + r3.y);
                        const float o2 = (acc[i][2] + r1.z) + (r2.z + r3.z);
                        const float o3 = (acc[i][3] + r1.w) + (r2.w + r3.w);
                        const int gn = n0 + nc_out;
                        float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                        if (nFull || gn + 3 < N)
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                        else
                        {
                            const float ov[4] = {o0, o1, o2, o3};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N) row_dst[gn + j] = ov[j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
} // namespace llaminar2::rocm::prefill_fast_q6k
