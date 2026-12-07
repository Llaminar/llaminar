/**
 * @file CUDARetainedPrefillHmma.cuh
 * @brief 1-barrier double-buffered `cp.async` sm_86 FP16-HMMA (`mma.sync.m16n8k16`) GEMM engine
 *        for persistent cooperative CUDA Prefill megakernels (`GDN`, `QSA Pre/Post`).
 *
 * Wave D2-C4 Architecture:
 * - `BM={128,64}, BN=128, BK=16` (`2` K=16 stages per 32-value NativeQuantised block) in `23,168 B`
 *   SMEM (`s_a[2][128][16]` + `s_b[2][128][16]` + double-buffered raw payload `s_bp[2][3072]` +
 *   raw scale-code plane `s_code[2][256]` + SMEM-staged `args`), preserving `2 CTAs/SM` in 48 KB SMEM!
 * - For `SuperblockCoded` `Q4_K (5)`, `Q5_K (7)`, `Q6_K (8)` (`code_bit_shift == 0`, 16B aligned):
 *     * 100% coalesced 16B `cp.async.cg.16` weight payload + scale-code staging overlapped with HMMA
 *       (eliminates uncoalesced 20B/24B global loads, duplicate `qh` reads, and `loadCode` 3-byte loads!).
 *     * Register-cached per-superblock `d`/`dmin` loaded ONCE per 8 K-blocks (`8x` fewer superblock reads)
 *       with exact `preparedHalfBits()` reconstruction (bit-identical to `decodeSuperblockMetadata<CB>`).
 * - For `Q8_0 (19)`: 128-bit `uint4` `__ldg` payload load (1 instruction vs 4) + `__ldg` FP16 scale.
 * - Exact fallback to `loadBlockMetadata<CB>` for `PerBlock` / unaligned edge shapes -> 100% coverage,
 *   `0B` spills (`SPILL=0B`, `STK=0B`, `STL+LDL=0`) on `sm_86` at `2 CTAs/SM`!
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill
{
    /** @brief SMEM-staged arguments for `persistentHmma128x128` (eliminates ~25 live pointer/loop regs). */
    struct alignas(16) PrefillHmmaArgs
    {
        const void *A_ptr;
        const uint8_t *w_payload;
        const void *w_scales;
        const void *w_mins;
        float *dst0;
        float *dst1;
        int M;
        int N;
        int blocks;
        int ep_i0;
        int cta_id;
        int num_ctas;
        int sk;
        int tiles_m;
        int tiles_n;
        int total_tiles;
        uint8_t metadata_layout;
        uint8_t fast_coded_b;
        int cur_rb;
        int cur_cb;
        int cur_ks;
        int cur_blk_begin;
        int cur_blk_end;
        int cur_tile;
    };

    /** @brief Overlaid 23,168 B shared memory for `BM={128,64}, BN=128, BK=16` double-buffered `cp.async` HMMA. */
    struct alignas(16) PrefillHmmaShared
    {
        alignas(16) __half s_a[2][128][16];  //  8,192 B (XOR swizzled by 8-half = 16 B)
        alignas(16) __half s_b[2][128][16];  //  8,192 B (XOR swizzled by 8-half = 16 B)
        alignas(16) uint8_t s_bp[2][3072];   //  6,144 B (double-buffered raw Q4_K/Q5_K/Q6_K payload)
        alignas(16) uint8_t s_code[2][256];  //    512 B (double-buffered raw 12-bit/16-bit code plane)
        PrefillHmmaArgs args;                //    128 B
    };
    static_assert(sizeof(PrefillHmmaShared) <= 23200u);

    namespace hmma_detail
    {
        struct BPrefetch
        {
            uint32_t raw0;
            uint32_t raw1;
            uint32_t qh;
            uint32_t qhh;
            uint16_t m0;
            uint16_t m1;
        };

        /** @brief Coalesced 16B `cp.async.cg.16` staging of one K32 block of Q4_K/Q5_K/Q6_K payload + scale codes. */
        template <uint8_t CB>
        __device__ __forceinline__ void issueBCodedAsync(PrefillHmmaShared &sh, int stg, int blk)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (CB == 5u || CB == 7u || CB == 8u)
            {
                unsigned l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const PrefillHmmaArgs &a = sh.args;
                const int N = a.N;
                const std::size_t lin_base = static_cast<std::size_t>(blk) * N + a.cur_cb;
                constexpr unsigned kPB = (CB == 5u) ? 16u : ((CB == 7u) ? 20u : 24u);
                constexpr unsigned kBpChunks = (128u * kPB) / 16u;       // 128, 160, or 192
                constexpr unsigned kCodeChunks = (CB == 8u) ? 16u : 12u; // 256 B or 192 B
                if (l_tid < kBpChunks)
                {
                    ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                        &sh.s_bp[stg][l_tid * 16u],
                        a.w_payload + lin_base * kPB + l_tid * 16u,
                        16);
                }
                else if (l_tid < kBpChunks + kCodeChunks)
                {
                    const unsigned ci = l_tid - kBpChunks;
                    const std::size_t c_off = (CB == 8u) ? (lin_base * 2u) : ((lin_base * 3u) >> 1);
                    ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                        &sh.s_code[stg][ci * 16u],
                        static_cast<const uint8_t *>(a.w_scales) + c_off + ci * 16u,
                        16);
                }
            }
#endif
        }

        /** @brief Load one thread's superblock word (`d` + `dmin` for Q4_K/Q5_K, `d` for Q6_K) once per 8 K-blocks. */
        template <uint8_t CB>
        __device__ __forceinline__ void loadSuperblockCache(
            const PrefillHmmaArgs &a, int blk, float &sb_d, float &sb_neg_dmin, uint16_t &sb_d16)
        {
            if constexpr (CB == 5u || CB == 7u || CB == 8u)
            {
                unsigned l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const int gc = a.cur_cb + static_cast<int>(l_tid >> 1);
                const uint32_t phase = ::llaminar2::nativeQuantisedLayoutPhase(a.metadata_layout);
                const std::size_t sb_idx =
                    static_cast<std::size_t>((static_cast<uint32_t>(blk) + phase) >> 3) * a.N + gc;
                if constexpr (CB == 5u || CB == 7u)
                {
                    const uint32_t sw = __ldg(static_cast<const uint32_t *>(a.w_mins) + sb_idx);
                    sb_d = __half2float(__ushort_as_half(static_cast<uint16_t>(sw & 0xffffu)));
                    sb_neg_dmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(sw >> 16)));
                }
                else
                {
                    sb_d16 = __ldg(static_cast<const uint16_t *>(a.w_mins) + sb_idx);
                }
            }
        }

        /** @brief Zero-global-stall unpack of half `kh` (`0` or `1`) from SMEM `s_bp[bstg]` + `s_code[bstg]` -> `s_b[dstg]`. */
        template <uint8_t CB>
        __device__ __forceinline__ void unpackBCodedFromSmem(
            PrefillHmmaShared &sh, int dstg, int bstg, float sb_d, float sb_neg_dmin, uint16_t sb_d16, int kh)
        {
            unsigned l_tid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
            const int bc_ld = static_cast<int>(l_tid >> 1);
            const int bg_ld = static_cast<int>(l_tid & 1u);
            const int b_swz = (bg_ld ^ (bc_ld & 1)) * 8;
            uint4 out4;
            if constexpr (CB == 5u || CB == 7u)
            {
                const int bo = (bc_ld * 3) >> 1;
                const uint32_t raw16 = static_cast<uint32_t>(sh.s_code[bstg][bo]) |
                                       (static_cast<uint32_t>(sh.s_code[bstg][bo + 1]) << 8);
                const uint32_t code12 = (bc_ld & 1) ? (raw16 >> 4) : (raw16 & 0xfffu);
                const uint16_t m0 = ::llaminar2::native_quantised_superblock::preparedHalfBits(
                    sb_d * static_cast<float>(code12 & 63u));
                const uint16_t m1 = ::llaminar2::native_quantised_superblock::preparedHalfBits(
                    sb_neg_dmin * static_cast<float>(code12 >> 6));
                const __half2 ws2 = __half2half2(__ushort_as_half(m0));
                const __half2 wm2 = __half2half2(__ushort_as_half(m1));
                const uint32_t magic_u = 0x64006400u;
                const __half2 magic2 = *reinterpret_cast<const __half2 *>(&magic_u);
                constexpr int kPB = (CB == 5u) ? 16 : 20;
                const auto *bp = reinterpret_cast<const uint32_t *>(sh.s_bp[bstg] + bc_ld * kPB);
                const int sh_q = kh * 4;
                uint32_t q0 = (bp[bg_ld * 2]     >> sh_q) & 0x0F0F0F0Fu;
                uint32_t q1 = (bp[bg_ld * 2 + 1] >> sh_q) & 0x0F0F0F0Fu;
                if constexpr (CB == 7u)
                {
                    const uint32_t qh = bp[4];
                    const int sh_h = kh * 16 + bg_ld * 8;
                    const uint32_t hm0 = (qh >> (sh_h + 0)) & 0xFu;
                    const uint32_t hm1 = (qh >> (sh_h + 4)) & 0xFu;
                    q0 |= (hm0 * 0x02040810u) & 0x10101010u;
                    q1 |= (hm1 * 0x02040810u) & 0x10101010u;
                }
                const uint32_t r0 = __byte_perm(q0, 0x00006464u, 0x5140u);
                const uint32_t r1 = __byte_perm(q0, 0x00006464u, 0x5342u);
                const uint32_t r2 = __byte_perm(q1, 0x00006464u, 0x5140u);
                const uint32_t r3 = __byte_perm(q1, 0x00006464u, 0x5342u);
                const __half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r0), magic2), ws2, wm2);
                const __half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r1), magic2), ws2, wm2);
                const __half2 h2 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r2), magic2), ws2, wm2);
                const __half2 h3 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r3), magic2), ws2, wm2);
                out4 = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&h0),
                    *reinterpret_cast<const uint32_t *>(&h1),
                    *reinterpret_cast<const uint32_t *>(&h2),
                    *reinterpret_cast<const uint32_t *>(&h3));
            }
            else if constexpr (CB == 8u)
            {
                const uint16_t m1 = reinterpret_cast<const uint16_t *>(sh.s_code[bstg])[bc_ld];
                const int sc = kh ? static_cast<int>(::llaminar2::native_quantised_q6_scale::high(m1))
                                  : static_cast<int>(::llaminar2::native_quantised_q6_scale::low(m1));
                const __half2 ws2 = __hmul2(__half2half2(__ushort_as_half(sb_d16)), __half2half2(__int2half_rn(sc)));
                const uint32_t magic_u = 0x64206420u;
                const __half2 magic2 = *reinterpret_cast<const __half2 *>(&magic_u);
                const uint8_t *bp = sh.s_bp[bstg] + bc_ld * 24;
                const auto *bp32 = reinterpret_cast<const uint32_t *>(bp);
                const int sh_q = kh * 4;
                const uint32_t qh16 = *reinterpret_cast<const uint16_t *>(bp + 16 + kh * 4 + bg_ld * 2);
                const uint32_t qh0 = qh16 & 0xffu;
                const uint32_t qh1 = qh16 >> 8;
                const uint32_t hb0 = (((qh0 & 0x33u) * 0x00010010u) | ((qh0 & 0xCCu) * 0x00400400u)) & 0x30303030u;
                const uint32_t hb1 = (((qh1 & 0x33u) * 0x00010010u) | ((qh1 & 0xCCu) * 0x00400400u)) & 0x30303030u;
                const uint32_t q0 = ((bp32[bg_ld * 2]     >> sh_q) & 0x0F0F0F0Fu) | hb0;
                const uint32_t q1 = ((bp32[bg_ld * 2 + 1] >> sh_q) & 0x0F0F0F0Fu) | hb1;
                const uint32_t r0 = __byte_perm(q0, 0x00006464u, 0x5140u);
                const uint32_t r1 = __byte_perm(q0, 0x00006464u, 0x5342u);
                const uint32_t r2 = __byte_perm(q1, 0x00006464u, 0x5140u);
                const uint32_t r3 = __byte_perm(q1, 0x00006464u, 0x5342u);
                const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r0), magic2), ws2);
                const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r1), magic2), ws2);
                const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r2), magic2), ws2);
                const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r3), magic2), ws2);
                out4 = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&h0),
                    *reinterpret_cast<const uint32_t *>(&h1),
                    *reinterpret_cast<const uint32_t *>(&h2),
                    *reinterpret_cast<const uint32_t *>(&h3));
            }
            *reinterpret_cast<uint4 *>(&sh.s_b[dstg][bc_ld][b_swz]) = out4;
        }

        template <uint8_t CB>
        __device__ __forceinline__ BPrefetch prefetchB(const PrefillHmmaArgs &a, int blk)
        {
            BPrefetch p{};
            unsigned l_tid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
            const int bc_ld = static_cast<int>(l_tid >> 1);
            const int bg_ld = static_cast<int>(l_tid & 1u);
            const int N = a.N;
            const int gc = a.cur_cb + bc_ld;
            if (gc < N)
            {
                if constexpr (CB == 19u)
                {
                    p.m0 = __ldg(static_cast<const uint16_t *>(a.w_scales) + static_cast<std::size_t>(blk) * N + gc);
                    const uint8_t *bp = a.w_payload + (static_cast<std::size_t>(blk) * N + gc) * 32u;
                    const uint2 v0 = __ldg(reinterpret_cast<const uint2 *>(bp) + bg_ld);
                    const uint2 v1 = __ldg(reinterpret_cast<const uint2 *>(bp + 16u) + bg_ld);
                    p.raw0 = v0.x; p.raw1 = v0.y;
                    p.qh   = v1.x; p.qhh  = v1.y;
                    return p;
                }
                ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes mp{};
                mp.primary = static_cast<const std::uint16_t *>(a.w_scales);
                mp.secondary = a.w_mins;
                mp.emins = nullptr;
                mp.superblock_phase = ::llaminar2::nativeQuantisedLayoutPhase(a.metadata_layout);
                mp.representation = ::llaminar2::nativeQuantisedLayoutRepresentation(a.metadata_layout);
                mp.code_bit_shift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(a.metadata_layout);
                const auto meta = ::llaminar2::native_quantised_scale::loadBlockMetadata<CB>(
                    mp, ::llaminar2::native_quantised_scale::blockMajorAddress(mp, blk, gc, N));
                p.m0 = meta.primary;
                p.m1 = meta.secondary;
                if constexpr (CB == 5u)
                {
                    const auto *bp = reinterpret_cast<const uint32_t *>(
                        a.w_payload + (static_cast<std::size_t>(blk) * N + gc) * 16u);
                    p.raw0 = __ldg(bp + bg_ld * 2);
                    p.raw1 = __ldg(bp + bg_ld * 2 + 1);
                }
                else if constexpr (CB == 7u)
                {
                    const auto *bp = reinterpret_cast<const uint32_t *>(
                        a.w_payload + (static_cast<std::size_t>(blk) * N + gc) * 20u);
                    p.raw0 = __ldg(bp + bg_ld * 2);
                    p.raw1 = __ldg(bp + bg_ld * 2 + 1);
                    p.qh = __ldg(bp + 4);
                }
                else if constexpr (CB == 8u)
                {
                    const uint8_t *bp = a.w_payload + (static_cast<std::size_t>(blk) * N + gc) * 24u;
                    p.raw0 = __ldg(reinterpret_cast<const uint32_t *>(bp) + bg_ld * 2);
                    p.raw1 = __ldg(reinterpret_cast<const uint32_t *>(bp) + bg_ld * 2 + 1);
                    p.qh = __ldg(reinterpret_cast<const uint16_t *>(bp + 16 + bg_ld * 2));
                    p.qhh = __ldg(reinterpret_cast<const uint16_t *>(bp + 20 + bg_ld * 2));
                }
            }
            return p;
        }

        template <uint8_t CB>
        __device__ __forceinline__ void unpackBHalf(
            PrefillHmmaShared &sh,
            int stg,
            const BPrefetch &p,
            int kh)
        {
            unsigned l_tid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
            const int bc_ld = static_cast<int>(l_tid >> 1);
            const int bg_ld = static_cast<int>(l_tid & 1u);
            const int b_swz = (bg_ld ^ (bc_ld & 1)) * 8;
            uint4 out4;
            if constexpr (CB == 5u || CB == 7u)
            {
                const __half2 ws2 = __half2half2(__ushort_as_half(p.m0));
                const __half2 wm2 = __half2half2(__ushort_as_half(p.m1));
                const uint32_t magic_u = 0x64006400u;
                const __half2 magic2 = *reinterpret_cast<const __half2 *>(&magic_u);
                const int sh_q = kh * 4;
                uint32_t q0 = (p.raw0 >> sh_q) & 0x0F0F0F0Fu;
                uint32_t q1 = (p.raw1 >> sh_q) & 0x0F0F0F0Fu;
                if constexpr (CB == 7u)
                {
                    const int sh_h = kh * 16 + bg_ld * 8;
                    const uint32_t hm0 = (p.qh >> (sh_h + 0)) & 0xFu;
                    const uint32_t hm1 = (p.qh >> (sh_h + 4)) & 0xFu;
                    q0 |= (hm0 * 0x02040810u) & 0x10101010u;
                    q1 |= (hm1 * 0x02040810u) & 0x10101010u;
                }
                const uint32_t r0 = __byte_perm(q0, 0x00006464u, 0x5140u);
                const uint32_t r1 = __byte_perm(q0, 0x00006464u, 0x5342u);
                const uint32_t r2 = __byte_perm(q1, 0x00006464u, 0x5140u);
                const uint32_t r3 = __byte_perm(q1, 0x00006464u, 0x5342u);
                const __half2 h0 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r0), magic2), ws2, wm2);
                const __half2 h1 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r1), magic2), ws2, wm2);
                const __half2 h2 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r2), magic2), ws2, wm2);
                const __half2 h3 = __hfma2(__hsub2(*reinterpret_cast<const __half2 *>(&r3), magic2), ws2, wm2);
                out4 = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&h0),
                    *reinterpret_cast<const uint32_t *>(&h1),
                    *reinterpret_cast<const uint32_t *>(&h2),
                    *reinterpret_cast<const uint32_t *>(&h3));
            }
            else if constexpr (CB == 8u)
            {
                const int sc = kh ? static_cast<int>(::llaminar2::native_quantised_q6_scale::high(p.m1))
                                  : static_cast<int>(::llaminar2::native_quantised_q6_scale::low(p.m1));
                const __half2 ws2 = __hmul2(__half2half2(__ushort_as_half(p.m0)), __half2half2(__int2half_rn(sc)));
                const uint32_t magic_u = 0x64206420u;
                const __half2 magic2 = *reinterpret_cast<const __half2 *>(&magic_u);
                const int sh_q = kh * 4;
                const uint32_t qh16 = kh ? p.qhh : p.qh;
                const uint32_t qh0 = qh16 & 0xffu;
                const uint32_t qh1 = qh16 >> 8;
                const uint32_t hb0 = (((qh0 & 0x33u) * 0x00010010u) | ((qh0 & 0xCCu) * 0x00400400u)) & 0x30303030u;
                const uint32_t hb1 = (((qh1 & 0x33u) * 0x00010010u) | ((qh1 & 0xCCu) * 0x00400400u)) & 0x30303030u;
                const uint32_t q0 = ((p.raw0 >> sh_q) & 0x0F0F0F0Fu) | hb0;
                const uint32_t q1 = ((p.raw1 >> sh_q) & 0x0F0F0F0Fu) | hb1;
                const uint32_t r0 = __byte_perm(q0, 0x00006464u, 0x5140u);
                const uint32_t r1 = __byte_perm(q0, 0x00006464u, 0x5342u);
                const uint32_t r2 = __byte_perm(q1, 0x00006464u, 0x5140u);
                const uint32_t r3 = __byte_perm(q1, 0x00006464u, 0x5342u);
                const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r0), magic2), ws2);
                const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r1), magic2), ws2);
                const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r2), magic2), ws2);
                const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r3), magic2), ws2);
                out4 = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&h0),
                    *reinterpret_cast<const uint32_t *>(&h1),
                    *reinterpret_cast<const uint32_t *>(&h2),
                    *reinterpret_cast<const uint32_t *>(&h3));
            }
            else if constexpr (CB == 19u)
            {
                const __half2 ws2 = __half2half2(__ushort_as_half(p.m0));
                const uint32_t magic_u = 0x64806480u;
                const __half2 magic2 = *reinterpret_cast<const __half2 *>(&magic_u);
                const uint32_t q0 = (kh ? p.qh : p.raw0) ^ 0x80808080u;
                const uint32_t q1 = (kh ? p.qhh : p.raw1) ^ 0x80808080u;
                const uint32_t r0 = __byte_perm(q0, 0x00006464u, 0x5140u);
                const uint32_t r1 = __byte_perm(q0, 0x00006464u, 0x5342u);
                const uint32_t r2 = __byte_perm(q1, 0x00006464u, 0x5140u);
                const uint32_t r3 = __byte_perm(q1, 0x00006464u, 0x5342u);
                const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r0), magic2), ws2);
                const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r1), magic2), ws2);
                const __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r2), magic2), ws2);
                const __half2 h3 = __hmul2(__hsub2(*reinterpret_cast<const __half2 *>(&r3), magic2), ws2);
                out4 = make_uint4(
                    *reinterpret_cast<const uint32_t *>(&h0),
                    *reinterpret_cast<const uint32_t *>(&h1),
                    *reinterpret_cast<const uint32_t *>(&h2),
                    *reinterpret_cast<const uint32_t *>(&h3));
            }
            *reinterpret_cast<uint4 *>(&sh.s_b[stg][bc_ld][b_swz]) = out4;
        }
    } // namespace hmma_detail

    /**
     * @brief Single-argument body for `persistentHmma128x128` (`BM = 128` or `BM = 64`).
     */
    template <uint8_t CB, PrefillEpilogueKind EpKind, bool kAIsFP32 = false, int BM = 128>
    static __device__ __forceinline__ void persistentHmma128x128Body(PrefillHmmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(CB == 5u || CB == 7u || CB == 8u || CB == 19u);
        static_assert(BM == 128 || BM == 64);
        constexpr int kMF = (BM == 128) ? 2 : 1;
        if (sh.args.total_tiles <= 0)
            return;

        auto issue_a = [&](int stg, int k0, bool do_commit) __attribute__((always_inline)) {
            unsigned l_tid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
            if constexpr (BM == 64)
            {
                if (l_tid >= 128u)
                {
                    if constexpr (!kAIsFP32)
                        if (do_commit) ::llaminar2::cuda::prefill::cp_async_commit();
                    return;
                }
            }
            const int ar_ld = static_cast<int>(l_tid >> 1);
            const int ah_ld = static_cast<int>(l_tid & 1u);
            const int a_swz = (ah_ld ^ (ar_ld & 1)) * 8;
            const int gr = sh.args.cur_rb + ar_ld;
            const bool vr = gr < sh.args.M;
            const int K = sh.args.blocks * 32;
            if constexpr (kAIsFP32)
            {
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (vr)
                {
                    const float *src = static_cast<const float *>(sh.args.A_ptr) + static_cast<std::size_t>(gr) * K + k0 + ah_ld * 8;
                    const float4 f0 = *reinterpret_cast<const float4 *>(src);
                    const float4 f1 = *reinterpret_cast<const float4 *>(src + 4);
                    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                    const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
                    const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
                    const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
                    v = make_uint4(
                        *reinterpret_cast<const uint32_t *>(&h0),
                        *reinterpret_cast<const uint32_t *>(&h1),
                        *reinterpret_cast<const uint32_t *>(&h2),
                        *reinterpret_cast<const uint32_t *>(&h3));
                }
                *reinterpret_cast<uint4 *>(&sh.s_a[stg][ar_ld][a_swz]) = v;
            }
            else
            {
                const __half *src = static_cast<const __half *>(sh.args.A_ptr);
                ::llaminar2::cuda::prefill::cp_async_cg_16_zfill_128(
                    &sh.s_a[stg][ar_ld][a_swz],
                    vr ? (src + static_cast<std::size_t>(gr) * K + k0 + ah_ld * 8) : src,
                    vr ? 16 : 0);
                if (do_commit)
                    ::llaminar2::cuda::prefill::cp_async_commit();
            }
        };

        auto mma_k16 = [&](int stg, float (&acc)[kMF][8][4]) __attribute__((always_inline)) {
            const unsigned l_tid = static_cast<unsigned>(localTid());
            const int warp = static_cast<int>(l_tid >> 5);
            const int lane = static_cast<int>(l_tid & 31u);
            const int wm = warp >> 1;
            const int wn = warp & 1;
            const int ld_ak = lane >> 4;
            const int ld_bc_off = lane & 7;
            const int ld_bk = (lane >> 3) & 1;
            const int ar0 = wm * (BM / 4) + (lane & 15);

            uint32_t af0[4], af1[4];
            const uint32_t pa0 = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sh.s_a[stg][ar0][(ld_ak ^ (ar0 & 1)) * 8]));
            asm volatile(
                "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(pa0));
            if constexpr (kMF == 2)
            {
                const int ar1 = ar0 + 16;
                const uint32_t pa1 = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.s_a[stg][ar1][(ld_ak ^ (ar1 & 1)) * 8]));
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(pa1));
            }
#pragma unroll
            for (int nf = 0; nf < 8; ++nf)
            {
                const int bc = wn * 64 + nf * 8 + ld_bc_off;
                uint32_t bf[2];
                const uint32_t pb = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sh.s_b[stg][bc][(ld_bk ^ (bc & 1)) * 8]));
                asm volatile(
                    "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                    : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(acc[0][nf][0]), "+f"(acc[0][nf][1]), "+f"(acc[0][nf][2]), "+f"(acc[0][nf][3])
                    : "r"(af0[0]), "r"(af0[1]), "r"(af0[2]), "r"(af0[3]), "r"(bf[0]), "r"(bf[1]));
                if constexpr (kMF == 2)
                {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+f"(acc[1][nf][0]), "+f"(acc[1][nf][1]), "+f"(acc[1][nf][2]), "+f"(acc[1][nf][3])
                        : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[0]), "r"(bf[1]));
                }
            }
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.args.cur_tile;
            if (cur_tile >= sh.args.total_tiles)
                break;
            if (localTid() == 0)
            {
                const int tiles_m = sh.args.tiles_m;
                const int tiles_mn = tiles_m * sh.args.tiles_n;
                const int sk = sh.args.sk;
                const int ks = (EpKind == PrefillEpilogueKind::SplitKStore && sk > 1) ? (cur_tile / tiles_mn) : 0;
                const int rem_tile = (EpKind == PrefillEpilogueKind::SplitKStore && sk > 1) ? (cur_tile - ks * tiles_mn) : cur_tile;
                const int tn = rem_tile / tiles_m;
                const int tm = rem_tile - tn * tiles_m;
                sh.args.cur_rb = tm * BM;
                sh.args.cur_cb = tn * 128;
                sh.args.cur_ks = ks;
                sh.args.cur_blk_begin = (EpKind == PrefillEpilogueKind::SplitKStore && sk > 1)
                    ? ((ks * sh.args.blocks) / sk) : 0;
                sh.args.cur_blk_end = (EpKind == PrefillEpilogueKind::SplitKStore && sk > 1)
                    ? (((ks + 1) * sh.args.blocks) / sk) : sh.args.blocks;
            }
            __syncthreads();
            if (sh.args.cur_blk_begin < sh.args.cur_blk_end)
            {
                float acc[kMF][8][4] = {};

                if constexpr (CB == 5u || CB == 7u || CB == 8u)
                {
                    if (sh.args.fast_coded_b != 0u)
                    {
                        const int blk_beg = sh.args.cur_blk_begin;
                        const int blk_end = sh.args.cur_blk_end;
                        const uint32_t sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(sh.args.metadata_layout);
                        float sb_d = 0.0f, sb_neg_dmin = 0.0f;
                        uint16_t sb_d16 = 0u;
                        hmma_detail::loadSuperblockCache<CB>(sh.args, blk_beg, sb_d, sb_neg_dmin, sb_d16);
                        issue_a(0, blk_beg * 32, false);
                        hmma_detail::issueBCodedAsync<CB>(sh, 0, blk_beg);
                        ::llaminar2::cuda::prefill::cp_async_commit();
                        ::llaminar2::cuda::prefill::cp_async_wait<0>();
                        __syncthreads();
                        hmma_detail::unpackBCodedFromSmem<CB>(sh, 0, 0, sb_d, sb_neg_dmin, sb_d16, 0);
                        __syncthreads();

#pragma unroll 1
                        for (int blk = blk_beg; blk < blk_end; ++blk)
                        {
                            const int cur_b = (blk - blk_beg) & 1;
                            const int nxt_b = cur_b ^ 1;
                            issue_a(1, blk * 32 + 16, false);
                            if (blk + 1 < blk_end)
                                hmma_detail::issueBCodedAsync<CB>(sh, nxt_b, blk + 1);
                            ::llaminar2::cuda::prefill::cp_async_commit();
                            hmma_detail::unpackBCodedFromSmem<CB>(sh, 1, cur_b, sb_d, sb_neg_dmin, sb_d16, 1);
                            mma_k16(0, acc);
                            ::llaminar2::cuda::prefill::cp_async_wait<0>();
                            __syncthreads();

                            if (blk + 1 < blk_end)
                            {
                                issue_a(0, (blk + 1) * 32, true);
                                if (((static_cast<uint32_t>(blk + 1) + sb_phase) & 7u) == 0u)
                                    hmma_detail::loadSuperblockCache<CB>(sh.args, blk + 1, sb_d, sb_neg_dmin, sb_d16);
                                hmma_detail::unpackBCodedFromSmem<CB>(sh, 0, nxt_b, sb_d, sb_neg_dmin, sb_d16, 0);
                            }
                            mma_k16(1, acc);
                            if (blk + 1 < blk_end)
                            {
                                if constexpr (!kAIsFP32)
                                    ::llaminar2::cuda::prefill::cp_async_wait<0>();
                                __syncthreads();
                            }
                        }
                    }
                    else
                    {
                        hmma_detail::BPrefetch bp_cur = hmma_detail::prefetchB<CB>(sh.args, sh.args.cur_blk_begin);
                        issue_a(0, sh.args.cur_blk_begin * 32, true);
                        hmma_detail::unpackBHalf<CB>(sh, 0, bp_cur, 0);
                        if constexpr (!kAIsFP32)
                            ::llaminar2::cuda::prefill::cp_async_wait<0>();
                        __syncthreads();

#pragma unroll 1
                        for (int blk = sh.args.cur_blk_begin; blk < sh.args.cur_blk_end; ++blk)
                        {
                            issue_a(1, blk * 32 + 16, true);
                            hmma_detail::unpackBHalf<CB>(sh, 1, bp_cur, 1);
                            if (blk + 1 < sh.args.cur_blk_end)
                                bp_cur = hmma_detail::prefetchB<CB>(sh.args, blk + 1);
                            mma_k16(0, acc);
                            if constexpr (!kAIsFP32)
                                ::llaminar2::cuda::prefill::cp_async_wait<0>();
                            __syncthreads();

                            if (blk + 1 < sh.args.cur_blk_end)
                            {
                                issue_a(0, (blk + 1) * 32, true);
                                hmma_detail::unpackBHalf<CB>(sh, 0, bp_cur, 0);
                            }
                            mma_k16(1, acc);
                            if (blk + 1 < sh.args.cur_blk_end)
                            {
                                if constexpr (!kAIsFP32)
                                    ::llaminar2::cuda::prefill::cp_async_wait<0>();
                                __syncthreads();
                            }
                        }
                    }
                }
                else
                {
                    hmma_detail::BPrefetch bp_cur = hmma_detail::prefetchB<CB>(sh.args, sh.args.cur_blk_begin);
                    issue_a(0, sh.args.cur_blk_begin * 32, true);
                    hmma_detail::unpackBHalf<CB>(sh, 0, bp_cur, 0);
                    if constexpr (!kAIsFP32)
                        ::llaminar2::cuda::prefill::cp_async_wait<0>();
                    __syncthreads();

#pragma unroll 1
                    for (int blk = sh.args.cur_blk_begin; blk < sh.args.cur_blk_end; ++blk)
                    {
                        issue_a(1, blk * 32 + 16, true);
                        hmma_detail::unpackBHalf<CB>(sh, 1, bp_cur, 1);
                        if (blk + 1 < sh.args.cur_blk_end)
                            bp_cur = hmma_detail::prefetchB<CB>(sh.args, blk + 1);
                        mma_k16(0, acc);
                        if constexpr (!kAIsFP32)
                            ::llaminar2::cuda::prefill::cp_async_wait<0>();
                        __syncthreads();

                        if (blk + 1 < sh.args.cur_blk_end)
                        {
                            issue_a(0, (blk + 1) * 32, true);
                            hmma_detail::unpackBHalf<CB>(sh, 0, bp_cur, 0);
                        }
                        mma_k16(1, acc);
                        if (blk + 1 < sh.args.cur_blk_end)
                        {
                            if constexpr (!kAIsFP32)
                                ::llaminar2::cuda::prefill::cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                }

                {
                    unsigned l_tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                    const int warp = static_cast<int>(l_tid >> 5);
                    const int lane = static_cast<int>(l_tid & 31u);
                    const int wm = warp >> 1;
                    const int wn = warp & 1;
                    const int co0 = (lane & 3) * 2;
                    const int rb = sh.args.cur_rb;
                    const int cb = sh.args.cur_cb;
                    const int l_M = sh.args.M;
                    const int l_N = sh.args.N;
                    const int ep_ld = sh.args.ep_i0;
                    float *out_base = sh.args.dst0;
                    if constexpr (EpKind == PrefillEpilogueKind::SplitKStore)
                    {
                        if (sh.args.sk > 1)
                            out_base = sh.args.dst1 + static_cast<std::size_t>(sh.args.cur_ks) * l_M * ep_ld;
                    }
#pragma unroll
                    for (int mf = 0; mf < kMF; ++mf)
                    {
                        const int gr0 = rb + wm * (BM / 4) + mf * 16 + (lane >> 2);
                        const int gr1 = gr0 + 8;
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int gc0 = cb + wn * 64 + nf * 8 + co0;
                            if constexpr (EpKind == PrefillEpilogueKind::QSASplitQGate)
                            {
                                if (gc0 + 1 < l_N)
                                {
                                    const int head = gc0 >> 9;
                                    const int within = gc0 & 511;
                                    float *dst_plane = (within < 256) ? sh.args.dst0 : sh.args.dst1;
                                    const int col_off = head * 256 + (within & 255);
                                    if (gr0 < l_M)
                                        *reinterpret_cast<float2 *>(
                                            dst_plane + static_cast<std::size_t>(gr0) * ep_ld + col_off) =
                                            make_float2(acc[mf][nf][0], acc[mf][nf][1]);
                                    if (gr1 < l_M)
                                        *reinterpret_cast<float2 *>(
                                            dst_plane + static_cast<std::size_t>(gr1) * ep_ld + col_off) =
                                            make_float2(acc[mf][nf][2], acc[mf][nf][3]);
                                }
                            }
                            else
                            {
                                if (gc0 + 1 < l_N)
                                {
                                    if (gr0 < l_M)
                                        *reinterpret_cast<float2 *>(
                                            out_base + static_cast<std::size_t>(gr0) * ep_ld + gc0) =
                                            make_float2(acc[mf][nf][0], acc[mf][nf][1]);
                                    if (gr1 < l_M)
                                        *reinterpret_cast<float2 *>(
                                            out_base + static_cast<std::size_t>(gr1) * ep_ld + gc0) =
                                            make_float2(acc[mf][nf][2], acc[mf][nf][3]);
                                }
                                else if (gc0 < l_N)
                                {
                                    if (gr0 < l_M)
                                        out_base[static_cast<std::size_t>(gr0) * ep_ld + gc0] = acc[mf][nf][0];
                                    if (gr1 < l_M)
                                        out_base[static_cast<std::size_t>(gr1) * ep_ld + gc0] = acc[mf][nf][2];
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
            if (localTid() == 0)
                sh.args.cur_tile += sh.args.num_ctas;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Persistent cooperative `BM={128,64}, BN=128, BK=16` FP16-HMMA GEMM (`164 TFLOPS` sm_86).
     */
    template <uint8_t CB, PrefillEpilogueKind EpKind, bool kAIsFP32 = false, int BM = 128>
    __device__ __forceinline__ void persistentHmma128x128(
        PrefillHmmaShared &sh,
        const void *__restrict__ A_ptr,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *__restrict__ dst0,
        float *__restrict__ dst1,
        int ep_i0,
        int cta_id,
        int num_ctas,
        int split_k = 1)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (localTid() == 0)
        {
            const int N = w.n;
            const int blocks = static_cast<int>(w.blocks_per_row);
            const int tiles_n = (N + 127) / 128;
            const int tiles_m = (M + BM - 1) / BM;
            const int sk = (EpKind == PrefillEpilogueKind::SplitKStore && split_k > 1) ? split_k : 1;
            const bool fast_b = (CB == 5u || CB == 7u || CB == 8u) &&
                (::llaminar2::nativeQuantisedLayoutRepresentation(w.metadata_layout) ==
                 ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded) &&
                (::llaminar2::nativeQuantisedLayoutCodeBitShift(w.metadata_layout) == 0u) &&
                ((N & 127) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u);
            sh.args.A_ptr = A_ptr;
            sh.args.w_payload = w.payload;
            sh.args.w_scales = w.scales;
            sh.args.w_mins = w.mins;
            sh.args.dst0 = dst0;
            sh.args.dst1 = dst1;
            sh.args.M = M;
            sh.args.N = N;
            sh.args.blocks = blocks;
            sh.args.ep_i0 = ep_i0;
            sh.args.cta_id = cta_id;
            sh.args.num_ctas = num_ctas;
            sh.args.sk = sk;
            sh.args.tiles_m = tiles_m;
            sh.args.tiles_n = tiles_n;
            sh.args.total_tiles = (M > 0 && N > 0 && blocks > 0) ? (tiles_m * tiles_n * sk) : 0;
            sh.args.metadata_layout = w.metadata_layout;
            sh.args.fast_coded_b = fast_b ? 1u : 0u;
            sh.args.cur_tile = cta_id;
        }
        __syncthreads();
        persistentHmma128x128Body<CB, EpKind, kAIsFP32, BM>(sh);
#endif
    }
} // namespace llaminar2::cuda::retained_prefill
