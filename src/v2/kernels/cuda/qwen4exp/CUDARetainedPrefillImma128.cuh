/**
 * @file CUDARetainedPrefillImma128.cuh
 * @brief 1-barrier double-buffered `cp.async` sm_86 signed-K32 `328 TOPS` `Q8_0 IMMA` GEMM engine
 *        (`BM={128,64}, BN=128, BK=32`) for persistent cooperative CUDA Prefill megakernels.
 *
 * Canonical `DeviceQ8ActivationNumericalContract.h` + `DeviceNativeQuantisedContributionContract.h`:
 * - `20,096 B <= 23,200 B` SMEM (`2 CTAs/SM` in 48 KB SMEM = `164` resident CTAs on RTX 3090):
 *     * `s_a[2][128][8]` (`int32_t`, XOR-swizzled 16B -> bank-conflict-free `ldmatrix.x4`)
 *     * `s_bp[2][4096]` (`uint8_t`, XOR-swizzled `ldmatrix.x2` for `Q8_0`, raw `cp.async` for `Q4_K/Q5_K/Q6_K`)
 *     * `s_sa[2][128]` (`float`, `cp.async.ca.4` Q8 activation scales)
 *     * `s_ws0[2][128]` (`float`, pre-unpacked scale0 for `Q4_K/Q5_K/Q6_K`, or `uint16_t[2][128]` for `Q8_0`)
 *     * `s_ws1[2][128]` (`float`, pre-unpacked scale1/neg_min for `Q4_K/Q5_K/Q6_K`)
 *     * `s_sb[128]` (`uint32_t`, cached superblock `d`/`dmin` refreshed ONCE per 8 K-blocks!)
 * - Metadata decode (`Q4_K`/`Q5_K`/`Q6_K`) executes ONCE per column (`128` threads in parallel)
 *   right after the MMA loop, hidden completely behind in-flight `cp.async` of `s_a[nxt]` + `s_bp[nxt]`,
 *   so the inner `nf = 0..7` MMA loop executes ZERO scale decode / ZERO `preparedHalfBits` / ZERO branches!
 * - `Q6_K (8)` executes 2x native `mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32` (100% of 328 TOPS)
 *   + Batch 14 Track 34 3-op `q6k_decode_4_signed`.
 * - `Q4_K (5)` and `Q5_K (7)` compute exact 32-element Q8 activation row sums directly from register
 *   `a_frag` via `__dp4a(af, 0x01010101)` + 2 `ptxShflBfly32` (0 global `A_sub_sums` traffic, 0 SMEM).
 * - Strictly `0B` register spills (`LOCAL == 0B`) and zero `-rdc=true` ABI `CALL`s on `sm_86`.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill
{
    /** @brief SMEM-staged arguments for `persistentImma128x128` (1 pointer-reg ABI -> 0B spills). */
    struct alignas(16) PrefillImma128Args
    {
        const int8_t *A_codes;
        const float *A_scales;
        const uint8_t *w_payload;
        const void *w_scales;
        const void *w_mins;
        float *dst0;
        float *dst1;
        float *partial_dst;
        int M;
        int N;
        int blocks;
        int ep_i0;
        int cta_id;
        int num_ctas;
        int sk;
        int sk_mode;     ///< 0=normal, 2=split-k in-place (ks=0->dst0, ks>=1->partial_dst)
        int tiles_m;
        int tiles_n;
        int total_tiles;
        uint8_t metadata_layout;
        uint8_t fast_coded_b;
        uint8_t fast_q8_sc;
        uint8_t col_major;   ///< 1=column-major (tm inner, tn outer) for L2 weight reuse across M-tiles
        int cur_rb;
        int cur_cb;
        int cur_ks;
        int cur_blk_begin;
        int cur_blk_end;
        int cur_n_blks;
        int cur_tile;
        uint8_t cur_async_meta;  ///< 1 when raw coded metadata is 16B cp.async.cg staged for this tile
        uint8_t cur_issue_flags; ///< bit0=fast_q8_sc, bit1=fast_bp16, bit2=cur_async_meta
    };

    /** @brief Overlaid 21,120 B shared memory for `BM={128,64}, BN=128, BK=32` double-buffered `cp.async` IMMA. */
    struct alignas(16) PrefillImma128Shared
    {
        alignas(16) int32_t  s_a[2][128][8];  //  8,192 B (XOR swizzled 16B: sw = ((r & 1) ^ ah) * 4)
        alignas(16) uint8_t  s_bp[2][4096];   //  8,192 B (Q8_0: int32_t[2][128][8] swizzled; Q4/5/6_K: raw)
        alignas(16) float    s_sa[2][128];    //  1,024 B (Q8 activation scales)
        alignas(16) float    s_ws0[2][128];   //  1,024 B (pre-unpacked scale0; Q8_0: uint16_t[2][128])
        alignas(16) float    s_ws1[2][128];   //  1,024 B (pre-unpacked scale1/neg_min)
        alignas(16) uint8_t  s_cd[2][256];    //    512 B (double-buffered raw coded scale plane: 256B Q6_K / 192B Q4/5_K)
        alignas(16) uint32_t s_sb[2][128];    //  1,024 B (double-buffered superblock d/dmin, 1x per 8 K-blks)
        PrefillImma128Args   args;            //    160 B
    };
    static_assert(sizeof(PrefillImma128Shared) <= 23200u);

    namespace imma128_detail
    {
        __device__ __forceinline__ void mma_m16n8k16_s8(
            int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(b0));
#endif
        }

        template <typename T>
        __device__ __forceinline__ const T *loadVolPtr(const T *const volatile &p)
        {
            return reinterpret_cast<const T *>(static_cast<std::uintptr_t>(
                reinterpret_cast<std::uintptr_t>(const_cast<const T *>(p))));
        }

        /** @brief Pure `cp.async` DMA launch: `kBM==64` keeps all descriptors non-volatile in UR; `kBM==128` reloads cold/extra pointers to stay `0B` spills across 64 `acc` regs. */
        template <uint8_t CB, int kBM>
        __device__ __forceinline__ void issueAsyncData(
            PrefillImma128Shared &sh, int stg, int blk, bool force_sb = false)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            using namespace ::llaminar2::cuda::prefill;
            constexpr bool kVolPtrs = (kBM == 128);
            const PrefillImma128Args &a = sh.args;
            const volatile PrefillImma128Args &va = sh.args;
            int l_tid;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
            const int M = a.M;
            const int N = a.N;
            const int blocks = a.blocks;
            const int rb = a.cur_rb;
            const int cb = a.cur_cb;
            const uint8_t flags = a.cur_issue_flags;

            // 1. Activation Q8 codes + scales (scoped so A pointers die before B loads!)
            if (kBM == 128 || l_tid < 128)
            {
                const int8_t *A_codes = (kVolPtrs && (CB == 5u || CB == 7u)) ? loadVolPtr(va.A_codes) : a.A_codes;
                const float *A_scales = kVolPtrs ? loadVolPtr(va.A_scales) : a.A_scales;
                const int r = l_tid >> 1;
                const int ah = l_tid & 1;
                const int gr = rb + r;
                const bool vr = (gr < M);
                const std::size_t s_off = static_cast<std::size_t>(gr) * blocks + blk;
                const int sw = ((r & 1) ^ ah) * 4;
                cp_async_cg_16_zfill_128(
                    &sh.s_a[stg][r][sw],
                    vr ? (A_codes + s_off * 32u + ah * 16u) : A_codes,
                    vr ? 16 : 0);
                if (ah == 0)
                {
                    cp_async_ca_4_zfill(
                        &sh.s_sa[stg][r],
                        vr ? (A_scales + s_off) : A_scales,
                        vr ? 4 : 0);
                }
            }

            // 2. Weight payload (+ Q8_0 fp16 scale plane or superblock-coded raw metadata)
            if constexpr (CB == 19u)
            {
                const uint8_t *w_payload = kVolPtrs ? loadVolPtr(va.w_payload) : a.w_payload;
                auto *s_b19 = reinterpret_cast<int32_t (*)[128][8]>(sh.s_bp);
                const int col = l_tid >> 1;
                const int h = l_tid & 1;
                const int gc = cb + col;
                const bool vb = (gc < N);
                const int sw = ((col & 1) ^ h) * 4;
                const std::size_t b_off = (static_cast<std::size_t>(blk) * N + gc) * 32u + h * 16u;
                if ((flags & 2u) != 0u)
                {
                    cp_async_cg_16_zfill_128(
                        &s_b19[stg][col][sw],
                        vb ? (w_payload + b_off) : w_payload,
                        vb ? 16 : 0);
                }
                else
                {
#pragma unroll 1
                    for (int wi = 0; wi < 4; ++wi)
                        s_b19[stg][col][sw + wi] = vb
                            ? *reinterpret_cast<const int32_t *>(w_payload + b_off + wi * 4) : 0;
                }
                const auto *w_sc = static_cast<const uint16_t *>(kVolPtrs ? loadVolPtr(va.w_scales) : a.w_scales);
                auto *s_sc16 = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws0);
                if ((flags & 1u) != 0u)
                {
                    if (l_tid < 16)
                    {
                        const int gc8 = cb + l_tid * 8;
                        const bool vc = (gc8 < N);
                        cp_async_cg_16_zfill_128(
                            &s_sc16[stg][l_tid * 8],
                            vc ? (w_sc + static_cast<std::size_t>(blk) * N + gc8) : w_sc,
                            vc ? 16 : 0);
                    }
                }
                else if (l_tid < 128)
                {
                    const int gc1 = cb + l_tid;
                    s_sc16[stg][l_tid] = (gc1 < N) ? __ldg(w_sc + static_cast<std::size_t>(blk) * N + gc1) : uint16_t{0};
                }
            }
            else
            {
                constexpr int kPB = (CB == 5u) ? 16 : ((CB == 7u) ? 20 : 24);
                constexpr int kBpChunks = (128 * kPB) / 16; // 128 (Q4_K), 160 (Q5_K), 192 (Q6_K)
                if (l_tid < kBpChunks)
                {
                    const uint8_t *w_payload = (kVolPtrs && (CB == 5u || CB == 7u)) ? loadVolPtr(va.w_payload) : a.w_payload;
                    const int byte_off = l_tid * 16;
                    const int valid_bytes = min(128, N - cb) * kPB;
                    const std::size_t row_byte_base = (static_cast<std::size_t>(blk) * N + cb) * kPB;
                    if ((flags & 2u) != 0u)
                    {
                        const bool vc = byte_off < valid_bytes;
                        cp_async_cg_16_zfill_128(
                            &sh.s_bp[stg][byte_off],
                            vc ? (w_payload + row_byte_base + byte_off) : w_payload,
                            vc ? 16 : 0);
                    }
                    else
                    {
#pragma unroll 1
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int bo = byte_off + wi * 4;
                            *reinterpret_cast<uint32_t *>(&sh.s_bp[stg][bo]) =
                                (bo < valid_bytes) ? __ldg(reinterpret_cast<const uint32_t *>(w_payload + row_byte_base + bo)) : 0u;
                        }
                    }
                }
                else if ((flags & 4u) != 0u)
                {
                    // Idle threads (l_tid >= kBpChunks) stage raw superblock-coded scale/min planes via
                    // 16B cp.async.cg BEFORE MMA (100% hidden behind MMA!).
                    const uint32_t blk_p = static_cast<uint32_t>(blk) +
                        ::llaminar2::nativeQuantisedLayoutPhase(a.metadata_layout);
                    if constexpr (CB == 8u)
                    {
                        if (l_tid < kBpChunks + 16)
                        {
                            const int q = l_tid - kBpChunks;
                            const auto *w_sc16 = static_cast<const uint16_t *>(kVolPtrs ? loadVolPtr(va.w_scales) : a.w_scales);
                            cp_async_cg_16_zfill_128(
                                &sh.s_cd[stg][q * 16],
                                w_sc16 + static_cast<std::size_t>(blk) * N + cb + q * 8, 16);
                        }
                        else if ((force_sb || ((blk_p & 7u) == 0u)) && l_tid < kBpChunks + 32)
                        {
                            const int q = l_tid - (kBpChunks + 16);
                            const auto *w_mn16 = static_cast<const uint16_t *>(loadVolPtr(va.w_mins));
                            cp_async_cg_16_zfill_128(
                                reinterpret_cast<uint16_t *>(sh.s_sb[(blk_p >> 3) & 1u]) + q * 8,
                                w_mn16 + static_cast<std::size_t>(blk_p >> 3) * N + cb + q * 8, 16);
                        }
                    }
                    else // CB == 5u || CB == 7u (12-bit packed: 128 cols = 192B = 12 x 16B; sb = 512B = 32 x 16B)
                    {
                        if (l_tid < kBpChunks + 12)
                        {
                            const int q = l_tid - kBpChunks;
                            const auto *w_sc8 = static_cast<const uint8_t *>(kVolPtrs ? loadVolPtr(va.w_scales) : a.w_scales);
                            const std::size_t bo = ((static_cast<std::size_t>(blk) * N + cb) * 3u) >> 1;
                            cp_async_cg_16_zfill_128(&sh.s_cd[stg][q * 16], w_sc8 + bo + q * 16, 16);
                        }
                        else if ((force_sb || ((blk_p & 7u) == 0u)) && l_tid < kBpChunks + 44)
                        {
                            const int q = l_tid - (kBpChunks + 12);
                            const auto *w_mn32 = static_cast<const uint32_t *>(loadVolPtr(va.w_mins));
                            cp_async_cg_16_zfill_128(
                                &sh.s_sb[(blk_p >> 3) & 1u][q * 4],
                                w_mn32 + static_cast<std::size_t>(blk_p >> 3) * N + cb + q * 4, 16);
                        }
                    }
                }
            }
            cp_async_commit();
#endif
        }

        /** @brief Decode SMEM-staged `s_cd[stg]` + `s_sb[sb_slot]` into `s_ws0[stg]`/`s_ws1[stg]` (0 global loads!). */
        template <uint8_t CB>
        __device__ __forceinline__ void decodeAsyncMetaStage(
            PrefillImma128Shared &sh, int stg, int blk)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (CB != 19u)
            {
                const int l_tid = localTid();
                if (l_tid < 128)
                {
                    using namespace ::llaminar2::cuda_native_quantised;
                    const uint32_t phase = ::llaminar2::nativeQuantisedLayoutPhase(sh.args.metadata_layout);
                    const uint32_t sb_slot = ((static_cast<uint32_t>(blk) + phase) >> 3) & 1u;
                    if constexpr (CB == 8u)
                    {
                        const uint32_t d16 = reinterpret_cast<const uint16_t *>(sh.s_sb[sb_slot])[l_tid];
                        const uint32_t code = reinterpret_cast<const uint16_t *>(sh.s_cd[stg])[l_tid];
                        const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<8>(code, d16);
                        const auto sc = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        sh.s_ws0[stg][l_tid] = sc.low;
                        sh.s_ws1[stg][l_tid] = sc.high;
                    }
                    else // CB == 5u || CB == 7u (12-bit packed, bit_shift == 0, cur_cb even)
                    {
                        const uint32_t sbv = sh.s_sb[sb_slot][l_tid];
                        const int bo = (l_tid * 3) >> 1;
                        const uint32_t b0 = sh.s_cd[stg][bo];
                        const uint32_t b1 = sh.s_cd[stg][bo + 1];
                        const uint32_t code = ((l_tid & 1) == 0) ? (b0 | ((b1 & 0x0Fu) << 8)) : ((b0 >> 4) | (b1 << 4));
                        const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(code, sbv);
                        sh.s_ws0[stg][l_tid] = native_quantised_single_scale_rn<CB>(meta.primary, meta.secondary);
                        sh.s_ws1[stg][l_tid] = fp16_bits_to_float(meta.secondary);
                    }
                }
            }
#endif
        }

        /**
         * @brief 128-thread parallel column-scale decode into `s_ws0[stg]`/`s_ws1[stg]` (hidden behind `cp.async`!).
         *
         * Runs ONCE per column (`128` threads) after MMA and before `cp_async_wait<0>(); __syncthreads();`
         * so the inner `nf = 0..7` MMA loop performs ZERO `decodeSuperblockMetadata` / ZERO `preparedHalfBits`!
         */
        template <uint8_t CB, int kBM>
        __device__ __forceinline__ void loadMetaStage(
            PrefillImma128Shared &sh, int stg, int blk, bool force_sb)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (CB != 19u)
            {
                const volatile PrefillImma128Args &va = sh.args;
                int l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                if (l_tid >= 128)
                {
                    using namespace ::llaminar2::cuda_native_quantised;
                    const int N = va.N;
                    const int c = l_tid - 128;
                    const int gc = va.cur_cb + c;
                    if (gc < N)
                    {
                        const uint8_t ml = va.metadata_layout;
                        const uint32_t phase = ::llaminar2::nativeQuantisedLayoutPhase(ml);
                        const void *w_scales = loadVolPtr(va.w_scales);
                        const void *w_mins = loadVolPtr(va.w_mins);
                        ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta;
                        if ((ml & 0x80u) != 0u)
                        {
                            const uint32_t blk_p = static_cast<uint32_t>(blk) + phase;
                            uint32_t sb_val;
                            if (force_sb || ((blk_p & 7u) == 0u))
                            {
                                const std::size_t sb_addr = static_cast<std::size_t>(blk_p >> 3) * N + gc;
                                sb_val = (CB == 8u)
                                    ? static_cast<uint32_t>(__ldg(static_cast<const uint16_t *>(w_mins) + sb_addr))
                                    : __ldg(static_cast<const uint32_t *>(w_mins) + sb_addr);
                                sh.s_sb[0][c] = sb_val;
                            }
                            else
                            {
                                sb_val = sh.s_sb[0][c];
                            }
                            const std::size_t linear = static_cast<std::size_t>(blk) * N + gc;
                            const uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml);
                            uint32_t code;
                            if (bshift == 0u)
                            {
                                if constexpr (CB == 8u)
                                {
                                    code = static_cast<uint32_t>(__ldg(static_cast<const uint16_t *>(w_scales) + linear));
                                }
                                else // CB == 5u || CB == 7u (12-bit packed: 2x __ldg byte vs 3x generic LD.E.U8!)
                                {
                                    const auto *sc8 = static_cast<const uint8_t *>(w_scales);
                                    const std::size_t bo = (linear * 3u) >> 1;
                                    const uint32_t b0 = __ldg(sc8 + bo);
                                    const uint32_t b1 = __ldg(sc8 + bo + 1u);
                                    code = ((linear & 1u) == 0u) ? (b0 | ((b1 & 0x0Fu) << 8)) : ((b0 >> 4) | (b1 << 4));
                                }
                            }
                            else
                            {
                                code = ::llaminar2::native_quantised_superblock::loadCode<CB>(w_scales, linear, bshift);
                            }
                            meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(code, sb_val);
                        }
                        else
                        {
                            ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes mp{};
                            mp.primary = static_cast<const std::uint16_t *>(w_scales);
                            mp.secondary = w_mins;
                            mp.emins = nullptr;
                            mp.superblock_phase = phase;
                            mp.representation = ::llaminar2::nativeQuantisedLayoutRepresentation(ml);
                            mp.code_bit_shift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml);
                            meta = ::llaminar2::native_quantised_scale::loadBlockMetadataAs<
                                CB, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>(
                                mp, ::llaminar2::native_quantised_scale::blockMajorAddress(mp, blk, gc, N));
                        }
                        if constexpr (CB == 8u)
                        {
                            const auto sc = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                            sh.s_ws0[stg][c] = sc.low;
                            sh.s_ws1[stg][c] = sc.high;
                        }
                        else
                        {
                            sh.s_ws0[stg][c] = native_quantised_single_scale_rn<CB>(meta.primary, meta.secondary);
                            sh.s_ws1[stg][c] = fp16_bits_to_float(meta.secondary);
                        }
                    }
                    else
                    {
                        sh.s_ws0[stg][c] = 0.0f;
                        sh.s_ws1[stg][c] = 0.0f;
                    }
                }
            }
#endif
        }

        // Compile-time bitmask of enabled scheduling modes per call site (keeps normal call sites compact).
        constexpr unsigned kSkNormal  = 0u;
        constexpr unsigned kSkInPlace = 1u << 1;

        template <uint8_t CB, PrefillEpilogueKind EpKind, int kBM, unsigned kSkMask>
        __device__ __forceinline__ void persistentImma128x128Body(PrefillImma128Shared &sh)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 5u,
                "persistentImma128x128 supports Q8_0 (19), Q6_K (8), Q5_K (7), Q4_K (5)");
            static_assert(kBM == 128 || kBM == 64, "persistentImma128x128 supports BM=128 or BM=64");
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::cuda::prefill;
            constexpr int kMChunks = (kBM == 128) ? 2 : 1;
            constexpr int kPB = (CB == 19u) ? 32 : ((CB == 8u) ? 24 : ((CB == 7u) ? 20 : 16));
            constexpr bool kIsSplitK = (EpKind == PrefillEpilogueKind::SplitKStore);
            constexpr bool kAllowInPlace = ((kSkMask & kSkInPlace) != 0u);

            if (localTid() == 0)
            {
                const int tm = (sh.args.M + kBM - 1) / kBM;
                const int tn = (sh.args.N + 127) / 128;
                const int tmn = tm * tn;
                sh.args.tiles_m = tm;
                sh.args.tiles_n = tn;
                const int sk_eff = (kIsSplitK || (kAllowInPlace && sh.args.sk_mode == 2)) ? sh.args.sk : 1;
                sh.args.total_tiles = tmn * sk_eff;
                sh.args.cur_tile = sh.args.cta_id;
            }
            __syncthreads();

#pragma unroll 1
            for (;;)
            {
                if (static_cast<const volatile int &>(sh.args.cur_tile) >=
                    static_cast<const volatile int &>(sh.args.total_tiles))
                    break;
                if (localTid() == 0)
                {
                    const uint32_t tm = static_cast<uint32_t>(sh.args.tiles_m);
                    const uint32_t tn = static_cast<uint32_t>(sh.args.tiles_n);
                    const int blks = sh.args.blocks;
                    const uint32_t tile_0 = static_cast<uint32_t>(sh.args.cur_tile);
                    const uint32_t tmn = tm * tn;
                    const bool use_sk = (kIsSplitK || (kAllowInPlace && sh.args.sk_mode == 2));
                    const uint32_t sk = static_cast<uint32_t>(use_sk ? sh.args.sk : 1);
                    const uint32_t ks = (use_sk && sk > 1u) ? (tile_0 / tmn) : 0u;
                    const uint32_t rem = (use_sk && sk > 1u) ? (tile_0 - ks * tmn) : tile_0;
                    const uint32_t tm_i = (sh.args.col_major != 0u) ? (rem % tm) : (rem / tn);
                    const uint32_t tn_i = (sh.args.col_major != 0u) ? (rem / tm) : (rem - tm_i * tn);
                    sh.args.cur_rb = static_cast<int>(tm_i) * kBM;
                    sh.args.cur_cb = static_cast<int>(tn_i) * 128;
                    sh.args.cur_ks = static_cast<int>(ks);
                    const int b_beg = (use_sk && sk > 1u) ? static_cast<int>((ks * static_cast<uint32_t>(blks)) / sk) : 0;
                    const int b_end = (use_sk && sk > 1u) ? static_cast<int>(((ks + 1u) * static_cast<uint32_t>(blks)) / sk) : blks;
                    const uint8_t am =
                        (CB != 19u && sh.args.fast_coded_b == 2u && (static_cast<int>(tn_i) * 128 + 128 <= sh.args.N))
                            ? uint8_t{1} : uint8_t{0};
                    const bool bp_al16 = (reinterpret_cast<std::uintptr_t>(sh.args.w_payload) & 15u) == 0u;
                    sh.args.cur_blk_begin = b_beg;
                    sh.args.cur_blk_end = b_end;
                    sh.args.cur_n_blks = b_end - b_beg;
                    sh.args.cur_async_meta = am;
                    sh.args.cur_issue_flags = static_cast<uint8_t>(
                        (sh.args.fast_q8_sc != 0u ? 1u : 0u) |
                        (((CB == 19u) ? bp_al16 : (((sh.args.N & 3) == 0) && bp_al16)) ? 2u : 0u) |
                        (am != 0u ? 4u : 0u));
                }
                __syncthreads();

                if (static_cast<const volatile int &>(sh.args.cur_n_blks) > 0)
                {
                    float acc[kMChunks][8][4] = {};
                    auto get_nblks = [&]() __attribute__((always_inline)) -> int {
                        return (kBM == 128) ? static_cast<const volatile int &>(sh.args.cur_n_blks) : sh.args.cur_n_blks;
                    };
                    auto get_bbeg = [&]() __attribute__((always_inline)) -> int {
                        return (kBM == 128) ? static_cast<const volatile int &>(sh.args.cur_blk_begin) : sh.args.cur_blk_begin;
                    };
                    auto get_am = [&]() __attribute__((always_inline)) -> bool {
                        return (CB != 19u) && (((kBM == 128)
                            ? static_cast<const volatile uint8_t &>(sh.args.cur_async_meta)
                            : sh.args.cur_async_meta) != 0u);
                    };

                    // Single-copy merged prologue + K-loop:
                    //   step == 0: stages cur_blk_begin into slot 0 (force_sb=true), skips MMA.
                    //   step >= 1: consumes slot ((step ^ 1) & 1), stages slot (step & 1) while step < cur_n_blks.
#pragma unroll 1
                    for (int step = 0; step <= get_nblks(); ++step)
                    {
                        if constexpr (CB != 19u)
                        {
                            if (step > 0 && get_am())
                            {
                                decodeAsyncMetaStage<CB>(sh, (step ^ 1) & 1, get_bbeg() + step - 1);
                                __syncthreads();
                            }
                        }
                        if (step < get_nblks())
                            issueAsyncData<CB, kBM>(sh, step & 1, get_bbeg() + step, step == 0);

                        if (step > 0)
                        {
                        int cur = (step ^ 1) & 1;
                        int l_tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                        const int l_warp = l_tid >> 5;
                        const int l_lane = l_tid & 31;
                        const int l_wm = l_warp >> 1; // 0..3
                        const int l_wn = l_warp & 1;  // 0..1 -> 64 cols/warp
                        const int l_lc = l_lane >> 2; // 0..7
                        const int l_grp = l_lane & 3; // 0..3
                        const int l_co0 = l_grp * 2;
                        const int m_base = l_wm * (kMChunks * 16);

                        if constexpr (CB == 19u)
                        {
                            // Q8_0: load A once for all kMChunks, reuse B + fp16 scales across all M-chunks!
                            uint32_t af[kMChunks][4];
                            float sa0[kMChunks], sa1[kMChunks];
#pragma unroll
                            for (int mc = 0; mc < kMChunks; ++mc)
                            {
                                const int row_ld = m_base + mc * 16 + (l_lane & 15);
                                const int swz_a = ((row_ld & 1) ^ (l_lane >> 4)) * 4;
                                const uint32_t ptr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_a[cur][row_ld][swz_a]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af[mc][0]), "=r"(af[mc][1]), "=r"(af[mc][2]), "=r"(af[mc][3])
                                    : "r"(ptr_a));
                                if constexpr (CB != 7u)
                                {
                                    const int r0 = m_base + mc * 16 + l_lc;
                                    sa0[mc] = sh.s_sa[cur][r0];
                                    sa1[mc] = sh.s_sa[cur][r0 + 8];
                                }
                            }
                            auto *s_b19 = reinterpret_cast<const int32_t (*)[128][8]>(sh.s_bp);
                            auto *s_sc16 = reinterpret_cast<const uint16_t (*)[128]>(sh.s_ws0);
                            const int bhalf = (l_lane >> 3) & 1;
                            int cur_s = cur;
#pragma unroll
                            for (int nf = 0; nf < 8; ++nf)
                            {
                                const int col0 = l_wn * 64 + nf * 8;
                                const int bc0 = col0 + (l_lane & 7);
                                uint32_t bf[2];
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                    : "=r"(bf[0]), "=r"(bf[1])
                                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_b19[cur_s][bc0][((bc0 & 1) ^ bhalf) * 4]))));
                                int32_t dot[kMChunks][4];
#pragma unroll
                                for (int mc = 0; mc < kMChunks; ++mc)
                                {
                                    dot[mc][0] = 0; dot[mc][1] = 0; dot[mc][2] = 0; dot[mc][3] = 0;
                                    mma_m16n8k32_s8(dot[mc], af[mc], bf);
                                }
                                const uint32_t sp0 = *reinterpret_cast<const uint32_t *>(&s_sc16[cur_s][col0 + l_co0]);
                                const float2 ws = __half22float2(*reinterpret_cast<const __half2 *>(&sp0));
#pragma unroll
                                for (int mc = 0; mc < kMChunks; ++mc)
                                {
                                    acc[mc][nf][0] = __fadd_rn(acc[mc][nf][0], device_native_quantised_contract::singleScaleBlock(dot[mc][0], ws.x, sa0[mc]));
                                    acc[mc][nf][1] = __fadd_rn(acc[mc][nf][1], device_native_quantised_contract::singleScaleBlock(dot[mc][1], ws.y, sa0[mc]));
                                    acc[mc][nf][2] = __fadd_rn(acc[mc][nf][2], device_native_quantised_contract::singleScaleBlock(dot[mc][2], ws.x, sa1[mc]));
                                    acc[mc][nf][3] = __fadd_rn(acc[mc][nf][3], device_native_quantised_contract::singleScaleBlock(dot[mc][3], ws.y, sa1[mc]));
                                }
                                if constexpr (CB == 8u)
                                    asm volatile("" : "+r"(cur_s) : "f"(acc[0][nf][0]));
                                else if ((nf & 1) == 1)
                                    asm volatile("" : "+r"(cur_s) : "f"(acc[0][nf - 1][0]));
                            }
                        }
                        else
                        {
                            // Q4_K / Q5_K / Q6_K: ZERO metadata decode in MMA loop (pure 64-bit LDS.64 scales!)
                            uint32_t af[kMChunks][4];
                            float sa0[kMChunks], sa1[kMChunks];
                            float r0_f[kMChunks], r1_f[kMChunks];
#pragma unroll
                            for (int mc = 0; mc < kMChunks; ++mc)
                            {
                                const int row_ld = m_base + mc * 16 + (l_lane & 15);
                                const int swz_a = ((row_ld & 1) ^ (l_lane >> 4)) * 4;
                                const uint32_t ptr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_a[cur][row_ld][swz_a]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af[mc][0]), "=r"(af[mc][1]), "=r"(af[mc][2]), "=r"(af[mc][3])
                                    : "r"(ptr_a));
                                if constexpr (CB != 7u)
                                {
                                    const int r0 = m_base + mc * 16 + l_lc;
                                    sa0[mc] = sh.s_sa[cur][r0];
                                    sa1[mc] = sh.s_sa[cur][r0 + 8];
                                }
                                if constexpr (CB == 5u || CB == 7u)
                                {
                                    int32_t s0 = __dp4a(static_cast<int>(af[mc][0]), 0x01010101,
                                        __dp4a(static_cast<int>(af[mc][2]), 0x01010101, 0));
                                    s0 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s0), 1));
                                    s0 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s0), 2));
                                    int32_t s1 = __dp4a(static_cast<int>(af[mc][1]), 0x01010101,
                                        __dp4a(static_cast<int>(af[mc][3]), 0x01010101, 0));
                                    s1 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s1), 1));
                                    s1 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s1), 2));
                                    // Hoist exact IEEE-754 int->float conversion once per K-block (14 fewer I2FP/blk, 0-ULP).
                                    r0_f[mc] = __int2float_rn(s0);
                                    r1_f[mc] = __int2float_rn(s1);
                                }
                            }

                            int cur_s = cur;
#pragma unroll
                            for (int nf = 0; nf < 8; ++nf)
                            {
                                const int col_off = l_wn * 64 + nf * 8;
                                const int c0 = col_off + l_co0;
                                const uint8_t *bp = &sh.s_bp[cur_s][(col_off + l_lc) * kPB];
                                uint32_t b_frag[2];
                                if constexpr (CB == 8u)
                                {
                                    const uint32_t raw = reinterpret_cast<const uint32_t *>(bp)[l_grp];
                                    // Single 8B-aligned LDS.64 broadcast (kPB=24 -> bp+16 is 8B-aligned) replaces 2x LDS.U8.
                                    const uint2 qh2 = *reinterpret_cast<const uint2 *>(bp + 16);
                                    const uint32_t bsel = 0x4440u | static_cast<uint32_t>(l_grp);
                                    b_frag[0] = q6k_decode_4_signed(raw & 0x0F0F0F0Fu, __byte_perm(qh2.x, 0u, bsel));
                                    b_frag[1] = q6k_decode_4_signed((raw >> 4) & 0x0F0F0F0Fu, __byte_perm(qh2.y, 0u, bsel));
                                }
                                else // CB == 5u || CB == 7u
                                {
                                    const auto *p32 = reinterpret_cast<const uint32_t *>(bp);
                                    const uint32_t raw = p32[l_grp];
                                    uint32_t lo = raw & 0x0F0F0F0Fu;
                                    uint32_t hi = (raw >> 4) & 0x0F0F0F0Fu;
                                    if constexpr (CB == 7u)
                                    {
                                        const uint32_t qh = p32[4];
                                        const uint32_t m_lo = (qh >> (l_grp * 4)) & 0xFu;
                                        const uint32_t m_hi = (qh >> (l_grp * 4 + 16)) & 0xFu;
                                        lo |= (m_lo * 0x02040810u) & 0x10101010u;
                                        hi |= (m_hi * 0x02040810u) & 0x10101010u;
                                    }
                                    b_frag[0] = lo;
                                    b_frag[1] = hi;
                                }

                                const float2 ws0 = *reinterpret_cast<const float2 *>(&sh.s_ws0[cur_s][c0]);
                                const float2 ws1 = *reinterpret_cast<const float2 *>(&sh.s_ws1[cur_s][c0]);

                                if constexpr (CB == 8u)
                                {
                                    // Issue both m16n8k16 MMAs back-to-back per mc (-8 live int32 regs vs all-mc -> 0B spills!).
#pragma unroll
                                    for (int mc = 0; mc < kMChunks; ++mc)
                                    {
                                        int32_t dlo[4] = {0, 0, 0, 0};
                                        int32_t dhi[4] = {0, 0, 0, 0};
                                        mma_m16n8k16_s8(dlo, af[mc][0], af[mc][1], b_frag[0]);
                                        mma_m16n8k16_s8(dhi, af[mc][2], af[mc][3], b_frag[1]);
                                        acc[mc][nf][0] = __fadd_rn(acc[mc][nf][0],
                                            device_native_quantised_contract::dualScaleBlock(dlo[0], dhi[0], ws0.x, ws1.x, sa0[mc]));
                                        acc[mc][nf][1] = __fadd_rn(acc[mc][nf][1],
                                            device_native_quantised_contract::dualScaleBlock(dlo[1], dhi[1], ws0.y, ws1.y, sa0[mc]));
                                        acc[mc][nf][2] = __fadd_rn(acc[mc][nf][2],
                                            device_native_quantised_contract::dualScaleBlock(dlo[2], dhi[2], ws0.x, ws1.x, sa1[mc]));
                                        acc[mc][nf][3] = __fadd_rn(acc[mc][nf][3],
                                            device_native_quantised_contract::dualScaleBlock(dlo[3], dhi[3], ws0.y, ws1.y, sa1[mc]));
                                    }
                                }
                                else if constexpr (CB == 7u) // asymmetric Q5_K: fuse mc MMA+accum & reload sa from SMEM (-20 live regs -> 0B spills)
                                {
#pragma unroll
                                    for (int mc = 0; mc < kMChunks; ++mc)
                                    {
                                        int32_t dot[4] = {0, 0, 0, 0};
                                        mma_m16n8k32_s8(dot, af[mc], b_frag);
                                        const int r0 = m_base + mc * 16 + l_lc;
                                        const float sa0_m = sh.s_sa[cur_s][r0];
                                        const float sa1_m = sh.s_sa[cur_s][r0 + 8];
                                        acc[mc][nf][0] = __fadd_rn(acc[mc][nf][0],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[0], ws0.x, sa0_m),
                                                __fmul_rn(__fmul_rn(sa0_m, ws1.x), r0_f[mc])));
                                        acc[mc][nf][1] = __fadd_rn(acc[mc][nf][1],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[1], ws0.y, sa0_m),
                                                __fmul_rn(__fmul_rn(sa0_m, ws1.y), r0_f[mc])));
                                        acc[mc][nf][2] = __fadd_rn(acc[mc][nf][2],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[2], ws0.x, sa1_m),
                                                __fmul_rn(__fmul_rn(sa1_m, ws1.x), r1_f[mc])));
                                        acc[mc][nf][3] = __fadd_rn(acc[mc][nf][3],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[3], ws0.y, sa1_m),
                                                __fmul_rn(__fmul_rn(sa1_m, ws1.y), r1_f[mc])));
                                    }
                                }
                                else // CB == 5u (asymmetric)
                                {
                                    int32_t dot[kMChunks][4];
#pragma unroll
                                    for (int mc = 0; mc < kMChunks; ++mc)
                                    {
                                        dot[mc][0] = 0; dot[mc][1] = 0; dot[mc][2] = 0; dot[mc][3] = 0;
                                        mma_m16n8k32_s8(dot[mc], af[mc], b_frag);
                                    }
#pragma unroll
                                    for (int mc = 0; mc < kMChunks; ++mc)
                                    {
                                        acc[mc][nf][0] = __fadd_rn(acc[mc][nf][0],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[mc][0], ws0.x, sa0[mc]),
                                                __fmul_rn(__fmul_rn(sa0[mc], ws1.x), r0_f[mc])));
                                        acc[mc][nf][1] = __fadd_rn(acc[mc][nf][1],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[mc][1], ws0.y, sa0[mc]),
                                                __fmul_rn(__fmul_rn(sa0[mc], ws1.y), r0_f[mc])));
                                        acc[mc][nf][2] = __fadd_rn(acc[mc][nf][2],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[mc][2], ws0.x, sa1[mc]),
                                                __fmul_rn(__fmul_rn(sa1[mc], ws1.x), r1_f[mc])));
                                        acc[mc][nf][3] = __fadd_rn(acc[mc][nf][3],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[mc][3], ws0.y, sa1[mc]),
                                                __fmul_rn(__fmul_rn(sa1[mc], ws1.y), r1_f[mc])));
                                    }
                                }
                                if ((nf & 1) == 1)
                                    asm volatile("" : "+r"(cur_s) : "f"(acc[0][nf - 1][0]));
                            }
                        }

                        } // if (step > 0)

                        if (step < get_nblks())
                        {
                            if constexpr (CB != 19u)
                            {
                                if (!get_am())
                                    loadMetaStage<CB, kBM>(sh, step & 1, get_bbeg() + step, step == 0);
                            }
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }

                    // Direct vectorized float2 epilogue (all 8 warps write in parallel, 0 staging barriers!).
                    // Uses evict-first `stcs_f2` when M > 128 to keep L2 clean, cached `float2` when M <= 128.
                    const volatile PrefillImma128Args &eva = sh.args;
                    const int l_tid = localTid();
                    const int l_warp = l_tid >> 5;
                    const int l_lane = l_tid & 31;
                    const int l_wm = l_warp >> 1;
                    const int l_wn = l_warp & 1;
                    const int l_M = eva.M;
                    const int l_N = eva.N;
                    const int row_base = eva.cur_rb;
                    const int col_base = eva.cur_cb;
                    const int l_co0 = (l_lane & 3) * 2;
                    const int m_base = l_wm * (kMChunks * 16);

                    float *dst0_p = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                        reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst0))));
                    float *out_base = dst0_p;
                    int out_ld = eva.ep_i0;
                    int out_col_base = col_base;
                    if constexpr (EpKind == PrefillEpilogueKind::QSASplitQGate)
                    {
                        float *dst1_p = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst1))));
                        if (dst1_p != nullptr)
                        {
                            const int head = col_base >> 9;
                            const int within = col_base & 511;
                            out_base = (within < 256) ? dst0_p : dst1_p;
                            out_col_base = head * 256 + ((within < 256) ? within : (within - 256));
                        }
                    }
                    else
                    {
                        const int l_sk = eva.sk;
                        const int l_ks = eva.cur_ks;
                        const int e_mode = eva.sk_mode;
                        if (kAllowInPlace && e_mode == 2 && l_sk > 1 && l_ks > 0)
                        {
                            float *part_p = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                                reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.partial_dst))));
                            out_base = part_p + static_cast<std::size_t>(l_ks - 1) * l_M * l_N;
                            out_ld = l_N;
                        }
                        else if constexpr (kIsSplitK)
                        {
                            if (l_sk > 1 && (!kAllowInPlace || e_mode == 0))
                            {
                                float *dst1_p = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                                    reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst1))));
                                out_base = dst1_p + static_cast<std::size_t>(l_ks) * l_M * l_N;
                            }
                            out_ld = l_N;
                        }
                    }
                    // Single-path vectorized float2 epilogue (compile-time stcs_f2 for BM=128 [M>=128],
                    // cached st.global.v2.f32 for BM=64 [M<128/small N]; avoids 3x epilogue .text bloat!).
                    const bool f2_ok = ((out_ld & 1) == 0) && ((out_col_base & 1) == 0) &&
                                       ((reinterpret_cast<std::uintptr_t>(out_base) & 7u) == 0u);
                    auto store_row_pair = [&](float *row_p, int oc0, int gc0, float v0, float v1) __attribute__((always_inline)) {
                        float *p = row_p + oc0;
                        if (f2_ok && gc0 + 1 < l_N)
                        {
                            if constexpr (kBM == 128)
                                stcs_f2(p, v0, v1);
                            else
                                *reinterpret_cast<float2 *>(p) = make_float2(v0, v1);
                        }
                        else
                        {
                            if (gc0 < l_N) p[0] = v0;
                            if (gc0 + 1 < l_N) p[1] = v1;
                        }
                    };
#pragma unroll
                    for (int mc = 0; mc < kMChunks; ++mc)
                    {
                        const int gr0 = row_base + m_base + mc * 16 + (l_lane >> 2);
                        if (gr0 < l_M)
                        {
                            float *row_p0 = out_base + static_cast<std::size_t>(gr0) * out_ld;
#pragma unroll
                            for (int nf = 0; nf < 8; ++nf)
                            {
                                const int loc_c = l_wn * 64 + nf * 8 + l_co0;
                                store_row_pair(row_p0, out_col_base + loc_c, col_base + loc_c,
                                               acc[mc][nf][0], acc[mc][nf][1]);
                            }
                        }
                        if (gr0 + 8 < l_M)
                        {
                            float *row_p1 = out_base + static_cast<std::size_t>(gr0 + 8) * out_ld;
#pragma unroll
                            for (int nf = 0; nf < 8; ++nf)
                            {
                                const int loc_c = l_wn * 64 + nf * 8 + l_co0;
                                store_row_pair(row_p1, out_col_base + loc_c, col_base + loc_c,
                                               acc[mc][nf][2], acc[mc][nf][3]);
                            }
                        }
                    }
                }
                __syncthreads();
                if (localTid() == 0)
                    sh.args.cur_tile = sh.args.cur_tile + sh.args.num_ctas;
                __syncthreads();
            }
#endif
        }

    } // namespace imma128_detail

    /**
     * @brief Persistent cooperative `BM={128,64}, BN=128, BK=32` signed-K32 `Q8_0 IMMA` launcher.
     *
     * Supports normal (`sk_mode=0`) and in-place Split-K (`sk_mode=2`, `ks=0->dst0`, `ks>=1->partial_dst`),
     * with optional column-major tile ordering (`col_major`) for L2 weight sharing across M-tiles.
     */
    template <uint8_t CB, PrefillEpilogueKind EpKind, int kBM = 128, unsigned kSkMask = 0u>
    static __device__ __forceinline__ void persistentImma128x128(
        PrefillImma128Shared &sh,
        const int8_t *A_codes,
        const float *A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *dst0,
        float *dst1,
        int ep_i0,
        int cta_id,
        int num_ctas,
        int split_k = 1,
        int sk_mode = 0,
        float *partial_dst = nullptr,
        bool col_major = false)
    {
        if (M <= 0 || w.n <= 0 || w.blocks_per_row == 0u || num_ctas <= 0)
            return;
        if (localTid() == 0)
        {
            sh.args.A_codes = A_codes;
            sh.args.A_scales = A_scales;
            sh.args.w_payload = w.payload;
            sh.args.w_scales = w.scales;
            sh.args.w_mins = w.mins;
            sh.args.dst0 = dst0;
            sh.args.dst1 = dst1;
            sh.args.partial_dst = partial_dst;
            sh.args.M = M;
            sh.args.N = w.n;
            sh.args.blocks = static_cast<int>(w.blocks_per_row);
            sh.args.ep_i0 = ep_i0;
            sh.args.cta_id = cta_id;
            sh.args.num_ctas = num_ctas;
            sh.args.sk_mode = sk_mode;
            sh.args.sk = ((EpKind == PrefillEpilogueKind::SplitKStore || sk_mode == 2) && split_k > 1)
                ? split_k : 1;
            sh.args.metadata_layout = w.metadata_layout;
            const bool is_coded = ((w.metadata_layout & 0x80u) != 0u);
            const bool can_async_meta = is_coded && (CB != 19u) &&
                (::llaminar2::nativeQuantisedLayoutCodeBitShift(w.metadata_layout) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u) &&
                ((reinterpret_cast<std::uintptr_t>(w.mins) & 15u) == 0u) &&
                (((CB == 8u) && ((w.n & 7) == 0)) || ((CB != 8u) && ((w.n & 31) == 0)));
            sh.args.fast_coded_b = can_async_meta ? uint8_t{2} : (is_coded ? uint8_t{1} : uint8_t{0});
            sh.args.fast_q8_sc = ((CB == 19u) && ((w.n & 7) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u)) ? uint8_t{1} : uint8_t{0};
            sh.args.col_major = col_major ? uint8_t{1} : uint8_t{0};
        }
        __syncthreads();
        imma128_detail::persistentImma128x128Body<CB, EpKind, kBM, kSkMask>(sh);
    }

    /** @brief Deterministic ascending-`ks` in-place Split-K fold (`dst0 += sum_{ks=1..sk-1} partial[ks-1]`). */
    static __device__ __forceinline__ void foldImma128SplitKInPlace(
        float *__restrict__ dst0,
        const float *__restrict__ partial_dst,
        int M,
        int N,
        int sk,
        int cta_id,
        int num_ctas)
    {
        if (sk <= 1 || M <= 0 || N <= 0)
            return;
        const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
        const int tid = localTid();
        const std::size_t stride = static_cast<std::size_t>(num_ctas) * 256u;
        const bool vec4_ok = ((total & 3u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(dst0) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(partial_dst) & 15u) == 0u);
        if (vec4_ok)
        {
            const std::size_t total4 = total >> 2;
            auto *d4 = reinterpret_cast<float4 *>(dst0);
            const bool st_cs = (M > 128);
#pragma unroll 1
            for (std::size_t i = static_cast<std::size_t>(cta_id) * 256u + tid; i < total4; i += stride)
            {
                float4 acc = st_cs ? ldcs_f4(dst0 + (i << 2)) : d4[i];
#pragma unroll 1
                for (int ks = 1; ks < sk; ++ks)
                {
                    const float4 pv = ldcs_f4(partial_dst + (static_cast<std::size_t>(ks - 1) * total4 + i) * 4u);
                    acc.x = __fadd_rn(acc.x, pv.x);
                    acc.y = __fadd_rn(acc.y, pv.y);
                    acc.z = __fadd_rn(acc.z, pv.z);
                    acc.w = __fadd_rn(acc.w, pv.w);
                }
                if (st_cs) stcs_f4(dst0 + (i << 2), acc);
                else       d4[i] = acc;
            }
        }
        else
        {
#pragma unroll 1
            for (std::size_t i = static_cast<std::size_t>(cta_id) * 256u + tid; i < total; i += stride)
            {
                float acc = dst0[i];
#pragma unroll 1
                for (int ks = 1; ks < sk; ++ks)
                    acc = __fadd_rn(acc, partial_dst[static_cast<std::size_t>(ks - 1) * total + i]);
                dst0[i] = acc;
            }
        }
    }
} // namespace llaminar2::cuda::retained_prefill
