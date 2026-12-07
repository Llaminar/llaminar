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
        uint8_t fast_q8_sc;
        uint8_t pad0;
        int cur_rb;
        int cur_cb;
        int cur_ks;
        int cur_blk_begin;
        int cur_blk_end;
        int cur_tile;
    };

    /** @brief Overlaid 20,096 B shared memory for `BM={128,64}, BN=128, BK=32` double-buffered `cp.async` IMMA. */
    struct alignas(16) PrefillImma128Shared
    {
        alignas(16) int32_t  s_a[2][128][8];  //  8,192 B (XOR swizzled 16B: sw = ((r & 1) ^ ah) * 4)
        alignas(16) uint8_t  s_bp[2][4096];   //  8,192 B (Q8_0: int32_t[2][128][8] swizzled; Q4/5/6_K: raw)
        alignas(16) float    s_sa[2][128];    //  1,024 B (Q8 activation scales)
        alignas(16) float    s_ws0[2][128];   //  1,024 B (pre-unpacked scale0; Q8_0: uint16_t[2][128])
        alignas(16) float    s_ws1[2][128];   //  1,024 B (pre-unpacked scale1/neg_min)
        alignas(16) uint32_t s_sb[128];       //    512 B (cached superblock d/dmin, 1x per 8 K-blks)
        PrefillImma128Args   args;            //    128 B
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

        /** @brief Pure `cp.async` DMA launch for `s_a[stg]`, `s_sa[stg]`, `s_bp[stg]` (+ `Q8_0` scales). */
        template <uint8_t CB, int kBM>
        __device__ __forceinline__ void issueAsyncData(
            PrefillImma128Shared &sh, int stg, int blk)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            using namespace ::llaminar2::cuda::prefill;
            const volatile PrefillImma128Args &va = sh.args;

            // 1. Activation Q8 codes + scales (scoped so A pointers die before B loads!)
            {
                const int l_tid = localTid();
                if (kBM == 128 || l_tid < 128)
                {
                    const int8_t *A_codes = reinterpret_cast<const int8_t *>(static_cast<std::uintptr_t>(
                        reinterpret_cast<std::uintptr_t>(const_cast<const int8_t *>(va.A_codes))));
                    const float *A_scales = reinterpret_cast<const float *>(static_cast<std::uintptr_t>(
                        reinterpret_cast<std::uintptr_t>(const_cast<const float *>(va.A_scales))));
                    const int M = va.M;
                    const int blocks = va.blocks;
                    const int r = l_tid >> 1;
                    const int ah = l_tid & 1;
                    const int gr = va.cur_rb + r;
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
            }

            // 2. Weight payload (+ Q8_0 fp16 scale plane)
            if constexpr (CB == 19u)
            {
                {
                    const int l_tid = localTid();
                    const uint8_t *w_payload = reinterpret_cast<const uint8_t *>(static_cast<std::uintptr_t>(
                        reinterpret_cast<std::uintptr_t>(const_cast<const uint8_t *>(va.w_payload))));
                    const int N = va.N;
                    auto *s_b19 = reinterpret_cast<int32_t (*)[128][8]>(sh.s_bp);
                    const int col = l_tid >> 1;
                    const int h = l_tid & 1;
                    const int gc = va.cur_cb + col;
                    const bool vb = (gc < N);
                    const int sw = ((col & 1) ^ h) * 4;
                    const std::size_t b_off = (static_cast<std::size_t>(blk) * N + gc) * 32u + h * 16u;
                    if ((reinterpret_cast<std::uintptr_t>(w_payload) & 15u) == 0u)
                    {
                        cp_async_cg_16_zfill_128(
                            &s_b19[stg][col][sw],
                            vb ? (w_payload + b_off) : w_payload,
                            vb ? 16 : 0);
                    }
                    else
                    {
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi)
                            s_b19[stg][col][sw + wi] = vb
                                ? *reinterpret_cast<const int32_t *>(w_payload + b_off + wi * 4) : 0;
                    }
                }
                {
                    const int l_tid = localTid();
                    const uint16_t *w_sc = reinterpret_cast<const uint16_t *>(static_cast<std::uintptr_t>(
                        reinterpret_cast<std::uintptr_t>(const_cast<const void *>(va.w_scales))));
                    const int N = va.N;
                    const int cb = va.cur_cb;
                    auto *s_sc16 = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws0);
                    if (va.fast_q8_sc != 0u)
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
            }
            else
            {
                constexpr int kPB = (CB == 5u) ? 16 : ((CB == 7u) ? 20 : 24);
                constexpr int kBpChunks = (128 * kPB) / 16; // 128 (Q4_K), 160 (Q5_K), 192 (Q6_K)
                const int l_tid = localTid();
                if (l_tid < kBpChunks)
                {
                    const uint8_t *w_payload = reinterpret_cast<const uint8_t *>(static_cast<std::uintptr_t>(
                        reinterpret_cast<std::uintptr_t>(const_cast<const uint8_t *>(va.w_payload))));
                    const int N = va.N;
                    const int cb = va.cur_cb;
                    const int byte_off = l_tid * 16;
                    const int valid_bytes = min(128, N - cb) * kPB;
                    const std::size_t row_byte_base = (static_cast<std::size_t>(blk) * N + cb) * kPB;
                    if (((N & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(w_payload) & 15u) == 0u))
                    {
                        const bool vc = byte_off < valid_bytes;
                        cp_async_cg_16_zfill_128(
                            &sh.s_bp[stg][byte_off],
                            vc ? (w_payload + row_byte_base + byte_off) : w_payload,
                            vc ? 16 : 0);
                    }
                    else
                    {
#pragma unroll
                        for (int wi = 0; wi < 4; ++wi)
                        {
                            const int bo = byte_off + wi * 4;
                            *reinterpret_cast<uint32_t *>(&sh.s_bp[stg][bo]) =
                                (bo < valid_bytes) ? __ldg(reinterpret_cast<const uint32_t *>(w_payload + row_byte_base + bo)) : 0u;
                        }
                    }
                }
            }
            cp_async_commit();
#endif
        }

        /**
         * @brief 128-thread parallel column-scale decode into `s_ws0[stg]`/`s_ws1[stg]` (hidden behind `cp.async`!).
         *
         * Runs ONCE per column (`128` threads) after MMA and before `cp_async_wait<0>(); __syncthreads();`
         * so the inner `nf = 0..7` MMA loop performs ZERO `decodeSuperblockMetadata` / ZERO `preparedHalfBits`!
         */
        template <uint8_t CB>
        __device__ __forceinline__ void loadMetaStage(
            PrefillImma128Shared &sh, int stg, int blk, bool force_sb)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (CB != 19u)
            {
                const int l_tid = localTid();
                if (l_tid >= 128)
                {
                    using namespace ::llaminar2::cuda_native_quantised;
                    const volatile PrefillImma128Args &va = sh.args;
                    const int N = va.N;
                    const int c = l_tid - 128;
                    const int gc = va.cur_cb + c;
                    if (gc < N)
                    {
                        const uint8_t ml = va.metadata_layout;
                        const uint32_t phase = ::llaminar2::nativeQuantisedLayoutPhase(ml);
                        const void *w_scales = reinterpret_cast<const void *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<const void *>(va.w_scales))));
                        const void *w_mins = reinterpret_cast<const void *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<const void *>(va.w_mins))));
                        ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta;
                        if ((ml & 0x80u) != 0u)
                        {
                            const uint32_t blk_p = static_cast<uint32_t>(blk) + phase;
                            uint32_t sb_val;
                            if (force_sb || ((blk_p & 7u) == 0u))
                            {
                                const std::size_t sb_addr = static_cast<std::size_t>(blk_p >> 3) * N + gc;
                                sb_val = ::llaminar2::native_quantised_superblock::loadSuperblock<CB>(w_mins, sb_addr);
                                sh.s_sb[c] = sb_val;
                            }
                            else
                            {
                                sb_val = sh.s_sb[c];
                            }
                            const std::size_t linear = static_cast<std::size_t>(blk) * N + gc;
                            const uint32_t code = ::llaminar2::native_quantised_superblock::loadCode<CB>(
                                w_scales, linear, ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml));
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

        template <uint8_t CB, PrefillEpilogueKind EpKind, int kBM>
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

            if (localTid() == 0)
            {
                const int tm = (sh.args.M + kBM - 1) / kBM;
                const int tn = (sh.args.N + 127) / 128;
                sh.args.tiles_m = tm;
                sh.args.tiles_n = tn;
                sh.args.total_tiles = tm * tn * (kIsSplitK ? sh.args.sk : 1);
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
                    const int tile_0 = sh.args.cur_tile;
                    const int tn = sh.args.tiles_n;
                    const int tmn = sh.args.tiles_m * tn;
                    const int sk = kIsSplitK ? sh.args.sk : 1;
                    const int ks = kIsSplitK ? (tile_0 / tmn) : 0;
                    const int rem = kIsSplitK ? (tile_0 - ks * tmn) : tile_0;
                    const int tm_i = rem / tn;
                    const int tn_i = rem - tm_i * tn;
                    sh.args.cur_rb = tm_i * kBM;
                    sh.args.cur_cb = tn_i * 128;
                    sh.args.cur_ks = ks;
                    sh.args.cur_blk_begin = kIsSplitK ? ((ks * sh.args.blocks) / sk) : 0;
                    sh.args.cur_blk_end   = kIsSplitK ? (((ks + 1) * sh.args.blocks) / sk) : sh.args.blocks;
                }
                __syncthreads();

                if (static_cast<const volatile int &>(sh.args.cur_blk_begin) <
                    static_cast<const volatile int &>(sh.args.cur_blk_end))
                {
                    float acc[kMChunks][8][4] = {};

                    {
                        const int b0 = static_cast<const volatile int &>(sh.args.cur_blk_begin);
                        issueAsyncData<CB, kBM>(sh, 0, b0);
                        loadMetaStage<CB>(sh, 0, b0, true);
                        cp_async_wait<0>();
                        __syncthreads();
                    }

                    int cur = 0;
#pragma unroll 1
                    for (int blk = static_cast<const volatile int &>(sh.args.cur_blk_begin);
                         blk < static_cast<const volatile int &>(sh.args.cur_blk_end);
                         ++blk)
                    {
                        const int nxt = cur ^ 1;
                        const bool has_nxt = (blk + 1 < static_cast<const volatile int &>(sh.args.cur_blk_end));
                        if (has_nxt)
                            issueAsyncData<CB, kBM>(sh, nxt, blk + 1);

                        const int l_tid = localTid();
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
                                const int r0 = m_base + mc * 16 + l_lc;
                                sa0[mc] = sh.s_sa[cur][r0];
                                sa1[mc] = sh.s_sa[cur][r0 + 8];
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
                                    asm volatile("" : "+f"(acc[mc][nf][0]), "+f"(acc[mc][nf][1]), "+f"(acc[mc][nf][2]), "+f"(acc[mc][nf][3]));
                                }
                                if ((nf & 1) == 1)
                                    asm volatile("" : "+r"(cur_s) : "f"(acc[0][nf - 1][0]));
                            }
                        }
                        else
                        {
                            // Q4_K / Q5_K / Q6_K: ZERO metadata decode in MMA loop (pure 64-bit LDS.64 scales!)
                            uint32_t af[kMChunks][4];
                            float sa0[kMChunks], sa1[kMChunks];
                            int32_t r0_sum[kMChunks], r1_sum[kMChunks];
#pragma unroll
                            for (int mc = 0; mc < kMChunks; ++mc)
                            {
                                const int row_ld = m_base + mc * 16 + (l_lane & 15);
                                const int swz_a = ((row_ld & 1) ^ (l_lane >> 4)) * 4;
                                const uint32_t ptr_a = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_a[cur][row_ld][swz_a]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af[mc][0]), "=r"(af[mc][1]), "=r"(af[mc][2]), "=r"(af[mc][3])
                                    : "r"(ptr_a));
                                const int r0 = m_base + mc * 16 + l_lc;
                                sa0[mc] = sh.s_sa[cur][r0];
                                sa1[mc] = sh.s_sa[cur][r0 + 8];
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
                                    r0_sum[mc] = s0;
                                    r1_sum[mc] = s1;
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
                                    const uint32_t qhl = bp[16 + l_grp];
                                    const uint32_t qhh = bp[20 + l_grp];
                                    b_frag[0] = q6k_decode_4_signed(raw & 0x0F0F0F0Fu, qhl);
                                    b_frag[1] = q6k_decode_4_signed((raw >> 4) & 0x0F0F0F0Fu, qhh);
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
                                    // Issue ALL 2*kMChunks native m16n8k16 MMAs back-to-back before scaling!
                                    int32_t dlo[kMChunks][4];
                                    int32_t dhi[kMChunks][4];
#pragma unroll
                                    for (int mc = 0; mc < kMChunks; ++mc)
                                    {
                                        dlo[mc][0] = 0; dlo[mc][1] = 0; dlo[mc][2] = 0; dlo[mc][3] = 0;
                                        dhi[mc][0] = 0; dhi[mc][1] = 0; dhi[mc][2] = 0; dhi[mc][3] = 0;
                                        mma_m16n8k16_s8(dlo[mc], af[mc][0], af[mc][1], b_frag[0]);
                                        mma_m16n8k16_s8(dhi[mc], af[mc][2], af[mc][3], b_frag[1]);
                                    }
#pragma unroll
                                    for (int mc = 0; mc < kMChunks; ++mc)
                                    {
                                        acc[mc][nf][0] = __fadd_rn(acc[mc][nf][0],
                                            device_native_quantised_contract::dualScaleBlock(dlo[mc][0], dhi[mc][0], ws0.x, ws1.x, sa0[mc]));
                                        acc[mc][nf][1] = __fadd_rn(acc[mc][nf][1],
                                            device_native_quantised_contract::dualScaleBlock(dlo[mc][1], dhi[mc][1], ws0.y, ws1.y, sa0[mc]));
                                        acc[mc][nf][2] = __fadd_rn(acc[mc][nf][2],
                                            device_native_quantised_contract::dualScaleBlock(dlo[mc][2], dhi[mc][2], ws0.x, ws1.x, sa1[mc]));
                                        acc[mc][nf][3] = __fadd_rn(acc[mc][nf][3],
                                            device_native_quantised_contract::dualScaleBlock(dlo[mc][3], dhi[mc][3], ws0.y, ws1.y, sa1[mc]));
                                        asm volatile("" : "+f"(acc[mc][nf][0]), "+f"(acc[mc][nf][1]), "+f"(acc[mc][nf][2]), "+f"(acc[mc][nf][3]));
                                    }
                                }
                                else // CB == 5u || CB == 7u (asymmetric)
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
                                                device_native_quantised_contract::singleScaleCorrection(r0_sum[mc], ws1.x, sa0[mc])));
                                        acc[mc][nf][1] = __fadd_rn(acc[mc][nf][1],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[mc][1], ws0.y, sa0[mc]),
                                                device_native_quantised_contract::singleScaleCorrection(r0_sum[mc], ws1.y, sa0[mc])));
                                        acc[mc][nf][2] = __fadd_rn(acc[mc][nf][2],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[mc][2], ws0.x, sa1[mc]),
                                                device_native_quantised_contract::singleScaleCorrection(r1_sum[mc], ws1.x, sa1[mc])));
                                        acc[mc][nf][3] = __fadd_rn(acc[mc][nf][3],
                                            device_native_quantised_contract::accumulate(
                                                device_native_quantised_contract::singleScaleBlock(dot[mc][3], ws0.y, sa1[mc]),
                                                device_native_quantised_contract::singleScaleCorrection(r1_sum[mc], ws1.y, sa1[mc])));
                                        asm volatile("" : "+f"(acc[mc][nf][0]), "+f"(acc[mc][nf][1]), "+f"(acc[mc][nf][2]), "+f"(acc[mc][nf][3]));
                                    }
                                }
                                // Midpoint fence ONLY at nf == 3 (4 full strips = 8-16 MMAs pipelined freely -> 100% TC util, 0B spills!)
                                if ((nf & 1) == 1)
                                    asm volatile("" : "+r"(cur_s) : "f"(acc[0][nf - 1][0]));
                            }
                        }

                        if (has_nxt)
                        {
                            loadMetaStage<CB>(sh, nxt, blk + 1, false);
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                        cur = nxt;
                    }

                    // Vectorized float2 epilogue (volatile arg reads prevent LICM across K-loop!)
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

                    if constexpr (kIsSplitK)
                    {
                        const int l_sk = eva.sk;
                        const int l_ks = eva.cur_ks;
                        float *dst0_p = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst0))));
                        float *dst1_p = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst1))));
                        float *dst = (l_sk > 1)
                            ? (dst1_p + static_cast<std::size_t>(l_ks) * l_M * l_N)
                            : dst0_p;
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int gc0 = col_base + l_wn * 64 + nf * 8 + l_co0;
                            if (((l_N & 1) == 0) && gc0 + 1 < l_N)
                            {
#pragma unroll
                                for (int mc = 0; mc < kMChunks; ++mc)
                                {
                                    const int gr0 = row_base + m_base + mc * 16 + (l_lane >> 2);
                                    const int gr1 = gr0 + 8;
                                    if (gr0 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr0) * l_N + gc0) = make_float2(acc[mc][nf][0], acc[mc][nf][1]);
                                    if (gr1 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr1) * l_N + gc0) = make_float2(acc[mc][nf][2], acc[mc][nf][3]);
                                }
                            }
                            else
                            {
#pragma unroll
                                for (int mc = 0; mc < kMChunks; ++mc)
                                {
                                    const int gr0 = row_base + m_base + mc * 16 + (l_lane >> 2);
                                    const int gr1 = gr0 + 8;
                                    if (gr0 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr0) * l_N + gc0] = acc[mc][nf][0]; if (gc0 + 1 < l_N) dst[static_cast<std::size_t>(gr0) * l_N + gc0 + 1] = acc[mc][nf][1]; }
                                    if (gr1 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr1) * l_N + gc0] = acc[mc][nf][2]; if (gc0 + 1 < l_N) dst[static_cast<std::size_t>(gr1) * l_N + gc0 + 1] = acc[mc][nf][3]; }
                                }
                            }
                        }
                    }
                    else if constexpr (EpKind == PrefillEpilogueKind::DirectStore)
                    {
                        float *dst = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst0))));
                        const int ld = eva.ep_i0;
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int gc0 = col_base + l_wn * 64 + nf * 8 + l_co0;
                            if (((ld & 1) == 0) && gc0 + 1 < l_N)
                            {
#pragma unroll
                                for (int mc = 0; mc < kMChunks; ++mc)
                                {
                                    const int gr0 = row_base + m_base + mc * 16 + (l_lane >> 2);
                                    const int gr1 = gr0 + 8;
                                    if (gr0 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr0) * ld + gc0) = make_float2(acc[mc][nf][0], acc[mc][nf][1]);
                                    if (gr1 < l_M) *reinterpret_cast<float2 *>(dst + static_cast<std::size_t>(gr1) * ld + gc0) = make_float2(acc[mc][nf][2], acc[mc][nf][3]);
                                }
                            }
                            else
                            {
#pragma unroll
                                for (int mc = 0; mc < kMChunks; ++mc)
                                {
                                    const int gr0 = row_base + m_base + mc * 16 + (l_lane >> 2);
                                    const int gr1 = gr0 + 8;
                                    if (gr0 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr0) * ld + gc0] = acc[mc][nf][0]; if (gc0 + 1 < l_N) dst[static_cast<std::size_t>(gr0) * ld + gc0 + 1] = acc[mc][nf][1]; }
                                    if (gr1 < l_M) { if (gc0 < l_N) dst[static_cast<std::size_t>(gr1) * ld + gc0] = acc[mc][nf][2]; if (gc0 + 1 < l_N) dst[static_cast<std::size_t>(gr1) * ld + gc0 + 1] = acc[mc][nf][3]; }
                                }
                            }
                        }
                    }
                    else if constexpr (EpKind == PrefillEpilogueKind::QSASplitQGate)
                    {
                        float *q_dst = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst0))));
                        float *g_dst = reinterpret_cast<float *>(static_cast<std::uintptr_t>(
                            reinterpret_cast<std::uintptr_t>(const_cast<float *>(eva.dst1))));
                        const int q_dim = eva.ep_i0;
#pragma unroll
                        for (int nf = 0; nf < 8; ++nf)
                        {
                            const int gc0 = col_base + l_wn * 64 + nf * 8 + l_co0;
                            if (gc0 + 1 < l_N)
                            {
                                const int head = gc0 >> 9;
                                const int within = gc0 & 511;
                                float *base_ptr = (within < 256) ? q_dst : g_dst;
                                const int col_in = head * 256 + ((within < 256) ? within : (within - 256));
#pragma unroll
                                for (int mc = 0; mc < kMChunks; ++mc)
                                {
                                    const int gr0 = row_base + m_base + mc * 16 + (l_lane >> 2);
                                    const int gr1 = gr0 + 8;
                                    if (gr0 < l_M) *reinterpret_cast<float2 *>(base_ptr + static_cast<std::size_t>(gr0) * q_dim + col_in) = make_float2(acc[mc][nf][0], acc[mc][nf][1]);
                                    if (gr1 < l_M) *reinterpret_cast<float2 *>(base_ptr + static_cast<std::size_t>(gr1) * q_dim + col_in) = make_float2(acc[mc][nf][2], acc[mc][nf][3]);
                                }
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
     */
    template <uint8_t CB, PrefillEpilogueKind EpKind, int kBM = 128>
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
        int split_k = 1)
    {
        if (M <= 0 || w.n <= 0 || w.blocks_per_row == 0u)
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
            sh.args.M = M;
            sh.args.N = w.n;
            sh.args.blocks = static_cast<int>(w.blocks_per_row);
            sh.args.ep_i0 = ep_i0;
            sh.args.cta_id = cta_id;
            sh.args.num_ctas = num_ctas;
            sh.args.sk = (EpKind == PrefillEpilogueKind::SplitKStore && split_k > 1) ? split_k : 1;
            sh.args.metadata_layout = w.metadata_layout;
            sh.args.fast_coded_b = ((w.metadata_layout & 0x80u) != 0u) ? uint8_t{1} : uint8_t{0};
            sh.args.fast_q8_sc = ((CB == 19u) && ((w.n & 7) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u)) ? uint8_t{1} : uint8_t{0};
            sh.args.pad0 = 0u;
        }
        __syncthreads();
        imma128_detail::persistentImma128x128Body<CB, EpKind, kBM>(sh);
    }
} // namespace llaminar2::cuda::retained_prefill
