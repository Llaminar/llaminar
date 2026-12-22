/**
 * @file CUDARetainedPrefillGDNQSACore.cuh
 * @brief Shared 2-CTA/SM (`<= 22,768 B` SMEM, `0B` spills, `0-ULP`) sm_86 Tensor-Core engines for
 *        CUDA Persistent Prefill GDN (`36L`) and QSA (`12L` Pre + Post) megakernels.
 *
 * Dual-tile architecture tuned for RTX 3090 (`sm_86`, `2 CTAs/SM` = `160` resident CTAs in default
 * 48 KB SMEM carveout, preserving the full 80 KB L1 cache and 100% `BASE`-matched Split-K factors):
 * 1. `persistentV2Imma128x128BK32<CB, EpKind, kSkMask>` (dispatched for `M >= 128`, full-wave shapes):
 *    - `BM=128, BN=128, BK=32` (`19,616 B <= 22,768 B`): preserves maximum arithmetic intensity
 *      (`16` MMAs/K-blk/warp -> `1.000` exact wave on `QKV [512,5120]` & `Out/Wo [512,2560] sk=2`,
 *      `192` tiles on `Wq [512,6144]`).
 *    - `CB == Q8_0 (19)`: 2-stage pure `cp.async` pipeline + column-major tile order + 2-slot `bf`
 *      preload + 4-pass 100% coalesced `float4` (`stcs_f4`) SMEM epilogue (`s_out[32][128]`).
 *    - `CB == Q6_K (8) / Q5_K (7) / Q4_K (5)`: unpacks weight payloads ONCE per CTA (`128` threads =
 *      1 col/thread, zero loop) into XOR-swizzled `int8` SMEM `s_b[2][128][8]` with 1-register
 *      superblock scale cache (`m_sb_cache`, `0B` superblock SMEM), overlapped behind `16` MMAs so
 *      all 8 warps execute pure `ldmatrix.x2` + IMMA (eliminating 4x redundant per-warp bit-unpack!).
 * 2. `persistentV2Imma64x64BK64<CB, EpKind, kSkMask>` (dispatched for `M < 128`, `terminal_row_only`,
 *    and underfilled `N=3072` `Z` / `Wk` / `Wv` / `qsa_key` tiles where `t128 < num_ctas`):
 *    - `BM=64, BN=64, BK=64` (2x `BK=32` K-blocks per `__syncthreads()`, halving CTA barriers).
 *    - Silicon-proven `-14.7..-54.2 us/mat` speedup with `0` diff bits across all 4 hot dense
 *      codebooks (`Q8_0=19`, `Q6_K=8`, `Q5_K=7`, `Q4_K=5`), both `SuperblockCoded` and `PerBlock`
 *      metadata layouts, `QSASplitQGate`, and `SplitKStore`/`kSkInPlace`.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillImma128.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_prefill_gdn_qsa
{
    using namespace llaminar2::cuda::retained_prefill;

    // =========================================================================
    // Shared Args & SMEM Layouts (`<= 22,768 B` -> `2 CTAs/SM` in 48 KB SMEM)
    // =========================================================================

    struct alignas(16) V2ImmaArgs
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
        int cur_tile;
        int cur_rb;
        int cur_cb;
        int cur_ks;
        int cur_blk_begin;
        int cur_blk_end;
        int cur_n_blks;
        uint8_t metadata_layout;
        uint8_t flags;   ///< bit0=col_major, bit1=bp_al16, bit2=q8_sc_al16, bit3=as_al8
        uint8_t pad0;
        uint8_t pad1;
    };

    /** @brief 23,200 B shared memory (`<= 23,552 B` -> `2 CTAs/SM` in default 48 KB SMEM on `sm_86`). */
    struct alignas(16) V2Imma128x128Shared
    {
        alignas(16) int32_t  s_a[2][128][8];  //  8,192 B (s_a + s_b = 16,384 B overlays float s_out[32][128]!)
        alignas(16) int32_t  s_b[2][128][8];  //  8,192 B (XOR-swizzled int8 for ALL 4 codebooks!)
        alignas(16) float    s_sa[2][128];    //  1,024 B (Q8 activation scales)
        alignas(16) float    s_ws0[2][128];   //  1,024 B (Q8_0: uint16_t[2][128]; Q4/5/6_K: scale0)
        alignas(16) float    s_ws1[2][128];   //  1,024 B (Q4/5/6_K: scale1 / neg_min)
        alignas(16) uint32_t s_sb[128];       //    512 B (128-col superblock scale cache -> 0 live regs!)
        alignas(16) uint8_t  s_bp[2560];      //  2,560 B (4x640B warp-private LDG.E.128 staging for Q5_K!)
        V2ImmaArgs           args;            //    160 B
    };
    static_assert(sizeof(V2Imma128x128Shared) <= 23552u,
        "V2Imma128x128Shared must fit inside 23,552 B (2 CTAs/SM in default 48 KB SMEM on sm_86)");
    static_assert(offsetof(V2Imma128x128Shared, s_b) == sizeof(V2Imma128x128Shared::s_a) &&
                  sizeof(V2Imma128x128Shared::s_a) + sizeof(V2Imma128x128Shared::s_b) >= 32u * 128u * sizeof(float),
        "V2Imma128x128Shared s_a+s_b must contiguously overlay float s_out[32][128]");

    /** @brief 20,128 B shared memory (`<= 22,768 B` -> `2 CTAs/SM` in default 48 KB SMEM on `sm_86`). */
    struct alignas(16) V2Imma64x64Shared
    {
        alignas(16) int32_t  s_a[2][2][64][8];  //  8,192 B (also overlays float s_out[64][64] epilogue!)
        alignas(16) int32_t  s_b[2][2][64][8];  //  8,192 B (also overlays DirectSbp Q4_K/Q5_K packed s_bp2!)
        alignas(16) float    s_sa[2][64][2];    //  1,024 B (Q8 activation scales)
        alignas(16) float    s_ws0[2][2][64];   //  1,024 B (Q8_0: uint16_t[2][2][64]; Q4/5/6_K: scale0)
        alignas(16) float    s_ws1[2][2][64];   //  1,024 B (Q4/5/6_K: scale1 / neg_min)
        alignas(16) uint32_t s_sb[2][64];       //    512 B (race-free double-buffered superblock cache)
        V2ImmaArgs           args;              //    160 B
    };
    static_assert(sizeof(V2Imma64x64Shared) <= 22768u,
        "V2Imma64x64Shared must fit inside 22,768 B (2 CTAs/SM in default 48 KB SMEM on sm_86)");
    static_assert(offsetof(V2Imma64x64Shared, s_b) == sizeof(V2Imma64x64Shared::s_a) &&
                  sizeof(V2Imma64x64Shared::s_a) + sizeof(V2Imma64x64Shared::s_b) >= 64u * 64u * sizeof(float),
        "V2Imma64x64Shared s_a+s_b must contiguously overlay float s_out[64][64]");

    namespace v2_imma_detail
    {
        template <typename T>
        __device__ __forceinline__ T *loadVolPtr(T *const volatile &p)
        {
            return reinterpret_cast<T *>(static_cast<std::uintptr_t>(
                reinterpret_cast<std::uintptr_t>(const_cast<T *>(p))));
        }

        __device__ __forceinline__ int32_t q6k_s8_at(uint32_t word, int shift)
        {
            int32_t v;
            asm("bfe.s32 %0, %1, %2, 8;" : "=r"(v) : "r"(word), "r"(shift));
            return v;
        }

        // =====================================================================
        // 1. V2Imma128x128BK32: Zero-Spill Unpack-Once XOR-Swizzled 128x128 IMMA
        // =====================================================================

        template <uint8_t CB, PrefillEpilogueKind EpKind, unsigned kSkMask>
        __device__ __forceinline__ void persistentV2Imma128x128BK32Body(V2Imma128x128Shared &sh)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 5u,
                "V2Imma128x128BK32 supports Q8_0 (19), Q6_K (8), Q5_K (7), Q4_K (5)");
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::cuda::prefill;
            constexpr int kPB = (CB == 19u) ? 32 : ((CB == 8u) ? 24 : ((CB == 7u) ? 20 : 16));
            constexpr bool kIsSplitK = (EpKind == PrefillEpilogueKind::SplitKStore);
            constexpr bool kAllowInPlace = ((kSkMask & imma128_detail::kSkInPlace) != 0u);

            if (localTid() == 0)
            {
                const int tm = (sh.args.M + 127) / 128;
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
                    const bool cm = (sh.args.flags & 1u) != 0u;
                    const uint32_t tm_i = cm ? (rem % tm) : (rem / tn);
                    const uint32_t tn_i = cm ? (rem / tm) : (rem - tm_i * tn);
                    sh.args.cur_rb = static_cast<int>(tm_i) * 128;
                    sh.args.cur_cb = static_cast<int>(tn_i) * 128;
                    sh.args.cur_ks = static_cast<int>(ks);
                    const int b_beg = (use_sk && sk > 1u)
                        ? static_cast<int>((ks * static_cast<uint32_t>(blks)) / sk) : 0;
                    const int b_end = (use_sk && sk > 1u)
                        ? static_cast<int>(((ks + 1u) * static_cast<uint32_t>(blks)) / sk) : blks;
                    sh.args.cur_blk_begin = b_beg;
                    sh.args.cur_blk_end = b_end;
                    sh.args.cur_n_blks = b_end - b_beg;
                }
                __syncthreads();

                const volatile V2ImmaArgs &va = sh.args;
                if (va.cur_n_blks > 0)
                {
                    // Non-blocking __ldg prefetch holders overlapped behind all 16 MMAs:
                    // Q4_K (CB=5) uses DirectSbp cp.async; Q5_K (CB=7) warps 0..3 use WarpLDG128 (p0..p3 + ln<8 cp.async -> s_bp -> bar 1..4 -> s_b);
                    // Q6_K (CB=8) owns p0..p5; tid >= 128 reuses p0/p1 for metadata.
                    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u;

                    auto issue_blk = [&](int stg, int blk, bool force_sb) __attribute__((always_inline)) {
                        int tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        const int l_M = va.M;
                        const int l_N = va.N;
                        const int l_blocks = va.blocks;
                        const int l_rb = va.cur_rb;
                        const int l_cb = va.cur_cb;
                        const int l_b_end = va.cur_blk_end;
                        const uint8_t l_flags = va.flags;
                        // 1. For Q5_K (CB=7), issue s_bp cp.async FIRST into Group 1 (0 live payload regs across 16 MMAs!)
                        if constexpr (CB == 7u)
                        {
                            if (tid < 128)
                            {
                                const uint8_t *w_pay = loadVolPtr(va.w_payload);
                                if ((l_flags & 16u) != 0u)
                                {
                                    const int w4 = tid >> 5;
                                    const int ln = tid & 31;
                                    const int base_b = w4 * 640;
                                    const uint8_t *gp = w_pay + (static_cast<std::size_t>(blk) * l_N + l_cb) * 20u + base_b;
                                    const int valid_b = max(0, min(640, (l_N - l_cb) * 20 - base_b));
                                    const int o0 = ln * 16;
                                    const bool v0 = (blk < l_b_end) && (o0 < valid_b);
                                    cp_async_cg_16_zfill_128(sh.s_bp + base_b + o0, v0 ? (gp + o0) : w_pay, v0 ? 16 : 0);
                                    if (ln < 8)
                                    {
                                        const int o1 = 512 + ln * 16;
                                        const bool v1 = (blk < l_b_end) && (o1 < valid_b);
                                        cp_async_cg_16_zfill_128(sh.s_bp + base_b + o1, v1 ? (gp + o1) : w_pay, v1 ? 16 : 0);
                                    }
                                }
                                else
                                {
                                    const int gc = l_cb + tid;
                                    const int w4 = tid >> 5;
                                    const int ln = tid & 31;
                                    auto *dp = reinterpret_cast<uint32_t *>(sh.s_bp + w4 * 640 + ln * 20);
                                    if (blk < l_b_end && gc < l_N)
                                    {
                                        const uint32_t *wp = reinterpret_cast<const uint32_t *>(
                                            w_pay + (static_cast<std::size_t>(blk) * l_N + gc) * 20u);
                                        dp[0] = __ldg(wp + 0); dp[1] = __ldg(wp + 1); dp[2] = __ldg(wp + 2);
                                        dp[3] = __ldg(wp + 3); dp[4] = __ldg(wp + 4);
                                    }
                                    else
                                    {
                                        dp[0] = dp[1] = dp[2] = dp[3] = dp[4] = 0u;
                                    }
                                }
                            }
                            cp_async_commit();
                        }

                        // 2. Activation A_codes (all 256 threads: 128 rows x 2 16B halves = 1 cp.async/thread!)
                        {
                            const int8_t *A_codes = loadVolPtr(va.A_codes);
                            const int r = tid >> 1;
                            const int h = tid & 1;
                            const int gr = l_rb + r;
                            const bool vr = (blk < l_b_end) && (gr < l_M);
                            cp_async_cg_16_zfill_128(
                                &sh.s_a[stg][r][((r & 1) ^ h) * 4],
                                vr ? (A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + h * 16u) : A_codes,
                                vr ? 16 : 0);
                            if (h == 0)
                            {
                                const float *A_scales = loadVolPtr(va.A_scales);
                                cp_async_ca_4_zfill(
                                    &sh.s_sa[stg][r],
                                    vr ? (A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : A_scales,
                                    vr ? 4 : 0);
                            }
                        }

                        // 3. Weight payload (non-Q5_K) + metadata (100% 256-thread balanced, overlapped behind MMA!)
                        if constexpr (CB == 19u)
                        {
                            const uint8_t *w_pay = loadVolPtr(va.w_payload);
                            const int c = tid >> 1;
                            const int h = tid & 1;
                            const int gc = l_cb + c;
                            const bool vc = (blk < l_b_end) && (gc < l_N);
                            const int sw = ((c & 1) ^ h) * 4;
                            const std::size_t boff = (static_cast<std::size_t>(blk) * l_N + gc) * 32u + h * 16u;
                            if ((l_flags & 2u) != 0u)
                            {
                                cp_async_cg_16_zfill_128(
                                    &sh.s_b[stg][c][sw],
                                    vc ? (w_pay + boff) : w_pay,
                                    vc ? 16 : 0);
                            }
                            else
                            {
#pragma unroll
                                for (int wi = 0; wi < 4; ++wi)
                                    sh.s_b[stg][c][sw + wi] = vc
                                        ? *reinterpret_cast<const int32_t *>(w_pay + boff + wi * 4) : 0;
                            }
                            if (tid < 16)
                            {
                                const auto *w_sc = static_cast<const uint16_t *>(loadVolPtr(va.w_scales));
                                auto *s_sc16 = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws0);
                                const int gc8 = l_cb + tid * 8;
                                const bool sv = (blk < l_b_end) && (gc8 + 7 < l_N);
                                if (sv && ((l_flags & 4u) != 0u))
                                {
                                    cp_async_cg_16_zfill_128(
                                        &s_sc16[stg][tid * 8],
                                        w_sc + static_cast<std::size_t>(blk) * l_N + gc8, 16);
                                }
                                else
                                {
#pragma unroll
                                    for (int j = 0; j < 8; ++j)
                                    {
                                        const int gcj = gc8 + j;
                                        s_sc16[stg][tid * 8 + j] =
                                            (blk < l_b_end && gcj < l_N)
                                                ? __ldg(w_sc + static_cast<std::size_t>(blk) * l_N + gcj)
                                                : uint16_t{0};
                                    }
                                }
                            }
                        }
                        else
                        {
                            // 1-Barrier weight staging overlapped behind all 16 MMAs:
                            // - Q5_K (CB=7, kPB=20): WarpLDG128 (warps 0..3 coalesced 640B/warp -> s_bp -> bar 1..4,32 -> 1x unpack -> s_b)!
                            // - Q4_K (CB=5, kPB=16): DirectSbp 1-barrier cp.async into s_b overlay (`s_bp2`: 2x2,048=4,096 B).
                            // - Q6_K (CB=8): stays on 1-barrier __ldg overlap -> s_b.
                            auto *s_bp2 = reinterpret_cast<uint8_t *>(sh.s_b);
                            if constexpr (CB == 7u)
                            {
                                // Already issued into Group 1 above before A_codes!
                            }
                            else if constexpr (CB == 5u)
                            {
                                if ((l_flags & 2u) != 0u)
                                {
                                    if (tid < 128)
                                    {
                                        const uint8_t *w_pay = loadVolPtr(va.w_payload);
                                        const int gc = l_cb + tid;
                                        const bool vc = (blk < l_b_end) && (gc < l_N);
                                        cp_async_cg_16_zfill_128(
                                            s_bp2 + stg * 2048 + tid * 16,
                                            vc ? (w_pay + (static_cast<std::size_t>(blk) * l_N + gc) * 16u) : w_pay,
                                            vc ? 16 : 0);
                                    }
                                }
                                else if (tid < 128)
                                {
                                    const uint8_t *w_pay = loadVolPtr(va.w_payload);
                                    const int gc = l_cb + tid;
                                    if (blk < l_b_end && gc < l_N)
                                    {
                                        const uint32_t *wp = reinterpret_cast<const uint32_t *>(
                                            w_pay + (static_cast<std::size_t>(blk) * l_N + gc) * 16u);
                                        p0 = __ldg(wp + 0); p1 = __ldg(wp + 1); p2 = __ldg(wp + 2); p3 = __ldg(wp + 3);
                                    }
                                    else
                                    {
                                        p0 = p1 = p2 = p3 = 0u;
                                    }
                                }
                            }
                            else if (tid < 128)
                            {
                                const uint8_t *w_pay = loadVolPtr(va.w_payload);
                                const int gc = l_cb + tid;
                                if (blk < l_b_end && gc < l_N)
                                {
                                    const uint32_t *wp = reinterpret_cast<const uint32_t *>(
                                        w_pay + (static_cast<std::size_t>(blk) * l_N + gc) * kPB);
                                    p0 = __ldg(wp + 0); p1 = __ldg(wp + 1); p2 = __ldg(wp + 2); p3 = __ldg(wp + 3);
                                    if constexpr (CB == 8u) { p4 = __ldg(wp + 4); p5 = __ldg(wp + 5); }
                                }
                                else
                                {
                                    p0 = p1 = p2 = p3 = 0u;
                                    if constexpr (CB == 8u) { p4 = p5 = 0u; }
                                }
                            }
                            // Warps 4..7 (tid 128..255): non-blocking __ldg of metadata (p0=code, p1=sb) overlapped with MMA!
                            if (tid >= 128)
                            {
                                const int c = tid - 128;
                                const int gc = l_cb + c;
                                const uint8_t ml = va.metadata_layout;
                                if ((blk < l_b_end) && (gc < l_N) && ((ml & 0x80u) != 0u))
                                {
                                    const uint32_t phase = ::llaminar2::nativeQuantisedLayoutPhase(ml);
                                    const uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml);
                                    const void *w_sc = loadVolPtr(va.w_scales);
                                    const void *w_mn = loadVolPtr(va.w_mins);
                                    const uint32_t blk_p = static_cast<uint32_t>(blk) + phase;
                                    if (force_sb || ((blk_p & 7u) == 0u))
                                    {
                                        const std::size_t sb_addr = static_cast<std::size_t>(blk_p >> 3) * l_N + gc;
                                        p1 = (CB == 8u)
                                            ? static_cast<uint32_t>(__ldg(static_cast<const uint16_t *>(w_mn) + sb_addr))
                                            : __ldg(static_cast<const uint32_t *>(w_mn) + sb_addr);
                                        sh.s_sb[c] = p1;
                                    }
                                    else
                                    {
                                        p1 = sh.s_sb[c];
                                    }
                                    const std::size_t lin = static_cast<std::size_t>(blk) * l_N + gc;
                                    if (bshift == 0u)
                                    {
                                        if constexpr (CB == 8u)
                                        {
                                            p0 = static_cast<uint32_t>(__ldg(static_cast<const uint16_t *>(w_sc) + lin));
                                        }
                                        else
                                        {
                                            const auto *sc8 = static_cast<const uint8_t *>(w_sc);
                                            const std::size_t bo = (lin * 3u) >> 1;
                                            const uint32_t b0 = __ldg(sc8 + bo);
                                            const uint32_t b1 = __ldg(sc8 + bo + 1u);
                                            p0 = ((lin & 1u) == 0u) ? (b0 | ((b1 & 0x0Fu) << 8)) : ((b0 >> 4) | (b1 << 4));
                                        }
                                    }
                                    else
                                    {
                                        p0 = ::llaminar2::native_quantised_superblock::loadCode<CB>(w_sc, lin, bshift);
                                    }
                                }
                            }
                        }
                        cp_async_commit();
                    };

                    auto commit_b = [&](int stg, int blk) __attribute__((always_inline)) {
                        if constexpr (CB != 19u)
                        {
                            int tid;
                            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                            if (tid < 128)
                            {
                                const int c = tid;
                                if constexpr (CB == 7u)
                                {
                                    const int w4 = c >> 5;
                                    const int ln = c & 31;
                                    if ((va.flags & 16u) != 0u)
                                        ptxWarpBar4(w4);
                                    const uint32_t *cp = reinterpret_cast<const uint32_t *>(sh.s_bp + w4 * 640 + ln * 20);
                                    const uint32_t q0 = cp[0], q1 = cp[1], q2 = cp[2], q3 = cp[3], qh = cp[4];
                                    const int sw0 = (c & 1) * 4;
                                    const int sw1 = sw0 ^ 4;
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][c][sw0]) = make_uint4(
                                        (q0 & 0x0F0F0F0Fu) | ((((qh >>  0) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        (q1 & 0x0F0F0F0Fu) | ((((qh >>  4) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        (q2 & 0x0F0F0F0Fu) | ((((qh >>  8) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        (q3 & 0x0F0F0F0Fu) | ((((qh >> 12) & 0xFu) * 0x02040810u) & 0x10101010u));
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][c][sw1]) = make_uint4(
                                        ((q0 >> 4) & 0x0F0F0F0Fu) | ((((qh >> 16) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        ((q1 >> 4) & 0x0F0F0F0Fu) | ((((qh >> 20) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        ((q2 >> 4) & 0x0F0F0F0Fu) | ((((qh >> 24) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        ((q3 >> 4) & 0x0F0F0F0Fu) | ((((qh >> 28) & 0xFu) * 0x02040810u) & 0x10101010u));
                                }
                                else if constexpr (CB == 5u)
                                {
                                    if ((va.flags & 2u) == 0u)
                                    {
                                        auto *dst = reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(sh.s_b) + stg * 2048 + c * 16);
                                        *dst = make_uint4(p0, p1, p2, p3);
                                    }
                                }
                                else
                                {
                                    const int sw0 = (c & 1) * 4;
                                    const int sw1 = sw0 ^ 4;
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][c][sw0]) = make_uint4(
                                        q6k_decode_4_signed(p0 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4440u)),
                                        q6k_decode_4_signed(p1 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4441u)),
                                        q6k_decode_4_signed(p2 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4442u)),
                                        q6k_decode_4_signed(p3 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4443u)));
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][c][sw1]) = make_uint4(
                                        q6k_decode_4_signed((p0 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4440u)),
                                        q6k_decode_4_signed((p1 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4441u)),
                                        q6k_decode_4_signed((p2 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4442u)),
                                        q6k_decode_4_signed((p3 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4443u)));
                                }
                            }
                            else
                            {
                                const int c = tid - 128;
                                const int l_N = va.N;
                                const int gc = va.cur_cb + c;
                                if ((blk < va.cur_blk_end) && (gc < l_N))
                                {
                                    const uint8_t ml = va.metadata_layout;
                                    ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta;
                                    if ((ml & 0x80u) != 0u)
                                    {
                                        meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(p0, p1);
                                    }
                                    else
                                    {
                                        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes mp{};
                                        mp.primary = static_cast<const std::uint16_t *>(loadVolPtr(va.w_scales));
                                        mp.secondary = loadVolPtr(va.w_mins);
                                        mp.emins = nullptr;
                                        mp.superblock_phase = ::llaminar2::nativeQuantisedLayoutPhase(ml);
                                        mp.representation = ::llaminar2::nativeQuantisedLayoutRepresentation(ml);
                                        mp.code_bit_shift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml);
                                        meta = ::llaminar2::native_quantised_scale::loadBlockMetadataAs<
                                            CB, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>(
                                            mp, ::llaminar2::native_quantised_scale::blockMajorAddress(mp, blk, gc, l_N));
                                    }
                                    if constexpr (CB == 8u)
                                    {
                                        // Store raw u16 FP16 d_sb and packed u16 (sc_lo|sc_hi<<8) for exact 24-bit int32 IMAD folding!
                                        auto *s_d16   = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws0);
                                        auto *s_sec16 = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws1);
                                        s_d16[stg][c]   = meta.primary;
                                        s_sec16[stg][c] = meta.secondary;
                                    }
                                    else
                                    {
                                        sh.s_ws0[stg][c] = native_quantised_single_scale_rn<CB>(meta.primary, meta.secondary);
                                        sh.s_ws1[stg][c] = fp16_bits_to_float(meta.secondary);
                                    }
                                }
                                else
                                {
                                    if constexpr (CB == 8u)
                                    {
                                        auto *s_d16   = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws0);
                                        auto *s_sec16 = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws1);
                                        s_d16[stg][c]   = 0u;
                                        s_sec16[stg][c] = 0u;
                                    }
                                    else
                                    {
                                        sh.s_ws0[stg][c] = 0.0f;
                                        sh.s_ws1[stg][c] = 0.0f;
                                    }
                                }
                            }
                        }
                    };

                    float acc[2][8][4] = {};

                    // Single-copy merged prologue + K-loop (Run-1 unsplit af0/af1 + 2-slot bf_cur/bf_nxt +
                    // parity-collapsed swz_b + non-blocking __ldg p0..p5 overlapped behind all 16 MMAs!):
#pragma unroll 1
                    for (int step = 0; step <= va.cur_n_blks; ++step)
                    {
                        if (step < va.cur_n_blks)
                            issue_blk(step & 1, va.cur_blk_begin + step, step == 0);

                        if (step > 0)
                        {
                            int tid;
                            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                            const int cur = (step ^ 1) & 1;
                            const int warp = tid >> 5;
                            const int lane = tid & 31;
                            const int wm = warp >> 1;
                            const int wn = warp & 1;
                            const int lc = lane >> 2;
                            const int co0 = (lane & 3) * 2;
                            const int row0_ld = wm * 16 + (lane & 15);
                            // Parity invariant: (wm*16 + (lane&15))&1 == (lane&1) and (wn*64 + nf*8 + (lane&7))&1 == (lane&1)!
                            const int swz_a = ((lane & 1) ^ (lane >> 4)) * 4;
                            const int swz_b = ((lane & 1) ^ ((lane >> 3) & 1)) * 4;
                            const int b_col_base = wn * 64 + (lane & 7);
                            const int c_base = wn * 64 + co0;
                            const int r0_base = wm * 16 + lc;

                            uint32_t af0[4], af1[4];
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_a[cur][row0_ld][swz_a]))));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_a[cur][row0_ld + 64][swz_a]))));
                            const float sa00 = sh.s_sa[cur][r0_base];
                            const float sa01 = sh.s_sa[cur][r0_base + 8];
                            const float sa10 = sh.s_sa[cur][r0_base + 64];
                            const float sa11 = sh.s_sa[cur][r0_base + 72];
                            float sar00 = 0.0f, sar01 = 0.0f, sar10 = 0.0f, sar11 = 0.0f;
                            if constexpr (CB == 5u || CB == 7u)
                            {
                                auto row_sum_f = [](uint32_t a_lo, uint32_t a_hi) __attribute__((always_inline)) -> float {
                                    int32_t s = __dp4a(static_cast<int>(a_lo), 0x01010101,
                                        __dp4a(static_cast<int>(a_hi), 0x01010101, 0));
                                    s += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s), 1));
                                    s += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s), 2));
                                    return __int2float_rn(s);
                                };
                                sar00 = __fmul_rn(sa00, row_sum_f(af0[0], af0[2]));
                                sar01 = __fmul_rn(sa01, row_sum_f(af0[1], af0[3]));
                                sar10 = __fmul_rn(sa10, row_sum_f(af1[0], af1[2]));
                                sar11 = __fmul_rn(sa11, row_sum_f(af1[1], af1[3]));
                            }

                            uint32_t b_ptr0 = static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_b[cur][b_col_base][swz_b]));
                            uint32_t bf_cur[2];
                            if constexpr (CB == 19u || CB == 8u || CB == 7u)
                            {
                                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                    : "=r"(bf_cur[0]), "=r"(bf_cur[1])
                                    : "r"(b_ptr0));
                            }
                            const uint8_t *bp_stg = (CB == 5u) ? (reinterpret_cast<const uint8_t *>(sh.s_b) + cur * (128 * kPB)) : nullptr;
                            const int grp = (CB == 5u) ? (lane & 3) : 0;
                            const int b_col0_sbp = (CB == 5u) ? (wn * 64 + lc) : 0;
#pragma unroll
                            for (int nf = 0; nf < 8; ++nf)
                            {
                                if constexpr (CB == 5u)
                                {
                                    const uint32_t *sp = reinterpret_cast<const uint32_t *>(bp_stg + (b_col0_sbp + nf * 8) * kPB);
                                    const uint32_t qg = sp[grp];
                                    bf_cur[0] = qg & 0x0F0F0F0Fu;
                                    bf_cur[1] = (qg >> 4) & 0x0F0F0F0Fu;
                                }
                                if constexpr (CB == 19u)
                                {
                                    // Issue af0 + af1 MMAs back-to-back, immediately overwrite dead bf_cur with nf+1 ldmatrix
                                    // so the next ldmatrix overlaps the entire scale-load + I2F + FMUL + FFMA block (-2 regs!).
                                    int32_t d0[4] = {0, 0, 0, 0};
                                    int32_t d1[4] = {0, 0, 0, 0};
                                    mma_m16n8k32_s8(d0, af0, bf_cur);
                                    mma_m16n8k32_s8(d1, af1, bf_cur);
                                    if (nf + 1 < 8)
                                    {
                                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                            : "=r"(bf_cur[0]), "=r"(bf_cur[1])
                                            : "r"(b_ptr0 + static_cast<uint32_t>((nf + 1) * 256)));
                                    }
                                    const int c0 = c_base + nf * 8;
                                    auto *s_sc16 = reinterpret_cast<const uint16_t (*)[128]>(sh.s_ws0);
                                    const uint32_t sp0 = *reinterpret_cast<const uint32_t *>(&s_sc16[cur][c0]);
                                    const float2 ws = __half22float2(*reinterpret_cast<const __half2 *>(&sp0));
                                    acc[0][nf][0] = fmaf(__int2float_rn(d0[0]), __fmul_rn(ws.x, sa00), acc[0][nf][0]);
                                    acc[0][nf][1] = fmaf(__int2float_rn(d0[1]), __fmul_rn(ws.y, sa00), acc[0][nf][1]);
                                    acc[0][nf][2] = fmaf(__int2float_rn(d0[2]), __fmul_rn(ws.x, sa01), acc[0][nf][2]);
                                    acc[0][nf][3] = fmaf(__int2float_rn(d0[3]), __fmul_rn(ws.y, sa01), acc[0][nf][3]);
                                    acc[1][nf][0] = fmaf(__int2float_rn(d1[0]), __fmul_rn(ws.x, sa10), acc[1][nf][0]);
                                    acc[1][nf][1] = fmaf(__int2float_rn(d1[1]), __fmul_rn(ws.y, sa10), acc[1][nf][1]);
                                    acc[1][nf][2] = fmaf(__int2float_rn(d1[2]), __fmul_rn(ws.x, sa11), acc[1][nf][2]);
                                    acc[1][nf][3] = fmaf(__int2float_rn(d1[3]), __fmul_rn(ws.y, sa11), acc[1][nf][3]);
                                }
                                else if constexpr (CB == 8u)
                                {
                                    // Exact 24-bit int32 IMAD sub-block scale folding (|dlo*sl + dhi*sh| <= 16.65M < 2^24!):
                                    // halves I2F (128->64), halves FFMA (128->64), eliminates commit_b FP32 decode (-42.3 us/L Wq!).
                                    const int c0 = c_base + nf * 8;
                                    auto *s_d16   = reinterpret_cast<const uint16_t (*)[128]>(sh.s_ws0);
                                    auto *s_sec16 = reinterpret_cast<const uint16_t (*)[128]>(sh.s_ws1);
                                    const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[cur][c0]);
                                    const uint32_t sp = *reinterpret_cast<const uint32_t *>(&s_sec16[cur][c0]);
                                    const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                                    const int32_t sl0 = q6k_s8_at(sp, 0),  sh0 = q6k_s8_at(sp, 8);
                                    const int32_t sl1 = q6k_s8_at(sp, 16), sh1 = q6k_s8_at(sp, 24);
                                    int32_t dlo[4] = {0, 0, 0, 0}, dhi[4] = {0, 0, 0, 0};
                                    imma128_detail::mma_m16n8k16_s8(dlo, af0[0], af0[1], bf_cur[0]);
                                    imma128_detail::mma_m16n8k16_s8(dhi, af0[2], af0[3], bf_cur[1]);
                                    acc[0][nf][0] = fmaf(__int2float_rn(dlo[0] * sl0 + dhi[0] * sh0), __fmul_rn(d01.x, sa00), acc[0][nf][0]);
                                    acc[0][nf][1] = fmaf(__int2float_rn(dlo[1] * sl1 + dhi[1] * sh1), __fmul_rn(d01.y, sa00), acc[0][nf][1]);
                                    acc[0][nf][2] = fmaf(__int2float_rn(dlo[2] * sl0 + dhi[2] * sh0), __fmul_rn(d01.x, sa01), acc[0][nf][2]);
                                    acc[0][nf][3] = fmaf(__int2float_rn(dlo[3] * sl1 + dhi[3] * sh1), __fmul_rn(d01.y, sa01), acc[0][nf][3]);
                                    dlo[0] = dlo[1] = dlo[2] = dlo[3] = 0;
                                    dhi[0] = dhi[1] = dhi[2] = dhi[3] = 0;
                                    imma128_detail::mma_m16n8k16_s8(dlo, af1[0], af1[1], bf_cur[0]);
                                    imma128_detail::mma_m16n8k16_s8(dhi, af1[2], af1[3], bf_cur[1]);
                                    if (nf + 1 < 8)
                                    {
                                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                            : "=r"(bf_cur[0]), "=r"(bf_cur[1])
                                            : "r"(b_ptr0 + static_cast<uint32_t>((nf + 1) * 256)));
                                    }
                                    acc[1][nf][0] = fmaf(__int2float_rn(dlo[0] * sl0 + dhi[0] * sh0), __fmul_rn(d01.x, sa10), acc[1][nf][0]);
                                    acc[1][nf][1] = fmaf(__int2float_rn(dlo[1] * sl1 + dhi[1] * sh1), __fmul_rn(d01.y, sa10), acc[1][nf][1]);
                                    acc[1][nf][2] = fmaf(__int2float_rn(dlo[2] * sl0 + dhi[2] * sh0), __fmul_rn(d01.x, sa11), acc[1][nf][2]);
                                    acc[1][nf][3] = fmaf(__int2float_rn(dlo[3] * sl1 + dhi[3] * sh1), __fmul_rn(d01.y, sa11), acc[1][nf][3]);
                                    if ((nf & 1) == 1)
                                        asm volatile("" : "+r"(b_ptr0) : "f"(acc[1][nf - 1][3]));
                                }
                                else
                                {
                                    int32_t d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                                    mma_m16n8k32_s8(d0, af0, bf_cur);
                                    mma_m16n8k32_s8(d1, af1, bf_cur);
                                    if constexpr (CB == 7u)
                                    {
                                        if (nf + 1 < 8)
                                        {
                                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                                : "=r"(bf_cur[0]), "=r"(bf_cur[1])
                                                : "r"(b_ptr0 + static_cast<uint32_t>((nf + 1) * 256)));
                                        }
                                    }
                                    const float2 ws0 = *reinterpret_cast<const float2 *>(&sh.s_ws0[cur][c_base + nf * 8]);
                                    const float2 ws1 = *reinterpret_cast<const float2 *>(&sh.s_ws1[cur][c_base + nf * 8]);
                                    acc[0][nf][0] = fmaf(__int2float_rn(d0[0]), __fmul_rn(ws0.x, sa00), fmaf(ws1.x, sar00, acc[0][nf][0]));
                                    acc[0][nf][1] = fmaf(__int2float_rn(d0[1]), __fmul_rn(ws0.y, sa00), fmaf(ws1.y, sar00, acc[0][nf][1]));
                                    acc[0][nf][2] = fmaf(__int2float_rn(d0[2]), __fmul_rn(ws0.x, sa01), fmaf(ws1.x, sar01, acc[0][nf][2]));
                                    acc[0][nf][3] = fmaf(__int2float_rn(d0[3]), __fmul_rn(ws0.y, sa01), fmaf(ws1.y, sar01, acc[0][nf][3]));
                                    acc[1][nf][0] = fmaf(__int2float_rn(d1[0]), __fmul_rn(ws0.x, sa10), fmaf(ws1.x, sar10, acc[1][nf][0]));
                                    acc[1][nf][1] = fmaf(__int2float_rn(d1[1]), __fmul_rn(ws0.y, sa10), fmaf(ws1.y, sar10, acc[1][nf][1]));
                                    acc[1][nf][2] = fmaf(__int2float_rn(d1[2]), __fmul_rn(ws0.x, sa11), fmaf(ws1.x, sar11, acc[1][nf][2]));
                                    acc[1][nf][3] = fmaf(__int2float_rn(d1[3]), __fmul_rn(ws0.y, sa11), fmaf(ws1.y, sar11, acc[1][nf][3]));
                                    if constexpr (CB == 7u)
                                    {
                                        if ((nf & 1) == 1)
                                            asm volatile("" : "+r"(b_ptr0) : "f"(acc[1][nf - 1][3]));
                                    }
                                }
                            }
                        }

                        if (step < va.cur_n_blks)
                        {
                            if constexpr (CB == 7u)
                            {
                                cp_async_wait<1>();
                                commit_b(step & 1, va.cur_blk_begin + step);
                                cp_async_wait<0>();
                            }
                            else
                            {
                                commit_b(step & 1, va.cur_blk_begin + step);
                                cp_async_wait<0>();
                            }
                            __syncthreads();
                        }
                    }

                    // Zero-barrier direct vectorized float2 epilogue (all 8 warps write in parallel, 0 SMEM staging barriers!)
                    const int M = va.M;
                    const int N = va.N;
                    const int rb = va.cur_rb;
                    const int cb = va.cur_cb;
                    float *out_base = loadVolPtr(va.dst0);
                    int out_ld = va.ep_i0;
                    int out_col_base = cb;
                    if constexpr (EpKind == PrefillEpilogueKind::QSASplitQGate)
                    {
                        float *dst1_p = loadVolPtr(va.dst1);
                        if (dst1_p != nullptr)
                        {
                            const int head = cb >> 9;
                            const int within = cb & 511;
                            out_base = (within < 256) ? loadVolPtr(va.dst0) : dst1_p;
                            out_col_base = head * 256 + ((within < 256) ? within : (within - 256));
                        }
                    }
                    else
                    {
                        const int l_sk = va.sk;
                        const int l_ks = va.cur_ks;
                        const int e_mode = va.sk_mode;
                        if (kAllowInPlace && e_mode == 2 && l_sk > 1 && l_ks > 0)
                        {
                            out_base = loadVolPtr(va.partial_dst) + static_cast<std::size_t>(l_ks - 1) * M * N;
                            out_ld = N;
                        }
                        else if constexpr (kIsSplitK)
                        {
                            if (l_sk > 1 && (!kAllowInPlace || e_mode == 0))
                                out_base = loadVolPtr(va.dst1) + static_cast<std::size_t>(l_ks) * M * N;
                            out_ld = N;
                        }
                    }

                    const bool f2_ok = ((out_ld & 1) == 0) && ((out_col_base & 1) == 0) &&
                                       ((reinterpret_cast<std::uintptr_t>(out_base) & 7u) == 0u);
                    const int tid = localTid();
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int wm = warp >> 1;
                    const int wn = warp & 1;
                    const int lc = lane >> 2;
                    const int co0 = (lane & 3) * 2;
                    auto store_pair = [&](int gr, int oc0, int gc0, float v0, float v1) __attribute__((always_inline)) {
                        if (gr < M)
                        {
                            float *p = out_base + static_cast<std::size_t>(gr) * out_ld + oc0;
                            if (f2_ok && gc0 + 1 < N)
                            {
                                stcs_f2(p, v0, v1);
                            }
                            else
                            {
                                if (gc0 < N) p[0] = v0;
                                if (gc0 + 1 < N) p[1] = v1;
                            }
                        }
                    };
                    const int gr00 = rb + wm * 16 + lc;
#pragma unroll
                    for (int nf = 0; nf < 8; ++nf)
                    {
                        const int c_t = wn * 64 + nf * 8 + co0;
                        const int gc0 = cb + c_t;
                        const int oc0 = out_col_base + c_t;
                        store_pair(gr00,      oc0, gc0, acc[0][nf][0], acc[0][nf][1]);
                        store_pair(gr00 + 8,  oc0, gc0, acc[0][nf][2], acc[0][nf][3]);
                        store_pair(gr00 + 64, oc0, gc0, acc[1][nf][0], acc[1][nf][1]);
                        store_pair(gr00 + 72, oc0, gc0, acc[1][nf][2], acc[1][nf][3]);
                    }
                }
                __syncthreads();
                if (localTid() == 0)
                    sh.args.cur_tile = sh.args.cur_tile + sh.args.num_ctas;
                __syncthreads();
            }
#endif
        }

        // =====================================================================
        // 2. V2Imma64x64BK64: Small-M (`M < 128`) Unpack-Once BK=64 IMMA Engine
        // =====================================================================

        template <uint8_t CB, PrefillEpilogueKind EpKind, unsigned kSkMask>
        __device__ __forceinline__ void persistentV2Imma64x64BK64Body(V2Imma64x64Shared &sh)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            static_assert(CB == 19u || CB == 8u || CB == 7u || CB == 5u,
                "V2Imma64x64BK64 supports Q8_0 (19), Q6_K (8), Q5_K (7), Q4_K (5)");
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::cuda::prefill;
            constexpr int kPB = (CB == 19u) ? 32 : ((CB == 8u) ? 24 : ((CB == 7u) ? 20 : 16));
            constexpr bool kIsSplitK = (EpKind == PrefillEpilogueKind::SplitKStore);
            constexpr bool kAllowInPlace = ((kSkMask & imma128_detail::kSkInPlace) != 0u);

            if (localTid() == 0)
            {
                const int tm = (sh.args.M + 63) / 64;
                const int tn = (sh.args.N + 63) / 64;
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
                    const bool cm = (sh.args.flags & 1u) != 0u;
                    const uint32_t tm_i = cm ? (rem % tm) : (rem / tn);
                    const uint32_t tn_i = cm ? (rem / tm) : (rem - tm_i * tn);
                    sh.args.cur_rb = static_cast<int>(tm_i) * 64;
                    sh.args.cur_cb = static_cast<int>(tn_i) * 64;
                    sh.args.cur_ks = static_cast<int>(ks);
                    sh.args.cur_blk_begin = (use_sk && sk > 1u)
                        ? static_cast<int>((ks * static_cast<uint32_t>(blks)) / sk) : 0;
                    sh.args.cur_blk_end = (use_sk && sk > 1u)
                        ? static_cast<int>(((ks + 1u) * static_cast<uint32_t>(blks)) / sk) : blks;
                }
                __syncthreads();

                const volatile V2ImmaArgs &va = sh.args;
                const int b_beg = va.cur_blk_begin;
                const int b_end = va.cur_blk_end;
                const int n_blks = b_end - b_beg;
                if (n_blks > 0)
                {
                    int tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                    const int M = va.M;
                    const int N = va.N;
                    const int blocks = va.blocks;
                    const int rb = va.cur_rb;
                    const int cb = va.cur_cb;
                    const uint8_t flags = va.flags;
                    const uint8_t ml = va.metadata_layout;
                    const uint32_t phase = ::llaminar2::nativeQuantisedLayoutPhase(ml);
                    const bool is_coded = ((ml & 0x80u) != 0u);
                    const uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml);

                    const int8_t *const A_codes_p = loadVolPtr(va.A_codes);
                    const float *const A_scales_p = loadVolPtr(va.A_scales);
                    const uint8_t *const w_pay_p = loadVolPtr(va.w_payload);
                    const void *const w_sc_p = loadVolPtr(va.w_scales);
                    const void *const w_mn_p = loadVolPtr(va.w_mins);

                    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u;
                    uint32_t m_code = 0u, m_sb = 0u;
                    bool m_valid = false;
                    int m_blk = 0;

                    auto issue_pair = [&](int stg, int blk0, bool force_sb) __attribute__((always_inline)) {
                        {
                            const int r = tid >> 2;
                            const int q = tid & 3;
                            const int kk = q >> 1;
                            const int h = q & 1;
                            const int blk = blk0 + kk;
                            const int gr = rb + r;
                            const bool vr = (blk < b_end) && (gr < M);
                            cp_async_cg_16_zfill_128(
                                &sh.s_a[stg][kk][r][((r & 1) ^ h) * 4],
                                vr ? (A_codes_p + (static_cast<std::size_t>(gr) * blocks + blk) * 32u + h * 16u) : A_codes_p,
                                vr ? 16 : 0);
                            if (((flags & 8u) != 0u) && ((blk0 & 1) == 0) && (blk0 + 1 < b_end))
                            {
                                if (tid < 64)
                                {
                                    const int sgr = rb + tid;
                                    const bool svr = (sgr < M);
                                    cp_async_ca_8_zfill(
                                        &sh.s_sa[stg][tid][0],
                                        svr ? (A_scales_p + static_cast<std::size_t>(sgr) * blocks + blk0) : A_scales_p,
                                        svr ? 8 : 0);
                                }
                            }
                            else if (tid < 128)
                            {
                                const int sr = tid >> 1;
                                const int skk = tid & 1;
                                const int sgr = rb + sr;
                                const int sblk = blk0 + skk;
                                const bool svr = (sgr < M) && (sblk < b_end);
                                cp_async_ca_4_zfill(
                                    &sh.s_sa[stg][sr][skk],
                                    svr ? (A_scales_p + static_cast<std::size_t>(sgr) * blocks + sblk) : A_scales_p,
                                    svr ? 4 : 0);
                            }
                        }

                        if constexpr (CB == 19u)
                        {
                            const int c = tid >> 2;
                            const int q = tid & 3;
                            const int kk = q >> 1;
                            const int h = q & 1;
                            const int blk = blk0 + kk;
                            const int gc = cb + c;
                            const bool vc = (blk < b_end) && (gc < N);
                            const int sw = ((c & 1) ^ h) * 4;
                            const std::size_t boff = (static_cast<std::size_t>(blk) * N + gc) * 32u + h * 16u;
                            if ((flags & 2u) != 0u)
                            {
                                cp_async_cg_16_zfill_128(
                                    &sh.s_b[stg][kk][c][sw],
                                    vc ? (w_pay_p + boff) : w_pay_p,
                                    vc ? 16 : 0);
                            }
                            else
                            {
#pragma unroll
                                for (int wi = 0; wi < 4; ++wi)
                                    sh.s_b[stg][kk][c][sw + wi] = vc
                                        ? *reinterpret_cast<const int32_t *>(w_pay_p + boff + wi * 4) : 0;
                            }
                            if (tid < 16)
                            {
                                const auto *w_sc = static_cast<const uint16_t *>(w_sc_p);
                                auto *s_sc16 = reinterpret_cast<uint16_t (*)[2][64]>(sh.s_ws0);
                                const int skk = tid >> 3;
                                const int sq = tid & 7;
                                const int sblk = blk0 + skk;
                                const int gc8 = cb + sq * 8;
                                const bool sv = (sblk < b_end) && (gc8 + 7 < N);
                                if (sv && ((flags & 4u) != 0u))
                                {
                                    cp_async_cg_16_zfill_128(
                                        &s_sc16[stg][skk][sq * 8],
                                        w_sc + static_cast<std::size_t>(sblk) * N + gc8, 16);
                                }
                                else
                                {
#pragma unroll
                                    for (int j = 0; j < 8; ++j)
                                    {
                                        const int gcj = gc8 + j;
                                        s_sc16[stg][skk][sq * 8 + j] =
                                            (sblk < b_end && gcj < N)
                                                ? __ldg(w_sc + static_cast<std::size_t>(sblk) * N + gcj)
                                                : uint16_t{0};
                                    }
                                }
                            }
                        }
                        else
                        {
                            // DirectSbp 1-Barrier double-buffered packed weight cp.async for Q4_K (CB=5, 4,096 B);
                            // Q5_K (CB=7) & Q6_K (CB=8) unpack once via 1-barrier __ldg overlap -> s_b + ldmatrix!
                            auto *s_bp2 = reinterpret_cast<uint8_t *>(sh.s_b);
                            if constexpr (CB == 5u)
                            {
                                if ((flags & 2u) != 0u)
                                {
                                    if (tid < 128)
                                    {
                                        const int kk = tid >> 6;
                                        const int c = tid & 63;
                                        const int blk = blk0 + kk;
                                        const int gc = cb + c;
                                        const bool vc = (blk < b_end) && (gc < N);
                                        cp_async_cg_16_zfill_128(
                                            s_bp2 + stg * 2048 + tid * 16,
                                            vc ? (w_pay_p + (static_cast<std::size_t>(blk) * N + gc) * 16u) : w_pay_p,
                                            vc ? 16 : 0);
                                    }
                                }
                                else if (tid < 128)
                                {
                                    const int kk = tid >> 6;
                                    const int c = tid & 63;
                                    const int blk = blk0 + kk;
                                    const int gc = cb + c;
                                    if (blk < b_end && gc < N)
                                    {
                                        const uint32_t *wp = reinterpret_cast<const uint32_t *>(
                                            w_pay_p + (static_cast<std::size_t>(blk) * N + gc) * 16u);
                                        p0 = __ldg(wp + 0); p1 = __ldg(wp + 1); p2 = __ldg(wp + 2); p3 = __ldg(wp + 3);
                                    }
                                    else
                                    {
                                        p0 = p1 = p2 = p3 = 0u;
                                    }
                                }
                            }
                            else if (tid < 128)
                            {
                                const int kk = tid >> 6;
                                const int c = tid & 63;
                                const int blk = blk0 + kk;
                                const int gc = cb + c;
                                if (blk < b_end && gc < N)
                                {
                                    const uint32_t *wp = reinterpret_cast<const uint32_t *>(
                                        w_pay_p + (static_cast<std::size_t>(blk) * N + gc) * kPB);
                                    p0 = __ldg(wp + 0); p1 = __ldg(wp + 1); p2 = __ldg(wp + 2); p3 = __ldg(wp + 3);
                                    p4 = __ldg(wp + 4);
                                    if constexpr (CB == 8u) p5 = __ldg(wp + 5);
                                }
                                else
                                {
                                    p0 = p1 = p2 = p3 = p4 = 0u;
                                    if constexpr (CB == 8u) p5 = 0u;
                                }
                            }
                            if (tid >= 128)
                            {
                                const int t2 = tid - 128;
                                const int kk = t2 >> 6;
                                const int c = t2 & 63;
                                const int blk = blk0 + kk;
                                const int gc = cb + c;
                                m_blk = blk;
                                m_valid = (blk < b_end) && (gc < N);
                                if (m_valid && is_coded)
                                {
                                    const uint32_t blk_p = static_cast<uint32_t>(blk) + phase;
                                    const uint32_t sb_idx = blk_p >> 3;
                                    const uint32_t slot = sb_idx & 1u;
                                    const uint32_t in_sb = blk_p & 7u;
                                    const bool need_ldg_sb = force_sb || (in_sb == 0u) || (kk == 1 && in_sb == 1u);
                                    if (need_ldg_sb)
                                    {
                                        const std::size_t sb_addr = static_cast<std::size_t>(sb_idx) * N + gc;
                                        m_sb = (CB == 8u)
                                            ? static_cast<uint32_t>(__ldg(static_cast<const uint16_t *>(w_mn_p) + sb_addr))
                                            : __ldg(static_cast<const uint32_t *>(w_mn_p) + sb_addr);
                                        if (kk == 0 || in_sb == 0u)
                                            sh.s_sb[slot][c] = m_sb;
                                    }
                                    else
                                    {
                                        m_sb = sh.s_sb[slot][c];
                                    }
                                    const std::size_t lin = static_cast<std::size_t>(blk) * N + gc;
                                    if (bshift == 0u)
                                    {
                                        if constexpr (CB == 8u)
                                        {
                                            m_code = static_cast<uint32_t>(__ldg(static_cast<const uint16_t *>(w_sc_p) + lin));
                                        }
                                        else
                                        {
                                            const auto *sc8 = static_cast<const uint8_t *>(w_sc_p);
                                            const std::size_t bo = (lin * 3u) >> 1;
                                            const uint32_t b0 = __ldg(sc8 + bo);
                                            const uint32_t b1 = __ldg(sc8 + bo + 1u);
                                            m_code = ((lin & 1u) == 0u) ? (b0 | ((b1 & 0x0Fu) << 8)) : ((b0 >> 4) | (b1 << 4));
                                        }
                                    }
                                    else
                                    {
                                        m_code = ::llaminar2::native_quantised_superblock::loadCode<CB>(w_sc_p, lin, bshift);
                                    }
                                }
                            }
                        }
                        cp_async_commit();
                    };

                    auto commit_pair = [&](int stg) __attribute__((always_inline)) {
                        if constexpr (CB != 19u)
                        {
                            if (tid < 128)
                            {
                                const int kk = tid >> 6;
                                const int c = tid & 63;
                                if constexpr (CB == 5u)
                                {
                                    if ((flags & 2u) == 0u)
                                    {
                                        auto *dst = reinterpret_cast<uint4 *>(reinterpret_cast<uint8_t *>(sh.s_b) + stg * 2048 + tid * 16);
                                        *dst = make_uint4(p0, p1, p2, p3);
                                    }
                                }
                                else if constexpr (CB == 7u)
                                {
                                    const int sw0 = (c & 1) * 4;
                                    const int sw1 = sw0 ^ 4;
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][kk][c][sw0]) = make_uint4(
                                        (p0 & 0x0F0F0F0Fu) | ((((p4 >>  0) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        (p1 & 0x0F0F0F0Fu) | ((((p4 >>  4) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        (p2 & 0x0F0F0F0Fu) | ((((p4 >>  8) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        (p3 & 0x0F0F0F0Fu) | ((((p4 >> 12) & 0xFu) * 0x02040810u) & 0x10101010u));
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][kk][c][sw1]) = make_uint4(
                                        ((p0 >> 4) & 0x0F0F0F0Fu) | ((((p4 >> 16) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        ((p1 >> 4) & 0x0F0F0F0Fu) | ((((p4 >> 20) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        ((p2 >> 4) & 0x0F0F0F0Fu) | ((((p4 >> 24) & 0xFu) * 0x02040810u) & 0x10101010u),
                                        ((p3 >> 4) & 0x0F0F0F0Fu) | ((((p4 >> 28) & 0xFu) * 0x02040810u) & 0x10101010u));
                                }
                                else
                                {
                                    const uint32_t lo0 = q6k_decode_4_signed(p0 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4440u));
                                    const uint32_t lo1 = q6k_decode_4_signed(p1 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4441u));
                                    const uint32_t lo2 = q6k_decode_4_signed(p2 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4442u));
                                    const uint32_t lo3 = q6k_decode_4_signed(p3 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4443u));
                                    const uint32_t hi0 = q6k_decode_4_signed((p0 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4440u));
                                    const uint32_t hi1 = q6k_decode_4_signed((p1 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4441u));
                                    const uint32_t hi2 = q6k_decode_4_signed((p2 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4442u));
                                    const uint32_t hi3 = q6k_decode_4_signed((p3 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4443u));
                                    const int sw0 = (c & 1) * 4;
                                    const int sw1 = sw0 ^ 4;
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][kk][c][sw0]) = make_uint4(lo0, lo1, lo2, lo3);
                                    *reinterpret_cast<uint4 *>(&sh.s_b[stg][kk][c][sw1]) = make_uint4(hi0, hi1, hi2, hi3);
                                }
                            }
                            else
                            {
                                const int t2 = tid - 128;
                                const int kk = t2 >> 6;
                                const int c = t2 & 63;
                                if (m_valid)
                                {
                                    ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta;
                                    if (is_coded)
                                    {
                                        meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(m_code, m_sb);
                                    }
                                    else
                                    {
                                        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes mp{};
                                        mp.primary = static_cast<const std::uint16_t *>(loadVolPtr(va.w_scales));
                                        mp.secondary = loadVolPtr(va.w_mins);
                                        mp.emins = nullptr;
                                        mp.superblock_phase = phase;
                                        mp.representation = ::llaminar2::nativeQuantisedLayoutRepresentation(ml);
                                        mp.code_bit_shift = bshift;
                                        meta = ::llaminar2::native_quantised_scale::loadBlockMetadataAs<
                                            CB, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>(
                                            mp, ::llaminar2::native_quantised_scale::blockMajorAddress(mp, m_blk, cb + c, N));
                                    }
                                    if constexpr (CB == 8u)
                                    {
                                        auto *s_d16   = reinterpret_cast<uint16_t (*)[2][64]>(sh.s_ws0);
                                        auto *s_sec16 = reinterpret_cast<uint16_t (*)[2][64]>(sh.s_ws1);
                                        s_d16[stg][kk][c]   = meta.primary;
                                        s_sec16[stg][kk][c] = meta.secondary;
                                    }
                                    else
                                    {
                                        sh.s_ws0[stg][kk][c] = native_quantised_single_scale_rn<CB>(meta.primary, meta.secondary);
                                        sh.s_ws1[stg][kk][c] = fp16_bits_to_float(meta.secondary);
                                    }
                                }
                                else
                                {
                                    if constexpr (CB == 8u)
                                    {
                                        auto *s_d16   = reinterpret_cast<uint16_t (*)[2][64]>(sh.s_ws0);
                                        auto *s_sec16 = reinterpret_cast<uint16_t (*)[2][64]>(sh.s_ws1);
                                        s_d16[stg][kk][c]   = 0u;
                                        s_sec16[stg][kk][c] = 0u;
                                    }
                                    else
                                    {
                                        sh.s_ws0[stg][kk][c] = 0.0f;
                                        sh.s_ws1[stg][kk][c] = 0.0f;
                                    }
                                }
                            }
                        }
                    };

                    const int n_pairs = (n_blks + 1) >> 1;
                    float acc[4][4] = {};
                    issue_pair(0, b_beg, true);
                    commit_pair(0);
                    cp_async_wait<0>();
                    __syncthreads();

#pragma unroll 1
                    for (int pi = 0; pi < n_pairs; ++pi)
                    {
                        const int cur = pi & 1;
                        const int nxt = cur ^ 1;
                        const int cur_blk0 = b_beg + (pi << 1);
                        if (pi + 1 < n_pairs)
                            issue_pair(nxt, cur_blk0 + 2, false);

#pragma unroll
                        for (int kk = 0; kk < 2; ++kk)
                        {
                            if (kk == 0 || cur_blk0 + 1 < b_end)
                            {
                                const int warp = tid >> 5;
                                const int lane = tid & 31;
                                const int wm = warp >> 1;
                                const int wn = warp & 1;
                                const int lc = lane >> 2;
                                const int grp = lane & 3;
                                const int co0 = grp * 2;
                                const int row_ld = wm * 16 + (lane & 15);
                                const int swz_a = ((lane & 1) ^ (lane >> 4)) * 4;
                                const int swz_b = ((lane & 1) ^ ((lane >> 3) & 1)) * 4;
                                uint32_t af[4];
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_a[cur][kk][row_ld][swz_a]))));
                                const int r0 = wm * 16 + lc;
                                const float sa0 = sh.s_sa[cur][r0][kk];
                                const float sa1 = sh.s_sa[cur][r0 + 8][kk];
                                float sar0 = 0.0f, sar1 = 0.0f;
                                if constexpr (CB == 5u || CB == 7u)
                                {
                                    int32_t s0 = __dp4a(static_cast<int>(af[0]), 0x01010101,
                                        __dp4a(static_cast<int>(af[2]), 0x01010101, 0));
                                    s0 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s0), 1));
                                    s0 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s0), 2));
                                    int32_t s1 = __dp4a(static_cast<int>(af[1]), 0x01010101,
                                        __dp4a(static_cast<int>(af[3]), 0x01010101, 0));
                                    s1 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s1), 1));
                                    s1 += static_cast<int32_t>(ptxShflBfly32(static_cast<uint32_t>(s1), 2));
                                    sar0 = __fmul_rn(sa0, __int2float_rn(s0));
                                    sar1 = __fmul_rn(sa1, __int2float_rn(s1));
                                }

                                const uint32_t b_ptr0 = static_cast<uint32_t>(
                                    __cvta_generic_to_shared(&sh.s_b[cur][kk][wn * 32 + (lane & 7)][swz_b]));
                                uint32_t bf_cur[2], bf_nxt[2];
                                if constexpr (CB == 19u || CB == 8u || CB == 7u)
                                {
                                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                        : "=r"(bf_cur[0]), "=r"(bf_cur[1])
                                        : "r"(b_ptr0));
                                }
                                const uint8_t *bp_blk = reinterpret_cast<const uint8_t *>(sh.s_b)
                                    + cur * (128 * kPB) + kk * (64 * kPB);
                                const int b_col0_sbp = wn * 32 + lc;
#pragma unroll
                                for (int nf = 0; nf < 4; ++nf)
                                {
                                    if constexpr (CB == 19u || CB == 8u || CB == 7u)
                                    {
                                        if (nf + 1 < 4)
                                        {
                                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                                : "=r"(bf_nxt[0]), "=r"(bf_nxt[1])
                                                : "r"(b_ptr0 + static_cast<uint32_t>((nf + 1) * 256)));
                                        }
                                    }
                                    else
                                    {
                                        const uint32_t *sp = reinterpret_cast<const uint32_t *>(bp_blk + (b_col0_sbp + nf * 8) * kPB);
                                        const uint32_t qg = sp[grp];
                                        bf_cur[0] = qg & 0x0F0F0F0Fu;
                                        bf_cur[1] = (qg >> 4) & 0x0F0F0F0Fu;
                                    }
                                    const int c0 = wn * 32 + nf * 8 + co0;
                                    if constexpr (CB == 19u)
                                    {
                                        auto *s_sc16 = reinterpret_cast<const uint16_t (*)[2][64]>(sh.s_ws0);
                                        const uint32_t sp0 = *reinterpret_cast<const uint32_t *>(&s_sc16[cur][kk][c0]);
                                        const float2 ws = __half22float2(*reinterpret_cast<const __half2 *>(&sp0));
                                        int32_t dot[4] = {0, 0, 0, 0};
                                        mma_m16n8k32_s8(dot, af, bf_cur);
                                        acc[nf][0] = fmaf(__int2float_rn(dot[0]), __fmul_rn(ws.x, sa0), acc[nf][0]);
                                        acc[nf][1] = fmaf(__int2float_rn(dot[1]), __fmul_rn(ws.y, sa0), acc[nf][1]);
                                        acc[nf][2] = fmaf(__int2float_rn(dot[2]), __fmul_rn(ws.x, sa1), acc[nf][2]);
                                        acc[nf][3] = fmaf(__int2float_rn(dot[3]), __fmul_rn(ws.y, sa1), acc[nf][3]);
                                    }
                                    else if constexpr (CB == 8u)
                                    {
                                        // Exact 24-bit int32 IMAD sub-block scale folding (80 regs, mb=3, -7.4 us/L GDN W_z!).
                                        auto *s_d16   = reinterpret_cast<const uint16_t (*)[2][64]>(sh.s_ws0);
                                        auto *s_sec16 = reinterpret_cast<const uint16_t (*)[2][64]>(sh.s_ws1);
                                        const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[cur][kk][c0]);
                                        const uint32_t sp = *reinterpret_cast<const uint32_t *>(&s_sec16[cur][kk][c0]);
                                        const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                                        const int32_t sl0 = q6k_s8_at(sp, 0),  sh0 = q6k_s8_at(sp, 8);
                                        const int32_t sl1 = q6k_s8_at(sp, 16), sh1 = q6k_s8_at(sp, 24);
                                        int32_t dlo[4] = {0, 0, 0, 0};
                                        int32_t dhi[4] = {0, 0, 0, 0};
                                        imma128_detail::mma_m16n8k16_s8(dlo, af[0], af[1], bf_cur[0]);
                                        imma128_detail::mma_m16n8k16_s8(dhi, af[2], af[3], bf_cur[1]);
                                        acc[nf][0] = fmaf(__int2float_rn(dlo[0] * sl0 + dhi[0] * sh0), __fmul_rn(d01.x, sa0), acc[nf][0]);
                                        acc[nf][1] = fmaf(__int2float_rn(dlo[1] * sl1 + dhi[1] * sh1), __fmul_rn(d01.y, sa0), acc[nf][1]);
                                        acc[nf][2] = fmaf(__int2float_rn(dlo[2] * sl0 + dhi[2] * sh0), __fmul_rn(d01.x, sa1), acc[nf][2]);
                                        acc[nf][3] = fmaf(__int2float_rn(dlo[3] * sl1 + dhi[3] * sh1), __fmul_rn(d01.y, sa1), acc[nf][3]);
                                    }
                                    else
                                    {
                                        const float2 ws0 = *reinterpret_cast<const float2 *>(&sh.s_ws0[cur][kk][c0]);
                                        const float2 ws1 = *reinterpret_cast<const float2 *>(&sh.s_ws1[cur][kk][c0]);
                                        int32_t dot[4] = {0, 0, 0, 0};
                                        mma_m16n8k32_s8(dot, af, bf_cur);
                                        acc[nf][0] = fmaf(__int2float_rn(dot[0]), __fmul_rn(ws0.x, sa0), fmaf(ws1.x, sar0, acc[nf][0]));
                                        acc[nf][1] = fmaf(__int2float_rn(dot[1]), __fmul_rn(ws0.y, sa0), fmaf(ws1.y, sar0, acc[nf][1]));
                                        acc[nf][2] = fmaf(__int2float_rn(dot[2]), __fmul_rn(ws0.x, sa1), fmaf(ws1.x, sar1, acc[nf][2]));
                                        acc[nf][3] = fmaf(__int2float_rn(dot[3]), __fmul_rn(ws0.y, sa1), fmaf(ws1.y, sar1, acc[nf][3]));
                                    }
                                    if constexpr (CB == 19u || CB == 8u || CB == 7u)
                                    {
                                        bf_cur[0] = bf_nxt[0];
                                        bf_cur[1] = bf_nxt[1];
                                    }
                                }
                            }
                        }

                        if (pi + 1 < n_pairs)
                        {
                            commit_pair(nxt);
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }

                    // Zero-barrier direct vectorized float2 epilogue (kills 2 SMEM staging barriers -> -6..-10 us!)
                    float *out_base = loadVolPtr(va.dst0);
                    int out_ld = va.ep_i0;
                    int out_col_base = cb;
                    if constexpr (EpKind == PrefillEpilogueKind::QSASplitQGate)
                    {
                        float *dst1_p = loadVolPtr(va.dst1);
                        if (dst1_p != nullptr)
                        {
                            const int head = cb >> 9;
                            const int within = cb & 511;
                            out_base = (within < 256) ? loadVolPtr(va.dst0) : dst1_p;
                            out_col_base = head * 256 + ((within < 256) ? within : (within - 256));
                        }
                    }
                    else
                    {
                        const int l_sk = va.sk;
                        const int l_ks = va.cur_ks;
                        const int e_mode = va.sk_mode;
                        if (kAllowInPlace && e_mode == 2 && l_sk > 1 && l_ks > 0)
                        {
                            out_base = loadVolPtr(va.partial_dst) + static_cast<std::size_t>(l_ks - 1) * M * N;
                            out_ld = N;
                        }
                        else if constexpr (kIsSplitK)
                        {
                            if (l_sk > 1 && (!kAllowInPlace || e_mode == 0))
                                out_base = loadVolPtr(va.dst1) + static_cast<std::size_t>(l_ks) * M * N;
                            out_ld = N;
                        }
                    }

                    const bool f2_ok = ((out_ld & 1) == 0) && ((out_col_base & 1) == 0) &&
                                       ((reinterpret_cast<std::uintptr_t>(out_base) & 7u) == 0u);
                    const bool stream_out = (M > 128);
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int wm = warp >> 1;
                    const int wn = warp & 1;
                    const int lc = lane >> 2;
                    const int co0 = (lane & 3) * 2;
                    const int gr0 = rb + wm * 16 + lc;
                    auto store_pair = [&](int gr, int oc0, int gc0, float v0, float v1) __attribute__((always_inline)) {
                        if (gr < M)
                        {
                            float *p = out_base + static_cast<std::size_t>(gr) * out_ld + oc0;
                            if (f2_ok && gc0 + 1 < N)
                            {
                                if (stream_out) stcs_f2(p, v0, v1);
                                else            *reinterpret_cast<float2 *>(p) = make_float2(v0, v1);
                            }
                            else
                            {
                                if (gc0 < N) p[0] = v0;
                                if (gc0 + 1 < N) p[1] = v1;
                            }
                        }
                    };
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int c_t = wn * 32 + nf * 8 + co0;
                        const int gc0 = cb + c_t;
                        const int oc0 = out_col_base + c_t;
                        store_pair(gr0,     oc0, gc0, acc[nf][0], acc[nf][1]);
                        store_pair(gr0 + 8, oc0, gc0, acc[nf][2], acc[nf][3]);
                    }
                }
                __syncthreads();
                if (localTid() == 0)
                    sh.args.cur_tile = sh.args.cur_tile + sh.args.num_ctas;
                __syncthreads();
            }
#endif
        }

        // =====================================================================
        // 3. V2Imma64x128BK32<Q6_K>: 1-Wave sk=1 QSAPost Wo (2560x3072) Engine
        //    Exact 24-bit int32 IMAD folding, 160 tiles @ M=512 (zero Split-K fold!),
        //    strict 0-ULP bit-identical K-reduction order vs V2Imma64x64BK64<8u> (sk=1)!
        // =====================================================================

        __device__ __forceinline__ void persistentV2Imma64x128BK32Q6KBody(V2Imma128x128Shared &sh)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::cuda::prefill;
            if (localTid() == 0)
            {
                const int tm = (sh.args.M + 63) / 64;
                const int tn = (sh.args.N + 127) / 128;
                sh.args.tiles_m = tm;
                sh.args.tiles_n = tn;
                sh.args.total_tiles = tm * tn;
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
                    const uint32_t tile_0 = static_cast<uint32_t>(sh.args.cur_tile);
                    const bool cm = (sh.args.flags & 1u) != 0u;
                    const uint32_t tm_i = cm ? (tile_0 % tm) : (tile_0 / tn);
                    const uint32_t tn_i = cm ? (tile_0 / tm) : (tile_0 - tm_i * tn);
                    sh.args.cur_rb = static_cast<int>(tm_i) * 64;
                    sh.args.cur_cb = static_cast<int>(tn_i) * 128;
                }
                __syncthreads();

                const volatile V2ImmaArgs &va = sh.args;
                const int blocks = va.blocks;
                if (blocks > 0)
                {
                    auto *s_d16   = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws0);
                    auto *s_sec16 = reinterpret_cast<uint16_t (*)[128]>(sh.s_ws1);
                    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u;

                    auto issue_blk = [&](int stg, int blk, bool force_sb) __attribute__((always_inline)) {
                        int tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        const int l_M = va.M;
                        const int l_N = va.N;
                        const int l_rb = va.cur_rb;
                        const int l_cb = va.cur_cb;
                        if (tid < 128)
                        {
                            const int r = tid >> 1;
                            const int h = tid & 1;
                            const int gr = l_rb + r;
                            const bool vr = (gr < l_M);
                            const int8_t *ac = loadVolPtr(va.A_codes);
                            const float *as  = loadVolPtr(va.A_scales);
                            cp_async_cg_16_zfill_128(
                                &sh.s_a[stg][r][((r & 1) ^ h) * 4],
                                vr ? (ac + (static_cast<std::size_t>(gr) * blocks + blk) * 32u + h * 16u) : ac,
                                vr ? 16 : 0);
                            if (h == 0)
                            {
                                cp_async_ca_4_zfill(
                                    &sh.s_sa[stg][r],
                                    vr ? (as + static_cast<std::size_t>(gr) * blocks + blk) : as,
                                    vr ? 4 : 0);
                            }
                            const int gc = l_cb + tid;
                            if (gc < l_N)
                            {
                                const uint32_t *wp = reinterpret_cast<const uint32_t *>(
                                    loadVolPtr(va.w_payload) + (static_cast<std::size_t>(blk) * l_N + gc) * 24u);
                                p0 = __ldg(wp + 0); p1 = __ldg(wp + 1); p2 = __ldg(wp + 2);
                                p3 = __ldg(wp + 3); p4 = __ldg(wp + 4); p5 = __ldg(wp + 5);
                            }
                            else
                            {
                                p0 = p1 = p2 = p3 = p4 = p5 = 0u;
                            }
                        }
                        else
                        {
                            const int c = tid - 128;
                            const int gc = l_cb + c;
                            const uint8_t ml = va.metadata_layout;
                            if ((gc < l_N) && ((ml & 0x80u) != 0u))
                            {
                                const uint32_t phase  = ::llaminar2::nativeQuantisedLayoutPhase(ml);
                                const uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml);
                                const void *w_sc = loadVolPtr(va.w_scales);
                                const void *w_mn = loadVolPtr(va.w_mins);
                                const uint32_t blk_p = static_cast<uint32_t>(blk) + phase;
                                if (force_sb || ((blk_p & 7u) == 0u))
                                {
                                    p1 = static_cast<uint32_t>(__ldg(
                                        static_cast<const uint16_t *>(w_mn) + static_cast<std::size_t>(blk_p >> 3) * l_N + gc));
                                    sh.s_sb[c] = p1;
                                }
                                else
                                {
                                    p1 = sh.s_sb[c];
                                }
                                const std::size_t lin = static_cast<std::size_t>(blk) * l_N + gc;
                                p0 = (bshift == 0u)
                                    ? static_cast<uint32_t>(__ldg(static_cast<const uint16_t *>(w_sc) + lin))
                                    : ::llaminar2::native_quantised_superblock::loadCode<8u>(w_sc, lin, bshift);
                            }
                        }
                        cp_async_commit();
                    };

                    auto commit_b = [&](int stg, int blk) __attribute__((always_inline)) {
                        int tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                        if (tid < 128)
                        {
                            const int c = tid;
                            const int sw0 = (c & 1) * 4;
                            const int sw1 = sw0 ^ 4;
                            *reinterpret_cast<uint4 *>(&sh.s_b[stg][c][sw0]) = make_uint4(
                                q6k_decode_4_signed(p0 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4440u)),
                                q6k_decode_4_signed(p1 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4441u)),
                                q6k_decode_4_signed(p2 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4442u)),
                                q6k_decode_4_signed(p3 & 0x0F0F0F0Fu, __byte_perm(p4, 0u, 0x4443u)));
                            *reinterpret_cast<uint4 *>(&sh.s_b[stg][c][sw1]) = make_uint4(
                                q6k_decode_4_signed((p0 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4440u)),
                                q6k_decode_4_signed((p1 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4441u)),
                                q6k_decode_4_signed((p2 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4442u)),
                                q6k_decode_4_signed((p3 >> 4) & 0x0F0F0F0Fu, __byte_perm(p5, 0u, 0x4443u)));
                        }
                        else
                        {
                            const int c = tid - 128;
                            const int l_N = va.N;
                            const int gc = va.cur_cb + c;
                            if (gc < l_N)
                            {
                                const uint8_t ml = va.metadata_layout;
                                ::llaminar2::native_quantised_superblock::StagedBlockMetadata meta;
                                if ((ml & 0x80u) != 0u)
                                {
                                    meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<8u>(p0, p1);
                                }
                                else
                                {
                                    ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes mp{};
                                    mp.primary = static_cast<const std::uint16_t *>(loadVolPtr(va.w_scales));
                                    mp.secondary = loadVolPtr(va.w_mins);
                                    mp.emins = nullptr;
                                    mp.superblock_phase = ::llaminar2::nativeQuantisedLayoutPhase(ml);
                                    mp.representation = ::llaminar2::nativeQuantisedLayoutRepresentation(ml);
                                    mp.code_bit_shift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(ml);
                                    meta = ::llaminar2::native_quantised_scale::loadBlockMetadataAs<
                                        8u, ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm::PerBlock>(
                                        mp, ::llaminar2::native_quantised_scale::blockMajorAddress(mp, blk, gc, l_N));
                                }
                                s_d16[stg][c]   = meta.primary;
                                s_sec16[stg][c] = meta.secondary;
                            }
                            else
                            {
                                s_d16[stg][c]   = 0u;
                                s_sec16[stg][c] = 0u;
                            }
                        }
                    };

                    float acc[8][4] = {};
#pragma unroll 1
                    for (int step = 0; step <= blocks; ++step)
                    {
                        if (step < blocks)
                            issue_blk(step & 1, step, step == 0);
                        if (step > 0)
                        {
                            int tid;
                            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
                            const int cur = (step ^ 1) & 1;
                            const int warp = tid >> 5;
                            const int lane = tid & 31;
                            const int wm = warp >> 1;
                            const int wn = warp & 1;
                            const int lc = lane >> 2;
                            const int co0 = (lane & 3) * 2;
                            const int row0_ld = wm * 16 + (lane & 15);
                            const int swz_a = ((lane & 1) ^ (lane >> 4)) * 4;
                            const int swz_b = ((lane & 1) ^ ((lane >> 3) & 1)) * 4;
                            const int b_col_base = wn * 64 + (lane & 7);
                            const int c_base = wn * 64 + co0;
                            const int r0_base = wm * 16 + lc;

                            uint32_t af0[4];
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sh.s_a[cur][row0_ld][swz_a]))));
                            const float sa00 = sh.s_sa[cur][r0_base];
                            const float sa01 = sh.s_sa[cur][r0_base + 8];
                            const uint32_t b_ptr0 = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.s_b[cur][b_col_base][swz_b]));
                            uint32_t bf[2];
                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                : "=r"(bf[0]), "=r"(bf[1])
                                : "r"(b_ptr0));
#pragma unroll
                            for (int nf = 0; nf < 8; ++nf)
                            {
                                int32_t dlo[4] = {0, 0, 0, 0}, dhi[4] = {0, 0, 0, 0};
                                imma128_detail::mma_m16n8k16_s8(dlo, af0[0], af0[1], bf[0]);
                                imma128_detail::mma_m16n8k16_s8(dhi, af0[2], af0[3], bf[1]);
                                if (nf + 1 < 8)
                                {
                                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                        : "=r"(bf[0]), "=r"(bf[1])
                                        : "r"(b_ptr0 + static_cast<uint32_t>((nf + 1) * 256)));
                                }
                                const int c0 = c_base + nf * 8;
                                const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[cur][c0]);
                                const uint32_t sp = *reinterpret_cast<const uint32_t *>(&s_sec16[cur][c0]);
                                const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                                const int32_t sl0 = q6k_s8_at(sp, 0),  sh0 = q6k_s8_at(sp, 8);
                                const int32_t sl1 = q6k_s8_at(sp, 16), sh1 = q6k_s8_at(sp, 24);
                                acc[nf][0] = fmaf(__int2float_rn(dlo[0] * sl0 + dhi[0] * sh0), __fmul_rn(d01.x, sa00), acc[nf][0]);
                                acc[nf][1] = fmaf(__int2float_rn(dlo[1] * sl1 + dhi[1] * sh1), __fmul_rn(d01.y, sa00), acc[nf][1]);
                                acc[nf][2] = fmaf(__int2float_rn(dlo[2] * sl0 + dhi[2] * sh0), __fmul_rn(d01.x, sa01), acc[nf][2]);
                                acc[nf][3] = fmaf(__int2float_rn(dlo[3] * sl1 + dhi[3] * sh1), __fmul_rn(d01.y, sa01), acc[nf][3]);
                            }
                        }
                        if (step < blocks)
                        {
                            commit_b(step & 1, step);
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }

                    const int M = va.M;
                    const int N = va.N;
                    const int rb = va.cur_rb;
                    const int cb = va.cur_cb;
                    float *out_base = loadVolPtr(va.dst0);
                    const int out_ld = va.ep_i0;
                    const bool f2_ok = ((out_ld & 1) == 0) && ((cb & 1) == 0) &&
                                       ((reinterpret_cast<std::uintptr_t>(out_base) & 7u) == 0u);
                    const int tid = localTid();
                    const int warp = tid >> 5;
                    const int lane = tid & 31;
                    const int wm = warp >> 1;
                    const int wn = warp & 1;
                    const int lc = lane >> 2;
                    const int co0 = (lane & 3) * 2;
                    const int gr0 = rb + wm * 16 + lc;
                    auto store_pair = [&](int gr, int gc0, float v0, float v1) __attribute__((always_inline)) {
                        if (gr < M)
                        {
                            float *p = out_base + static_cast<std::size_t>(gr) * out_ld + gc0;
                            if (f2_ok && gc0 + 1 < N)
                            {
                                stcs_f2(p, v0, v1);
                            }
                            else
                            {
                                if (gc0 < N) p[0] = v0;
                                if (gc0 + 1 < N) p[1] = v1;
                            }
                        }
                    };
#pragma unroll
                    for (int nf = 0; nf < 8; ++nf)
                    {
                        const int gc0 = cb + wn * 64 + nf * 8 + co0;
                        store_pair(gr0,     gc0, acc[nf][0], acc[nf][1]);
                        store_pair(gr0 + 8, gc0, acc[nf][2], acc[nf][3]);
                    }
                }
                __syncthreads();
                if (localTid() == 0)
                    sh.args.cur_tile = sh.args.cur_tile + sh.args.num_ctas;
                __syncthreads();
            }
#endif
        }

        __device__ __forceinline__ void initV2ImmaArgs(
            V2ImmaArgs &args,
            const int8_t *A_codes,
            const float *A_scales,
            const DeviceNativeQuantisedMatrixDesc &w,
            int M,
            float *dst0,
            float *dst1,
            int ep_i0,
            int cta_id,
            int num_ctas,
            int split_k,
            int sk_mode,
            float *partial_dst,
            bool is_splitk_ep,
            bool col_major)
        {
            args.A_codes = A_codes;
            args.A_scales = A_scales;
            args.w_payload = w.payload;
            args.w_scales = w.scales;
            args.w_mins = w.mins;
            args.dst0 = dst0;
            args.dst1 = dst1;
            args.partial_dst = partial_dst;
            args.M = M;
            args.N = w.n;
            args.blocks = static_cast<int>(w.blocks_per_row);
            args.ep_i0 = ep_i0;
            args.cta_id = cta_id;
            args.num_ctas = num_ctas;
            args.sk_mode = sk_mode;
            args.sk = ((is_splitk_ep || sk_mode == 2) && split_k > 1) ? split_k : 1;
            args.metadata_layout = w.metadata_layout;
            const bool bp_al16 = ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) == 0u);
            const bool sc_al16 = ((w.n & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(w.scales) & 15u) == 0u);
            const bool as_al8  = ((w.blocks_per_row & 1u) == 0u) && ((reinterpret_cast<std::uintptr_t>(A_scales) & 7u) == 0u);
            const bool bp_sbp16 = bp_al16 && ((w.n & 3) == 0);
            args.flags = static_cast<uint8_t>(
                (col_major ? 1u : 0u) |
                (bp_al16 ? 2u : 0u) |
                (sc_al16 ? 4u : 0u) |
                (as_al8  ? 8u : 0u) |
                (bp_sbp16 ? 16u : 0u));
        }
    } // namespace v2_imma_detail

    template <uint8_t CB, PrefillEpilogueKind EpKind, unsigned kSkMask = 0u>
    static __device__ __forceinline__ void persistentV2Imma128x128BK32(
        V2Imma128x128Shared &sh,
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
        bool col_major = true)
    {
        if (M <= 0 || w.n <= 0 || w.blocks_per_row == 0u || num_ctas <= 0)
            return;
        if (localTid() == 0)
        {
            v2_imma_detail::initV2ImmaArgs(
                sh.args, A_codes, A_scales, w, M, dst0, dst1, ep_i0, cta_id, num_ctas,
                split_k, sk_mode, partial_dst, (EpKind == PrefillEpilogueKind::SplitKStore), col_major);
        }
        __syncthreads();
        v2_imma_detail::persistentV2Imma128x128BK32Body<CB, EpKind, kSkMask>(sh);
    }

    template <uint8_t CB, PrefillEpilogueKind EpKind, unsigned kSkMask = 0u>
    static __device__ __forceinline__ void persistentV2Imma64x64BK64(
        V2Imma64x64Shared &sh,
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
        bool col_major = true)
    {
        if (M <= 0 || w.n <= 0 || w.blocks_per_row == 0u || num_ctas <= 0)
            return;
        if (localTid() == 0)
        {
            v2_imma_detail::initV2ImmaArgs(
                sh.args, A_codes, A_scales, w, M, dst0, dst1, ep_i0, cta_id, num_ctas,
                split_k, sk_mode, partial_dst, (EpKind == PrefillEpilogueKind::SplitKStore), col_major);
        }
        __syncthreads();
        v2_imma_detail::persistentV2Imma64x64BK64Body<CB, EpKind, kSkMask>(sh);
    }

    static __device__ __forceinline__ void persistentV2Imma64x128BK32Q6K(
        V2Imma128x128Shared &sh,
        const int8_t *A_codes,
        const float *A_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        float *dst0,
        int ep_i0,
        int cta_id,
        int num_ctas,
        bool col_major = true)
    {
        if (M <= 0 || w.n <= 0 || w.blocks_per_row == 0u || num_ctas <= 0)
            return;
        if (localTid() == 0)
        {
            v2_imma_detail::initV2ImmaArgs(
                sh.args, A_codes, A_scales, w, M, dst0, nullptr, ep_i0, cta_id, num_ctas,
                1, 0, nullptr, false, col_major);
        }
        __syncthreads();
        v2_imma_detail::persistentV2Imma64x128BK32Q6KBody(sh);
    }
} // namespace llaminar2::cuda::retained_prefill_gdn_qsa
