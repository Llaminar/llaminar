/**
 * @file CUDARetainedPrefillMoeKernels.cuh
 * @brief Roofline Routed MoE Prefill IMMA kernels (`IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `Q2_0`) for sm_86+.
 *
 * Wave D2-C3 Architecture:
 *  - Resident one-time SMEM LUTs inside `PrefillMoeShared::raw[23,040]`:
 *      * `IQ2_S (13)`:  `s_lut32[1024]` (`18,688..22,784 B`) + `s_sgn4[16]` (`32 B`) + `0-ULP` FP32-pipe
 *        `s_oddf[16]` (`64 B`) + 1-LUT-per-thread via zero-CALL `ptxShflBfly32(..., 1)` (`2x` fewer SMEM lookups!).
 *      * `IQ2_XXS (15)`: `s_lut32[256]` (`17,408..18,432 B`) + `s_sgn32[128]` (`512 B`) + `s_oddf[16]` (`64 B`)
 *        + 1-LUT+sign-per-thread via zero-CALL `ptxShflBfly32(..., 1)` (`2x` fewer SMEM lookups!).
 *      * `Q2_0 (26)`:   `s_q2_lut[256]` (`21,760..22,784 B`, `1,024 B`) + direct `uint8_t` byte load (1 LDS
 *        instead of 5 ALU ops + `__byte_perm`, `-11.4%` latency & `-19` regs!).
 *  - Dual-geometry dispatch matched to LPT hot-expert-first ordering (`CUDARetainedPrefillHCFFN.cuh`):
 *      * Cold/warm experts (`cnt <= 32`): `BM=32, BN=160` (Gate+Up) and `BM=32, BN=256` (Down, preloaded A).
 *      * Hot experts (`cnt > 32`): **`BM=64, BN=64`** (Gate+Up, `5` exact tiles on `Fr=320`, `32` acc regs,
 *        `2x` fewer weight DRAM reads + `2x` less decode ALU, fits under resident LUT with 0 reload!) and
 *        **`BM=64, BN=128`** (Down, `20` exact tiles on `H=2560`, `32` acc regs, `2x` fewer `w_down` DRAM reads,
 *        fits under resident `s_q2_lut[256]` with 0 reload!).
 *  - Strictly `0B` register spills, zero `-rdc=true` `CALL`s, and `0-ULP` integer/FP32 equivalence!
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

namespace llaminar2::cuda::retained_prefill
{
    /**
     * @brief One-time CTA initialization of resident SMEM IQ2 selector, sign, and odd-scale LUTs.
     *
     * Must be called once before the Phase 6 work-stealing loop so LUT tables stay pinned above the
     * compute and epilogue overlays (`>= 17,408 B` for `IQ2_XXS`, `>= 18,688 B` for `IQ2_S`) across
     * both `BM=64, BN=64` (hot) and `BM=32, BN=160` (cold/warm) experts with zero per-tile reloads!
     */
    template <int kMode>
    static __device__ __forceinline__ void initRoutedGateUpLut(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const int tid = localTid();
        if constexpr (kMode == 0)
        {
            auto *s_lut32 = reinterpret_cast<uint32_t *>(sh.raw + 18688u); // 1,024 B [18688..19712)
            auto *s_sgn32 = reinterpret_cast<uint32_t *>(sh.raw + 19712u); //   512 B [19712..20224)
            auto *s_oddf  = reinterpret_cast<float *>(sh.raw + 20224u);    //    64 B [20224..20288)
            s_lut32[tid] = __ldg(prefill_iq2_xxs_selectors.words + tid);
            if (tid < 128)
            {
                const uint32_t sg = static_cast<uint32_t>(tid) | ((__popc(tid) & 1u) << 7);
                s_sgn32[tid] = prefill_iq2_sign_selectors(sg);
            }
            if (tid < 16)
                s_oddf[tid] = static_cast<float>((tid << 1) | 1);
            __syncthreads();
        }
        else if constexpr (kMode == 1)
        {
            // IQ2_S (13): s_lut10[1024] [17664..21760) + full s_sgn8[256] [21760..22784) + s_oddf[16] [22784..22848)
            // Disjoint from BM64BN64 epilogue [0..17408) and NoBp epilogue [0..13312)!
            auto *s_lut32 = reinterpret_cast<uint32_t *>(sh.raw + 17664u);
            auto *s_sgn8  = reinterpret_cast<uint32_t *>(sh.raw + 21760u);
            auto *s_oddf  = reinterpret_cast<float *>(sh.raw + 22784u);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                s_lut32[i * 256 + tid] = __ldg(prefill_iq2_s_selectors.words + i * 256 + tid);
            s_sgn8[tid] = prefill_iq2_sign_selectors(static_cast<uint32_t>(tid));
            if (tid < 16)
                s_oddf[tid] = static_cast<float>((tid << 1) | 1);
            __syncthreads();
        }
        else if constexpr (kMode == 2)
        {
            // IQ2_XS (14): s_lut9[512] [18688..20736) + s_sgn7[128] [20736..21248) + s_oddf[16] [21248..21312)
            auto *s_lut32 = reinterpret_cast<uint32_t *>(sh.raw + 18688u);
            auto *s_sgn32 = reinterpret_cast<uint32_t *>(sh.raw + 20736u);
            auto *s_oddf  = reinterpret_cast<float *>(sh.raw + 21248u);
#pragma unroll
            for (int i = 0; i < 2; ++i)
                s_lut32[i * 256 + tid] = __ldg(prefill_iq2_xs_selectors.words + i * 256 + tid);
            if (tid < 128)
            {
                const uint32_t sg = static_cast<uint32_t>(tid) | ((__popc(tid) & 1u) << 7);
                s_sgn32[tid] = prefill_iq2_sign_selectors(sg);
            }
            if (tid < 16)
                s_oddf[tid] = static_cast<float>((tid << 1) | 1);
            __syncthreads();
        }
        else if constexpr (kMode == 3)
        {
            // Mixed {IQ2_S (13), IQ2_XXS (15)} (e.g., UD-IQ1_S L18):
            //   s_lut10[1024] [15360..19456) + s_lut8[256] [19456..20480) +
            //   s_sgn8[256]   [20480..21504) + s_sgn7[128] [21504..22016) + s_oddf[16] [22016..22080)
            // Disjoint from NoBp compute [0..10624) and NoBp epilogue [0..13312)!
            auto *s_lut10 = reinterpret_cast<uint32_t *>(sh.raw + 15360u);
            auto *s_lut8  = reinterpret_cast<uint32_t *>(sh.raw + 19456u);
            auto *s_sgn8  = reinterpret_cast<uint32_t *>(sh.raw + 20480u);
            auto *s_sgn7  = reinterpret_cast<uint32_t *>(sh.raw + 21504u);
            auto *s_oddf  = reinterpret_cast<float *>(sh.raw + 22016u);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                s_lut10[i * 256 + tid] = __ldg(prefill_iq2_s_selectors.words + i * 256 + tid);
            s_lut8[tid] = __ldg(prefill_iq2_xxs_selectors.words + tid);
            s_sgn8[tid] = prefill_iq2_sign_selectors(static_cast<uint32_t>(tid));
            if (tid < 128)
            {
                const uint32_t sg = static_cast<uint32_t>(tid) | ((__popc(tid) & 1u) << 7);
                s_sgn7[tid] = prefill_iq2_sign_selectors(sg);
            }
            if (tid < 16)
                s_oddf[tid] = static_cast<float>((tid << 1) | 1);
            __syncthreads();
        }
#endif
    }

    /**
     * @brief One-time CTA initialization of resident 256-entry `Q2_0` byte-unpack LUT (`1,024 B`).
     *
     * Maps every 8-bit `Q2_0` quartet byte (`4 x 2-bit` indices in `{0..3}`) to packed signed INT8
     * weights `{-1, 0, +1, +2}` at `sh.raw + 21,760..22,784 B` (disjoint from both `BM=32` and `BM=64`!).
     */
    static __device__ __forceinline__ void initRoutedDownQ20Lut(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t b = static_cast<uint32_t>(localTid());
        const uint32_t pairs = (b | (b << 4)) & 0x0f0fu;
        const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
        reinterpret_cast<uint32_t *>(sh.raw + 21760u)[b] = __byte_perm(0x020100ffu, 0u, sel);
        __syncthreads();
#endif
    }

    /**
     * @brief Wave D2-C3 `BM=32, BN=160` 2K Double-Buffered Routed Fused Gate+Up+SwiGLU-Q8 IMMA.
     *
     * Upgraded with 1-LUT-per-thread via zero-CALL `ptxShflBfly32(..., 1)` + `s_sgn4[16]` + `0-ULP`
     * FP32-pipe `s_oddf[16]` across `kMode == 0` (`IQ2_XXS`) and `kMode == 1` (`IQ2_S`), plus
     * `kMode == 2` mixed/general `{IQ2_XXS, IQ2_XS, IQ2_S}` (e.g. UD-IQ1_S L18).
     */
    template <int kMode, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpBM32BN160(PrefillMoeShared &sh, bool lut_ready = false)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;

        constexpr bool kPure15 = (kMode == 0);
        constexpr bool kPure13 = (kMode == 1);
        constexpr bool kDualRow = (kPure15 || kPure13);
        constexpr int kMaxPB = kPure15 ? 8 : 9;
        constexpr int kRowBytes = 160 * kMaxPB; // 1280 (PB=8) or 1440 (PB=9)
        constexpr std::size_t kOffBp   = 0u;                                  // 10,240 B or 11,520 B
        constexpr std::size_t kOffA    = 8u * static_cast<std::size_t>(kRowBytes);
        constexpr std::size_t kOffSa   = kOffA + 4096u;                       // 14,336 B or 15,616 B
        constexpr std::size_t kOffD16  = kOffSa + 512u;                       // 14,848 B or 16,128 B (1,280 B)
        constexpr std::size_t kOffCd8  = kOffD16 + 1280u;                     // 16,128 B (s_d32) or 17,408 B (s_cd8)
        constexpr std::size_t kOffLut  = 18688u;
        constexpr std::size_t kEndSmem = kPure15 ? 20288u : (kPure13 ? 22880u : 18688u);
        static_assert(kEndSmem <= 22912u, "BM32 BN160 SMEM layout must stay below s_src_r at 22,912 B");
        static_assert(kOffLut >= 13312u, "Resident IQ2 LUT must sit above 2-pass epilogue y96 + s_q8_w (13,312 B)");

        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp    = [&]() -> uint8_t  (*)[2][2][kRowBytes] { return reinterpret_cast<uint8_t  (*)[2][2][kRowBytes]>(raw_s() + kOffBp); };
        auto get_s_a     = [&]() -> int32_t  (*)[2][32][8]        { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s() + kOffA); };
        auto get_s_sa    = [&]() -> float    (*)[2][32]           { return reinterpret_cast<float    (*)[2][32]>(raw_s() + kOffSa); };
        auto get_s_d16   = [&]() -> uint16_t (*)[2][160]          { return reinterpret_cast<uint16_t (*)[2][160]>(raw_s() + kOffD16); };
        auto get_s_d32   = [&]() -> float    (*)[160]             { return reinterpret_cast<float    (*)[160]>(raw_s() + kOffCd8); };
        auto get_s_cd8   = [&]() -> uint8_t  (*)[2][2][160]       { return reinterpret_cast<uint8_t  (*)[2][2][160]>(raw_s() + kOffCd8); };
        auto get_s_lut8  = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 18688u); };
        auto get_s_sgn8  = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 19712u); };
        auto get_s_odd15 = [&]() -> float    *                    { return reinterpret_cast<float    *>(raw_s() + 20224u); };
        auto get_s_lut10 = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 18688u); };
        auto get_s_sgn4  = [&]() -> uint16_t *                    { return reinterpret_cast<uint16_t *>(raw_s() + 22784u); };
        auto get_s_odd13 = [&]() -> float    *                    { return reinterpret_cast<float    *>(raw_s() + 22816u); };
        auto get_s_src_r = [&]() -> int32_t  *                    { return reinterpret_cast<int32_t  *>(raw_s() + 22912u); };

        const int l_M_init = sh.args.M;
        const int l_N_init = sh.args.w_n;
        const int l_blocks_init = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M_init <= 0 || l_N_init <= 0 || l_blocks_init <= 0)
            return;

        if constexpr (kPure15 || kPure13)
        {
            if (!lut_ready)
                initRoutedGateUpLut<kMode>(sh);
        }

        if (localTid() == 0)
        {
            const int tn_cnt = (sh.args.w_n + 159) / 160;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + 31) / 32) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
        }
        __syncthreads();

        auto issue_2k = [&](int stg, int blk0) {
            const int l_tid = localTid();
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M;
            const int l_N = a.w_n;
            const int l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int row_base = sh.loop_state[3];
            const int col_base = sh.loop_state[4];
            const bool load_m1 = (sh.loop_state[6] != 0);
            const int rem_cols = min(160, l_N - col_base);
            const uint8_t cb1 = a.w_codebook_id;
            const uint8_t cb2 = a.w2_codebook_id;
            const bool g_coded = ((a.w_metadata_layout & 0x80u) != 0u);
            const bool u_coded = ((a.w2_metadata_layout & 0x80u) != 0u);
            auto *s_bp  = get_s_bp();
            auto *s_a   = get_s_a();
            auto *s_sa  = get_s_sa();

            const int pb1 = kPure15 ? 8 : (kPure13 ? 9 : ((cb1 == 15u) ? 8 : 9));
            const int pb2 = kPure15 ? 8 : (kPure13 ? 9 : ((cb2 == 15u) ? 8 : 9));
            const int kc1 = pb1 * 10;
            const int kc2 = pb2 * 10;
            const int total_b_chunks = 2 * kc1 + 2 * kc2;
            auto cp_b = [&](int idx) __attribute__((always_inline)) {
                const int bm = (idx >= 2 * kc1) ? 1 : 0;
                const int rem = bm ? (idx - 2 * kc1) : idx;
                const int kc  = bm ? kc2 : kc1;
                const int pb  = bm ? pb2 : pb1;
                const int kk  = (rem >= kc) ? 1 : 0;
                const int ch  = rem - kk * kc;
                const int blk = blk0 + kk;
                const int act_ch = (rem_cols * pb) >> 4;
                const bool vb = (blk < l_blocks) && (ch < act_ch);
                const uint8_t *base = bm ? a.w2_payload : a.w_payload;
                const uint8_t *src = vb ? (base + (static_cast<std::size_t>(blk) * l_N + col_base) * pb + ch * 16) : base;
                cp_async_cg_16_zfill_128(&s_bp[stg][kk][bm][ch * 16], src, vb ? 16 : 0);
            };
            cp_b(l_tid);
            if (l_tid + 256 < total_b_chunks)
                cp_b(l_tid + 256);

            const int a_tid_end = (kDualRow && load_m1) ? 232 : 168;
            if (l_tid >= 104 && l_tid < a_tid_end)
            {
                const int aidx = l_tid - 104;
                const int kk = (kDualRow && load_m1) ? (aidx >> 6) : (aidx >> 5);
                const int rem = (kDualRow && load_m1) ? (aidx & 63) : (aidx & 31);
                const int ar = rem >> 1;
                const int ah = rem & 1;
                const int gr = row_base + ar;
                const int blk = blk0 + kk;
                const bool vr = (gr < l_M) && (blk < l_blocks);
                const int src_r = (vr && a.ep_idx != nullptr) ? get_s_src_r()[ar] : gr;
                const int8_t *src_a = vr ? (a.A_codes + (static_cast<std::size_t>(src_r) * l_blocks + blk) * 32u + ah * 16) : a.A_codes;
                cp_async_cg_16_zfill_128(&s_a[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                {
                    const float *sp = vr ? (a.A_scales + static_cast<std::size_t>(src_r) * l_blocks + blk) : a.A_scales;
                    cp_async_ca_4_zfill(&s_sa[stg][kk][ar], sp, vr ? 4 : 0);
                }
            }

            if ((blk0 & 7) == 0 && l_tid >= 216 && l_tid < 256)
            {
                const int didx = l_tid - 216;
                const int dm = (didx >= 20) ? 1 : 0;
                const int dq = didx - dm * 20;
                if ((dm ? u_coded : g_coded) && (dq * 8 < rem_cols))
                {
                    const int sb_idx = blk0 >> 3;
                    const uint16_t *sb_ptr = static_cast<const uint16_t *>(dm ? a.w2_mins : a.w_mins);
                    cp_async_cg_16_zfill_128(&get_s_d16()[sb_idx & 1][dm][dq * 8],
                        sb_ptr + static_cast<std::size_t>(sb_idx) * l_N + col_base + dq * 8, 16);
                }
            }

            if constexpr (!kPure15)
            {
                if (l_tid >= 176 && l_tid < 216)
                {
                    auto *s_cd8 = get_s_cd8();
                    const int cidx = l_tid - 176;
                    const int cm = (cidx >= 20) ? 1 : 0;
                    const int rem = cidx - cm * 20;
                    const int kk = (rem >= 10) ? 1 : 0;
                    const int cq = rem - kk * 10;
                    const bool want = kPure13
                        ? (cm ? u_coded : g_coded)
                        : ((cm == 0 && cb1 == 13u && g_coded) || (cm == 1 && cb2 == 13u && u_coded));
                    const int blk = blk0 + kk;
                    if (want && blk < l_blocks && (cq * 16 < rem_cols))
                    {
                        const uint8_t *sc_ptr = static_cast<const uint8_t *>(cm ? a.w2_scales : a.w_scales);
                        cp_async_cg_16_zfill_128(&s_cd8[stg][kk][cm][cq * 16], sc_ptr + static_cast<std::size_t>(blk) * l_N + col_base + cq * 16, 16);
                    }
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (localTid() == 0)
            {
                const int tn_cnt = sh.loop_state[2];
                const int tm = cur_tile / tn_cnt;
                const int tn = cur_tile - tm * tn_cnt;
                sh.loop_state[3] = tm * 32;
                sh.loop_state[4] = tn * 160;
                sh.loop_state[5] = tn;
                sh.loop_state[6] = (kDualRow && (tm * 32 + 16 < sh.args.M)) ? 1 : 0;
            }
            __syncthreads();
            const int n_mh = (!kDualRow && (sh.loop_state[3] + 16 < sh.args.M)) ? 2 : 1;
#pragma unroll 1
            for (int mh = 0; mh < n_mh; ++mh)
            {
            if constexpr (!kDualRow)
            {
                if (mh > 0)
                {
                    if (localTid() == 0)
                        sh.loop_state[3] += 16;
                    __syncthreads();
                }
            }
            const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks + 1) >> 1;

            float acc0[5][4] = {};
            float acc1[kDualRow ? 5 : 1][kDualRow ? 4 : 1] = {};
            if (sh.args.ep_idx != nullptr)
            {
                const unsigned lt = static_cast<unsigned>(localTid());
                if (lt < 32u)
                {
                    const int gr = sh.loop_state[3] + static_cast<int>(lt);
                    get_s_src_r()[lt] = (gr < sh.args.M) ? (sh.args.ep_idx[gr] >> 8) : 0;
                }
                __syncthreads();
            }
            issue_2k(0, 0);
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                if (iter + 1 < n_iters)
                    issue_2k((iter & 1) ^ 1, iter * 2 + 2);

                const int l_tid = localTid();
                const int l_warp = l_tid >> 5;
                const int l_lane = l_tid & 31;
                const int mat_w = l_warp >> 2;
                const int wcol_base = (l_warp & 3) * 40;
                const int local_col = l_lane >> 2;
                const int group = l_lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = group * 2;
                const int half_b = group & 1;
                const int shA = (group >> 1) * 8, shB = shA + 16;
                const int row_ld = l_lane & 15, half_ld = l_lane >> 4;
                const int swz_ld = ((row_ld & 1) ^ half_ld) * 4;
                const int nk = min(2, l_blocks - iter * 2);
                const bool has_m1 = kDualRow && (static_cast<volatile int *>(sh.loop_state)[6] != 0);
                auto *s_bp  = get_s_bp();
                auto *s_a   = get_s_a();
                auto *s_sa  = get_s_sa();
                auto *s_d16 = get_s_d16();
                constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;

#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    const int cur = iter & 1;
                    uint32_t af0[4], af1[4];
                    {
                        const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][row_ld][swz_ld]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aa0));
                        if constexpr (kDualRow)
                        {
                            if (has_m1)
                            {
                                const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][16 + row_ld][swz_ld]));
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aa1));
                            }
                        }
                    }
                    const float sa00 = s_sa[cur][kk][r0], sa01 = s_sa[cur][kk][r1];
                    const float sa10 = (kDualRow && has_m1) ? s_sa[cur][kk][16 + r0] : 0.0f;
                    const float sa11 = (kDualRow && has_m1) ? s_sa[cur][kk][16 + r1] : 0.0f;
                    const uint8_t *bp_row = &s_bp[cur][kk][mat_w][0];

                    if constexpr (kPure15)
                    {
                        auto *s_lut32 = get_s_lut8();
                        auto *s_sgn32 = get_s_sgn8();
                        auto *s_oddf  = get_s_odd15();
                        const int my_sh = half_b ? shB : shA;
#pragma unroll
                        for (int s = 0; s < 5; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint64_t rv = reinterpret_cast<const uint64_t *>(bp_row)[col_off + local_col];
                            const uint32_t rlo = static_cast<uint32_t>(rv);
                            const uint32_t rhi = static_cast<uint32_t>(rv >> 32);
                            // 1 LUT + 1 sign lookup per thread + zero-CALL butterfly swap with partner lane (2x less SMEM!)
                            const uint32_t my_w = s_lut32[(rlo >> my_sh) & 0xffu] | s_sgn32[(rhi >> my_sh) & 0x7fu];
                            const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                            const uint32_t selA = half_b ? (ot_w >> 16) : (my_w & 0xffffu);
                            const uint32_t selB = half_b ? (my_w >> 16) : (ot_w & 0xffffu);
                            const uint32_t bf[2] = { __byte_perm(kPos, kNeg, selA), __byte_perm(kPos, kNeg, selB) };

                            const uint4 ch_pair = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint64_t *>(bp_row) + col_off + c0);
                            const uint32_t sc0 = (((ch_pair.y & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                            const uint32_t sc1 = (((ch_pair.w & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                            const float o0 = s_oddf[sc0];
                            const float o1 = s_oddf[sc1];
                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float2 d01h = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                            const float d0_8 = d01h.x * 0.125f, d1_8 = d01h.y * 0.125f;

                            const float ws0 = device_fp32_contract::multiply(o0, d0_8);
                            const float ws1 = device_fp32_contract::multiply(o1, d1_8);

                            int32_t dot0[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot0, af0, bf);
                            acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_native_quantised_contract::singleScaleBlock(dot0[0], ws0, sa00));
                            acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_native_quantised_contract::singleScaleBlock(dot0[1], ws1, sa00));
                            acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_native_quantised_contract::singleScaleBlock(dot0[2], ws0, sa01));
                            acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_native_quantised_contract::singleScaleBlock(dot0[3], ws1, sa01));
                            if (has_m1)
                            {
                                int32_t dot1[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dot1, af1, bf);
                                acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_native_quantised_contract::singleScaleBlock(dot1[0], ws0, sa10));
                                acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_native_quantised_contract::singleScaleBlock(dot1[1], ws1, sa10));
                                acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_native_quantised_contract::singleScaleBlock(dot1[2], ws0, sa11));
                                acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_native_quantised_contract::singleScaleBlock(dot1[3], ws1, sa11));
                            }
                        }
                    }
                    else if constexpr (kPure13)
                    {
                        auto *s_lut32 = get_s_lut10();
                        auto *s_sgn4  = get_s_sgn4();
                        auto *s_oddf  = get_s_odd13();
                        auto *s_cd8   = get_s_cd8();
                        const int subA = group >> 1, subB = subA + 2;
                        const int my_sub = half_b ? subB : subA;
#pragma unroll
                        for (int s = 0; s < 5; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint8_t *p = bp_row + (col_off + local_col) * 9;
                            const uint32_t ex = static_cast<uint32_t>(p[4]);
                            // 1 LUT lookup per thread + zero-CALL ptxShflBfly32(my_w, 1) -> 2x fewer random SMEM loads!
                            const uint32_t my_idx = static_cast<uint32_t>(p[my_sub]) | (((ex >> (2 * my_sub)) & 3u) << 8);
                            const uint32_t my_w = s_lut32[my_idx];
                            const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                            const uint32_t mA16 = half_b ? (ot_w >> 16) : (my_w & 0xffffu);
                            const uint32_t mB16 = half_b ? (my_w >> 16) : (ot_w & 0xffffu);
                            const uint32_t sgA = static_cast<uint32_t>(p[5 + subA]);
                            const uint32_t sgB = static_cast<uint32_t>(p[5 + subB]);
                            const uint32_t s4A = half_b ? ((sgA >> 4) & 0xfu) : (sgA & 0xfu);
                            const uint32_t s4B = half_b ? ((sgB >> 4) & 0xfu) : (sgB & 0xfu);
                            const uint32_t bA = __byte_perm(kPos, kNeg, mA16 | static_cast<uint32_t>(s_sgn4[s4A]));
                            const uint32_t bB = __byte_perm(kPos, kNeg, mB16 | static_cast<uint32_t>(s_sgn4[s4B]));

                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                            const float d0_8 = d01.x * 0.125f, d1_8 = d01.y * 0.125f;
                            const uint16_t cd_pair = *reinterpret_cast<const uint16_t *>(&s_cd8[cur][kk][mat_w][col_off + c0]);
                            const float o0_lo = s_oddf[cd_pair & 0xfu];
                            const float o0_hi = s_oddf[(cd_pair >> 4) & 0xfu];
                            const float o1_lo = s_oddf[(cd_pair >> 8) & 0xfu];
                            const float o1_hi = s_oddf[cd_pair >> 12];
                            {
                                int32_t dlo0[4] = {0, 0, 0, 0}, dhi0[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo0[0]), "+r"(dlo0[1]), "+r"(dlo0[2]), "+r"(dlo0[3]) : "r"(af0[0]), "r"(af0[1]), "r"(bA));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi0[0]), "+r"(dhi0[1]), "+r"(dhi0[2]), "+r"(dhi0[3]) : "r"(af0[2]), "r"(af0[3]), "r"(bB));
                                // 0-ULP FP32-pipe odd-scale fold: |dlo*o_lo + dhi*o_hi| <= 5.42e6 < 2^24 (exact IEEE-754 int!)
                                // Outer block accumulation uses canonical non-contracted mul+add (`device_fp32_contract`).
                                const float s00 = fmaf(static_cast<float>(dlo0[0]), o0_lo, static_cast<float>(dhi0[0]) * o0_hi);
                                const float s01 = fmaf(static_cast<float>(dlo0[1]), o1_lo, static_cast<float>(dhi0[1]) * o1_hi);
                                const float s02 = fmaf(static_cast<float>(dlo0[2]), o0_lo, static_cast<float>(dhi0[2]) * o0_hi);
                                const float s03 = fmaf(static_cast<float>(dlo0[3]), o1_lo, static_cast<float>(dhi0[3]) * o1_hi);
                                acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_fp32_contract::multiply(device_fp32_contract::multiply(sa00, d0_8), s00));
                                acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_fp32_contract::multiply(device_fp32_contract::multiply(sa00, d1_8), s01));
                                acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_fp32_contract::multiply(device_fp32_contract::multiply(sa01, d0_8), s02));
                                acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_fp32_contract::multiply(device_fp32_contract::multiply(sa01, d1_8), s03));
                            }
                            if (has_m1)
                            {
                                int32_t dlo1[4] = {0, 0, 0, 0}, dhi1[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo1[0]), "+r"(dlo1[1]), "+r"(dlo1[2]), "+r"(dlo1[3]) : "r"(af1[0]), "r"(af1[1]), "r"(bA));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi1[0]), "+r"(dhi1[1]), "+r"(dhi1[2]), "+r"(dhi1[3]) : "r"(af1[2]), "r"(af1[3]), "r"(bB));
                                const float s10 = fmaf(static_cast<float>(dlo1[0]), o0_lo, static_cast<float>(dhi1[0]) * o0_hi);
                                const float s11 = fmaf(static_cast<float>(dlo1[1]), o1_lo, static_cast<float>(dhi1[1]) * o1_hi);
                                const float s12 = fmaf(static_cast<float>(dlo1[2]), o0_lo, static_cast<float>(dhi1[2]) * o0_hi);
                                const float s13 = fmaf(static_cast<float>(dlo1[3]), o1_lo, static_cast<float>(dhi1[3]) * o1_hi);
                                acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_fp32_contract::multiply(device_fp32_contract::multiply(sa10, d0_8), s10));
                                acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_fp32_contract::multiply(device_fp32_contract::multiply(sa10, d1_8), s11));
                                acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_fp32_contract::multiply(device_fp32_contract::multiply(sa11, d0_8), s12));
                                acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_fp32_contract::multiply(device_fp32_contract::multiply(sa11, d1_8), s13));
                            }
                        }
                    }
                    else
                    {
                        const bool my_coded = ((mat_w == 0 ? sh.args.w_metadata_layout : sh.args.w2_metadata_layout) & 0x80u) != 0u;
                        const int col_base = sh.loop_state[4];
                        const int l_N = sh.args.w_n;
                        const int blk = iter * 2 + kk;
                        const int c1 = c0 + 1;
                        const uint8_t my_cb = (mat_w == 0) ? sh.args.w_codebook_id : sh.args.w2_codebook_id;
#pragma unroll 1
                        for (int s = 0; s < 5; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float d0_8 = __half2float(__ushort_as_half(static_cast<uint16_t>(dp & 0xffffu))) * 0.125f;
                            const float d1_8 = __half2float(__ushort_as_half(static_cast<uint16_t>(dp >> 16))) * 0.125f;
                            float dv0[4];
                            if (my_cb == 15u)
                            {
                                const uint64_t rv = reinterpret_cast<const uint64_t *>(bp_row)[col_off + local_col];
                                const uint32_t rlo = static_cast<uint32_t>(rv), rhi = static_cast<uint32_t>(rv >> 32);
                                const uint32_t lA = (rhi >> shA) & 0x7fu, lB = (rhi >> shB) & 0x7fu;
                                const uint32_t s4A = half_b ? ((lA >> 4) | ((__popc(lA) & 1u) << 3)) : (lA & 0xfu);
                                const uint32_t s4B = half_b ? ((lB >> 4) | ((__popc(lB) & 1u) << 3)) : (lB & 0xfu);
                                const uint32_t sgnA = (((s4A & 5u) * 0x0104u) | ((s4A & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t sgnB = (((s4B & 5u) * 0x0104u) | ((s4B & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t mA = __ldg(prefill_iq2_xxs_selectors.words + ((rlo >> shA) & 0xffu));
                                const uint32_t mB = __ldg(prefill_iq2_xxs_selectors.words + ((rlo >> shB) & 0xffu));
                                const uint32_t bf[2] = {
                                    __byte_perm(kPos, kNeg, ((mA >> (half_b * 16)) & 0xffffu) | sgnA),
                                    __byte_perm(kPos, kNeg, ((mB >> (half_b * 16)) & 0xffffu) | sgnB)
                                };
                                float ws0, ws1;
                                if (my_coded)
                                {
                                    const uint4 ch_pair = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint64_t *>(bp_row) + col_off + c0);
                                    const int32_t m0 = static_cast<int32_t>((((ch_pair.y & 0x80808080u) >> 7) * 0x01020408u) >> 23) | 1;
                                    const int32_t m1 = static_cast<int32_t>((((ch_pair.w & 0x80808080u) >> 7) * 0x01020408u) >> 23) | 1;
                                    ws0 = device_fp32_contract::multiply(d0_8, static_cast<float>(m0));
                                    ws1 = device_fp32_contract::multiply(d1_8, static_cast<float>(m1));
                                }
                                else
                                {
                                    const uint16_t *sp = static_cast<const uint16_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales);
                                    ws0 = __half2float(__ushort_as_half(__ldg(sp + static_cast<std::size_t>(blk) * l_N + col_base + col_off + c0)));
                                    ws1 = __half2float(__ushort_as_half(__ldg(sp + static_cast<std::size_t>(blk) * l_N + col_base + col_off + c1)));
                                }
                                int32_t dot0[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dot0, af0, bf);
                                dv0[0] = device_native_quantised_contract::singleScaleBlock(dot0[0], ws0, sa00);
                                dv0[1] = device_native_quantised_contract::singleScaleBlock(dot0[1], ws1, sa00);
                                dv0[2] = device_native_quantised_contract::singleScaleBlock(dot0[2], ws0, sa01);
                                dv0[3] = device_native_quantised_contract::singleScaleBlock(dot0[3], ws1, sa01);
                            }
                            else
                            {
                                const uint8_t *p = bp_row + (col_off + local_col) * 9;
                                const int subA = group >> 1, subB = subA + 2;
                                const uint32_t ex = static_cast<uint32_t>(p[4]);
                                uint32_t idxA = static_cast<uint32_t>(p[subA]);
                                uint32_t idxB = static_cast<uint32_t>(p[subB]);
                                const uint32_t sgA = static_cast<uint32_t>(p[5 + subA]);
                                const uint32_t sgB = static_cast<uint32_t>(p[5 + subB]);
                                uint32_t mA, mB, s4A, s4B;
                                if (my_cb == 13u)
                                {
                                    idxA |= ((ex >> (2 * subA)) & 3u) << 8;
                                    idxB |= ((ex >> (2 * subB)) & 3u) << 8;
                                    mA = (__ldg(prefill_iq2_s_selectors.words + idxA) >> (half_b * 16)) & 0xffffu;
                                    mB = (__ldg(prefill_iq2_s_selectors.words + idxB) >> (half_b * 16)) & 0xffffu;
                                    s4A = half_b ? ((sgA >> 4) & 0xfu) : (sgA & 0xfu);
                                    s4B = half_b ? ((sgB >> 4) & 0xfu) : (sgB & 0xfu);
                                }
                                else
                                {
                                    idxA |= ((ex >> subA) & 1u) << 8;
                                    idxB |= ((ex >> subB) & 1u) << 8;
                                    mA = (__ldg(prefill_iq2_xs_selectors.words + idxA) >> (half_b * 16)) & 0xffffu;
                                    mB = (__ldg(prefill_iq2_xs_selectors.words + idxB) >> (half_b * 16)) & 0xffffu;
                                    const uint32_t lA = sgA & 0x7fu, lB = sgB & 0x7fu;
                                    s4A = half_b ? ((lA >> 4) | ((__popc(lA) & 1u) << 3)) : (lA & 0xfu);
                                    s4B = half_b ? ((lB >> 4) | ((__popc(lB) & 1u) << 3)) : (lB & 0xfu);
                                }
                                const uint32_t sgnA = (((s4A & 5u) * 0x0104u) | ((s4A & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t sgnB = (((s4B & 5u) * 0x0104u) | ((s4B & 10u) * 0x0820u)) & 0x4444u;
                                const uint32_t bA = __byte_perm(kPos, kNeg, mA | sgnA);
                                const uint32_t bB = __byte_perm(kPos, kNeg, mB | sgnB);
                                int32_t dlo0[4] = {0, 0, 0, 0}, dhi0[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo0[0]), "+r"(dlo0[1]), "+r"(dlo0[2]), "+r"(dlo0[3]) : "r"(af0[0]), "r"(af0[1]), "r"(bA));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi0[0]), "+r"(dhi0[1]), "+r"(dhi0[2]), "+r"(dhi0[3]) : "r"(af0[2]), "r"(af0[3]), "r"(bB));

                                if (my_coded)
                                {
                                    int32_t m0_lo, m0_hi, m1_lo, m1_hi;
                                    if (my_cb == 13u)
                                    {
                                        const uint16_t cd_pair = *reinterpret_cast<const uint16_t *>(&get_s_cd8()[cur][kk][mat_w][col_off + c0]);
                                        m0_lo = static_cast<int32_t>((cd_pair & 0xfu) << 1) | 1;
                                        m0_hi = static_cast<int32_t>(((cd_pair >> 4) & 0xfu) << 1) | 1;
                                        m1_lo = static_cast<int32_t>(((cd_pair >> 8) & 0xfu) << 1) | 1;
                                        m1_hi = static_cast<int32_t>(((cd_pair >> 12) & 0xfu) << 1) | 1;
                                    }
                                    else
                                    {
                                        const uint8_t *p0 = bp_row + (col_off + c0) * 9;
                                        const uint8_t *p1 = bp_row + (col_off + c1) * 9;
                                        const uint32_t cd0_lo = ((p0[5] >> 7) & 1u) | (((p0[6] >> 7) & 1u) << 1) | (((p0[7] >> 7) & 1u) << 2) | (((p0[8] >> 7) & 1u) << 3);
                                        const uint32_t cd0_hi = (p0[4] >> 4) & 0xfu;
                                        const uint32_t cd1_lo = ((p1[5] >> 7) & 1u) | (((p1[6] >> 7) & 1u) << 1) | (((p1[7] >> 7) & 1u) << 2) | (((p1[8] >> 7) & 1u) << 3);
                                        const uint32_t cd1_hi = (p1[4] >> 4) & 0xfu;
                                        m0_lo = static_cast<int32_t>(cd0_lo << 1) | 1;
                                        m0_hi = static_cast<int32_t>(cd0_hi << 1) | 1;
                                        m1_lo = static_cast<int32_t>(cd1_lo << 1) | 1;
                                        m1_hi = static_cast<int32_t>(cd1_hi << 1) | 1;
                                    }
                                    dv0[0] = device_native_quantised_contract::singleScaleBlock(dlo0[0] * m0_lo + dhi0[0] * m0_hi, d0_8, sa00);
                                    dv0[1] = device_native_quantised_contract::singleScaleBlock(dlo0[1] * m1_lo + dhi0[1] * m1_hi, d1_8, sa00);
                                    dv0[2] = device_native_quantised_contract::singleScaleBlock(dlo0[2] * m0_lo + dhi0[2] * m0_hi, d0_8, sa01);
                                    dv0[3] = device_native_quantised_contract::singleScaleBlock(dlo0[3] * m1_lo + dhi0[3] * m1_hi, d1_8, sa01);
                                }
                                else
                                {
                                    const uint16_t *sp0 = static_cast<const uint16_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales);
                                    const uint16_t *sp1 = static_cast<const uint16_t *>(mat_w ? sh.args.w2_mins   : sh.args.w_mins);
                                    const std::size_t i0 = static_cast<std::size_t>(blk) * l_N + col_base + col_off + c0;
                                    const auto sc0 = native_quantised_dual_scales_rn<13>(__ldg(sp0 + i0), __ldg(sp1 + i0));
                                    const auto sc1 = native_quantised_dual_scales_rn<13>(__ldg(sp0 + i0 + 1u), __ldg(sp1 + i0 + 1u));
                                    dv0[0] = device_native_quantised_contract::dualScaleBlock(dlo0[0], dhi0[0], sc0.low, sc0.high, sa00);
                                    dv0[1] = device_native_quantised_contract::dualScaleBlock(dlo0[1], dhi0[1], sc1.low, sc1.high, sa00);
                                    dv0[2] = device_native_quantised_contract::dualScaleBlock(dlo0[2], dhi0[2], sc0.low, sc0.high, sa01);
                                    dv0[3] = device_native_quantised_contract::dualScaleBlock(dlo0[3], dhi0[3], sc1.low, sc1.high, sa01);
                                }
                            }
                            auto add4 = [&](int idx) __attribute__((always_inline)) {
                                acc0[idx][0] = device_fp32_contract::add(acc0[idx][0], dv0[0]);
                                acc0[idx][1] = device_fp32_contract::add(acc0[idx][1], dv0[1]);
                                acc0[idx][2] = device_fp32_contract::add(acc0[idx][2], dv0[2]);
                                acc0[idx][3] = device_fp32_contract::add(acc0[idx][3], dv0[3]);
                            };
                            if      (s == 0) add4(0);
                            else if (s == 1) add4(1);
                            else if (s == 2) add4(2);
                            else if (s == 3) add4(3);
                            else             add4(4);
                        }
                    }
                }

                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            auto emit_chunk = [&](int chunk_rb, float (&ac)[5][4]) __attribute__((always_inline)) {
                if (sh.args.M - chunk_rb <= 0)
                    return;
                __syncthreads();
                {
                    int ep_tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
                    const int ep_warp = ep_tid >> 5;
                    const int ep_lane = ep_tid & 31;
                    const int mat_w = ep_warp >> 2;
                    const int wcol_base = (ep_warp & 3) * 40;
                    const int r0 = ep_lane >> 2, r1 = r0 + 8;
                    const int c0 = (ep_lane & 3) * 2, c1 = c0 + 1;
                    auto *y96 = reinterpret_cast<float (*)[16][96]>(raw_s());
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const int cb = wcol_base + s * 8;
                        if (cb < 96)
                        {
                            y96[mat_w][r0][cb + c0] = ac[s][0]; y96[mat_w][r0][cb + c1] = ac[s][1];
                            y96[mat_w][r1][cb + c0] = ac[s][2]; y96[mat_w][r1][cb + c1] = ac[s][3];
                        }
                    }
                }
                __syncthreads();
                {
                    int ep_tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
                    const int ep_warp = ep_tid >> 5;
                    const int ep_lane = ep_tid & 31;
                    const int valid_rows = min(16, sh.args.M - chunk_rb);
                    const int n_blocks_n = sh.args.w_n >> 5;
                    const int tile_blk_base = static_cast<volatile int *>(sh.loop_state)[5] * 5;
                    const int pass0_blks = min(3, n_blocks_n - tile_blk_base);
                    const int p0_total = valid_rows * 3;
                    const int p0_steps = (p0_total + 7) >> 3;
                    auto *y96 = reinterpret_cast<float (*)[16][96]>(raw_s());
                    float *s_q8_w = reinterpret_cast<float *>(raw_s() + 12288u) + ep_warp * 32;
#pragma unroll 1
                    for (int step = 0; step < p0_steps; ++step)
                    {
                        const int idx = step * 8 + ep_warp;
                        const int lr = idx / 3, lb = idx - lr * 3;
                        const bool act = (idx < p0_total) && (lb < pass0_blks);
                        float yv = 0.0f;
                        int q_blk = 0;
                        if (act)
                        {
                            const float gv = y96[0][lr][lb * 32 + ep_lane];
                            const float uv = y96[1][lr][lb * 32 + ep_lane];
                            yv = (gv / (1.0f + expf(-gv))) * uv;
                            q_blk = (chunk_rb + lr) * n_blocks_n + tile_blk_base + lb;
                        }
                        quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8_w, sh.args, q_blk, static_cast<unsigned>(ep_lane));
                    }
                }
                __syncthreads();
                if ((sh.args.w_n >> 5) - static_cast<volatile int *>(sh.loop_state)[5] * 5 > 3)
                {
                    {
                        int ep_tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
                        const int ep_warp = ep_tid >> 5;
                        const int ep_lane = ep_tid & 31;
                        const int mat_w = ep_warp >> 2;
                        const int wcol_base = (ep_warp & 3) * 40;
                        const int r0 = ep_lane >> 2, r1 = r0 + 8;
                        const int c0 = (ep_lane & 3) * 2, c1 = c0 + 1;
                        auto *y64 = reinterpret_cast<float (*)[16][64]>(raw_s());
#pragma unroll
                        for (int s = 0; s < 5; ++s)
                        {
                            const int cb = wcol_base + s * 8;
                            if (cb >= 96)
                            {
                                const int cc = cb - 96;
                                y64[mat_w][r0][cc + c0] = ac[s][0]; y64[mat_w][r0][cc + c1] = ac[s][1];
                                y64[mat_w][r1][cc + c0] = ac[s][2]; y64[mat_w][r1][cc + c1] = ac[s][3];
                            }
                        }
                    }
                    __syncthreads();
                    {
                        int ep_tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ep_tid));
                        const int ep_warp = ep_tid >> 5;
                        const int ep_lane = ep_tid & 31;
                        const int valid_rows = min(16, sh.args.M - chunk_rb);
                        const int n_blocks_n = sh.args.w_n >> 5;
                        const int tile_blk_base = static_cast<volatile int *>(sh.loop_state)[5] * 5;
                        const int pass1_blks = min(2, n_blocks_n - tile_blk_base - 3);
                        const int p1_total = valid_rows * 2;
                        const int p1_steps = (p1_total + 7) >> 3;
                        auto *y64 = reinterpret_cast<float (*)[16][64]>(raw_s());
                        float *s_q8_w = reinterpret_cast<float *>(raw_s() + 12288u) + ep_warp * 32;
#pragma unroll 1
                        for (int step = 0; step < p1_steps; ++step)
                        {
                            const int idx = step * 8 + ep_warp;
                            const int lr = idx >> 1, lb = idx & 1;
                            const bool act = (idx < p1_total) && (lb < pass1_blks);
                            float yv = 0.0f;
                            int q_blk = 0;
                            if (act)
                            {
                                const float gv = y64[0][lr][lb * 32 + ep_lane];
                                const float uv = y64[1][lr][lb * 32 + ep_lane];
                                yv = (gv / (1.0f + expf(-gv))) * uv;
                                q_blk = (chunk_rb + lr) * n_blocks_n + tile_blk_base + 3 + lb;
                            }
                            quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8_w, sh.args, q_blk, static_cast<unsigned>(ep_lane));
                        }
                    }
                    __syncthreads();
                }
            };
            emit_chunk(static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if constexpr (kDualRow)
            {
                if (static_cast<volatile int *>(sh.loop_state)[6] != 0)
                    emit_chunk(static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);
            }
            } // mh

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave 3 Hot-Expert `BM=64, BN=64` 2K Double-Buffered Routed Gate+Up+SwiGLU-Q8 IMMA (`cnt > 32`).
     *
     * Supports pure `IQ2_XXS (kMode=0)`, pure `IQ2_S (kMode=1, single-lookup s_sgn8[256])`, and pure
     * `IQ2_XS (kMode=2, zero w_scales loads + warp-shfl cd_lo)`. Uses `5` exact N-tiles on `Fr=320`
     * (`0%` column waste) and `32` FP32 acc regs, with compute (`15,104 B`) and 32-row epilogue
     * (`17,408 B`) strictly below all resident SMEM LUTs (`>= 17,664 B`) -> zero LUT reloads!
     */
    template <int kMode, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpBM64BN64(PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(kMode == 0 || kMode == 1 || kMode == 2,
            "BM64 BN64 hot-expert kernel supports pure IQ2_XXS (0), IQ2_S (1), and IQ2_XS (2)");
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;

        constexpr bool kPure15 = (kMode == 0);
        constexpr bool kPure13 = (kMode == 1);
        constexpr int kPB = kPure15 ? 8 : 9;
        constexpr int kRowBytes = 64 * kPB; // 512 (IQ2_XXS) or 576 (IQ2_S / IQ2_XS), 16B multiples!
        // Compute SMEM overlay [0..15,104 B) <= 17,408 B (disjoint from all resident LUTs >= 17,664 B!)
        constexpr std::size_t kOffBp   = 0u;      // <= 4,608 B
        constexpr std::size_t kOffA    = 4608u;   //    8,192 B [2][2][64][8]
        constexpr std::size_t kOffSa   = 12800u;  //    1,024 B [2][2][64]
        constexpr std::size_t kOffD16  = 13824u;  //      512 B [2][2][64]
        constexpr std::size_t kOffAux  = 14336u;  //      512 B (s_cd8[2][2][2][64] for IQ2_S)
        constexpr std::size_t kOffSrcR = 14848u;  //      256 B s_src_r[64] -> end 15,104 B!
        static_assert(kOffSrcR + 256u <= 17408u);

        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp    = [&]() -> uint8_t  (*)[2][2][kRowBytes] { return reinterpret_cast<uint8_t  (*)[2][2][kRowBytes]>(raw_s() + kOffBp); };
        auto get_s_a     = [&]() -> int32_t  (*)[2][64][8]        { return reinterpret_cast<int32_t  (*)[2][64][8]>(raw_s() + kOffA); };
        auto get_s_sa    = [&]() -> float    (*)[2][64]           { return reinterpret_cast<float    (*)[2][64]>(raw_s() + kOffSa); };
        auto get_s_d16   = [&]() -> uint16_t (*)[2][64]           { return reinterpret_cast<uint16_t (*)[2][64]>(raw_s() + kOffD16); };
        auto get_s_cd8   = [&]() -> uint8_t  (*)[2][2][64]        { return reinterpret_cast<uint8_t  (*)[2][2][64]>(raw_s() + kOffAux); };
        auto get_s_src_r = [&]() -> int32_t  *                    { return reinterpret_cast<int32_t  *>(raw_s() + kOffSrcR); };
        auto get_s_lut8  = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 18688u); };
        auto get_s_sgn8  = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 19712u); };
        auto get_s_odd15 = [&]() -> float    *                    { return reinterpret_cast<float    *>(raw_s() + 20224u); };
        auto get_s_lut10 = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 17664u); };
        auto get_s_sgn13 = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 21760u); };
        auto get_s_odd13 = [&]() -> float    *                    { return reinterpret_cast<float    *>(raw_s() + 22784u); };
        auto get_s_lut9  = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 18688u); };
        auto get_s_sgn14 = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 20736u); };
        auto get_s_odd14 = [&]() -> float    *                    { return reinterpret_cast<float    *>(raw_s() + 21248u); };

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;
        if (!lut_ready)
            initRoutedGateUpLut<kMode>(sh);

        if (localTid() == 0)
        {
            const int tn_cnt = (sh.args.w_n + 63) / 64;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + 63) / 64) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
        }
        __syncthreads();

        auto issue_2k = [&](int stg, int blk0) {
            const int l_tid = localTid();
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M;
            const int l_N = a.w_n;
            const int l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int row_base = sh.loop_state[3];
            const int col_base = sh.loop_state[4];
            const int rem_cols = min(64, l_N - col_base);
            auto *s_bp = get_s_bp();
            auto *s_a  = get_s_a();
            auto *s_sa = get_s_sa();

            // 1. B payload: 4 * (64*kPB/16) = 128 (IQ2_XXS) or 144 (IQ2_S) 16B async chunks (<= 1 per thread!)
            constexpr int kc = kPB * 4;
            constexpr int total_b_chunks = 4 * kc;
            if (l_tid < total_b_chunks)
            {
                const int bm = (l_tid >= 2 * kc) ? 1 : 0;
                const int rem = bm ? (l_tid - 2 * kc) : l_tid;
                const int kk = (rem >= kc) ? 1 : 0;
                const int ch = rem - kk * kc;
                const int blk = blk0 + kk;
                const int act_ch = (rem_cols * kPB) >> 4;
                const bool vb = (blk < l_blocks) && (ch < act_ch);
                const uint8_t *base = bm ? a.w2_payload : a.w_payload;
                const uint8_t *src = vb ? (base + (static_cast<std::size_t>(blk) * l_N + col_base) * kPB + ch * 16) : base;
                cp_async_cg_16_zfill_128(&s_bp[stg][kk][bm][ch * 16], src, vb ? 16 : 0);
            }

            // 2. A codes + scales: 2 K-blocks x 64 rows x 2 16B halves = 256 exact 16B async chunks (1 per thread!)
            {
                const int kk = l_tid >> 7;
                const int rem = l_tid & 127;
                const int ar = rem >> 1;
                const int ah = rem & 1;
                const int gr = row_base + ar;
                const int blk = blk0 + kk;
                const bool vr = (gr < l_M) && (blk < l_blocks);
                const int src_r = (vr && a.ep_idx != nullptr) ? get_s_src_r()[ar] : gr;
                const int8_t *src_a = vr ? (a.A_codes + (static_cast<std::size_t>(src_r) * l_blocks + blk) * 32u + ah * 16) : a.A_codes;
                cp_async_cg_16_zfill_128(&s_a[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                {
                    const float *sp = vr ? (a.A_scales + static_cast<std::size_t>(src_r) * l_blocks + blk) : a.A_scales;
                    cp_async_ca_4_zfill(&s_sa[stg][kk][ar], sp, vr ? 4 : 0);
                }
            }

            // 3. Superblock d16: 2 mats x 64 cols = 16 16B chunks (threads 160..175)
            if ((blk0 & 7) == 0 && l_tid >= 160 && l_tid < 176)
            {
                const int didx = l_tid - 160;
                const int dm = didx >> 3;
                const int dq = didx & 7;
                if (dq * 8 < rem_cols)
                {
                    const int sb_idx = blk0 >> 3;
                    const uint16_t *sb_ptr = static_cast<const uint16_t *>(dm ? a.w2_mins : a.w_mins);
                    cp_async_cg_16_zfill_128(&get_s_d16()[sb_idx & 1][dm][dq * 8],
                        sb_ptr + static_cast<std::size_t>(sb_idx) * l_N + col_base + dq * 8, 16);
                }
            }

            // 4. IQ2_S 1-byte code plane: 2 mats x 2 K x 64 bytes = 16 16B chunks (threads 176..191)
            if constexpr (kPure13)
            {
                if (l_tid >= 176 && l_tid < 192)
                {
                    const int cidx = l_tid - 176;
                    const int cm = cidx >> 3;
                    const int rem = cidx & 7;
                    const int kk = rem >> 2;
                    const int cq = rem & 3;
                    const int blk = blk0 + kk;
                    if (blk < l_blocks && (cq * 16 < rem_cols))
                    {
                        const uint8_t *sc_ptr = static_cast<const uint8_t *>(cm ? a.w2_scales : a.w_scales);
                        cp_async_cg_16_zfill_128(&get_s_cd8()[stg][kk][cm][cq * 16],
                            sc_ptr + static_cast<std::size_t>(blk) * l_N + col_base + cq * 16, 16);
                    }
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (localTid() == 0)
            {
                const int tn_cnt = sh.loop_state[2];
                const int tm = cur_tile / tn_cnt;
                const int tn = cur_tile - tm * tn_cnt;
                const int rb = tm * 64;
                sh.loop_state[3] = rb;
                sh.loop_state[4] = tn * 64;
                sh.loop_state[5] = tn;
                sh.loop_state[6] = min(4, (sh.args.M - rb + 15) / 16); // active 16-row chunks (1..4)
            }
            __syncthreads();

            if (sh.args.ep_idx != nullptr)
            {
                const unsigned lt = static_cast<unsigned>(localTid());
                if (lt < 64u)
                {
                    const int gr = sh.loop_state[3] + static_cast<int>(lt);
                    get_s_src_r()[lt] = (gr < sh.args.M) ? (sh.args.ep_idx[gr] >> 8) : 0;
                }
                __syncthreads();
            }

            const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks + 1) >> 1;
            float acc0[2][4] = {};
            float acc1[2][4] = {};
            float acc2[2][4] = {};
            float acc3[2][4] = {};

            issue_2k(0, 0);
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                if (iter + 1 < n_iters)
                    issue_2k((iter & 1) ^ 1, iter * 2 + 2);

                const int l_tid = localTid();
                const int l_warp = l_tid >> 5;
                const int l_lane = l_tid & 31;
                const int mat_w = l_warp >> 2;
                const int wcol_base = (l_warp & 3) * 16;
                const int local_col = l_lane >> 2;
                const int group = l_lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = group * 2;
                const int half_b = group & 1;
                const int shA = (group >> 1) * 8, shB = shA + 16;
                const int row_ld = l_lane & 15, half_ld = l_lane >> 4;
                const int swz_ld = ((row_ld & 1) ^ half_ld) * 4;
                const int nk = min(2, l_blocks - iter * 2);
                const int n_mc = static_cast<volatile int *>(sh.loop_state)[6];
                auto *s_bp  = get_s_bp();
                auto *s_a   = get_s_a();
                auto *s_sa  = get_s_sa();
                auto *s_d16 = get_s_d16();
                constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;

#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    const int cur = iter & 1;
                    const uint8_t *bp_row = &s_bp[cur][kk][mat_w][0];

                    if constexpr (kPure15)
                    {
                        auto *s_lut32 = get_s_lut8();
                        auto *s_sgn32 = get_s_sgn8();
                        auto *s_oddf  = get_s_odd15();
                        const int my_sh = half_b ? shB : shA;
                        uint32_t bf_s[2][2];
                        float ws0_s[2], ws1_s[2];
#pragma unroll
                        for (int s = 0; s < 2; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint64_t rv = reinterpret_cast<const uint64_t *>(bp_row)[col_off + local_col];
                            const uint32_t rlo = static_cast<uint32_t>(rv);
                            const uint32_t rhi = static_cast<uint32_t>(rv >> 32);
                            const uint32_t my_w = s_lut32[(rlo >> my_sh) & 0xffu] | s_sgn32[(rhi >> my_sh) & 0x7fu];
                            const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                            const uint32_t selA = half_b ? (ot_w >> 16) : (my_w & 0xffffu);
                            const uint32_t selB = half_b ? (my_w >> 16) : (ot_w & 0xffffu);
                            bf_s[s][0] = __byte_perm(kPos, kNeg, selA);
                            bf_s[s][1] = __byte_perm(kPos, kNeg, selB);
                            const uint4 ch_pair = *reinterpret_cast<const uint4 *>(reinterpret_cast<const uint64_t *>(bp_row) + col_off + c0);
                            const float o0 = s_oddf[(((ch_pair.y & 0x80808080u) >> 7) * 0x01020408u) >> 24];
                            const float o1 = s_oddf[(((ch_pair.w & 0x80808080u) >> 7) * 0x01020408u) >> 24];
                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                            ws0_s[s] = device_fp32_contract::multiply(o0, d01.x * 0.125f);
                            ws1_s[s] = device_fp32_contract::multiply(o1, d01.y * 0.125f);
                        }
                        auto run_mc15 = [&](int mc, float (&ac)[2][4]) __attribute__((always_inline)) {
                            uint32_t af[4];
                            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][mc * 16 + row_ld][swz_ld]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(aa));
                            const float sa0 = s_sa[cur][kk][mc * 16 + r0];
                            const float sa1 = s_sa[cur][kk][mc * 16 + r1];
#pragma unroll
                            for (int s = 0; s < 2; ++s)
                            {
                                int32_t dot[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dot, af, bf_s[s]);
                                ac[s][0] = device_fp32_contract::add(ac[s][0], device_native_quantised_contract::singleScaleBlock(dot[0], ws0_s[s], sa0));
                                ac[s][1] = device_fp32_contract::add(ac[s][1], device_native_quantised_contract::singleScaleBlock(dot[1], ws1_s[s], sa0));
                                ac[s][2] = device_fp32_contract::add(ac[s][2], device_native_quantised_contract::singleScaleBlock(dot[2], ws0_s[s], sa1));
                                ac[s][3] = device_fp32_contract::add(ac[s][3], device_native_quantised_contract::singleScaleBlock(dot[3], ws1_s[s], sa1));
                            }
                        };
                        run_mc15(0, acc0);
                        if (n_mc > 1) run_mc15(1, acc1);
                        if (n_mc > 2) run_mc15(2, acc2);
                        if (n_mc > 3) run_mc15(3, acc3);
                    }
                    else
                    {
                        const int subA = group >> 1, subB = subA + 2;
                        const int my_sub = half_b ? subB : subA;
                        uint32_t bA_s[2], bB_s[2];
                        int32_t o0l_s[2], o0h_s[2], o1l_s[2], o1h_s[2];
                        float d0_s[2], d1_s[2];
                        if constexpr (kPure13)
                        {
                            auto *s_lut32 = get_s_lut10();
                            auto *s_sgn8  = get_s_sgn13();
                            auto *s_cd8   = get_s_cd8();
#pragma unroll
                            for (int s = 0; s < 2; ++s)
                            {
                                const int col_off = wcol_base + s * 8;
                                const uint8_t *p = bp_row + (col_off + local_col) * 9;
                                const uint32_t ex = static_cast<uint32_t>(p[4]);
                                const uint32_t my_idx = static_cast<uint32_t>(p[my_sub]) | (((ex >> (2 * my_sub)) & 3u) << 8);
                                const uint32_t my_w = s_lut32[my_idx] | s_sgn8[p[5 + my_sub]];
                                const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                                const uint32_t pA = __byte_perm(my_w, ot_w, half_b ? 0x0076u : 0x0010u);
                                const uint32_t pB = __byte_perm(my_w, ot_w, half_b ? 0x0032u : 0x0054u);
                                bA_s[s] = __byte_perm(kPos, kNeg, pA);
                                bB_s[s] = __byte_perm(kPos, kNeg, pB);
                                const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                                const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                                d0_s[s] = d01.x * 0.125f;
                                d1_s[s] = d01.y * 0.125f;
                                const uint32_t cd_pair = static_cast<uint32_t>(*reinterpret_cast<const uint16_t *>(&s_cd8[cur][kk][mat_w][col_off + c0]));
                                o0l_s[s] = static_cast<int32_t>(((cd_pair & 0xfu) << 1) | 1u);
                                o0h_s[s] = static_cast<int32_t>((((cd_pair >> 4) & 0xfu) << 1) | 1u);
                                o1l_s[s] = static_cast<int32_t>((((cd_pair >> 8) & 0xfu) << 1) | 1u);
                                o1h_s[s] = static_cast<int32_t>(((cd_pair >> 12) << 1) | 1u);
                            }
                        }
                        else
                        {
                            // kMode == 2: IQ2_XS (14), 9-bit grid + 7-bit parity signs + embedded cd_lo/cd_hi
                            auto *s_lut32 = get_s_lut9();
                            auto *s_sgn7  = get_s_sgn14();
#pragma unroll
                            for (int s = 0; s < 2; ++s)
                            {
                                const int col_off = wcol_base + s * 8;
                                const uint8_t *p = bp_row + (col_off + local_col) * 9;
                                const uint32_t ex = static_cast<uint32_t>(p[4]);
                                const uint32_t sg = static_cast<uint32_t>(p[5 + my_sub]);
                                const uint32_t my_idx = static_cast<uint32_t>(p[my_sub]) | (((ex >> my_sub) & 1u) << 8);
                                const uint32_t my_w = s_lut32[my_idx] | s_sgn7[sg & 0x7fu];
                                const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                                const uint32_t pA = __byte_perm(my_w, ot_w, half_b ? 0x0076u : 0x0010u);
                                const uint32_t pB = __byte_perm(my_w, ot_w, half_b ? 0x0032u : 0x0054u);
                                bA_s[s] = __byte_perm(kPos, kNeg, pA);
                                bB_s[s] = __byte_perm(kPos, kNeg, pB);
                                uint32_t my_cd = (sg >> 7) << my_sub;
                                my_cd |= ptxShflBfly32(my_cd, 1);
                                my_cd |= ptxShflBfly32(my_cd, 2);
                                my_cd |= (ex & 0xf0u);
                                const uint32_t cd0 = ptxShflIdx32(my_cd, c0 * 4);
                                const uint32_t cd1 = ptxShflIdx32(my_cd, (c0 + 1) * 4);
                                o0l_s[s] = static_cast<int32_t>(((cd0 & 0xfu) << 1) | 1u);
                                o0h_s[s] = static_cast<int32_t>(((cd0 >> 4) << 1) | 1u);
                                o1l_s[s] = static_cast<int32_t>(((cd1 & 0xfu) << 1) | 1u);
                                o1h_s[s] = static_cast<int32_t>(((cd1 >> 4) << 1) | 1u);
                                const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                                const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                                d0_s[s] = d01.x * 0.125f;
                                d1_s[s] = d01.y * 0.125f;
                            }
                        }
                        auto run_mc13 = [&](int mc, float (&ac)[2][4]) __attribute__((always_inline)) {
                            uint32_t af[4];
                            const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][mc * 16 + row_ld][swz_ld]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(aa));
                            const float sa0 = s_sa[cur][kk][mc * 16 + r0];
                            const float sa1 = s_sa[cur][kk][mc * 16 + r1];
#pragma unroll
                            for (int s = 0; s < 2; ++s)
                            {
                                int32_t dlo[4] = {0, 0, 0, 0}, dhi[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo[0]), "+r"(dlo[1]), "+r"(dlo[2]), "+r"(dlo[3]) : "r"(af[0]), "r"(af[1]), "r"(bA_s[s]));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi[0]), "+r"(dhi[1]), "+r"(dhi[2]), "+r"(dhi[3]) : "r"(af[2]), "r"(af[3]), "r"(bB_s[s]));
                                // Bit-exact 0-ULP: |dlo*ol + dhi*oh| <= 2*16*128*43*31 = 5,459,968 < 2^24 (exact in int32 & FP32).
                                ac[s][0] = device_fp32_contract::add(ac[s][0], device_native_quantised_contract::singleScaleBlock(dlo[0] * o0l_s[s] + dhi[0] * o0h_s[s], d0_s[s], sa0));
                                ac[s][1] = device_fp32_contract::add(ac[s][1], device_native_quantised_contract::singleScaleBlock(dlo[1] * o1l_s[s] + dhi[1] * o1h_s[s], d1_s[s], sa0));
                                ac[s][2] = device_fp32_contract::add(ac[s][2], device_native_quantised_contract::singleScaleBlock(dlo[2] * o0l_s[s] + dhi[2] * o0h_s[s], d0_s[s], sa1));
                                ac[s][3] = device_fp32_contract::add(ac[s][3], device_native_quantised_contract::singleScaleBlock(dlo[3] * o1l_s[s] + dhi[3] * o1h_s[s], d1_s[s], sa1));
                            }
                        };
                        run_mc13(0, acc0);
                        if (n_mc > 1) run_mc13(1, acc1);
                        if (n_mc > 2) run_mc13(2, acc2);
                        if (n_mc > 3) run_mc13(3, acc3);
                    }
                }

                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // 32-row SwiGLU-Q8 epilogue overlay: y64[2][32][64] (16,384 B) + s_q8_w[8][32] (1,024 B) = 17,408 B!
            auto emit_32 = [&](int chunk_rb, float (&ac_lo)[2][4], float (&ac_hi)[2][4]) __attribute__((always_inline)) {
                const int ep_tid = localTid();
                const PrefillImmaArgs &a = sh.args;
                const int valid_rows = min(32, a.M - chunk_rb);
                if (valid_rows <= 0)
                    return;
                const int ep_warp = ep_tid >> 5;
                const int ep_lane = ep_tid & 31;
                const int mat_w = ep_warp >> 2;
                const int wcol_base = (ep_warp & 3) * 16;
                const int r0 = ep_lane >> 2, r1 = r0 + 8;
                const int c0 = (ep_lane & 3) * 2, c1 = c0 + 1;
                const int n_blocks_n = a.w_n >> 5;
                const int tile_blk_base = static_cast<volatile int *>(sh.loop_state)[5] * 2;
                const int n_tile_blks = min(2, n_blocks_n - tile_blk_base);
                __syncthreads();
                auto *y64 = reinterpret_cast<float (*)[32][64]>(raw_s());
#pragma unroll
                for (int s = 0; s < 2; ++s)
                {
                    const int cb = wcol_base + s * 8;
                    y64[mat_w][r0][cb + c0]      = ac_lo[s][0]; y64[mat_w][r0][cb + c1]      = ac_lo[s][1];
                    y64[mat_w][r1][cb + c0]      = ac_lo[s][2]; y64[mat_w][r1][cb + c1]      = ac_lo[s][3];
                    y64[mat_w][16 + r0][cb + c0] = ac_hi[s][0]; y64[mat_w][16 + r0][cb + c1] = ac_hi[s][1];
                    y64[mat_w][16 + r1][cb + c0] = ac_hi[s][2]; y64[mat_w][16 + r1][cb + c1] = ac_hi[s][3];
                }
                __syncthreads();
                const int p_total = valid_rows * 2;
                const int p_steps = (p_total + 7) >> 3;
                float *s_q8_w = reinterpret_cast<float *>(raw_s() + 16384u) + ep_warp * 32;
#pragma unroll 1
                for (int step = 0; step < p_steps; ++step)
                {
                    const int idx = step * 8 + ep_warp;
                    const int lr = idx >> 1, lb = idx & 1;
                    const bool act = (idx < p_total) && (lb < n_tile_blks);
                    float yv = 0.0f;
                    int q_blk = 0;
                    if (act)
                    {
                        const float gv = y64[0][lr][lb * 32 + ep_lane];
                        const float uv = y64[1][lr][lb * 32 + ep_lane];
                        yv = (gv / (1.0f + expf(-gv))) * uv;
                        q_blk = (chunk_rb + lr) * n_blocks_n + tile_blk_base + lb;
                    }
                    quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8_w, a, q_blk, static_cast<unsigned>(ep_lane));
                }
                __syncthreads();
            };

            const int rb_ep = static_cast<volatile int *>(sh.loop_state)[3];
            emit_32(rb_ep, acc0, acc1);
            if (static_cast<volatile int *>(sh.loop_state)[6] > 2)
                emit_32(rb_ep + 32, acc2, acc3);

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave D2-C3 Hot-Expert `Q2_0 (26)` `BM=64, BN=128` Double-Buffered Routed Down IMMA GEMM (`cnt > 32`).
     *
     * Cuts `w_down` DRAM reads and decodes by **2x** on hot experts (`cnt > 32`) while keeping `32` acc regs
     * (`4 M-chunks x 2 strips/warp`) and `14,336 B` SMEM cleanly below resident `s_q2_lut[256]` (`21,760 B`)!
     */
    template <PrefillEpilogueKind EpKind>
    static __device__ __forceinline__ void persistentRoutedDownQ20FastBM64(
        PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        static_assert(EpKind == PrefillEpilogueKind::RoutedDownScatter || EpKind == PrefillEpilogueKind::DirectStore,
            "persistentRoutedDownQ20FastBM64 supports RoutedDownScatter and DirectStore");

        const int l_M = sh.args.M;
        const int l_N = sh.args.w_n;
        const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M <= 0 || l_N <= 0 || l_blocks <= 0)
            return;

        if (!lut_ready)
            initRoutedDownQ20Lut(sh);

        // Disjoint SMEM partition inside sh.raw[23,040]:
        //   [0 .. 5,120):       s_bp[2][2][128] (4,096 B) + s_sc[2][2][128] (1,024 B)
        //   [0 .. 8,448):       y16[16][132] (8,448 B) during emit_dn (strictly below 8,448 B!)
        //   [5,120 .. 14,336):  Streamed double-buf A when !tm_preload:
        //                         s_a2[2][2][64][8] (8,192 B) + s_sa2[2][2][64] (1,024 B)
        //   [8,448 .. 20,224):  Persistent flat A when tm_preload (l_blocks * m_pad <= 320, e.g.
        //                       Fr=640 cnt<=16, Fr=320 cnt<=32, Fr=160 cnt<=64):
        //                         s_a_pre[320][8] (10,240 B) + s_sa_pre[320] (1,280 B) +
        //                         s_pk[64] (256 B) = 11,776 B -> end 20,224 B <= 21,760 B!
        //   [21,760 .. 22,784): Resident s_q2_lut[256] (1,024 B) — untouched across ALL phases!
        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp  = [&]() -> uint64_t (*)[2][128]   { return reinterpret_cast<uint64_t (*)[2][128]>(raw_s()); };          // 4,096 B
        auto get_s_sc  = [&]() -> uint16_t (*)[2][128]   { return reinterpret_cast<uint16_t (*)[2][128]>(raw_s() + 4096u); };  // 1,024 B
        auto get_s_a2  = [&]() -> int32_t  (*)[2][64][8] { return reinterpret_cast<int32_t  (*)[2][64][8]>(raw_s() + 5120u); };// 8,192 B
        auto get_s_sa2 = [&]() -> float    (*)[2][64]    { return reinterpret_cast<float    (*)[2][64]>(raw_s() + 13312u); };  // 1,024 B
        auto get_sa_p  = [&]() -> int32_t  (*)[8]        { return reinterpret_cast<int32_t  (*)[8]>(raw_s() + 8448u); };       // 10,240 B
        auto get_ssa_p = [&]() -> float    *             { return reinterpret_cast<float    *>(raw_s() + 18688u); };           // 1,280 B
        auto get_spk   = [&]() -> int32_t  *             { return reinterpret_cast<int32_t  *>(raw_s() + 19968u); };           // 256 B
        auto get_s_lut = [&]() -> const uint32_t *       { return reinterpret_cast<const uint32_t *>(raw_s() + 21760u); };     // 1,024 B

        if (localTid() == 0)
        {
            const int tn_c = (l_N + 127) / 128;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((l_M + 63) / 64) * tn_c, sh.args.tile_end);
            sh.loop_state[2] = tn_c;
            sh.loop_state[5] = -1; // last preloaded tm
        }
        __syncthreads();

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;

        auto preload_a_for_tm = [&](int rb, int active_rows, int m_pad) {
            auto *sa_p = get_sa_p();
            auto *ssa_p = get_ssa_p();
            const int total_ch = l_blocks * m_pad * 2;
#pragma unroll 1
            for (int idx = tid; idx < total_ch; idx += 256)
            {
                const int blk = idx / (m_pad * 2);
                const int rem = idx - blk * (m_pad * 2);
                const int ar  = rem >> 1;
                const int ah  = rem & 1;
                const bool vr = (ar < active_rows);
                const int gr  = rb + ar;
                const int flat = blk * m_pad + ar;
                const int8_t *src_a = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + ah * 16) : sh.args.A_codes;
                cp_async_cg_16_zfill_128(&sa_p[flat][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                    ssa_p[flat] = vr ? sh.args.A_scales[static_cast<std::size_t>(gr) * l_blocks + blk] : 0.0f;
            }
            if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
            {
                if (tid < m_pad)
                    get_spk()[tid] = (tid < active_rows) ? sh.args.ep_idx[rb + tid] : 0;
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
        };

        auto issue_2k = [&](int stg, int blk0, bool tm_preload, int m_pad) {
            const int row_base = sh.loop_state[3];
            const int col_base = sh.loop_state[4];
            auto *s_bp = get_s_bp();
            auto *s_sc = get_s_sc();
            auto *s_a2 = get_s_a2();
            auto *s_sa2 = get_s_sa2();
            const bool b_aligned16 = ((l_N & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(sh.args.w_payload) & 15u) == 0u);
            const bool sc_aligned16 = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(sh.args.w_scales) & 15u) == 0u);
            // 1. B payload: 2 K-blocks x 128 cols = 128 16B chunks (threads 0..127)
            if (tid < 128)
            {
                const int kb = tid >> 6;
                const int pair = tid & 63;
                const int blk = blk0 + kb;
                const int gc = col_base + pair * 2;
                const bool vb = (blk < l_blocks) && (gc + 1 < l_N);
                if (b_aligned16 && vb)
                {
                    cp_async_cg_16_zfill_128(&s_bp[stg][kb][pair * 2],
                        sh.args.w_payload + (static_cast<std::size_t>(blk) * l_N + gc) * 8u, 16);
                }
                else if (b_aligned16 && (blk >= l_blocks || gc >= l_N))
                {
                    cp_async_cg_16_zfill_128(&s_bp[stg][kb][pair * 2], sh.args.w_payload, 0);
                }
                else
                {
                    const auto *p64 = reinterpret_cast<const uint64_t *>(sh.args.w_payload);
                    s_bp[stg][kb][pair * 2 + 0] = (blk < l_blocks && gc < l_N)     ? __ldg(p64 + static_cast<std::size_t>(blk) * l_N + gc)     : 0ULL;
                    s_bp[stg][kb][pair * 2 + 1] = (blk < l_blocks && gc + 1 < l_N) ? __ldg(p64 + static_cast<std::size_t>(blk) * l_N + gc + 1) : 0ULL;
                }
            }
            // 2. B scales: 2 K-blocks x 128 uint16 = 32 16B chunks (threads 128..159)
            else if (tid < 160)
            {
                const int sidx = tid - 128;
                const int skb = sidx >> 4;
                const int sgrp = sidx & 15;
                const int sblk = blk0 + skb;
                const int sgc = col_base + sgrp * 8;
                const uint16_t *sc_ptr = static_cast<const uint16_t *>(sh.args.w_scales);
                if (sc_aligned16 && sblk < l_blocks && sgc + 7 < l_N)
                {
                    cp_async_cg_16_zfill_128(&s_sc[stg][skb][sgrp * 8], sc_ptr + static_cast<std::size_t>(sblk) * l_N + sgc, 16);
                }
                else
                {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        s_sc[stg][skb][sgrp * 8 + j] = (sblk < l_blocks && sgc + j < l_N)
                            ? __ldg(sc_ptr + static_cast<std::size_t>(sblk) * l_N + sgc + j) : uint16_t{0};
                }
            }
            // 3. Streamed A codes + scales (ONLY when !tm_preload; skip dead rows ar >= m_pad!)
            if (!tm_preload)
            {
                const int kk = tid >> 7;
                const int rem = tid & 127;
                const int ar = rem >> 1, ah = rem & 1;
                if (ar < m_pad)
                {
                    const int gr = row_base + ar;
                    const int ablk = blk0 + kk;
                    const bool vr = (gr < l_M) && (ablk < l_blocks);
                    const int8_t *src_a = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + ablk) * 32u + ah * 16) : sh.args.A_codes;
                    cp_async_cg_16_zfill_128(&s_a2[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                    if (ah == 0)
                        cp_async_ca_4_zfill(&s_sa2[stg][kk][ar], vr ? (sh.args.A_scales + static_cast<std::size_t>(gr) * l_blocks + ablk) : sh.args.A_scales, vr ? 4 : 0);
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = sh.loop_state[0];
            if (cur_tile >= sh.loop_state[1])
                break;
            if (localTid() == 0)
            {
                const int tn_c = sh.loop_state[2];
                const int tm = cur_tile / tn_c;
                const int tn = cur_tile - tm * tn_c;
                const int rb = tm * 64;
                sh.loop_state[3] = rb;
                sh.loop_state[4] = tn * 128;
                sh.loop_state[6] = min(4, (l_M - rb + 15) / 16);
                sh.loop_state[7] = tm;
            }
            __syncthreads();
            const int tm_cur = sh.loop_state[7];
            const int rb_cur = sh.loop_state[3];
            const int active_rows_cur = min(64, l_M - rb_cur);
            const int m_pad_cur = (active_rows_cur + 15) & ~15;
            const bool tm_preload = (l_blocks * m_pad_cur <= 320);
            if (tm_preload)
            {
                if (tm_cur != sh.loop_state[5])
                {
                    preload_a_for_tm(rb_cur, active_rows_cur, m_pad_cur);
                    if (localTid() == 0)
                        sh.loop_state[5] = tm_cur;
                    __syncthreads();
                }
            }
            else if (sh.loop_state[5] != -1)
            {
                if (localTid() == 0)
                    sh.loop_state[5] = -1;
                __syncthreads();
            }

            float acc0[2][4] = {};
            float acc1[2][4] = {};
            float acc2[2][4] = {};
            float acc3[2][4] = {};
            issue_2k(0, 0, tm_preload, m_pad_cur);
            cp_async_wait<0>();
            __syncthreads();

            const int n_iters = (l_blocks + 1) >> 1;
            const int n_mc = static_cast<volatile int *>(sh.loop_state)[6];
#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int blk0 = iter * 2;
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_2k(cur ^ 1, blk0 + 2, tm_preload, m_pad_cur);

                const int nk = min(2, l_blocks - blk0);
                const int local_col = lane >> 2;
                const int group = lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = group * 2;
                const int row_ld = lane & 15, half_ld = lane >> 4;
                const int swz_ld = ((row_ld & 1) ^ half_ld) * 4;
                auto *s_bp = get_s_bp();
                auto *s_sc = get_s_sc();
                auto *s_a2 = get_s_a2();
                auto *s_sa2 = get_s_sa2();
                auto *sa_p = get_sa_p();
                auto *ssa_p = get_ssa_p();
                const uint32_t *s_q2_lut = get_s_lut();
                for (int kk = 0; kk < nk; ++kk)
                {
                    const int ablk = blk0 + kk;
                    uint32_t bf_t[2][2];
                    float ws0_t[2], ws1_t[2];
#pragma unroll
                    for (int T = 0; T < 2; ++T)
                    {
                        const int wc = warp * 16 + T * 8;
                        const uint8_t *bp8 = reinterpret_cast<const uint8_t *>(&s_bp[cur][kk][wc + local_col]);
                        bf_t[T][0] = s_q2_lut[bp8[group]];
                        bf_t[T][1] = s_q2_lut[bp8[group + 4]];
                        const uint32_t sp = *reinterpret_cast<const uint32_t *>(&s_sc[cur][kk][wc + c0]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp));
                        ws0_t[T] = ws01.x;
                        ws1_t[T] = ws01.y;
                    }
                    auto run_mc = [&](int mc, float (&ac)[2][4]) __attribute__((always_inline)) {
                        uint32_t af[4];
                        const int32_t *a_ptr = tm_preload
                            ? &sa_p[ablk * m_pad_cur + mc * 16 + row_ld][swz_ld]
                            : &s_a2[cur][kk][mc * 16 + row_ld][swz_ld];
                        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(a_ptr));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(aa));
                        const float sa0 = tm_preload ? ssa_p[ablk * m_pad_cur + mc * 16 + r0] : s_sa2[cur][kk][mc * 16 + r0];
                        const float sa1 = tm_preload ? ssa_p[ablk * m_pad_cur + mc * 16 + r1] : s_sa2[cur][kk][mc * 16 + r1];
#pragma unroll
                        for (int T = 0; T < 2; ++T)
                        {
                            int32_t dot[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot, af, bf_t[T]);
                            ac[T][0] = device_fp32_contract::add(ac[T][0], device_native_quantised_contract::singleScaleBlock(dot[0], ws0_t[T], sa0));
                            ac[T][1] = device_fp32_contract::add(ac[T][1], device_native_quantised_contract::singleScaleBlock(dot[1], ws1_t[T], sa0));
                            ac[T][2] = device_fp32_contract::add(ac[T][2], device_native_quantised_contract::singleScaleBlock(dot[2], ws0_t[T], sa1));
                            ac[T][3] = device_fp32_contract::add(ac[T][3], device_native_quantised_contract::singleScaleBlock(dot[3], ws1_t[T], sa1));
                        }
                    };
                    run_mc(0, acc0);
                    if (n_mc > 1) run_mc(1, acc1);
                    if (n_mc > 2) run_mc(2, acc2);
                    if (n_mc > 3) run_mc(3, acc3);
                }
                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Coalesced SMEM-staged emit_dn inside raw_s [0..8,448 B) <= 21,760 B (preserves preloaded A & s_q2_lut!):
            // 32 consecutive threads write 128 contiguous floats (512 B = 4 full cache lines) via st.global.cs.v4.f32!
            auto emit_dn = [&](int mc, float (&ac)[2][4]) __attribute__((always_inline)) {
                const int rb = static_cast<volatile int *>(sh.loop_state)[3] + mc * 16;
                const int valid_rows = min(16, l_M - rb);
                if (valid_rows <= 0)
                    return;
                const int col_base = static_cast<volatile int *>(sh.loop_state)[4];
                const int rem_cols = min(128, l_N - col_base);
                const bool full_128 = (rem_cols == 128) && ((l_N & 3) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(sh.args.ep_ptr0) & 15u) == 0u);
                const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) * 2;
                auto *y16 = reinterpret_cast<float (*)[132]>(raw_s()); // 8,448 B <= 21,760 B (bank-conflict-free!)
                __syncthreads();
#pragma unroll
                for (int T = 0; T < 2; ++T)
                {
                    const int lc = warp * 16 + T * 8 + c0;
                    y16[r0][lc + 0] = ac[T][0]; y16[r0][lc + 1] = ac[T][1];
                    y16[r1][lc + 0] = ac[T][2]; y16[r1][lc + 1] = ac[T][3];
                }
                __syncthreads();
                if (full_128)
                {
                    const int total_f4 = valid_rows * 32;
#pragma unroll 1
                    for (int idx = tid; idx < total_f4; idx += 256)
                    {
                        const int lr = idx >> 5;
                        const int lc = (idx & 31) << 2;
                        const int gr = rb + lr;
                        float4 v = *reinterpret_cast<const float4 *>(&y16[lr][lc]);
                        float *dst;
                        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                        {
                            const int32_t pk = tm_preload ? get_spk()[mc * 16 + lr] : sh.args.ep_idx[gr];
                            const std::size_t flat_slot =
                                static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF);
                            if (sh.args.ep_ptr1 != nullptr)
                            {
                                const float w = sh.args.ep_ptr1[flat_slot];
                                v = make_float4(
                                    __fmul_rn(w, v.x), __fmul_rn(w, v.y),
                                    __fmul_rn(w, v.z), __fmul_rn(w, v.w));
                            }
                            dst = sh.args.ep_ptr0 + flat_slot * sh.args.ep_i1;
                        }
                        else
                        {
                            dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                        }
                        stcs_f4(dst + col_base + lc, v);
                    }
                }
                else
                {
#pragma unroll 1
                    for (int lr = 0; lr < valid_rows; ++lr)
                    {
                        const int gr = rb + lr;
                        float *dst;
                        float w = 1.0f;
                        bool has_w = false;
                        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                        {
                            const int32_t pk = tm_preload ? get_spk()[mc * 16 + lr] : sh.args.ep_idx[gr];
                            const std::size_t flat_slot =
                                static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF);
                            if (sh.args.ep_ptr1 != nullptr)
                            {
                                w = sh.args.ep_ptr1[flat_slot];
                                has_w = true;
                            }
                            dst = sh.args.ep_ptr0 + flat_slot * sh.args.ep_i1;
                        }
                        else
                        {
                            dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                        }
                        if (tid < rem_cols)
                        {
                            float val = y16[lr][tid];
                            if (has_w) val = __fmul_rn(w, val);
                            stcs_f32(dst + col_base + tid, val);
                        }
                    }
                }
            };
            emit_dn(0, acc0);
            if (n_mc > 1) emit_dn(1, acc1);
            if (n_mc > 2) emit_dn(2, acc2);
            if (n_mc > 3) emit_dn(3, acc3);

            if (localTid() == 0)
                sh.loop_state[0] = cur_tile + sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave D2-C4b Direct-Register SW-Pipelined `IQ2_XXS` (`kPure15`) Fused Gate+Up+SwiGLU-Q8 IMMA.
     *
     * Eliminates `s_bp` SMEM copy (no two warps share a weight column!), eliminates `ch_pair` `LDS.128`,
     * caches superblock `d16 * 0.125f` ONCE per 8 K-blocks, software-pipelines next K-block's 5x
     * `ld.global.cs.u64` against current IMMA, specializes `kDualRow = false` (`M <= 16`) vs `true` (`17..32`),
     * and uses a 1-pass `y8[2][8][160]` epilogue when `valid_rows <= 8`. Verified 0-ULP & 0B spills!
     */
    /**
     * @brief Unified 2-half `y8[2][8][160]` (`10,240 B << 15,360 B`) warp-shuffle SwiGLU + SingleQ8 epilogue.
     *
     * Eliminates `s_q8` SMEM staging, `3x ptxWarpSync` per block, and duplicate `y96`/`y64` codegen
     * while remaining strictly 0-ULP bit-identical to `quantizeWarp32BlockQ8Bar`.
     */
    template <bool kHasEpSums>
    static __device__ __forceinline__ void emitNoBp160SwiGLUQ8(
        PrefillMoeShared &sh, int chunk_rb, const float (&ac)[5][4])
    {
        const int valid_rows = min(16, sh.args.M - chunk_rb);
        if (valid_rows <= 0)
            return;
        const int e_tid = localTid();
        const int e_warp = e_tid >> 5;
        const unsigned e_lane = static_cast<unsigned>(e_tid & 31);
        const int mat_w = e_warp >> 2;
        const int wcol_base = (e_warp & 3) * 40;
        const int r0 = static_cast<int>(e_lane >> 2);
        const int c0 = static_cast<int>((e_lane & 3u) * 2u);
        const int n_blocks_n = sh.args.w_n >> 5;
        const int tile_blk_base = static_cast<volatile int *>(sh.loop_state)[5] * 5;
        const int tile_blks = min(5, n_blocks_n - tile_blk_base);
        auto *y8 = reinterpret_cast<float (*)[8][160]>(sh.raw);
#pragma unroll 1
        for (int half = 0; half < 2; ++half)
        {
            const int rb_off = half * 8;
            if (rb_off >= valid_rows)
                break;
            const int nr = min(8, valid_rows - rb_off);
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 5; ++s)
            {
                const int cb = wcol_base + s * 8 + c0;
                y8[mat_w][r0][cb]     = (half == 0) ? ac[s][0] : ac[s][2];
                y8[mat_w][r0][cb + 1] = (half == 0) ? ac[s][1] : ac[s][3];
            }
            __syncthreads();
            const int p_total = nr * 5;
#pragma unroll 1
            for (int idx = e_warp; idx < p_total; idx += 8)
            {
                const int lr = idx / 5;
                const int lb = idx - lr * 5;
                if (lb < tile_blks)
                {
                    const float gv = y8[0][lr][lb * 32 + static_cast<int>(e_lane)];
                    const float uv = y8[1][lr][lb * 32 + static_cast<int>(e_lane)];
                    const float yv = (gv / (1.0f + expf(-gv))) * uv;
                    const std::size_t q_blk = static_cast<std::size_t>(
                        (chunk_rb + rb_off + lr) * n_blocks_n + tile_blk_base + lb);
                    quantizeWarp32BlockQ8(
                        yv,
                        sh.args.ep_q8_codes + q_blk * 32u,
                        sh.args.ep_ptr0 + q_blk,
                        kHasEpSums ? (sh.args.ep_q8_sums + q_blk * 4u) : nullptr,
                        e_lane);
                }
            }
        }
        __syncthreads();
    }

    template <bool kDualRow, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpNoBpIQ15(PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;
        constexpr int kRows = kDualRow ? 32 : 16;

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;
        if (!lut_ready)
            initRoutedGateUpLut<0>(sh);

        if (localTid() == 0)
        {
            const int tn_cnt = (sh.args.w_n + 159) / 160;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + 31) / 32) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
        }
        __syncthreads();

        // SMEM layout (ALL <= 17,024 B << 18,688 B s_lut32):
        //   s_a[2][4][kRows][8] = 4,096 or 8,192 B (offset      0)
        //   s_sa[2][4][kRows]   =   512 or 1,024 B (offset  8,192)
        //   s_src[32]           =          128 B   (offset  9,216)
        //   s_w[2][8][40] (u64) =        5,120 B   (offset  9,344 -> 14,464)
        //   s_ws[2][8][40] (f32)=        2,560 B   (offset 14,464 -> 17,024 << 18,688!)
        static_assert(9344u + 2u * 8u * 40u * (sizeof(uint64_t) + sizeof(float)) <= 18688u,
            "Double-buffered warp-private s_w/s_ws must stay strictly below s_lut32 at 18,688 B");
        auto raw_s   = [&]() -> uint8_t *            { return sh.raw; };
        auto get_sa  = [&]() -> int32_t (*)[4][32][8] { return reinterpret_cast<int32_t (*)[4][32][8]>(raw_s()); };
        auto get_ssa = [&]() -> float   (*)[4][32]    { return reinterpret_cast<float   (*)[4][32]>(raw_s() + 8192u); };
        auto get_src = [&]() -> int32_t *             { return reinterpret_cast<int32_t *>(raw_s() + 9216u); };

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = static_cast<volatile int *>(sh.loop_state)[0];
            if (cur_tile >= static_cast<volatile int *>(sh.loop_state)[1])
                break;
            if (localTid() == 0)
            {
                const int tn_cnt = sh.loop_state[2];
                const int tm = cur_tile / tn_cnt;
                const int tn = cur_tile - tm * tn_cnt;
                sh.loop_state[3] = tm * 32;
                sh.loop_state[4] = tn * 160;
                sh.loop_state[5] = tn;
            }
            __syncthreads();

            {
                const int l_tid = localTid();
                if (l_tid < kRows)
                {
                    const int gr = sh.loop_state[3] + l_tid;
                    get_src()[l_tid] = (gr < sh.args.M) ? (sh.args.ep_idx ? (sh.args.ep_idx[gr] >> 8) : gr) : 0;
                }
            }
            __syncthreads();

            auto issue_4k_a = [&](int stg, int blk0) __attribute__((always_inline)) {
                const int l_tid = localTid();
                constexpr int n_ch = 4 * kRows * 2;
                if (l_tid < n_ch)
                {
                    const int kk = l_tid / (kRows * 2);
                    const int rem = l_tid - kk * (kRows * 2);
                    const int ar = rem >> 1;
                    const int ah = rem & 1;
                    const int blk = blk0 + kk;
                    const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
                    const bool vr = (sh.loop_state[3] + ar < sh.args.M) && (blk < l_blocks);
                    const int sr = vr ? get_src()[ar] : 0;
                    cp_async_cg_16_zfill_128(&get_sa()[stg][kk][ar][((ar & 1) ^ ah) * 4],
                        vr ? (sh.args.A_codes + (static_cast<std::size_t>(sr) * l_blocks + blk) * 32u + ah * 16u) : sh.args.A_codes,
                        vr ? 16 : 0);
                    if (ah == 0)
                        get_ssa()[stg][kk][ar] = vr ? sh.args.A_scales[static_cast<std::size_t>(sr) * l_blocks + blk] : 0.0f;
                }
                cp_async_commit();
            };

            const int l_blocks_k = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks_k + 3) >> 2;
            const int n_sb_k = (l_blocks_k + 7) >> 3;
            const int l_tid0 = localTid();
            const int warp = l_tid0 >> 5;
            const int lane = l_tid0 & 31;
            const int mat_w = warp >> 2;
            const int l_N = sh.args.w_n;
            const int wc = sh.loop_state[4] + (warp & 3) * 40;
            const int c03 = min(wc + lane, l_N - 1);
            const int c4  = min(wc + 32 + lane, l_N - 1);
            const uint64_t *__restrict__ wp_base = reinterpret_cast<const uint64_t *>(mat_w ? sh.args.w2_payload : sh.args.w_payload);
            const uint16_t *__restrict__ wd_base = static_cast<const uint16_t *>(mat_w ? sh.args.w2_mins : sh.args.w_mins);
            const uint32_t *s_lut32 = reinterpret_cast<const uint32_t *>(raw_s() + 18688u);

            float acc0[5][4] = {};
            float acc1[kDualRow ? 5 : 1][kDualRow ? 4 : 1] = {};
            issue_4k_a(0, 0);

            // Coalesced 32-lane 2-blk-ahead hoisted payload + 1-superblock-ahead async `d` scale prefetch
            // + warp-private SMEM broadcast (`s_w`/`s_ws` + `ptxWarpSync`) for `!kDualRow` (`M <= 16`)
            // and zero-spill register `ptxShflIdx32` for `kDualRow` (`17..32`) -> used 1 barrier, 0B spills, 0-ULP!
            uint64_t rv03_0 = 0u, rv4_0 = 0u, rv03_1 = 0u, rv4_1 = 0u;
            uint16_t d03_c = 0u, d4_c = 0u, d03_n = 0u, d4_n = 0u;
            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv03_0) : "l"(wp_base + c03));
            if (lane < 8)
                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv4_0) : "l"(wp_base + c4));
            if (l_blocks_k > 1)
            {
                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv03_1) : "l"(wp_base + l_N + c03));
                if (lane < 8)
                    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv4_1) : "l"(wp_base + l_N + c4));
            }
            if (wc + lane < l_N)
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(d03_c) : "l"(wd_base + wc + lane));
            if (lane < 8 && wc + 32 + lane < l_N)
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(d4_c) : "l"(wd_base + wc + 32 + lane));
            if (n_sb_k > 1)
            {
                if (wc + lane < l_N)
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(d03_n) : "l"(wd_base + l_N + wc + lane));
                if (lane < 8 && wc + 32 + lane < l_N)
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(d4_n) : "l"(wd_base + l_N + wc + 32 + lane));
            }
            cp_async_wait<0>();
            __syncthreads();

            float d03 = __half2float(__ushort_as_half(d03_c)) * 0.125f;
            float d4  = __half2float(__ushort_as_half(d4_c)) * 0.125f;

#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_4k_a(cur ^ 1, (iter + 1) * 4);

                if (iter > 0 && (iter & 1) == 0)
                {
                    d03 = __half2float(__ushort_as_half(d03_n)) * 0.125f;
                    d4  = __half2float(__ushort_as_half(d4_n)) * 0.125f;
                    const int nsb = (iter >> 1) + 1;
                    if (nsb < n_sb_k)
                    {
                        const uint16_t *wds = wd_base + static_cast<std::size_t>(nsb) * l_N + wc;
                        d03_n = 0u;
                        d4_n  = 0u;
                        if (wc + lane < l_N)
                            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(d03_n) : "l"(wds + lane));
                        if (lane < 8 && wc + 32 + lane < l_N)
                            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(d4_n) : "l"(wds + 32 + lane));
                    }
                }

                const int nk = min(4, l_blocks_k - iter * 4);
#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    const int blk = iter * 4 + kk;
                    uint64_t rv03_2 = 0u, rv4_2 = 0u;
                    if (blk + 2 < l_blocks_k)
                    {
                        const uint64_t *wp_n = wp_base + static_cast<std::size_t>(blk + 2) * l_N;
                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv03_2) : "l"(wp_n + c03));
                        if (lane < 8)
                            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv4_2) : "l"(wp_n + c4));
                    }
                    const uint32_t cur03_hi = static_cast<uint32_t>(rv03_0 >> 32);
                    const uint32_t cur4_hi  = static_cast<uint32_t>(rv4_0 >> 32);
                    const uint32_t sc03 = (((cur03_hi & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                    const uint32_t sc4  = (((cur4_hi  & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                    const float ws03 = device_fp32_contract::multiply(static_cast<float>((sc03 << 1) | 1u), d03);
                    const float ws4  = device_fp32_contract::multiply(static_cast<float>((sc4  << 1) | 1u), d4);
                    // 2-stage warp-private SMEM broadcast via ptxWarpBarDyn(warp): eliminates 20 MIO SHFL.IDX/blk
                    // with only 1 warp barrier/blk and 0B spills under -rdc=true (-18.0 us/L @ M=512, 0-ULP!).
                    auto *s_w  = reinterpret_cast<uint64_t (*)[8][40]>(raw_s() + 9344u);
                    auto *s_ws = reinterpret_cast<float    (*)[8][40]>(raw_s() + 14464u);
                    const int sw_st = blk & 1;
                    s_w[sw_st][warp][lane]  = rv03_0;
                    s_ws[sw_st][warp][lane] = ws03;
                    if (lane < 8)
                    {
                        s_w[sw_st][warp][32 + lane]  = rv4_0;
                        s_ws[sw_st][warp][32 + lane] = ws4;
                    }
                    ptxWarpSync();
                    const int row_ld = lane & 15;
                    const int swz_ld = ((row_ld & 1) ^ (lane >> 4)) * 4;
                    uint32_t af0[4], af1[4];
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][row_ld][swz_ld]))));
                    if constexpr (kDualRow)
                    {
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][16 + row_ld][swz_ld]))));
                    }
                    const int local_col = lane >> 2;
                    const int group = lane & 3;
                    const int c0 = group * 2;
                    const float sa00 = get_ssa()[cur][kk][local_col], sa01 = get_ssa()[cur][kk][local_col + 8];
                    const float sa10 = kDualRow ? get_ssa()[cur][kk][16 + local_col] : 0.0f;
                    const float sa11 = kDualRow ? get_ssa()[cur][kk][24 + local_col] : 0.0f;
                    const int half_b = group & 1;
                    const uint32_t byte_sel = 0x4440u | static_cast<uint32_t>((group >> 1) + (half_b ? 2 : 0));
                    const uint32_t pmA = half_b ? 0x0076u : 0x0010u;
                    const uint32_t pmB = half_b ? 0x0032u : 0x0054u;

#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const uint2 rv_s = *reinterpret_cast<const uint2 *>(&s_w[sw_st][warp][s * 8 + local_col]);
                        const uint32_t rlo = rv_s.x;
                        const uint32_t rhi = rv_s.y;
                        const uint32_t b_lo = __byte_perm(rlo, 0u, byte_sel);
                        const uint32_t b_hi = __byte_perm(rhi, 0u, byte_sel) & 0x7fu;
                        const uint32_t my_w = s_lut32[b_lo] | s_lut32[256u + b_hi];
                        const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                        const uint32_t pA = ptxPrmtB32(my_w, ot_w, pmA);
                        const uint32_t pB = ptxPrmtB32(my_w, ot_w, pmB);
                        const uint32_t bf[2] = { ptxPrmtB32(kPos, kNeg, pA), ptxPrmtB32(kPos, kNeg, pB) };

                        const float2 ws01_s = *reinterpret_cast<const float2 *>(&s_ws[sw_st][warp][s * 8 + c0]);
                        const float ws0 = ws01_s.x;
                        const float ws1 = ws01_s.y;

                        int32_t dot0[4] = {0, 0, 0, 0};
                        int32_t dot1[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dot0, af0, bf);
                        if constexpr (kDualRow)
                            mma_m16n8k32_s8(dot1, af1, bf);
                        acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_native_quantised_contract::singleScaleBlock(dot0[0], ws0, sa00));
                        acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_native_quantised_contract::singleScaleBlock(dot0[1], ws1, sa00));
                        acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_native_quantised_contract::singleScaleBlock(dot0[2], ws0, sa01));
                        acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_native_quantised_contract::singleScaleBlock(dot0[3], ws1, sa01));
                        if constexpr (kDualRow)
                        {
                            acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_native_quantised_contract::singleScaleBlock(dot1[0], ws0, sa10));
                            acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_native_quantised_contract::singleScaleBlock(dot1[1], ws1, sa10));
                            acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_native_quantised_contract::singleScaleBlock(dot1[2], ws0, sa11));
                            acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_native_quantised_contract::singleScaleBlock(dot1[3], ws1, sa11));
                        }
                    }
                    rv03_0 = rv03_1; rv4_0 = rv4_1;
                    rv03_1 = rv03_2; rv4_1 = rv4_2;
                }
                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            emitNoBp160SwiGLUQ8<kHasEpSums>(sh, static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if constexpr (kDualRow)
                emitNoBp160SwiGLUQ8<kHasEpSums>(sh, static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave 3 Direct-Register 1-s-Ahead `IQ2_S (13)` / `IQ2_XS (14)` / Mixed `{13,15}` Fused Gate+Up+SwiGLU-Q8 IMMA.
     *
     * Eliminates `s_bp` and `s_cd8` SMEM staging, cuts global loads to 2.25 bytes/lane (`p[my_sub]`, `p[5+my_sub]`,
     * `group==0` `p[4]` broadcast + `local_col==0` `u16 cd` broadcast for `IQ2_S`, ZERO `w_scales` loads for `IQ2_XS`),
     * uses full single-lookup `s_sgn8[256]` / `s_sgn7[128]`, prefetches 1 sub-tile ahead for both `kDualRow = false`
     * (`M <= 16`) and `true` (`M > 16`), and uses warp-uniform `mat_w` dispatch for mixed `{IQ2_S, IQ2_XXS}` (`kCb == 1315`).
     */
    template <int kCb, bool kDualRow, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpNoBpIQ9B(PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(kCb == 13 || kCb == 14 || kCb == 1315,
            "persistentRoutedGateUpNoBpIQ9B supports IQ2_S (13), IQ2_XS (14), and Mixed {13,15} (1315)");
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;
        constexpr int kRows = kDualRow ? 32 : 16;
        constexpr int kLutMode = (kCb == 13) ? 1 : ((kCb == 14) ? 2 : 3);
        constexpr std::size_t kLut9BOff = (kCb == 13) ? 17664u : ((kCb == 14) ? 18688u : 15360u);
        constexpr std::size_t kSgn9BOff = (kCb == 13) ? 21760u : ((kCb == 14) ? 20736u : 20480u);

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;
        if (!lut_ready)
            initRoutedGateUpLut<kLutMode>(sh);

        constexpr int kRowStep = (kCb == 1315 && !kDualRow) ? 16 : 32;
        if (localTid() == 0)
        {
            const int tn_cnt = (sh.args.w_n + 159) / 160;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + kRowStep - 1) / kRowStep) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
        }
        __syncthreads();

        auto raw_s   = [&]() -> uint8_t *            { return sh.raw; };
        auto get_sa  = [&]() -> int32_t (*)[4][32][8] { return reinterpret_cast<int32_t (*)[4][32][8]>(raw_s()); };
        auto get_ssa = [&]() -> float   (*)[4][32]    { return reinterpret_cast<float   (*)[4][32]>(raw_s() + 8192u); };
        auto get_src = [&]() -> int32_t *             { return reinterpret_cast<int32_t *>(raw_s() + 9216u); };
        auto get_d32 = [&]() -> float   (*)[160]      { return reinterpret_cast<float   (*)[160]>(raw_s() + 9344u); };
        static_assert(10624u + 8u * 100u * 4u <= kLut9BOff,
            "Single-buffered streaming s_w9[8][100] must fit below kLut9BOff");

#pragma unroll 1
        for (;;)
        {
            const int cur_tile = static_cast<volatile int *>(sh.loop_state)[0];
            if (cur_tile >= static_cast<volatile int *>(sh.loop_state)[1])
                break;
            if (localTid() == 0)
            {
                const int tn_cnt = sh.loop_state[2];
                const int tm = cur_tile / tn_cnt;
                const int tn = cur_tile - tm * tn_cnt;
                sh.loop_state[3] = tm * kRowStep;
                sh.loop_state[4] = tn * 160;
                sh.loop_state[5] = tn;
            }
            __syncthreads();

            {
                const int l_tid = localTid();
                if (l_tid < kRows)
                {
                    const int gr = sh.loop_state[3] + l_tid;
                    get_src()[l_tid] = (gr < sh.args.M) ? (sh.args.ep_idx ? (sh.args.ep_idx[gr] >> 8) : gr) : 0;
                }
            }
            __syncthreads();

            auto rd_uptr = [](const void *const volatile &p) __attribute__((always_inline)) -> std::uintptr_t {
                return reinterpret_cast<std::uintptr_t>(const_cast<const void *>(p));
            };
            auto issue_4k_a_nc = [&](int stg, int blk0) __attribute__((always_inline)) {
                const int l_tid = localTid();
                constexpr int n_ch = 4 * kRows * 2;
                if (l_tid < n_ch)
                {
                    const volatile PrefillImmaArgs &va = sh.args;
                    const auto *l_ac = reinterpret_cast<const int8_t *>(rd_uptr(reinterpret_cast<const void *const volatile &>(va.A_codes)));
                    const auto *l_as = reinterpret_cast<const float *>(rd_uptr(reinterpret_cast<const void *const volatile &>(va.A_scales)));
                    const int kk = l_tid / (kRows * 2);
                    const int rem = l_tid - kk * (kRows * 2);
                    const int ar = rem >> 1;
                    const int ah = rem & 1;
                    const int blk = blk0 + kk;
                    const int l_blocks = static_cast<int>(va.w_blocks_per_row);
                    const bool vr = (static_cast<volatile int *>(sh.loop_state)[3] + ar < va.M) && (blk < l_blocks);
                    const int sr = vr ? get_src()[ar] : 0;
                    cp_async_cg_16_zfill_128(&get_sa()[stg][kk][ar][((ar & 1) ^ ah) * 4],
                        vr ? (l_ac + (static_cast<std::size_t>(sr) * l_blocks + blk) * 32u + ah * 16u) : l_ac,
                        vr ? 16 : 0);
                    if (ah == 0)
                        get_ssa()[stg][kk][ar] = vr ? l_as[static_cast<std::size_t>(sr) * l_blocks + blk] : 0.0f;
                }
            };
            auto load_sb_d32_warp = [&](int sb) __attribute__((always_inline)) {
                const volatile PrefillImmaArgs &va = sh.args;
                const int l_warp = localTid() >> 5;
                const int l_lane = localTid() & 31;
                const int l_mat = l_warp >> 2;
                const int l_wcb = (l_warp & 3) * 40;
                const int l_N = va.w_n;
                const int l_wc = static_cast<volatile int *>(sh.loop_state)[4] + l_wcb;
                const auto *wds = reinterpret_cast<const uint16_t *>(
                    rd_uptr(l_mat ? va.w2_mins : va.w_mins)) + static_cast<std::size_t>(sb) * l_N + l_wc;
                uint16_t h0 = 0u, h1 = 0u;
                if (l_wc + l_lane < l_N)
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(h0) : "l"(wds + l_lane));
                if (l_lane < 8 && l_wc + 32 + l_lane < l_N)
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(h1) : "l"(wds + 32 + l_lane));
                get_d32()[l_mat][l_wcb + l_lane] = __half2float(__ushort_as_half(h0)) * 0.125f;
                if (l_lane < 8)
                    get_d32()[l_mat][l_wcb + 32 + l_lane] = __half2float(__ushort_as_half(h1)) * 0.125f;
            };
            // Unified 1-K-block-ahead streaming ld.global.cs.u64 path for BOTH !kDualRow & kDualRow:
            //   - Retires L1/L2-polluting cp.async.ca double-buffering (also shrinks .text!).
            //   - Bit-exact 0-ULP int32 odd-scale fold: |dlo*ol + dhi*oh| <= 2*16*128*43*31 = 5,459,968 < 2^24.
            //   - Ablated pure-ALU sign selectors on (kCb == 14 || (kDualRow && kCb == 13)) (-90..-289 us/L!).
            //   - Hoisted af1 out of s=0..4 for BOTH IQ2_S and IQ2_XS kDualRow (0B spills via int32 odd fold).
            float acc0[5][4] = {};
            float acc1[kDualRow ? 5 : 1][kDualRow ? 4 : 1];
            if constexpr (kDualRow && kCb == 14)
            {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    acc1[s][0] = 0.0f; acc1[s][1] = 0.0f; acc1[s][2] = 0.0f; acc1[s][3] = 0.0f;
                }
                static_assert(13824u + 32u <= 14080u && (14080u & 15u) == 0u &&
                    14080u + 256u * 16u <= kLut9BOff && 2u * 8u * 160u * 4u <= 14080u,
                    "acc1[4] float4 SMEM tail slot for IQ2_XS kDualRow must be 16B-aligned and disjoint");
                const uint32_t tail_s = static_cast<uint32_t>(__cvta_generic_to_shared(
                    raw_s() + 14080u + static_cast<std::size_t>(localTid()) * 16u));
                asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};"
                    :: "r"(tail_s), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
            }
            else if constexpr (kDualRow)
            {
#pragma unroll
                for (int s = 0; s < 5; ++s)
                {
                    acc1[s][0] = 0.0f; acc1[s][1] = 0.0f; acc1[s][2] = 0.0f; acc1[s][3] = 0.0f;
                }
            }
            else
            {
                acc1[0][0] = 0.0f;
            }
            if constexpr (kCb == 13)
            {
                // Upgraded NoBpIQ13 V2 (2-stage s_w9 + 2-blk-ahead cs.u64/cs.u32 + hoisted ptrs/af1 + ALU signs + B2B MMA):
                //   -17.4 us/L @ M=512, -10.2 us/L @ M=83 on IQ2_S (ShardIQc), 0-ULP, ~25 KB smaller .text!
                static_assert(10624u + 2u * 8u * 400u <= kLut9BOff,
                    "2-stage s_w9[2][8][100] for IQ2_S must fit strictly below kLut9BOff");
                const int l_blocks_k = static_cast<int>(sh.args.w_blocks_per_row);
                const int warp = localTid() >> 5, lane = localTid() & 31;
                const int mat_w = warp >> 2, wcol_base = (warp & 3) * 40;
                const int l_N = sh.args.w_n, wc = sh.loop_state[4] + wcol_base;
                const uint8_t *wp0 = mat_w ? sh.args.w2_payload : sh.args.w_payload;
                const uint8_t *cp0 = static_cast<const uint8_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales);
                const bool fast8 = ((wc + 40) <= l_N) && ((l_N & 7) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(wp0) & 7u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(cp0) & 3u) == 0u);

                issue_4k_a_nc(0, 0);
                cp_async_commit();

                const uint64_t *p64_cur = fast8 ? reinterpret_cast<const uint64_t *>(wp0 + static_cast<std::size_t>(wc) * 9u) : nullptr;
                const uint32_t *c32_cur = fast8 ? reinterpret_cast<const uint32_t *>(cp0 + wc) : nullptr;
                const std::size_t p64_stride = (static_cast<std::size_t>(l_N) * 9u) >> 3;
                const std::size_t c32_stride = static_cast<std::size_t>(l_N) >> 2;

                uint64_t c0 = 0u, c1 = 0u, n0 = 0u, n1 = 0u;
                uint32_t cc = 0u, nc = 0u;
                auto ld_pf = [&](const uint64_t *p, const uint32_t *c, uint64_t &v0, uint64_t &v1, uint32_t &cv) __attribute__((always_inline)) {
                    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v0) : "l"(p + lane));
                    if (lane < 13)
                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v1) : "l"(p + 32 + lane));
                    if (lane < 10)
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(cv) : "l"(c + lane));
                };
                if (fast8)
                {
                    ld_pf(p64_cur, c32_cur, c0, c1, cc);
                    if (1 < l_blocks_k)
                        ld_pf(p64_cur + p64_stride, c32_cur + c32_stride, n0, n1, nc);
                }
                cp_async_wait<0>();
                __syncthreads();

                const int local_col = lane >> 2, group = lane & 3, c0_g = group * 2, half_b = group & 1;
                const int my_sub = half_b ? ((group >> 1) + 2) : (group >> 1);
                const int row_ld = lane & 15, swz_ld = ((row_ld & 1) ^ (lane >> 4)) * 4;
                const uint32_t *s_lut32 = reinterpret_cast<const uint32_t *>(raw_s() + kLut9BOff);
                const uint32_t *s_sgn32 = reinterpret_cast<const uint32_t *>(raw_s() + kSgn9BOff);

#pragma unroll 1
                for (int blk = 0; blk < l_blocks_k; ++blk)
                {
                    const int cur_a = (blk >> 2) & 1, kk = blk & 3;
                    if (kk == 0 && blk + 4 < l_blocks_k)
                    {
                        issue_4k_a_nc(cur_a ^ 1, blk + 4);
                        cp_async_commit();
                    }

                    uint32_t *s_w9 = reinterpret_cast<uint32_t *>(raw_s() + 10624u) + ((blk & 1) * 8 + warp) * 100;
                    if (fast8)
                    {
                        auto *s_w64 = reinterpret_cast<uint2 *>(s_w9);
                        s_w64[lane] = make_uint2(static_cast<uint32_t>(c0), static_cast<uint32_t>(c0 >> 32));
                        if (lane < 13)
                            s_w64[32 + lane] = make_uint2(static_cast<uint32_t>(c1), static_cast<uint32_t>(c1 >> 32));
                        if (lane < 10)
                            s_w9[90 + lane] = cc;
                        c0 = n0; c1 = n1; cc = nc;
                        if (blk + 2 < l_blocks_k)
                        {
                            ld_pf(p64_cur + static_cast<std::size_t>(blk + 2) * p64_stride,
                                  c32_cur + static_cast<std::size_t>(blk + 2) * c32_stride,
                                  n0, n1, nc);
                        }
                    }
                    else
                    {
                        const uint8_t *bp_row = wp0 + static_cast<std::size_t>(blk) * l_N * 9u;
                        uint8_t *sb = reinterpret_cast<uint8_t *>(s_w9);
#pragma unroll 1
                        for (int ob = lane; ob < 360; ob += 32)
                        {
                            const int lc = (ob * 57) >> 9;
                            const int gc = min(wc + lc, l_N - 1);
                            sb[ob] = __ldg(bp_row + static_cast<std::size_t>(gc) * 9u + (ob - lc * 9));
                        }
                        const uint8_t *cp_row = cp0 + static_cast<std::size_t>(blk) * l_N + wc;
                        uint8_t *scb = reinterpret_cast<uint8_t *>(s_w9 + 90);
                        scb[lane] = (wc + lane < l_N) ? __ldg(cp_row + lane) : uint8_t{0};
                        if (lane < 8)
                            scb[32 + lane] = (wc + 32 + lane < l_N) ? __ldg(cp_row + 32 + lane) : uint8_t{0};
                    }
                    if ((blk & 7) == 0)
                        load_sb_d32_warp(blk >> 3);
                    ptxWarpSync();

                    uint32_t af0[4], af1[4];
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur_a][kk][row_ld][swz_ld]))));
                    if constexpr (kDualRow)
                    {
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur_a][kk][16 + row_ld][swz_ld]))));
                    }
                    const float sa00 = get_ssa()[cur_a][kk][local_col], sa01 = get_ssa()[cur_a][kk][local_col + 8];
                    const float sa10 = kDualRow ? get_ssa()[cur_a][kk][16 + local_col] : 0.0f;
                    const float sa11 = kDualRow ? get_ssa()[cur_a][kk][24 + local_col] : 0.0f;
                    const uint8_t *w9_base = reinterpret_cast<const uint8_t *>(s_w9);

#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const uint8_t *p = w9_base + (s * 8 + local_col) * 9;
                        const uint32_t b_sub = p[my_sub], ex = p[4], b_sg = p[5 + my_sub];
                        const uint32_t my_idx = b_sub | (((ex >> (2 * my_sub)) & 3u) << 8);
                        const uint32_t my_w = s_lut32[my_idx] | s_sgn32[b_sg];
                        const uint32_t cd_pk = static_cast<uint32_t>(reinterpret_cast<const uint16_t *>(w9_base + 360)[s * 4 + group]);
                        const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                        const uint32_t bA = ptxPrmtB32(kPos, kNeg, ptxPrmtB32(my_w, ot_w, half_b ? 0x0076u : 0x0010u));
                        const uint32_t bB = ptxPrmtB32(kPos, kNeg, ptxPrmtB32(my_w, ot_w, half_b ? 0x0032u : 0x0054u));
                        const int32_t o0_lo = static_cast<int32_t>(((cd_pk & 0xfu) << 1) | 1u);
                        const int32_t o0_hi = static_cast<int32_t>((((cd_pk >> 4) & 0xfu) << 1) | 1u);
                        const int32_t o1_lo = static_cast<int32_t>((((cd_pk >> 8) & 0xfu) << 1) | 1u);
                        const int32_t o1_hi = static_cast<int32_t>((((cd_pk >> 12) & 0xfu) << 1) | 1u);
                        const float2 d01_8 = *reinterpret_cast<const float2 *>(&get_d32()[mat_w][wcol_base + s * 8 + c0_g]);
                        const float d0_8 = d01_8.x;
                        const float d1_8 = d01_8.y;
                        int32_t dlo0[4], dhi0[4];
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};"
                            : "=r"(dlo0[0]), "=r"(dlo0[1]), "=r"(dlo0[2]), "=r"(dlo0[3])
                            : "r"(af0[0]), "r"(af0[1]), "r"(bA), "r"(0), "r"(0), "r"(0), "r"(0));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};"
                            : "=r"(dhi0[0]), "=r"(dhi0[1]), "=r"(dhi0[2]), "=r"(dhi0[3])
                            : "r"(af0[2]), "r"(af0[3]), "r"(bB), "r"(0), "r"(0), "r"(0), "r"(0));
                        if constexpr (kDualRow)
                        {
                            int32_t dlo1[4], dhi1[4];
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};"
                                : "=r"(dlo1[0]), "=r"(dlo1[1]), "=r"(dlo1[2]), "=r"(dlo1[3])
                                : "r"(af1[0]), "r"(af1[1]), "r"(bA), "r"(0), "r"(0), "r"(0), "r"(0));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%8,%9,%10};"
                                : "=r"(dhi1[0]), "=r"(dhi1[1]), "=r"(dhi1[2]), "=r"(dhi1[3])
                                : "r"(af1[2]), "r"(af1[3]), "r"(bB), "r"(0), "r"(0), "r"(0), "r"(0));
                            acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_native_quantised_contract::singleScaleBlock(dlo0[0] * o0_lo + dhi0[0] * o0_hi, d0_8, sa00));
                            acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_native_quantised_contract::singleScaleBlock(dlo0[1] * o1_lo + dhi0[1] * o1_hi, d1_8, sa00));
                            acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_native_quantised_contract::singleScaleBlock(dlo0[2] * o0_lo + dhi0[2] * o0_hi, d0_8, sa01));
                            acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_native_quantised_contract::singleScaleBlock(dlo0[3] * o1_lo + dhi0[3] * o1_hi, d1_8, sa01));
                            acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_native_quantised_contract::singleScaleBlock(dlo1[0] * o0_lo + dhi1[0] * o0_hi, d0_8, sa10));
                            acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_native_quantised_contract::singleScaleBlock(dlo1[1] * o1_lo + dhi1[1] * o1_hi, d1_8, sa10));
                            acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_native_quantised_contract::singleScaleBlock(dlo1[2] * o0_lo + dhi1[2] * o0_hi, d0_8, sa11));
                            acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_native_quantised_contract::singleScaleBlock(dlo1[3] * o1_lo + dhi1[3] * o1_hi, d1_8, sa11));
                        }
                        else
                        {
                            acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_native_quantised_contract::singleScaleBlock(dlo0[0] * o0_lo + dhi0[0] * o0_hi, d0_8, sa00));
                            acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_native_quantised_contract::singleScaleBlock(dlo0[1] * o1_lo + dhi0[1] * o1_hi, d1_8, sa00));
                            acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_native_quantised_contract::singleScaleBlock(dlo0[2] * o0_lo + dhi0[2] * o0_hi, d0_8, sa01));
                            acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_native_quantised_contract::singleScaleBlock(dlo0[3] * o1_lo + dhi0[3] * o1_hi, d1_8, sa01));
                        }
                    }
                    if (kk == 3 && blk + 1 < l_blocks_k)
                    {
                        cp_async_wait<0>();
                        __syncthreads();
                    }
                }
            }
            else if constexpr (kDualRow && kCb != 1315)
            {
                // Flat SMEM-indexed streaming ld.global.cs.u64 loop (zero live iter/kk/pointer/tid regs across acc0+acc1 -> 0B spills!).
                static_assert(13824u + 32u <= kLut9BOff,
                    "Warp-private blk slot at offset 13824 must fit strictly below kLut9BOff");
                issue_4k_a_nc(0, 0);
                cp_async_commit();
                load_sb_d32_warp(0);
                uint32_t pf0 = 0u, pf1 = 0u, pf2 = 0u, pf3 = 0u, pf_cv = 0u;
                {
                    int p_tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(p_tid));
                    const volatile PrefillImmaArgs &va = sh.args;
                    const int p_warp = p_tid >> 5, p_lane = p_tid & 31, p_mat = p_warp >> 2;
                    const int p_l_N = va.w_n;
                    const int p_wc = static_cast<volatile int *>(sh.loop_state)[4] + (p_warp & 3) * 40;
                    const auto *p_wp0 = reinterpret_cast<const uint8_t *>(
                        rd_uptr(reinterpret_cast<const void *const volatile &>(p_mat ? va.w2_payload : va.w_payload)));
                    const auto *p_cp0 = (kCb != 14)
                        ? reinterpret_cast<const uint8_t *>(rd_uptr(p_mat ? va.w2_scales : va.w_scales)) : nullptr;
                    const bool fast8 = ((static_cast<volatile int *>(sh.loop_state)[4] + 160) <= p_l_N) &&
                        ((p_l_N & 7) == 0) &&
                        ((rd_uptr(reinterpret_cast<const void *const volatile &>(va.w_payload)) & 7u) == 0u) &&
                        ((rd_uptr(reinterpret_cast<const void *const volatile &>(va.w2_payload)) & 7u) == 0u) &&
                        (kCb == 14 || (((rd_uptr(va.w_scales) & 3u) == 0u) && ((rd_uptr(va.w2_scales) & 3u) == 0u)));
                    if (p_lane == 0)
                        reinterpret_cast<int *>(raw_s() + 13824u)[p_warp] = fast8 ? 1 : 0; // warp-private: bit0=fast8, [31:1]=blk
                    if (fast8)
                    {
                        const auto *p64 = reinterpret_cast<const uint64_t *>(p_wp0 + static_cast<std::size_t>(p_wc) * 9u);
                        uint64_t v0 = 0u, v1 = 0u;
                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v0) : "l"(p64 + p_lane));
                        if (p_lane < 13)
                            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v1) : "l"(p64 + 32 + p_lane));
                        pf0 = static_cast<uint32_t>(v0); pf1 = static_cast<uint32_t>(v0 >> 32);
                        pf2 = static_cast<uint32_t>(v1); pf3 = static_cast<uint32_t>(v1 >> 32);
                        if constexpr (kCb != 14)
                        {
                            if (p_lane < 10)
                                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf_cv) : "l"(reinterpret_cast<const uint32_t *>(p_cp0 + p_wc) + p_lane));
                        }
                    }
                }
                cp_async_wait<0>();
                __syncthreads();

#pragma unroll 1
                for (;;)
                {
                    const int st6 = reinterpret_cast<volatile int *>(raw_s() + 13824u)[localTid() >> 5];
                    const int blk = st6 >> 1;
                    const int l_blocks_k = static_cast<int>(static_cast<const volatile PrefillImmaArgs &>(sh.args).w_blocks_per_row);
                    if (blk >= l_blocks_k)
                        break;
                    if (((blk & 3) == 0) && (blk + 4 < l_blocks_k))
                    {
                        issue_4k_a_nc(((blk >> 2) & 1) ^ 1, blk + 4);
                        cp_async_commit();
                    }
                    {
                        int p_tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(p_tid));
                        const int p_warp = p_tid >> 5, p_lane = p_tid & 31, p_mat = p_warp >> 2;
                        const volatile PrefillImmaArgs &va = sh.args;
                        const int l_N = va.w_n;
                        const int wc = static_cast<volatile int *>(sh.loop_state)[4] + (p_warp & 3) * 40;
                        uint32_t *s_w9 = reinterpret_cast<uint32_t *>(raw_s() + 10624u) + p_warp * 100;
                        if ((st6 & 1) != 0)
                        {
                            auto *s_w64 = reinterpret_cast<uint2 *>(s_w9);
                            s_w64[p_lane] = make_uint2(pf0, pf1);
                            if (p_lane < 13) s_w64[32 + p_lane] = make_uint2(pf2, pf3);
                            if constexpr (kCb != 14)
                            {
                                if (p_lane < 10) s_w9[90 + p_lane] = pf_cv;
                            }
                            if (blk + 1 < l_blocks_k)
                            {
                                const auto *wp0 = reinterpret_cast<const uint8_t *>(
                                    rd_uptr(reinterpret_cast<const void *const volatile &>(p_mat ? va.w2_payload : va.w_payload)));
                                const auto *p64 = reinterpret_cast<const uint64_t *>(
                                    wp0 + (static_cast<std::size_t>(blk + 1) * l_N + wc) * 9u);
                                uint64_t v0 = 0u, v1 = 0u;
                                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v0) : "l"(p64 + p_lane));
                                if (p_lane < 13)
                                    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v1) : "l"(p64 + 32 + p_lane));
                                pf0 = static_cast<uint32_t>(v0); pf1 = static_cast<uint32_t>(v0 >> 32);
                                pf2 = static_cast<uint32_t>(v1); pf3 = static_cast<uint32_t>(v1 >> 32);
                                if constexpr (kCb != 14)
                                {
                                    if (p_lane < 10)
                                    {
                                        const auto *cp0 = reinterpret_cast<const uint8_t *>(
                                            rd_uptr(p_mat ? va.w2_scales : va.w_scales));
                                        const auto *c32 = reinterpret_cast<const uint32_t *>(
                                            cp0 + static_cast<std::size_t>(blk + 1) * l_N + wc);
                                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf_cv) : "l"(c32 + p_lane));
                                    }
                                }
                            }
                        }
                        else
                        {
                            const auto *wp0 = reinterpret_cast<const uint8_t *>(
                                rd_uptr(reinterpret_cast<const void *const volatile &>(p_mat ? va.w2_payload : va.w_payload)));
                            const uint8_t *bp_row = wp0 + static_cast<std::size_t>(blk) * l_N * 9u;
                            uint8_t *sb = reinterpret_cast<uint8_t *>(s_w9);
#pragma unroll 1
                            for (int ob = p_lane; ob < 360; ob += 32)
                            {
                                const int lc = (ob * 57) >> 9;
                                const int gc = min(wc + lc, l_N - 1);
                                sb[ob] = __ldg(bp_row + static_cast<std::size_t>(gc) * 9u + (ob - lc * 9));
                            }
                            if constexpr (kCb != 14)
                            {
                                const auto *cp0 = reinterpret_cast<const uint8_t *>(
                                    rd_uptr(p_mat ? va.w2_scales : va.w_scales));
                                const uint8_t *cp_row = cp0 + static_cast<std::size_t>(blk) * l_N + wc;
                                uint8_t *scb = reinterpret_cast<uint8_t *>(s_w9 + 90);
                                scb[p_lane] = (wc + p_lane < l_N) ? __ldg(cp_row + p_lane) : uint8_t{0};
                                if (p_lane < 8)
                                    scb[32 + p_lane] = (wc + 32 + p_lane < l_N) ? __ldg(cp_row + 32 + p_lane) : uint8_t{0};
                            }
                        }
                    }
                    ptxWarpSync();
                    {
                        int m_tid;
                        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(m_tid));
                        const int m_blk = reinterpret_cast<volatile int *>(raw_s() + 13824u)[m_tid >> 5] >> 1;
                        const int cur = (m_blk >> 2) & 1;
                        const int kk = m_blk & 3;
                        const int warp = m_tid >> 5, lane = m_tid & 31;
                        const int mat_w = warp >> 2, wcol_base = (warp & 3) * 40;
                        const int local_col = lane >> 2, group = lane & 3, c0 = group * 2, half_b = group & 1;
                        const int my_sub = half_b ? ((group >> 1) + 2) : (group >> 1);
                        const int row_ld = lane & 15;
                        const int swz_ld = ((row_ld & 1) ^ (lane >> 4)) * 4;
                        uint32_t af0[4], af1[4];
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][row_ld][swz_ld]))));
                        const uint8_t *w9_base = raw_s() + 10624u + warp * 400;
                        const uint32_t *s_lut32 = reinterpret_cast<const uint32_t *>(raw_s() + kLut9BOff);
#pragma unroll
                        for (int s = 0; s < 5; ++s)
                        {
                            const uint8_t *p = w9_base + (s * 8 + local_col) * 9;
                            const uint32_t b_sub = static_cast<uint32_t>(p[my_sub]);
                            const uint32_t ex    = static_cast<uint32_t>(p[4]);
                            const uint32_t b_sg  = static_cast<uint32_t>(p[5 + my_sub]);
                            uint32_t my_w, cd_pk;
                            if constexpr (kCb == 14)
                            {
                                const uint32_t my_idx = b_sub | (((ex >> my_sub) & 1u) << 8);
                                const uint32_t s7 = b_sg & 0x7fu;
                                my_w = s_lut32[my_idx] | prefill_iq2_sign_selectors(s7 | ((__popc(s7) & 1u) << 7));
                                uint32_t my_cd = (b_sg >> 7) << my_sub;
                                my_cd |= ptxShflBfly32(my_cd, 1);
                                my_cd |= ptxShflBfly32(my_cd, 2);
                                my_cd |= (ex & 0xf0u);
                                cd_pk = ptxShflIdx32(my_cd, c0 * 4) | (ptxShflIdx32(my_cd, (c0 + 1) * 4) << 8);
                            }
                            else
                            {
                                const uint32_t my_idx = b_sub | (((ex >> (2 * my_sub)) & 3u) << 8);
                                my_w = s_lut32[my_idx] | prefill_iq2_sign_selectors(b_sg);
                                cd_pk = static_cast<uint32_t>(reinterpret_cast<const uint16_t *>(w9_base + 360)[s * 4 + group]);
                            }
                            const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                            const uint32_t bA = __byte_perm(kPos, kNeg, __byte_perm(my_w, ot_w, half_b ? 0x0076u : 0x0010u));
                            const uint32_t bB = __byte_perm(kPos, kNeg, __byte_perm(my_w, ot_w, half_b ? 0x0032u : 0x0054u));
                            auto odd_nib = [](uint32_t pk, int sh_b) __attribute__((always_inline)) -> int32_t {
                                return static_cast<int32_t>((((pk >> sh_b) & 0xfu) << 1) | 1u);
                            };
                            {
                                int32_t dlo0[4] = {0, 0, 0, 0}, dhi0[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo0[0]), "+r"(dlo0[1]), "+r"(dlo0[2]), "+r"(dlo0[3]) : "r"(af0[0]), "r"(af0[1]), "r"(bA));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi0[0]), "+r"(dhi0[1]), "+r"(dhi0[2]), "+r"(dhi0[3]) : "r"(af0[2]), "r"(af0[3]), "r"(bB));
                                const float sa00 = get_ssa()[cur][kk][local_col];
                                const float sa01 = get_ssa()[cur][kk][local_col + 8];
                                {
                                    const float d0_8 = get_d32()[mat_w][wcol_base + s * 8 + c0];
                                    const int32_t o0_lo = odd_nib(cd_pk, 0), o0_hi = odd_nib(cd_pk, 4);
                                    acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_native_quantised_contract::singleScaleBlock(dlo0[0] * o0_lo + dhi0[0] * o0_hi, d0_8, sa00));
                                    acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_native_quantised_contract::singleScaleBlock(dlo0[2] * o0_lo + dhi0[2] * o0_hi, d0_8, sa01));
                                }
                                {
                                    const float d1_8 = get_d32()[mat_w][wcol_base + s * 8 + c0 + 1];
                                    const int32_t o1_lo = odd_nib(cd_pk, 8), o1_hi = odd_nib(cd_pk, 12);
                                    acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_native_quantised_contract::singleScaleBlock(dlo0[1] * o1_lo + dhi0[1] * o1_hi, d1_8, sa00));
                                    acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_native_quantised_contract::singleScaleBlock(dlo0[3] * o1_lo + dhi0[3] * o1_hi, d1_8, sa01));
                                }
                            }
                            {
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][16 + row_ld][swz_ld]))));
                                int32_t dlo1[4] = {0, 0, 0, 0}, dhi1[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo1[0]), "+r"(dlo1[1]), "+r"(dlo1[2]), "+r"(dlo1[3]) : "r"(af1[0]), "r"(af1[1]), "r"(bA));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi1[0]), "+r"(dhi1[1]), "+r"(dhi1[2]), "+r"(dhi1[3]) : "r"(af1[2]), "r"(af1[3]), "r"(bB));
                                const float sa10 = get_ssa()[cur][kk][16 + local_col];
                                const float sa11 = get_ssa()[cur][kk][24 + local_col];
                                if constexpr (kCb == 14)
                                {
                                    if (s == 4)
                                    {
                                        // Keep acc1[4] in bank-conflict-free float4 SMEM across K-loop (frees 4 permanent regs -> 0B spills).
                                        const uint32_t tail_s = static_cast<uint32_t>(__cvta_generic_to_shared(
                                            raw_s() + 14080u + static_cast<std::size_t>(m_tid) * 16u));
                                        float t0, t1, t2, t3;
                                        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                                            : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3) : "r"(tail_s));
                                        {
                                            const float d0_8 = get_d32()[mat_w][wcol_base + 32 + c0];
                                            const int32_t o0_lo = odd_nib(cd_pk, 0), o0_hi = odd_nib(cd_pk, 4);
                                            t0 = device_fp32_contract::add(t0, device_native_quantised_contract::singleScaleBlock(dlo1[0] * o0_lo + dhi1[0] * o0_hi, d0_8, sa10));
                                            t2 = device_fp32_contract::add(t2, device_native_quantised_contract::singleScaleBlock(dlo1[2] * o0_lo + dhi1[2] * o0_hi, d0_8, sa11));
                                        }
                                        {
                                            const float d1_8 = get_d32()[mat_w][wcol_base + 32 + c0 + 1];
                                            const int32_t o1_lo = odd_nib(cd_pk, 8), o1_hi = odd_nib(cd_pk, 12);
                                            t1 = device_fp32_contract::add(t1, device_native_quantised_contract::singleScaleBlock(dlo1[1] * o1_lo + dhi1[1] * o1_hi, d1_8, sa10));
                                            t3 = device_fp32_contract::add(t3, device_native_quantised_contract::singleScaleBlock(dlo1[3] * o1_lo + dhi1[3] * o1_hi, d1_8, sa11));
                                        }
                                        asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};"
                                            :: "r"(tail_s), "f"(t0), "f"(t1), "f"(t2), "f"(t3));
                                    }
                                    else
                                    {
                                        {
                                            const float d0_8 = get_d32()[mat_w][wcol_base + s * 8 + c0];
                                            const int32_t o0_lo = odd_nib(cd_pk, 0), o0_hi = odd_nib(cd_pk, 4);
                                            acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_native_quantised_contract::singleScaleBlock(dlo1[0] * o0_lo + dhi1[0] * o0_hi, d0_8, sa10));
                                            acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_native_quantised_contract::singleScaleBlock(dlo1[2] * o0_lo + dhi1[2] * o0_hi, d0_8, sa11));
                                        }
                                        {
                                            const float d1_8 = get_d32()[mat_w][wcol_base + s * 8 + c0 + 1];
                                            const int32_t o1_lo = odd_nib(cd_pk, 8), o1_hi = odd_nib(cd_pk, 12);
                                            acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_native_quantised_contract::singleScaleBlock(dlo1[1] * o1_lo + dhi1[1] * o1_hi, d1_8, sa10));
                                            acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_native_quantised_contract::singleScaleBlock(dlo1[3] * o1_lo + dhi1[3] * o1_hi, d1_8, sa11));
                                        }
                                    }
                                }
                                else
                                {
                                    {
                                        const float d0_8 = get_d32()[mat_w][wcol_base + s * 8 + c0];
                                        const int32_t o0_lo = odd_nib(cd_pk, 0), o0_hi = odd_nib(cd_pk, 4);
                                        acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_native_quantised_contract::singleScaleBlock(dlo1[0] * o0_lo + dhi1[0] * o0_hi, d0_8, sa10));
                                        acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_native_quantised_contract::singleScaleBlock(dlo1[2] * o0_lo + dhi1[2] * o0_hi, d0_8, sa11));
                                    }
                                    {
                                        const float d1_8 = get_d32()[mat_w][wcol_base + s * 8 + c0 + 1];
                                        const int32_t o1_lo = odd_nib(cd_pk, 8), o1_hi = odd_nib(cd_pk, 12);
                                        acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_native_quantised_contract::singleScaleBlock(dlo1[1] * o1_lo + dhi1[1] * o1_hi, d1_8, sa10));
                                        acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_native_quantised_contract::singleScaleBlock(dlo1[3] * o1_lo + dhi1[3] * o1_hi, d1_8, sa11));
                                    }
                                }
                            }
                            if constexpr (kCb == 14)
                            {
                                if (s < 4)
                                    asm volatile("" : "+r"(m_tid) : "f"(acc0[s][0]), "f"(acc1[s][0]));
                                else
                                    asm volatile("" : "+r"(m_tid) : "f"(acc0[s][0]));
                            }
                            else
                            {
                                asm volatile("" : "+r"(m_tid) : "f"(acc0[s][0]), "f"(acc1[s][0]));
                            }
                        }
                    }
                    ptxWarpSync();
                    {
                        const int e_tid = localTid();
                        const int e_warp = e_tid >> 5;
                        const int st6_e = reinterpret_cast<volatile int *>(raw_s() + 13824u)[e_warp];
                        const int blk_e = st6_e >> 1;
                        const int l_bk_e = static_cast<int>(static_cast<const volatile PrefillImmaArgs &>(sh.args).w_blocks_per_row);
                        ptxWarpSync();
                        if ((e_tid & 31) == 0)
                            reinterpret_cast<int *>(raw_s() + 13824u)[e_warp] = st6_e + 2;
                        ptxWarpSync();
                        if (((blk_e & 3) == 3) && (blk_e + 1 < l_bk_e))
                        {
                            if (((blk_e + 1) & 7) == 0)
                                load_sb_d32_warp((blk_e + 1) >> 3);
                            cp_async_wait<0>();
                            __syncthreads();
                        }
                    }
                }
            }
            else
            {
                issue_4k_a_nc(0, 0);
                cp_async_commit();
                constexpr bool kUseFast64 = (kCb != 1315);
                constexpr bool kAluSgn = (kCb == 14) || (kDualRow && kCb == 13);
                load_sb_d32_warp(0);
                uint32_t w_flags = 0u;
                uint64_t v0_64 = 0u, v1_64 = 0u;
                uint32_t pf0 = 0u, pf1 = 0u, pf2 = 0u, pf3 = 0u, pf_cv = 0u;
                {
                    const int p_warp = localTid() >> 5;
                    const int p_lane = localTid() & 31;
                    const int p_mat = p_warp >> 2;
                    const int p_l_N = sh.args.w_n;
                    const int p_wc = sh.loop_state[4] + (p_warp & 3) * 40;
                    const bool p_is15 = (kCb == 1315) && ((p_mat ? sh.args.w2_codebook_id : sh.args.w_codebook_id) == 15u);
                    const uint8_t *p_wp0 = p_mat ? sh.args.w2_payload : sh.args.w_payload;
                    const uint8_t *p_cp0 = (kCb != 14) ? static_cast<const uint8_t *>(p_mat ? sh.args.w2_scales : sh.args.w_scales) : nullptr;
                    if constexpr (kUseFast64)
                    {
                        const bool p_fast8 = ((p_wc + 40) <= p_l_N) && ((p_l_N & 7) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(p_wp0) & 7u) == 0u) &&
                            (kCb == 14 || ((reinterpret_cast<std::uintptr_t>(p_cp0) & 3u) == 0u));
                        w_flags = p_fast8 ? 2u : 0u;
                        if (p_fast8)
                        {
                            const auto *p64 = reinterpret_cast<const uint64_t *>(p_wp0 + static_cast<std::size_t>(p_wc) * 9u);
                            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v0_64) : "l"(p64 + p_lane));
                            if (p_lane < 13)
                                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v1_64) : "l"(p64 + 32 + p_lane));
                            if constexpr (kCb != 14)
                            {
                                if (p_lane < 10)
                                    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf_cv) : "l"(reinterpret_cast<const uint32_t *>(p_cp0 + p_wc) + p_lane));
                            }
                        }
                    }
                    else
                    {
                        const bool p_fast_w9 = !p_is15 && ((p_wc + 40) <= p_l_N) && ((p_l_N & 3) == 0) &&
                            ((reinterpret_cast<std::uintptr_t>(p_wp0) & 3u) == 0u) &&
                            ((reinterpret_cast<std::uintptr_t>(p_cp0) & 3u) == 0u);
                        w_flags = (p_is15 ? 1u : 0u) | (p_fast_w9 ? 2u : 0u);
                        if (p_is15)
                        {
                            const auto *wp15 = reinterpret_cast<const uint64_t *>(p_wp0);
                            uint64_t r03 = 0u, r4 = 0u;
                            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(r03) : "l"(wp15 + min(p_wc + p_lane, p_l_N - 1)));
                            if (p_lane < 8)
                                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(r4) : "l"(wp15 + min(p_wc + 32 + p_lane, p_l_N - 1)));
                            pf0 = static_cast<uint32_t>(r03);
                            pf1 = static_cast<uint32_t>(r03 >> 32);
                            pf2 = static_cast<uint32_t>(r4);
                            pf3 = static_cast<uint32_t>(r4 >> 32);
                        }
                        else if (p_fast_w9)
                        {
                            const auto *p32 = reinterpret_cast<const uint32_t *>(p_wp0 + static_cast<std::size_t>(p_wc) * 9u);
                            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf0) : "l"(p32 + p_lane));
                            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf1) : "l"(p32 + 32 + p_lane));
                            if (p_lane < 26)
                                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf2) : "l"(p32 + 64 + p_lane));
                            if (p_lane < 10)
                                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf3) : "l"(reinterpret_cast<const uint32_t *>(p_cp0 + p_wc) + p_lane));
                        }
                    }
                }
                cp_async_wait<0>();
                __syncthreads();

                const int n_iters = (static_cast<int>(sh.args.w_blocks_per_row) + 3) >> 2;
#pragma unroll 1
                for (int iter = 0; iter < n_iters; ++iter)
                {
                    const int cur = iter & 1;
                    if (iter + 1 < n_iters)
                    {
                        issue_4k_a_nc(cur ^ 1, (iter + 1) * 4);
                        cp_async_commit();
                    }
                    const int l_blocks_k = static_cast<int>(static_cast<const volatile PrefillImmaArgs &>(sh.args).w_blocks_per_row);
                    const int warp = localTid() >> 5;
                    const int lane = localTid() & 31;
                    const int mat_w = warp >> 2;
                    const int wcol_base = (warp & 3) * 40;
                    const int local_col = lane >> 2;
                    const int group = lane & 3;
                    const int c0 = group * 2;
                    const int half_b = group & 1;
                    const int l_N = sh.args.w_n;
                    const int wc = sh.loop_state[4] + wcol_base;
                    const int nk = min(4, l_blocks_k - iter * 4);
                    const uint8_t *wp0_h = (!kDualRow) ? (mat_w ? sh.args.w2_payload : sh.args.w_payload) : nullptr;
                    const uint8_t *cp0_h = (!kDualRow && kCb != 14) ? static_cast<const uint8_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales) : nullptr;
                    auto get_wp0 = [&]() __attribute__((always_inline)) -> const uint8_t * {
                        if constexpr (!kDualRow) return wp0_h;
                        const volatile PrefillImmaArgs &va = sh.args;
                        return reinterpret_cast<const uint8_t *>(rd_uptr(reinterpret_cast<const void *const volatile &>(mat_w ? va.w2_payload : va.w_payload)));
                    };
                    auto get_cp0 = [&]() __attribute__((always_inline)) -> const uint8_t * {
                        if constexpr (!kDualRow) return cp0_h;
                        const volatile PrefillImmaArgs &va = sh.args;
                        return reinterpret_cast<const uint8_t *>(rd_uptr(mat_w ? va.w2_scales : va.w_scales));
                    };

                    if ((kCb == 1315) && ((w_flags & 1u) != 0u))
                    {
                        if constexpr (kCb == 1315)
                        {
#pragma unroll 1
                            for (int kk = 0; kk < nk; ++kk)
                            {
                                const int blk = iter * 4 + kk;
                                uint64_t n15_03 = 0u, n15_4 = 0u;
                                if (blk + 1 < l_blocks_k)
                                {
                                    const auto *wp_n = reinterpret_cast<const uint64_t *>(get_wp0()) + static_cast<std::size_t>(blk + 1) * l_N;
                                    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(n15_03) : "l"(wp_n + min(wc + lane, l_N - 1)));
                                    if (lane < 8)
                                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(n15_4) : "l"(wp_n + min(wc + 32 + lane, l_N - 1)));
                                }
                                uint32_t af0[4], af1[4];
                                {
                                    const int row_ld = lane & 15;
                                    const int swz_ld = ((row_ld & 1) ^ (lane >> 4)) * 4;
                                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                        : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][row_ld][swz_ld]))));
                                    if constexpr (kDualRow)
                                    {
                                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                            : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                                            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][16 + row_ld][swz_ld]))));
                                    }
                                }
                                const float sa00 = get_ssa()[cur][kk][local_col], sa01 = get_ssa()[cur][kk][local_col + 8];
                                const float sa10 = kDualRow ? get_ssa()[cur][kk][16 + local_col] : 0.0f;
                                const float sa11 = kDualRow ? get_ssa()[cur][kk][24 + local_col] : 0.0f;
                                const uint32_t sc03 = (((pf1 & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                                const float ws03 = static_cast<float>((sc03 << 1) | 1u) * get_d32()[mat_w][wcol_base + lane];
                                const uint32_t sc4 = (((pf3 & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                                const float ws4 = (lane < 8) ? (static_cast<float>((sc4 << 1) | 1u) * get_d32()[mat_w][wcol_base + 32 + lane]) : 0.0f;
                                const uint32_t byte_sel = 0x4440u | static_cast<uint32_t>((group >> 1) + (half_b ? 2 : 0));
                                const uint32_t *s_lut8 = reinterpret_cast<const uint32_t *>(raw_s() + 19456u);
#pragma unroll
                                for (int s = 0; s < 5; ++s)
                                {
                                    const uint32_t rlo = (s < 4) ? ptxShflIdx32(pf0, s * 8 + local_col) : ptxShflIdx32(pf2, local_col);
                                    const uint32_t rhi = (s < 4) ? ptxShflIdx32(pf1, s * 8 + local_col) : ptxShflIdx32(pf3, local_col);
                                    const uint32_t b_lo = __byte_perm(rlo, 0u, byte_sel);
                                    const uint32_t b_hi = __byte_perm(rhi, 0u, byte_sel) & 0x7fu;
                                    const uint32_t sg = b_hi | ((__popc(b_hi) & 1u) << 7);
                                    const uint32_t my_w = s_lut8[b_lo] | prefill_iq2_sign_selectors(sg);
                                    const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                                    const uint32_t bf[2] = {
                                        __byte_perm(kPos, kNeg, __byte_perm(my_w, ot_w, half_b ? 0x0076u : 0x0010u)),
                                        __byte_perm(kPos, kNeg, __byte_perm(my_w, ot_w, half_b ? 0x0032u : 0x0054u))
                                    };
                                    int32_t dot0[4] = {0, 0, 0, 0};
                                    mma_m16n8k32_s8(dot0, af0, bf);
                                    const float ws0 = (s < 4) ? ptxShflIdxF32(ws03, s * 8 + c0)     : ptxShflIdxF32(ws4, c0);
                                    const float ws1 = (s < 4) ? ptxShflIdxF32(ws03, s * 8 + c0 + 1) : ptxShflIdxF32(ws4, c0 + 1);
                                    acc0[s][0] = __fadd_rn(acc0[s][0], __fmul_rn(static_cast<float>(dot0[0]), __fmul_rn(ws0, sa00)));
                                    acc0[s][1] = __fadd_rn(acc0[s][1], __fmul_rn(static_cast<float>(dot0[1]), __fmul_rn(ws1, sa00)));
                                    acc0[s][2] = __fadd_rn(acc0[s][2], __fmul_rn(static_cast<float>(dot0[2]), __fmul_rn(ws0, sa01)));
                                    acc0[s][3] = __fadd_rn(acc0[s][3], __fmul_rn(static_cast<float>(dot0[3]), __fmul_rn(ws1, sa01)));
                                    if constexpr (kDualRow)
                                    {
                                        int32_t dot1[4] = {0, 0, 0, 0};
                                        mma_m16n8k32_s8(dot1, af1, bf);
                                        acc1[s][0] = __fadd_rn(acc1[s][0], __fmul_rn(static_cast<float>(dot1[0]), __fmul_rn(ws0, sa10)));
                                        acc1[s][1] = __fadd_rn(acc1[s][1], __fmul_rn(static_cast<float>(dot1[1]), __fmul_rn(ws1, sa10)));
                                        acc1[s][2] = __fadd_rn(acc1[s][2], __fmul_rn(static_cast<float>(dot1[2]), __fmul_rn(ws0, sa11)));
                                        acc1[s][3] = __fadd_rn(acc1[s][3], __fmul_rn(static_cast<float>(dot1[3]), __fmul_rn(ws1, sa11)));
                                    }
                                }
                                pf0 = static_cast<uint32_t>(n15_03);
                                pf1 = static_cast<uint32_t>(n15_03 >> 32);
                                pf2 = static_cast<uint32_t>(n15_4);
                                pf3 = static_cast<uint32_t>(n15_4 >> 32);
                            }
                        }
                    }
                    else
                    {
                        // Double-buffered warp-private s_w9[2][8][100] (6,400 B <= 7,040 B below kLut9BOff) for IQ2_S (13):
                        // eliminates trailing ptxWarpSync() per K-block (-80 warp barriers/tile, 0-ULP!).
                        constexpr bool kDblW9 = (kCb == 13);
                        static_assert(!kDblW9 || (10624u + 2u * 3200u <= kLut9BOff));
#pragma unroll 1
                        for (int kk = 0; kk < nk; ++kk)
                        {
                            const int blk = iter * 4 + kk;
                            const std::size_t w9_stg_off = 10624u + (kDblW9 ? (static_cast<std::size_t>(blk & 1) * 3200u) : 0u);
                            {
                                uint32_t *s_w9 = reinterpret_cast<uint32_t *>(raw_s() + w9_stg_off) + warp * 100;
                                if ((w_flags & 2u) != 0u)
                                {
                                    if constexpr (kUseFast64)
                                    {
                                        auto *s_w64 = reinterpret_cast<uint2 *>(s_w9);
                                        s_w64[lane] = make_uint2(static_cast<uint32_t>(v0_64), static_cast<uint32_t>(v0_64 >> 32));
                                        if (lane < 13)
                                            s_w64[32 + lane] = make_uint2(static_cast<uint32_t>(v1_64), static_cast<uint32_t>(v1_64 >> 32));
                                        if constexpr (kCb != 14)
                                        {
                                            if (lane < 10) s_w9[90 + lane] = pf_cv;
                                        }
                                        if (blk + 1 < l_blocks_k)
                                        {
                                            const auto *p64 = reinterpret_cast<const uint64_t *>(
                                                get_wp0() + (static_cast<std::size_t>(blk + 1) * l_N + wc) * 9u);
                                            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v0_64) : "l"(p64 + lane));
                                            if (lane < 13)
                                                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(v1_64) : "l"(p64 + 32 + lane));
                                            if constexpr (kCb != 14)
                                            {
                                                if (lane < 10)
                                                {
                                                    const auto *c32 = reinterpret_cast<const uint32_t *>(
                                                        get_cp0() + static_cast<std::size_t>(blk + 1) * l_N + wc);
                                                    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf_cv) : "l"(c32 + lane));
                                                }
                                            }
                                        }
                                    }
                                    else
                                    {
                                        s_w9[lane] = pf0;
                                        s_w9[32 + lane] = pf1;
                                        if (lane < 26) s_w9[64 + lane] = pf2;
                                        if (lane < 10) s_w9[90 + lane] = pf3;
                                        if (blk + 1 < l_blocks_k)
                                        {
                                            const auto *p32 = reinterpret_cast<const uint32_t *>(
                                                get_wp0() + (static_cast<std::size_t>(blk + 1) * l_N + wc) * 9u);
                                            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf0) : "l"(p32 + lane));
                                            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf1) : "l"(p32 + 32 + lane));
                                            if (lane < 26)
                                                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf2) : "l"(p32 + 64 + lane));
                                            if (lane < 10)
                                            {
                                                const auto *c32 = reinterpret_cast<const uint32_t *>(
                                                    get_cp0() + static_cast<std::size_t>(blk + 1) * l_N + wc);
                                                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(pf3) : "l"(c32 + lane));
                                            }
                                        }
                                    }
                                }
                                else
                                {
                                    const uint8_t *bp_row = get_wp0() + static_cast<std::size_t>(blk) * l_N * 9u;
                                    uint8_t *sb = reinterpret_cast<uint8_t *>(s_w9);
#pragma unroll 1
                                    for (int ob = lane; ob < 360; ob += 32)
                                    {
                                        const int lc = (ob * 57) >> 9;
                                        const int gc = min(wc + lc, l_N - 1);
                                        sb[ob] = __ldg(bp_row + static_cast<std::size_t>(gc) * 9u + (ob - lc * 9));
                                    }
                                    if constexpr (kCb != 14)
                                    {
                                        const uint8_t *cp_row = get_cp0() + static_cast<std::size_t>(blk) * l_N + wc;
                                        uint8_t *scb = reinterpret_cast<uint8_t *>(s_w9 + 90);
                                        scb[lane] = (wc + lane < l_N) ? __ldg(cp_row + lane) : uint8_t{0};
                                        if (lane < 8)
                                            scb[32 + lane] = (wc + 32 + lane < l_N) ? __ldg(cp_row + 32 + lane) : uint8_t{0};
                                    }
                                }
                            }
                            ptxWarpSync();
                            const uint8_t *w9_base = raw_s() + w9_stg_off + warp * 400;
                            const uint8_t *p0 = w9_base + local_col * 9;
                            const uint32_t *s_lut32 = reinterpret_cast<const uint32_t *>(raw_s() + kLut9BOff);
                            const uint32_t *s_sgn32 = reinterpret_cast<const uint32_t *>(raw_s() + kSgn9BOff);
                            const int my_sub = half_b ? ((group >> 1) + 2) : (group >> 1);
                            const uint32_t pmA = half_b ? 0x0076u : 0x0010u;
                            const uint32_t pmB = half_b ? 0x0032u : 0x0054u;
                            uint32_t af0[4], af1[4];
                            {
                                const int row_ld = lane & 15;
                                const int swz_ld = ((row_ld & 1) ^ (lane >> 4)) * 4;
                                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                    : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][row_ld][swz_ld]))));
                                if constexpr (kDualRow)
                                {
                                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                        : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&get_sa()[cur][kk][16 + row_ld][swz_ld]))));
                                }
                            }
                            const float sa00 = get_ssa()[cur][kk][local_col], sa01 = get_ssa()[cur][kk][local_col + 8];
                            const float sa10 = kDualRow ? get_ssa()[cur][kk][16 + local_col] : 0.0f;
                            const float sa11 = kDualRow ? get_ssa()[cur][kk][24 + local_col] : 0.0f;
                            auto odd_nib_ptx = [](uint32_t shifted) __attribute__((always_inline)) -> int32_t {
                                uint32_t r;
                                asm("lop3.b32 %0, %1, 0x1e, 1, 0xea;" : "=r"(r) : "r"(shifted));
                                return static_cast<int32_t>(r);
                            };
#pragma unroll
                            for (int s = 0; s < 5; ++s)
                            {
                                const uint8_t *p = p0 + s * 72;
                                const uint32_t b_sub = static_cast<uint32_t>(p[my_sub]);
                                const uint32_t ex    = static_cast<uint32_t>(p[4]);
                                const uint32_t b_sg  = static_cast<uint32_t>(p[5 + my_sub]);
                                uint32_t my_w, cd_pk;
                                if constexpr (kCb == 14)
                                {
                                    const uint32_t my_idx = b_sub | (((ex >> my_sub) & 1u) << 8);
                                    if constexpr (kAluSgn)
                                    {
                                        const uint32_t s7 = b_sg & 0x7fu;
                                        my_w = s_lut32[my_idx] | prefill_iq2_sign_selectors(s7 | ((__popc(s7) & 1u) << 7));
                                    }
                                    else
                                    {
                                        my_w = s_lut32[my_idx] | s_sgn32[b_sg & 0x7fu];
                                    }
                                    uint32_t my_cd = (b_sg >> 7) << my_sub;
                                    my_cd |= ptxShflBfly32(my_cd, 1);
                                    my_cd |= ptxShflBfly32(my_cd, 2);
                                    my_cd |= (ex & 0xf0u);
                                    cd_pk = ptxShflIdx32(my_cd, c0 * 4) | (ptxShflIdx32(my_cd, (c0 + 1) * 4) << 8);
                                }
                                else
                                {
                                    const uint32_t my_idx = b_sub | (((ex >> (2 * my_sub)) & 3u) << 8);
                                    if constexpr (kAluSgn)
                                        my_w = s_lut32[my_idx] | prefill_iq2_sign_selectors(b_sg);
                                    else
                                        my_w = s_lut32[my_idx] | s_sgn32[b_sg];
                                    cd_pk = static_cast<uint32_t>(reinterpret_cast<const uint16_t *>(w9_base + 360)[s * 4 + group]);
                                }
                                const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                                const uint32_t bA = ptxPrmtB32(kPos, kNeg, ptxPrmtB32(my_w, ot_w, pmA));
                                const uint32_t bB = ptxPrmtB32(kPos, kNeg, ptxPrmtB32(my_w, ot_w, pmB));
                                const int32_t o0_lo = odd_nib_ptx(cd_pk << 1);
                                const int32_t o0_hi = odd_nib_ptx(cd_pk >> 3);
                                const int32_t o1_lo = odd_nib_ptx(cd_pk >> 7);
                                const int32_t o1_hi = odd_nib_ptx(cd_pk >> 11);
                                int32_t dlo0[4] = {0, 0, 0, 0}, dhi0[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo0[0]), "+r"(dlo0[1]), "+r"(dlo0[2]), "+r"(dlo0[3]) : "r"(af0[0]), "r"(af0[1]), "r"(bA));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi0[0]), "+r"(dhi0[1]), "+r"(dhi0[2]), "+r"(dhi0[3]) : "r"(af0[2]), "r"(af0[3]), "r"(bB));
                                const float2 d01 = *reinterpret_cast<const float2 *>(&get_d32()[mat_w][wcol_base + s * 8 + c0]);
                                const float d0_8 = d01.x;
                                const float d1_8 = d01.y;
                                acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_native_quantised_contract::singleScaleBlock(dlo0[0] * o0_lo + dhi0[0] * o0_hi, d0_8, sa00));
                                acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_native_quantised_contract::singleScaleBlock(dlo0[1] * o1_lo + dhi0[1] * o1_hi, d1_8, sa00));
                                acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_native_quantised_contract::singleScaleBlock(dlo0[2] * o0_lo + dhi0[2] * o0_hi, d0_8, sa01));
                                acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_native_quantised_contract::singleScaleBlock(dlo0[3] * o1_lo + dhi0[3] * o1_hi, d1_8, sa01));
                                if constexpr (kDualRow)
                                {
                                    int32_t dlo1[4] = {0, 0, 0, 0}, dhi1[4] = {0, 0, 0, 0};
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                        : "+r"(dlo1[0]), "+r"(dlo1[1]), "+r"(dlo1[2]), "+r"(dlo1[3]) : "r"(af1[0]), "r"(af1[1]), "r"(bA));
                                    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                        : "+r"(dhi1[0]), "+r"(dhi1[1]), "+r"(dhi1[2]), "+r"(dhi1[3]) : "r"(af1[2]), "r"(af1[3]), "r"(bB));
                                    acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_native_quantised_contract::singleScaleBlock(dlo1[0] * o0_lo + dhi1[0] * o0_hi, d0_8, sa10));
                                    acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_native_quantised_contract::singleScaleBlock(dlo1[1] * o1_lo + dhi1[1] * o1_hi, d1_8, sa10));
                                    acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_native_quantised_contract::singleScaleBlock(dlo1[2] * o0_lo + dhi1[2] * o0_hi, d0_8, sa11));
                                    acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_native_quantised_contract::singleScaleBlock(dlo1[3] * o1_lo + dhi1[3] * o1_hi, d1_8, sa11));
                                }
                            }
                            if constexpr (!kDblW9)
                                ptxWarpSync();
                        }
                    }
                    if ((iter + 1) * 4 < static_cast<int>(static_cast<const volatile PrefillImmaArgs &>(sh.args).w_blocks_per_row))
                    {
                        if (((iter + 1) & 1) == 0)
                        {
                            ptxWarpSync();
                            load_sb_d32_warp((iter + 1) >> 1);
                        }
                        cp_async_wait<0>();
                        __syncthreads();
                    }
                }
            }

            emitNoBp160SwiGLUQ8<kHasEpSums>(sh, static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if constexpr (kDualRow)
            {
                if constexpr (kCb == 14)
                {
                    const uint32_t tail_s = static_cast<uint32_t>(__cvta_generic_to_shared(
                        raw_s() + 14080u + static_cast<std::size_t>(localTid()) * 16u));
                    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                        : "=f"(acc1[4][0]), "=f"(acc1[4][1]), "=f"(acc1[4][2]), "=f"(acc1[4][3]) : "r"(tail_s));
                }
                emitNoBp160SwiGLUQ8<kHasEpSums>(sh, static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);
            }

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave D2-C4b Grouped-N-Tile SW-Pipelined Direct-Register `Q2_0` Routed Down IMMA (`M <= 32, K <= 320`).
     *
     * Keeps `s_a[10][32][8]` (`10,240 B`), `s_sa[10][32]` (`1,280 B`), and `s_pk[32]` (`128 B`) completely disjoint
     * from both `y8[8][260]` (`8,320 B` at offset 0) and `s_q2_lut[256]` (`1,024 B` at offset `21,760 B`), so A &
     * scatter indices are loaded ONCE per grouped ticket (up to 5 N-tiles = 1,280 cols -> 5x less A traffic and 0B spills!).
     */
    template <PrefillEpilogueKind EpKind, bool kDualRow>
    static __device__ __forceinline__ void persistentRoutedDownQ20Grouped(PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda::prefill;
        constexpr int kRows = kDualRow ? 32 : 16;
        constexpr int kChunk = kDualRow ? 10 : 20;

        const int l_M = sh.args.M;
        const int l_N = sh.args.w_n;
        const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M <= 0 || l_N <= 0 || l_blocks <= 0)
            return;
        if (!lut_ready)
            initRoutedDownQ20Lut(sh);

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wcol_base = warp * 32;
        const int local_col = lane >> 2;
        const int group = lane & 3;
        const int r0 = local_col, r1 = local_col + 8;
        const int c0 = group * 2;
        const int row_ld = lane & 15, half_ld = lane >> 4;
        const int swz_ld = ((row_ld & 1) ^ half_ld) * 4;

        const int tn_cnt = (l_N + 255) >> 8;
        const int t_beg = sh.args.tile_start;
        const int t_end = min(tn_cnt, sh.args.tile_end); // M <= 32 -> single M-tile (tm = 0)!
        if (t_beg >= t_end)
            return;

        // Disjoint SMEM layout (ALL <= 11,648 B << 21,760 B s_lut; ZERO y8/s_w/s_sp SMEM, ZERO K-loop/epilogue barriers!):
        //   s_a[B][kRows][8]  = 10,240 B (offset      0 -> 10,240; B=20 for kRows=16, B=10 chunked for kRows=32)
        //   s_sa[B][kRows]    =  1,280 B (offset 10,240 -> 11,520)
        //   s_pk[32]          =    128 B (offset 11,520 -> 11,648 << 21,760)
        auto *raw   = sh.raw;
        auto *s_a   = reinterpret_cast<int32_t  (*)[kRows][8]>(raw);
        auto *s_sa  = reinterpret_cast<float    (*)[kRows]>(raw + 10240u);
        auto *s_pk  = reinterpret_cast<int32_t  *>(raw + 11520u);
        const uint32_t *s_lut = reinterpret_cast<const uint32_t *>(raw + 21760u);

        auto load_a_chunk = [&](int b0, int nb) __attribute__((always_inline)) {
            const int total_ch = nb * kRows * 2;
#pragma unroll 1
            for (int idx = tid; idx < total_ch; idx += 256)
            {
                const int lb  = idx / (kRows * 2);
                const int rem = idx - lb * (kRows * 2);
                const int ar  = rem >> 1;
                const int ah  = rem & 1;
                const bool vr = (ar < l_M);
                const int blk = b0 + lb;
                cp_async_cg_16_zfill_128(&s_a[lb][ar][((ar & 1) ^ ah) * 4],
                    vr ? (sh.args.A_codes + (static_cast<std::size_t>(ar) * l_blocks + blk) * 32u + ah * 16u) : sh.args.A_codes,
                    vr ? 16 : 0);
                if (ah == 0)
                    s_sa[lb][ar] = vr ? sh.args.A_scales[static_cast<std::size_t>(ar) * l_blocks + blk] : 0.0f;
            }
            cp_async_commit();
        };

        const bool multi_chunk = (l_blocks > kChunk);
        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
        {
            if (tid < kRows)
                s_pk[tid] = (tid < l_M) ? sh.args.ep_idx[tid] : 0;
        }
        if (!multi_chunk)
            load_a_chunk(0, l_blocks);

        const uint64_t *__restrict__ wp = reinterpret_cast<const uint64_t *>(sh.args.w_payload);
        const uint16_t *__restrict__ ws = static_cast<const uint16_t *>(sh.args.w_scales);
        auto ld_w = [&](int c_base, int blk, uint64_t &rv, uint32_t &sp) __attribute__((always_inline)) {
            const std::size_t bo = static_cast<std::size_t>(blk) * l_N;
            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv) : "l"(wp + bo + min(c_base + wcol_base + lane, l_N - 1)));
            if (lane < 16)
            {
                const int gc0 = c_base + wcol_base + lane * 2;
                if (gc0 + 1 < l_N)
                    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(sp) : "l"(reinterpret_cast<const uint32_t *>(ws + bo + gc0)));
                else if (gc0 < l_N)
                {
                    uint16_t h0;
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(h0) : "l"(ws + bo + gc0));
                    sp = static_cast<uint32_t>(h0);
                }
            }
        };

        // Zero-barrier register ptxShflIdx32 broadcast + DirectF2 epilogue (0 K-loop/epilogue barriers, 0 CALL, 0B spills!).
        // !kDualRow uses 2-blk-ahead prefetch; kDualRow uses 1-blk-ahead prefetch to stay <= 108 regs (0B spills).
        constexpr bool kPref2 = !kDualRow;
        uint64_t rv0 = 0u, rv1 = 0u;
        uint32_t sp0 = 0u, sp1 = 0u;
        if constexpr (kPref2)
        {
            if (l_blocks >= 2)
            {
                ld_w(t_beg * 256, 0, rv0, sp0);
                ld_w(t_beg * 256, 1, rv1, sp1);
            }
        }
        else
        {
            ld_w(t_beg * 256, 0, rv0, sp0);
        }
        if (!multi_chunk)
        {
            cp_async_wait<0>();
            __syncthreads();
        }
        if (tid == 0)
        {
            sh.loop_state[0] = t_beg;
            sh.loop_state[1] = t_end;
        }
        __syncthreads();

#pragma unroll 1
        for (int tn = static_cast<volatile int *>(sh.loop_state)[0];
             tn < static_cast<volatile int *>(sh.loop_state)[1]; ++tn)
        {
            const int col_base = tn * 256;
            if constexpr (kPref2)
            {
                if (l_blocks == 1)
                    ld_w(col_base, 0, rv0, sp0);
            }

            float acc0[4][4] = {};
            float acc1[kDualRow ? 4 : 1][kDualRow ? 4 : 1] = {};

#pragma unroll 1
            for (int b0 = 0; b0 < l_blocks; b0 += kChunk)
            {
                const int nb = min(kChunk, l_blocks - b0);
                if (multi_chunk)
                {
                    load_a_chunk(b0, nb);
                    cp_async_wait<0>();
                    __syncthreads();
                }
#pragma unroll 1
                for (int lb = 0; lb < nb; ++lb)
                {
                    const int blk = b0 + lb;
                    uint64_t rv_nxt = 0u;
                    uint32_t sp_nxt = 0u;
                    if constexpr (kPref2)
                    {
                        if (l_blocks >= 2)
                        {
                            if (blk + 2 < l_blocks)
                                ld_w(col_base, blk + 2, rv_nxt, sp_nxt);
                            else if (tn + 1 < static_cast<volatile int *>(sh.loop_state)[1])
                                ld_w(col_base + 256, blk + 2 - l_blocks, rv_nxt, sp_nxt);
                        }
                    }
                    else
                    {
                        if (blk + 1 < l_blocks)
                            ld_w(col_base, blk + 1, rv_nxt, sp_nxt);
                        else if (tn + 1 < static_cast<volatile int *>(sh.loop_state)[1])
                            ld_w(col_base + 256, 0, rv_nxt, sp_nxt);
                    }
                    // 2-stage warp-private SMEM broadcast (`s_w[2][8][32]` + `s_ws[2][8][16]` = 6,144 B at 11,648..17,792 << 21,760):
                    // eliminates 12 MIO SHFL.IDX/blk and converts fp16 scales ONCE per 16 lanes (-8x H2F)!
                    auto *s_wq  = reinterpret_cast<uint64_t (*)[8][32]>(raw + 11648u);
                    auto *s_wsp = reinterpret_cast<float2   (*)[8][16]>(raw + 15744u);
                    const int sw_st = blk & 1;
                    s_wq[sw_st][warp][lane] = rv0;
                    if (lane < 16)
                        s_wsp[sw_st][warp][lane] = __half22float2(*reinterpret_cast<const __half2 *>(&sp0));
                    ptxWarpSync();
                    uint32_t af0[4], af1[4];
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[lb][row_ld][swz_ld]))));
                    if constexpr (kDualRow)
                    {
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[lb][16 + row_ld][swz_ld]))));
                    }
                    const float sa00 = s_sa[lb][r0], sa01 = s_sa[lb][r1];
                    const uint32_t byte_sel = 0x4440u | static_cast<uint32_t>(group);

#pragma unroll
                    for (int s = 0; s < 4; ++s)
                    {
                        const uint2 rv_s = *reinterpret_cast<const uint2 *>(&s_wq[sw_st][warp][s * 8 + local_col]);
                        const float2 w01 = s_wsp[sw_st][warp][s * 4 + group];
                        const uint32_t bf[2] = {
                            s_lut[__byte_perm(rv_s.x, 0u, byte_sel)],
                            s_lut[__byte_perm(rv_s.y, 0u, byte_sel)]
                        };
                        int32_t d0[4] = {0, 0, 0, 0};
                        int32_t d1[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(d0, af0, bf);
                        if constexpr (kDualRow)
                            mma_m16n8k32_s8(d1, af1, bf);
                        acc0[s][0] = device_fp32_contract::add(acc0[s][0], device_native_quantised_contract::singleScaleBlock(d0[0], w01.x, sa00));
                        acc0[s][1] = device_fp32_contract::add(acc0[s][1], device_native_quantised_contract::singleScaleBlock(d0[1], w01.y, sa00));
                        acc0[s][2] = device_fp32_contract::add(acc0[s][2], device_native_quantised_contract::singleScaleBlock(d0[2], w01.x, sa01));
                        acc0[s][3] = device_fp32_contract::add(acc0[s][3], device_native_quantised_contract::singleScaleBlock(d0[3], w01.y, sa01));
                        if constexpr (kDualRow)
                        {
                            const float sa10 = s_sa[lb][16 + r0], sa11 = s_sa[lb][16 + r1];
                            acc1[s][0] = device_fp32_contract::add(acc1[s][0], device_native_quantised_contract::singleScaleBlock(d1[0], w01.x, sa10));
                            acc1[s][1] = device_fp32_contract::add(acc1[s][1], device_native_quantised_contract::singleScaleBlock(d1[1], w01.y, sa10));
                            acc1[s][2] = device_fp32_contract::add(acc1[s][2], device_native_quantised_contract::singleScaleBlock(d1[2], w01.x, sa11));
                            acc1[s][3] = device_fp32_contract::add(acc1[s][3], device_native_quantised_contract::singleScaleBlock(d1[3], w01.y, sa11));
                        }
                    }
                    if constexpr (kPref2)
                    {
                        rv0 = rv1; sp0 = sp1;
                        rv1 = rv_nxt; sp1 = sp_nxt;
                    }
                    else
                    {
                        rv0 = rv_nxt; sp0 = sp_nxt;
                    }
                }
                if (multi_chunk && b0 + kChunk < l_blocks)
                    __syncthreads();
            }

            // DirectF2 zero-barrier coalesced 32B-sector epilogue (0 y8 SMEM, 0 CTA barriers per tile!).
            const bool align_f2 = ((reinterpret_cast<std::uintptr_t>(sh.args.ep_ptr0) & 7u) == 0u) &&
                (((EpKind == PrefillEpilogueKind::RoutedDownScatter ? sh.args.ep_i1 : sh.args.ep_i0) & 1) == 0);
            auto emit_row_f2 = [&](int gr, const float (&ac)[4][4], bool hi_half) __attribute__((always_inline)) {
                if (gr >= l_M)
                    return;
                float *dst;
                float w = 1.0f;
                bool has_w = false;
                if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                {
                    const int32_t pk = s_pk[gr];
                    const std::size_t flat_slot =
                        static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF);
                    if (sh.args.ep_ptr1 != nullptr)
                    {
                        w = sh.args.ep_ptr1[flat_slot];
                        has_w = true;
                    }
                    dst = sh.args.ep_ptr0 + flat_slot * sh.args.ep_i1;
                }
                else
                {
                    dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                }
                const int cb0 = col_base + wcol_base + c0;
#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    const int gc = cb0 + s * 8;
                    float v0 = hi_half ? ac[s][2] : ac[s][0];
                    float v1 = hi_half ? ac[s][3] : ac[s][1];
                    if (has_w)
                    {
                        v0 = __fmul_rn(w, v0);
                        v1 = __fmul_rn(w, v1);
                    }
                    if (align_f2 && gc + 1 < l_N)
                    {
                        stcs_f2(dst + gc, v0, v1);
                    }
                    else
                    {
                        if (gc < l_N) stcs_f32(dst + gc, v0);
                        if (gc + 1 < l_N) stcs_f32(dst + gc + 1, v1);
                    }
                }
            };
            emit_row_f2(r0, acc0, false);
            emit_row_f2(r1, acc0, true);
            if constexpr (kDualRow)
            {
                emit_row_f2(16 + r0, acc1, false);
                emit_row_f2(16 + r1, acc1, true);
            }
        }
        __syncthreads();
#endif
    }

    // =========================================================================
    // Wave 4 Zero-Barrier Warp-Autonomous 32-Col Routed Gate+Up+SwiGLU-Q8
    // for IQ2_XXS (CB=15) and IQ2_S (CB=13), M <= 16 (`0-ULP` exact, `0B` spills).
    //
    // Each warp independently processes one 32-col strip (`1` exact `Q8_0` output
    // block) of BOTH Gate and Up with ZERO CTA `__syncthreads()`!
    //   - `M <= 4`:     WARP32_0BAR DP4A (`1` lane = `1` col, direct `quantizeWarp32BlockQ8`)
    //   - `5 <= M <= 8`: WARP32_0BAR IMMA (`kSkipHi8=true`, direct `__ldg` A reused for Gate+Up)
    //   - `9 <= M <= 16`:WARP32_0BAR IMMA (`kSkipHi8=false`, direct `__ldg` A reused for Gate+Up)
    //
    // Uses `sh.raw[0 .. 4,864)` for per-warp scratch (completely disjoint from
    // resident `s_lut32/s_sgn32` at `18,688..20,224` and `s_lut10/s_sgn8` at `17,664..22,784`).
    // =========================================================================

    /**
     * @brief Per-warp task descriptor in SMEM (`sh.raw + 4864u`, `8 x 128 B = 1,024 B`, strictly below LUTs at `17,664`).
     *
     * Keeps ALL outer work-stealing / epilogue / superblock-scale pointers out of registers across the inner K-loop
     * so `cudaRetainedPrefillHCFFNKernel` (`__launch_bounds__(256, 2)`) compiles with strict `0B` register spills!
     */
    struct alignas(16) Warp32TaskArgs
    {
        const void *g_pay;
        const void *u_pay;
        const void *g_sc;
        const void *u_sc;
        const void *g_mn;
        const void *u_mn;
        const int8_t *A_codes;
        const float *A_scales;
        const std::int32_t *ep_idx;
        int8_t *sw_c;
        float *sw_s;
        int16_t *sw_sums;
        int M;
        int strip;
        int strips_per_exp;
        int l_N;
        int blocks;
        int pad;
    };
    static_assert(sizeof(Warp32TaskArgs) == 128u && (4864u + sizeof(Warp32TaskArgs) * 8u) <= 17664u,
        "Warp32TaskArgs[8] must sit cleanly between wsh[8] (4,864 B) and s_lut10 (17,664 B)");

    static __device__ __forceinline__ Warp32TaskArgs &warp32TaskArgsSlot(PrefillMoeShared &sh, int warp)
    {
        return reinterpret_cast<Warp32TaskArgs *>(sh.raw + 4864u)[warp];
    }

    static __device__ __forceinline__ std::uintptr_t rdWarpPtr(const void *const volatile &p)
    {
        return reinterpret_cast<std::uintptr_t>(p);
    }

    /**
     * @brief Zero-SHFL, zero-SMEM-epilogue `Q2_0 (CB=26)` Routed Down DP4A (`1 <= M <= kMaxR`, `l_blocks <= 10`).
     *
     * Caches `A_codes`/`A_scales`/`ep_idx` in SMEM ONCE across all grouped `tn` tiles and pipelines
     * 2-blk-ahead + cross-`tn` `Q2_0` loads with zero warp shuffles and zero `y8` transpose (`-17..-20 us/L`, `0-ULP`).
     */
    template <PrefillEpilogueKind EpKind, int kMaxR = 4>
    static __device__ __forceinline__ void persistentRoutedDownQ20Dp4a(PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const int l_M = sh.args.M;
        const int l_N = sh.args.w_n;
        const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M <= 0 || l_N <= 0 || l_blocks <= 0)
            return;
        if (!lut_ready)
            initRoutedDownQ20Lut(sh);

        const int tid = localTid();
        const int tn_cnt = (l_N + 255) >> 8;
        const int t_beg = sh.args.tile_start;
        const int t_end = min(tn_cnt, sh.args.tile_end);
        if (t_beg >= t_end)
            return;

        // Disjoint SMEM [0..4640) strictly below s_lut at 21,760 B
        auto *s_a  = reinterpret_cast<int4 *>(sh.raw);
        auto *s_sa = reinterpret_cast<float *>(sh.raw + 4096u);
        auto *s_pk = reinterpret_cast<int32_t *>(sh.raw + 4608u);
        const uint32_t *s_lut = reinterpret_cast<const uint32_t *>(sh.raw + 21760u);

        const int tot_a = l_M * l_blocks * 2;
#pragma unroll 1
        for (int i = tid; i < tot_a; i += 256)
            s_a[i] = __ldg(reinterpret_cast<const int4 *>(sh.args.A_codes) + i);
        const int tot_s = l_M * l_blocks;
        if (tid < tot_s)
            s_sa[tid] = __ldg(sh.args.A_scales + tid);
        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
        {
            if (tid < l_M)
                s_pk[tid] = sh.args.ep_idx[tid];
        }
        __syncthreads();

        const uint64_t *__restrict__ wp = reinterpret_cast<const uint64_t *>(sh.args.w_payload);
        const uint16_t *__restrict__ ws = static_cast<const uint16_t *>(sh.args.w_scales);
        float *ep_ptr0 = sh.args.ep_ptr0;
        const float *ep_ptr1 = sh.args.ep_ptr1;
        const int ep_i0 = sh.args.ep_i0;
        const int ep_i1 = sh.args.ep_i1;

        uint64_t rv0 = 0u, rv1 = 0u;
        uint16_t ws0 = 0u, ws1 = 0u;
        if (l_blocks >= 2)
        {
            const int gc0 = min(t_beg * 256 + tid, l_N - 1);
            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv0) : "l"(wp + gc0));
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(ws0) : "l"(ws + gc0));
            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv1) : "l"(wp + l_N + gc0));
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(ws1) : "l"(ws + l_N + gc0));
        }

#pragma unroll 1
        for (int tn = t_beg; tn < t_end; ++tn)
        {
            const int gc = tn * 256 + tid;
            const bool vc = (gc < l_N);
            const int gc_c = min(gc, l_N - 1);
            const int gc_n = min((tn + 1) * 256 + tid, l_N - 1);
            if (l_blocks == 1)
            {
                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv0) : "l"(wp + gc_c));
                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(ws0) : "l"(ws + gc_c));
            }
            float acc[kMaxR] = {};
#pragma unroll 1
            for (int blk = 0; blk < l_blocks; ++blk)
            {
                uint64_t rv2 = 0u;
                uint16_t ws2 = 0u;
                if (l_blocks >= 2)
                {
                    if (blk + 2 < l_blocks)
                    {
                        const std::size_t off2 = static_cast<std::size_t>(blk + 2) * l_N + gc_c;
                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv2) : "l"(wp + off2));
                        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(ws2) : "l"(ws + off2));
                    }
                    else if (tn + 1 < t_end)
                    {
                        const int nb = blk + 2 - l_blocks;
                        const std::size_t off2 = static_cast<std::size_t>(nb) * l_N + gc_n;
                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv2) : "l"(wp + off2));
                        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(ws2) : "l"(ws + off2));
                    }
                }
                const uint32_t lo = static_cast<uint32_t>(rv0);
                const uint32_t hi = static_cast<uint32_t>(rv0 >> 32);
                const uint32_t w0 = s_lut[lo & 0xffu],         w1 = s_lut[(lo >> 8) & 0xffu];
                const uint32_t w2 = s_lut[(lo >> 16) & 0xffu], w3 = s_lut[lo >> 24];
                const uint32_t w4 = s_lut[hi & 0xffu],         w5 = s_lut[(hi >> 8) & 0xffu];
                const uint32_t w6 = s_lut[(hi >> 16) & 0xffu], w7 = s_lut[hi >> 24];
                const float wsf = __half2float(__ushort_as_half(ws0));
#pragma unroll
                for (int r = 0; r < kMaxR; ++r)
                {
                    if (r < l_M)
                    {
                        const int idx = r * l_blocks + blk;
                        const int4 a0 = s_a[idx * 2 + 0];
                        const int4 a1 = s_a[idx * 2 + 1];
                        const float sa = s_sa[idx];
                        int32_t d = 0;
                        d = __dp4a(a0.x, static_cast<int>(w0), d);
                        d = __dp4a(a0.y, static_cast<int>(w1), d);
                        d = __dp4a(a0.z, static_cast<int>(w2), d);
                        d = __dp4a(a0.w, static_cast<int>(w3), d);
                        d = __dp4a(a1.x, static_cast<int>(w4), d);
                        d = __dp4a(a1.y, static_cast<int>(w5), d);
                        d = __dp4a(a1.z, static_cast<int>(w6), d);
                        d = __dp4a(a1.w, static_cast<int>(w7), d);
                        acc[r] = device_fp32_contract::add(acc[r],
                            device_native_quantised_contract::singleScaleBlock(d, wsf, sa));
                    }
                }
                rv0 = rv1; ws0 = ws1;
                rv1 = rv2; ws1 = ws2;
            }
            if (vc)
            {
#pragma unroll 1
                for (int r = 0; r < l_M; ++r)
                {
                    float val = (r == 0) ? acc[0] : ((r == 1) ? acc[1] : ((r == 2) ? acc[2] : acc[3]));
                    float *dst;
                    if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                    {
                        const int32_t pk = s_pk[r];
                        const std::size_t flat_slot =
                            static_cast<std::size_t>(pk >> 8) * ep_i0 + (pk & 0xFF);
                        if (ep_ptr1 != nullptr)
                            val = __fmul_rn(ep_ptr1[flat_slot], val);
                        dst = ep_ptr0 + flat_slot * ep_i1;
                    }
                    else
                    {
                        dst = ep_ptr0 + static_cast<std::size_t>(r) * ep_i0;
                    }
                    stcs_f32(dst + gc, val);
                }
            }
        }
        __syncthreads();
#endif
    }

    /**
     * @brief Zero-CTA-barrier warp-autonomous `Q2_0 (CB=26)` Routed Down DP4A (`1 <= M <= kMaxR`, `1 <= blocks <= 10`).
     *
     * Each warp independently evaluates one `kStripsCols`-wide column strip (`8 x 32` cols) of an active `bkt 3`
     * expert, caching `A_codes`/`A_scales`/`ep_idx` once into warp-private SMEM (`1,536 B/warp * 8 = 12,288 B << 21,760 B`
     * `s_lut`), overlapping 2-blk-ahead + cross-strip `Q2_0` loads with 100% coalesced 128B streaming writes (`0-ULP`).
     */
    template <int kMaxR = 4, int kStripsCols = 256>
    static __device__ __forceinline__ void warp32RoutedDownQ20Dp4a(
        PrefillMoeShared &sh,
        const uint64_t *__restrict__ wp,
        const uint16_t *__restrict__ ws,
        const int8_t *__restrict__ A_codes,
        const float *__restrict__ A_scales,
        const int32_t *__restrict__ ep_idx,
        float *__restrict__ route_partials,
        const float *__restrict__ preweight_ptr,
        int M,
        int col0,
        int top_k,
        int H,
        int blocks)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(kMaxR == 4 && (kStripsCols & 31) == 0, "warp32RoutedDownQ20Dp4a requires kMaxR=4 and 32-aligned strip");
        static_assert(8u * 1536u <= 16384u, "Per-warp Q2_0 Down SMEM must stay strictly below Phase8bCtx at 16,384 B");
        if (M <= 0 || H <= 0 || blocks <= 0 || blocks > 10 || col0 >= H)
            return;

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const uint32_t *s_lut = reinterpret_cast<const uint32_t *>(sh.raw + 21760u);
        uint8_t *wraw = sh.raw + static_cast<std::size_t>(warp) * 1536u;
        auto *s_a  = reinterpret_cast<int4 *>(wraw);              // 80 x 16B = 1,280 B
        auto *s_sa = reinterpret_cast<float *>(wraw + 1280u);     // 40 x 4B  =   160 B
        auto *s_pk = reinterpret_cast<int32_t *>(wraw + 1440u);   //  4 x 4B  =    16 B

        const int tot_a = M * blocks * 2;
        const int4 *a_src = reinterpret_cast<const int4 *>(A_codes);
#pragma unroll 1
        for (int i = lane; i < tot_a; i += 32)
            s_a[i] = __ldg(a_src + i);
        const int tot_s = M * blocks;
#pragma unroll 1
        for (int i = lane; i < tot_s; i += 32)
            s_sa[i] = __ldg(A_scales + i);
        if (lane < M)
            s_pk[lane] = ep_idx[lane];
        ptxWarpSync();

        const int n_sub = min(kStripsCols >> 5, (H - col0 + 31) >> 5);
        uint64_t rv0 = 0u;
        uint16_t ws0 = 0u;
        {
            const int gc_init = min(col0 + lane, H - 1);
            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv0) : "l"(wp + gc_init));
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(ws0) : "l"(ws + gc_init));
        }

#pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub)
        {
            const int gc = col0 + sub * 32 + lane;
            const bool vc = (gc < H);
            const int gc_c = min(gc, H - 1);
            const int gc_n = min(col0 + (sub + 1) * 32 + lane, H - 1);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll 1
            for (int blk = 0; blk < blocks; ++blk)
            {
                uint64_t rv1 = 0u;
                uint16_t ws1 = 0u;
                const bool in_sub = (blk + 1 < blocks);
                if (in_sub || (sub + 1 < n_sub))
                {
                    const std::size_t o1 = static_cast<std::size_t>(in_sub ? (blk + 1) : 0) * H
                        + (in_sub ? gc_c : gc_n);
                    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv1) : "l"(wp + o1));
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(ws1) : "l"(ws + o1));
                }
                const uint32_t lo = static_cast<uint32_t>(rv0);
                const uint32_t hi = static_cast<uint32_t>(rv0 >> 32);
                const uint32_t w0 = s_lut[lo & 0xffu],         w1 = s_lut[(lo >> 8) & 0xffu];
                const uint32_t w2 = s_lut[(lo >> 16) & 0xffu], w3 = s_lut[lo >> 24];
                const uint32_t w4 = s_lut[hi & 0xffu],         w5 = s_lut[(hi >> 8) & 0xffu];
                const uint32_t w6 = s_lut[(hi >> 16) & 0xffu], w7 = s_lut[hi >> 24];
                const float wsf = __half2float(__ushort_as_half(ws0));
#pragma unroll 1
                for (int r = 0; r < M; ++r)
                {
                    const int idx = r * blocks + blk;
                    const int4 a0 = s_a[idx * 2 + 0];
                    const int4 a1 = s_a[idx * 2 + 1];
                    const float sa = s_sa[idx];
                    int32_t d = 0;
                    d = __dp4a(a0.x, static_cast<int>(w0), d);
                    d = __dp4a(a0.y, static_cast<int>(w1), d);
                    d = __dp4a(a0.z, static_cast<int>(w2), d);
                    d = __dp4a(a0.w, static_cast<int>(w3), d);
                    d = __dp4a(a1.x, static_cast<int>(w4), d);
                    d = __dp4a(a1.y, static_cast<int>(w5), d);
                    d = __dp4a(a1.z, static_cast<int>(w6), d);
                    d = __dp4a(a1.w, static_cast<int>(w7), d);
                    const float term = device_native_quantised_contract::singleScaleBlock(d, wsf, sa);
                    if (r == 0)      acc0 = device_fp32_contract::add(acc0, term);
                    else if (r == 1) acc1 = device_fp32_contract::add(acc1, term);
                    else if (r == 2) acc2 = device_fp32_contract::add(acc2, term);
                    else             acc3 = device_fp32_contract::add(acc3, term);
                }
                rv0 = rv1; ws0 = ws1;
            }
            if (vc)
            {
#pragma unroll 1
                for (int r = 0; r < M; ++r)
                {
                    float val = (r == 0) ? acc0 : ((r == 1) ? acc1 : ((r == 2) ? acc2 : acc3));
                    const int32_t pk = s_pk[r];
                    const std::size_t flat_slot = static_cast<std::size_t>(pk >> 8) * top_k + (pk & 0xFF);
                    if (preweight_ptr != nullptr)
                        val = __fmul_rn(preweight_ptr[flat_slot], val);
                    stcs_f32(route_partials + flat_slot * H + gc, val);
                }
            }
        }
        ptxWarpSync();
#endif
    }

    /**
     * @brief Zero-barrier, hoisted-pointer, 2-blk-ahead `IQ2_XXS (CB=15)` DP4A Gate+Up+SwiGLU-Q8 (`1 <= M <= kMaxR`).
     *
     * Eliminates all `ptxWarpSync()`, per-block SMEM pointer reloads, and SMEM epilogue bounce
     * (`-22.5 us/L` @ M=512, `-140.3 us/L` @ M=83 paired with `NoBpIQ15_2Blk`, `0B` spills, `0-ULP`).
     */
    template <int kMaxR = 4>
    static __device__ __forceinline__ void warp32RoutedGateUpIQ15Dp4aV2(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;
        const int tid0 = localTid();
        const int warp = tid0 >> 5;
        const int lane = tid0 & 31;
        const volatile Warp32TaskArgs &wt = warp32TaskArgsSlot(sh, warp);

        const int l_N = wt.l_N;
        const int blocks = wt.blocks;
        const int M = wt.M;
        const int strip = wt.strip;
        const int strips_per_exp = wt.strips_per_exp;
        const int col0 = strip * 32;
        if (blocks <= 0 || col0 >= l_N)
            return;
        const int col = min(col0 + lane, l_N - 1);

        const auto *ep_idx = reinterpret_cast<const std::int32_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.ep_idx)));
        int src_r[kMaxR];
#pragma unroll
        for (int r = 0; r < kMaxR; ++r)
            src_r[r] = (r < M) ? (ep_idx ? (ep_idx[r] >> 8) : r) : 0;

        const uint64_t *__restrict__ gp = reinterpret_cast<const uint64_t *>(rdWarpPtr(wt.g_pay)) + col;
        const uint64_t *__restrict__ up = reinterpret_cast<const uint64_t *>(rdWarpPtr(wt.u_pay)) + col;
        const uint16_t *__restrict__ gm = reinterpret_cast<const uint16_t *>(rdWarpPtr(wt.g_mn)) + col;
        const uint16_t *__restrict__ um = reinterpret_cast<const uint16_t *>(rdWarpPtr(wt.u_mn)) + col;
        const int8_t *__restrict__ A_codes = reinterpret_cast<const int8_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.A_codes)));
        const float *__restrict__ A_scales = reinterpret_cast<const float *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.A_scales)));
        const uint32_t *s_lut32 = reinterpret_cast<const uint32_t *>(sh.raw + 18688u);

        uint64_t rg0 = 0u, ru0 = 0u, rg1 = 0u, ru1 = 0u;
        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rg0) : "l"(gp));
        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(ru0) : "l"(up));
        if (blocks > 1)
        {
            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rg1) : "l"(gp + l_N));
            asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(ru1) : "l"(up + l_N));
        }
        uint16_t dgc = 0u, duc = 0u, dgn = 0u, dun = 0u;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(dgc) : "l"(gm));
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(duc) : "l"(um));
        if (blocks > 8)
        {
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(dgn) : "l"(gm + l_N));
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(dun) : "l"(um + l_N));
        }
        float dg = __half2float(__ushort_as_half(dgc)) * 0.125f;
        float du = __half2float(__ushort_as_half(duc)) * 0.125f;

        float ag[kMaxR] = {};
        float au[kMaxR] = {};

#pragma unroll 1
        for (int blk = 0; blk < blocks; ++blk)
        {
            if (blk > 0 && (blk & 7) == 0)
            {
                dg = __half2float(__ushort_as_half(dgn)) * 0.125f;
                du = __half2float(__ushort_as_half(dun)) * 0.125f;
                const int nsb = (blk >> 3) + 1;
                if ((nsb << 3) < blocks)
                {
                    const std::size_t off = static_cast<std::size_t>(nsb) * l_N;
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(dgn) : "l"(gm + off));
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(dun) : "l"(um + off));
                }
            }
            uint64_t rg2 = 0u, ru2 = 0u;
            if (blk + 2 < blocks)
            {
                const std::size_t off2 = static_cast<std::size_t>(blk + 2) * l_N;
                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rg2) : "l"(gp + off2));
                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(ru2) : "l"(up + off2));
            }
            // Hoist row 0 A_codes/A_scales BEFORE wg/wu decode; load r>0 in-place (zero extra live regs, 0B spills, 0-ULP!).
            int4 ca0{}, ca1{};
            float csa = 0.0f;
            if (M > 0)
            {
                const std::size_t roff = static_cast<std::size_t>(src_r[0]) * blocks + blk;
                const int4 *ap = reinterpret_cast<const int4 *>(A_codes + roff * 32u);
                ca0 = __ldg(ap + 0); ca1 = __ldg(ap + 1); csa = __ldg(A_scales + roff);
            }
            uint32_t wg[8], wu[8];
            float wsg, wsu;
            {
                const uint32_t lo = static_cast<uint32_t>(rg0), hi = static_cast<uint32_t>(rg0 >> 32);
                const uint32_t sc = (((hi & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                wsg = device_fp32_contract::multiply(static_cast<float>((sc << 1) | 1u), dg);
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    const uint32_t sel = s_lut32[(lo >> (g * 8)) & 0xffu] | s_lut32[256u + ((hi >> (g * 8)) & 0x7fu)];
                    wg[g * 2 + 0] = __byte_perm(kPos, kNeg, sel);
                    wg[g * 2 + 1] = __byte_perm(kPos, kNeg, sel >> 16);
                }
            }
            {
                const uint32_t lo = static_cast<uint32_t>(ru0), hi = static_cast<uint32_t>(ru0 >> 32);
                const uint32_t sc = (((hi & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                wsu = device_fp32_contract::multiply(static_cast<float>((sc << 1) | 1u), du);
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    const uint32_t sel = s_lut32[(lo >> (g * 8)) & 0xffu] | s_lut32[256u + ((hi >> (g * 8)) & 0x7fu)];
                    wu[g * 2 + 0] = __byte_perm(kPos, kNeg, sel);
                    wu[g * 2 + 1] = __byte_perm(kPos, kNeg, sel >> 16);
                }
            }
#pragma unroll
            for (int r = 0; r < kMaxR; ++r)
            {
                if (r < M)
                {
                    int4 na0{}, na1{};
                    float nsa = 0.0f;
                    if (r + 1 < kMaxR && r + 1 < M)
                    {
                        const std::size_t roff = static_cast<std::size_t>(src_r[r + 1]) * blocks + blk;
                        const int4 *ap = reinterpret_cast<const int4 *>(A_codes + roff * 32u);
                        na0 = __ldg(ap + 0); na1 = __ldg(ap + 1); nsa = __ldg(A_scales + roff);
                    }
                    int32_t dg_i = 0, du_i = 0;
                    dg_i = __dp4a(ca0.x, static_cast<int>(wg[0]), dg_i); du_i = __dp4a(ca0.x, static_cast<int>(wu[0]), du_i);
                    dg_i = __dp4a(ca0.y, static_cast<int>(wg[1]), dg_i); du_i = __dp4a(ca0.y, static_cast<int>(wu[1]), du_i);
                    dg_i = __dp4a(ca0.z, static_cast<int>(wg[2]), dg_i); du_i = __dp4a(ca0.z, static_cast<int>(wu[2]), du_i);
                    dg_i = __dp4a(ca0.w, static_cast<int>(wg[3]), dg_i); du_i = __dp4a(ca0.w, static_cast<int>(wu[3]), du_i);
                    dg_i = __dp4a(ca1.x, static_cast<int>(wg[4]), dg_i); du_i = __dp4a(ca1.x, static_cast<int>(wu[4]), du_i);
                    dg_i = __dp4a(ca1.y, static_cast<int>(wg[5]), dg_i); du_i = __dp4a(ca1.y, static_cast<int>(wu[5]), du_i);
                    dg_i = __dp4a(ca1.z, static_cast<int>(wg[6]), dg_i); du_i = __dp4a(ca1.z, static_cast<int>(wu[6]), du_i);
                    dg_i = __dp4a(ca1.w, static_cast<int>(wg[7]), dg_i); du_i = __dp4a(ca1.w, static_cast<int>(wu[7]), du_i);
                    ag[r] = device_fp32_contract::add(ag[r], device_native_quantised_contract::singleScaleBlock(dg_i, wsg, csa));
                    au[r] = device_fp32_contract::add(au[r], device_native_quantised_contract::singleScaleBlock(du_i, wsu, csa));
                    ca0 = na0; ca1 = na1; csa = nsa;
                }
            }
            rg0 = rg1; ru0 = ru1;
            rg1 = rg2; ru1 = ru2;
        }

        auto *sw_c = reinterpret_cast<int8_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.sw_c)));
        auto *sw_s = reinterpret_cast<float *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.sw_s)));
        auto *sw_sums = reinterpret_cast<int16_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.sw_sums)));
        const bool vc = (col0 + lane < l_N);
#pragma unroll 1
        for (int r = 0; r < M; ++r)
        {
            const float gv = (r == 0) ? ag[0] : ((r == 1) ? ag[1] : ((r == 2) ? ag[2] : ag[3]));
            const float uv = (r == 0) ? au[0] : ((r == 1) ? au[1] : ((r == 2) ? au[2] : au[3]));
            const float yv = vc ? ((gv / (1.0f + expf(-gv))) * uv) : 0.0f;
            const std::size_t q_blk = static_cast<std::size_t>(r) * strips_per_exp + strip;
            quantizeWarp32BlockQ8<true>(
                yv, sw_c + q_blk * 32u, sw_s + q_blk,
                sw_sums ? (sw_sums + q_blk * 4u) : nullptr,
                static_cast<unsigned>(lane), false);
        }
#endif
    }

    /**
     * @brief Zero-barrier, zero-SMEM 3-word `__funnelshift_r` `IQ2_S (CB=13)` DP4A Gate+Up+SwiGLU-Q8 (`1 <= M <= kMaxR`).
     *
     * Requires `(l_N & 3) == 0` and 4B-aligned `g_pay`/`u_pay` (guaranteed in-bounds for every col `0..l_N-1`,
     * `-140.3 us/L` @ M=83 on `ShardIQc`, `0B` spills, `0-ULP`).
     */
    template <int kMaxR = 4>
    static __device__ __forceinline__ void warp32RoutedGateUpIQ13Dp4a3Word(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(kMaxR == 4, "warp32RoutedGateUpIQ13Dp4a3Word supports kMaxR == 4");
        constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;
        const int tid0 = localTid();
        const int warp = tid0 >> 5;
        const int lane = tid0 & 31;
        const volatile Warp32TaskArgs &wt = warp32TaskArgsSlot(sh, warp);

        const int l_N = wt.l_N;
        const int blocks = wt.blocks;
        const int M = wt.M;
        const int strip = wt.strip;
        const int strips_per_exp = wt.strips_per_exp;
        const int col0 = strip * 32;
        if (blocks <= 0 || col0 >= l_N)
            return;
        const int col = min(col0 + lane, l_N - 1);

        const auto *ep_idx = reinterpret_cast<const std::int32_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.ep_idx)));
        int src_r[kMaxR];
#pragma unroll
        for (int r = 0; r < kMaxR; ++r)
            src_r[r] = (r < M) ? (ep_idx ? (ep_idx[r] >> 8) : r) : 0;

        const std::size_t col_b = static_cast<std::size_t>(col) * 9u;
        const std::size_t stride_u32 = (static_cast<std::size_t>(l_N) * 9u) >> 2;
        const uint32_t sh_b = static_cast<uint32_t>((col_b & 3u) << 3);
        const uint32_t *__restrict__ gp = reinterpret_cast<const uint32_t *>(rdWarpPtr(wt.g_pay)) + (col_b >> 2);
        const uint32_t *__restrict__ up = reinterpret_cast<const uint32_t *>(rdWarpPtr(wt.u_pay)) + (col_b >> 2);
        const uint8_t  *__restrict__ gs = reinterpret_cast<const uint8_t *>(rdWarpPtr(wt.g_sc)) + col;
        const uint8_t  *__restrict__ us = reinterpret_cast<const uint8_t *>(rdWarpPtr(wt.u_sc)) + col;
        const uint16_t *__restrict__ gm = reinterpret_cast<const uint16_t *>(rdWarpPtr(wt.g_mn)) + col;
        const uint16_t *__restrict__ um = reinterpret_cast<const uint16_t *>(rdWarpPtr(wt.u_mn)) + col;
        const int8_t *__restrict__ A_codes = reinterpret_cast<const int8_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.A_codes)));
        const float *__restrict__ A_scales = reinterpret_cast<const float *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.A_scales)));
        const uint32_t *s_lut10 = reinterpret_cast<const uint32_t *>(sh.raw + 17664u);
        const uint32_t *s_sgn8  = reinterpret_cast<const uint32_t *>(sh.raw + 21760u);

        auto ld9 = [](const uint32_t *p, uint32_t &q0, uint32_t &q1, uint32_t &q2) __attribute__((always_inline)) {
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(q0) : "l"(p + 0));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(q1) : "l"(p + 1));
            asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(q2) : "l"(p + 2));
        };
        uint32_t g0, g1, g2, u0, u1, u2;
        ld9(gp, g0, g1, g2);
        ld9(up, u0, u1, u2);
        uint8_t cg0 = __ldg(gs), cu0 = __ldg(us);
        uint16_t gmh = 0u, umh = 0u, gmhn = 0u, umhn = 0u;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(gmh) : "l"(gm));
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(umh) : "l"(um));
        if (blocks > 8)
        {
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(gmhn) : "l"(gm + l_N));
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(umhn) : "l"(um + l_N));
        }
        float dg = __half2float(__ushort_as_half(gmh)) * 0.125f;
        float du = __half2float(__ushort_as_half(umh)) * 0.125f;

        float ag[kMaxR] = {};
        float au[kMaxR] = {};

#pragma unroll 1
        for (int blk = 0; blk < blocks; ++blk)
        {
            if (blk > 0 && (blk & 7) == 0)
            {
                dg = __half2float(__ushort_as_half(gmhn)) * 0.125f;
                du = __half2float(__ushort_as_half(umhn)) * 0.125f;
                const int nsb = (blk >> 3) + 1;
                if ((nsb << 3) < blocks)
                {
                    const std::size_t sb_off = static_cast<std::size_t>(nsb) * l_N;
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(gmhn) : "l"(gm + sb_off));
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(umhn) : "l"(um + sb_off));
                }
            }
            uint32_t ng0 = 0u, ng1 = 0u, ng2 = 0u, nu0 = 0u, nu1 = 0u, nu2 = 0u;
            uint8_t ncg = 0u, ncu = 0u;
            if (blk + 1 < blocks)
            {
                const std::size_t noff = static_cast<std::size_t>(blk + 1) * stride_u32;
                ld9(gp + noff, ng0, ng1, ng2);
                ld9(up + noff, nu0, nu1, nu2);
                const std::size_t soff = static_cast<std::size_t>(blk + 1) * l_N;
                ncg = __ldg(gs + soff);
                ncu = __ldg(us + soff);
            }
            int4 ca0{}, ca1{};
            float csa = 0.0f;
            if (M > 0)
            {
                const std::size_t roff = static_cast<std::size_t>(src_r[0]) * blocks + blk;
                const int4 *ap = reinterpret_cast<const int4 *>(A_codes + roff * 32u);
                ca0 = __ldg(ap + 0); ca1 = __ldg(ap + 1); csa = __ldg(A_scales + roff);
            }
            auto dec = [&](uint32_t q0, uint32_t q1, uint32_t q2, uint32_t out[8]) __attribute__((always_inline)) {
                const uint32_t b03 = __funnelshift_r(q0, q1, sh_b);
                const uint32_t b47 = __funnelshift_r(q1, q2, sh_b);
                const uint32_t b8  = (q2 >> sh_b) & 0xffu;
                const uint32_t ex  = b47 & 0xffu;
                const uint32_t sg[4] = { (b47 >> 8) & 0xffu, (b47 >> 16) & 0xffu, b47 >> 24, b8 };
#pragma unroll
                for (int sub = 0; sub < 4; ++sub)
                {
                    const uint32_t idx = ((b03 >> (sub * 8)) & 0xffu) | (((ex >> (2 * sub)) & 3u) << 8);
                    const uint32_t sel = s_lut10[idx] | s_sgn8[sg[sub]];
                    out[sub * 2 + 0] = __byte_perm(kPos, kNeg, sel);
                    out[sub * 2 + 1] = __byte_perm(kPos, kNeg, sel >> 16);
                }
            };
            uint32_t wg[8], wu[8];
            dec(g0, g1, g2, wg);
            dec(u0, u1, u2, wu);
            const int32_t og_lo = static_cast<int32_t>(((cg0 & 0xfu) << 1) | 1u);
            const int32_t og_hi = static_cast<int32_t>((((cg0 >> 4) & 0xfu) << 1) | 1u);
            const int32_t ou_lo = static_cast<int32_t>(((cu0 & 0xfu) << 1) | 1u);
            const int32_t ou_hi = static_cast<int32_t>((((cu0 >> 4) & 0xfu) << 1) | 1u);
#pragma unroll
            for (int r = 0; r < kMaxR; ++r)
            {
                if (r < M)
                {
                    int4 na0{}, na1{};
                    float nsa = 0.0f;
                    if (r + 1 < kMaxR && r + 1 < M)
                    {
                        const std::size_t roff = static_cast<std::size_t>(src_r[r + 1]) * blocks + blk;
                        const int4 *ap = reinterpret_cast<const int4 *>(A_codes + roff * 32u);
                        na0 = __ldg(ap + 0); na1 = __ldg(ap + 1); nsa = __ldg(A_scales + roff);
                    }
                    int32_t dgl = 0, dgh = 0, dul = 0, duh = 0;
                    dgl = __dp4a(ca0.x, static_cast<int>(wg[0]), dgl); dul = __dp4a(ca0.x, static_cast<int>(wu[0]), dul);
                    dgl = __dp4a(ca0.y, static_cast<int>(wg[1]), dgl); dul = __dp4a(ca0.y, static_cast<int>(wu[1]), dul);
                    dgl = __dp4a(ca0.z, static_cast<int>(wg[2]), dgl); dul = __dp4a(ca0.z, static_cast<int>(wu[2]), dul);
                    dgl = __dp4a(ca0.w, static_cast<int>(wg[3]), dgl); dul = __dp4a(ca0.w, static_cast<int>(wu[3]), dul);
                    dgh = __dp4a(ca1.x, static_cast<int>(wg[4]), dgh); duh = __dp4a(ca1.x, static_cast<int>(wu[4]), duh);
                    dgh = __dp4a(ca1.y, static_cast<int>(wg[5]), dgh); duh = __dp4a(ca1.y, static_cast<int>(wu[5]), duh);
                    dgh = __dp4a(ca1.z, static_cast<int>(wg[6]), dgh); duh = __dp4a(ca1.z, static_cast<int>(wu[6]), duh);
                    dgh = __dp4a(ca1.w, static_cast<int>(wg[7]), dgh); duh = __dp4a(ca1.w, static_cast<int>(wu[7]), duh);
                    ag[r] = device_fp32_contract::add(ag[r], device_native_quantised_contract::singleScaleBlock(dgl * og_lo + dgh * og_hi, dg, csa));
                    au[r] = device_fp32_contract::add(au[r], device_native_quantised_contract::singleScaleBlock(dul * ou_lo + duh * ou_hi, du, csa));
                    ca0 = na0; ca1 = na1; csa = nsa;
                }
            }
            g0 = ng0; g1 = ng1; g2 = ng2; u0 = nu0; u1 = nu1; u2 = nu2;
            cg0 = ncg; cu0 = ncu;
        }

        auto *sw_c = reinterpret_cast<int8_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.sw_c)));
        auto *sw_s = reinterpret_cast<float *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.sw_s)));
        auto *sw_sums = reinterpret_cast<int16_t *>(rdWarpPtr(reinterpret_cast<const void *const volatile &>(wt.sw_sums)));
        const bool vc = (col0 + lane < l_N);
#pragma unroll 1
        for (int r = 0; r < M; ++r)
        {
            const float gv = (r == 0) ? ag[0] : ((r == 1) ? ag[1] : ((r == 2) ? ag[2] : ag[3]));
            const float uv = (r == 0) ? au[0] : ((r == 1) ? au[1] : ((r == 2) ? au[2] : au[3]));
            const float yv = vc ? ((gv / (1.0f + expf(-gv))) * uv) : 0.0f;
            const std::size_t q_blk = static_cast<std::size_t>(r) * strips_per_exp + strip;
            quantizeWarp32BlockQ8<true>(
                yv, sw_c + q_blk * 32u, sw_s + q_blk,
                sw_sums ? (sw_sums + q_blk * 4u) : nullptr,
                static_cast<unsigned>(lane), false);
        }
#endif
    }

    /**
     * @brief Wave 5 Roofline Shared Gate+Up+SwiGLU-Q8 for `Q8_0 (19)` at `M >= 256` (`BM=64, BN=32, BK=64`).
     *
     * Uses `PrefillMoeShared::raw` (`17,920 B <= 23,040 B`, zero extra SMEM bytes for `HCFFN`), cutting weight
     * traffic in half and doubling MMAs per barrier vs `BM32` (`42.98 -> 32.77 us/L` @ M=512, `-10.21 us/L`,
     * strict `0-ULP` `diffB=0`, `0B` spills).
     */
    template <bool kBreakTid = false>
    static __device__ __forceinline__ void persistentSharedGateUpSwiGLUQ8BM64(PrefillMoeShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda::prefill;
        auto get_tid = []() __attribute__((always_inline)) -> int {
            if constexpr (kBreakTid) { int t; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t)); return t; }
            else { return localTid(); }
        };
        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;

        // 2-stage BK=64 XOR-swizzled SMEM inside PrefillMoeShared::raw (17,920 B <= 23,040 B):
        //   s_a[2][2][64][8]  =  8,192 B (offset      0)
        //   s_bg[2][2][32][8] =  4,096 B (offset  8,192)
        //   s_bu[2][2][32][8] =  4,096 B (offset 12,288)
        //   s_sa[2][2][64]    =  1,024 B (offset 16,384)
        //   s_sg[2][2][32]    =    256 B (offset 17,408)
        //   s_su[2][2][32]    =    256 B (offset 17,664 -> end 17,920 B <= 23,040 B!)
        // Epilogue overlays s_gt[128][32] = 16,384 B at offset 0.
        auto *raw  = sh.raw;
        auto *s_a  = reinterpret_cast<int32_t  (*)[2][64][8]>(raw);
        auto *s_bg = reinterpret_cast<int32_t  (*)[2][32][8]>(raw + 8192u);
        auto *s_bu = reinterpret_cast<int32_t  (*)[2][32][8]>(raw + 12288u);
        auto *s_sa = reinterpret_cast<float    (*)[2][64]>(raw + 16384u);
        auto *s_sg = reinterpret_cast<uint16_t (*)[2][32]>(raw + 17408u);
        auto *s_su = reinterpret_cast<uint16_t (*)[2][32]>(raw + 17664u);
        auto *s_gt = reinterpret_cast<float    (*)[32]>(raw);

        if (localTid() == 0)
        {
            const int tn_c = (sh.args.w_n + 31) >> 5;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = ((sh.args.M + 63) >> 6) * tn_c;
            sh.loop_state[2] = tn_c;
        }
        __syncthreads();

        auto issue_2k = [&](int stg, int blk0) {
            const int l_tid = get_tid();
            const PrefillImmaArgs &a = sh.args;
            const int l_M = a.M, l_N = a.w_n, l_blocks = static_cast<int>(a.w_blocks_per_row);
            const int rb = sh.loop_state[3], cb = sh.loop_state[4];
            {
                const int r = l_tid >> 2, q = l_tid & 3, kk = q >> 1, h = q & 1;
                const int blk = blk0 + kk, gr = rb + r;
                const bool vr = (gr < l_M) && (blk < l_blocks);
                cp_async_cg_16_zfill_128(&s_a[stg][kk][r][((r & 1) ^ h) * 4],
                    vr ? (a.A_codes + (static_cast<std::size_t>(gr) * l_blocks + blk) * 32u + h * 16) : a.A_codes,
                    vr ? 16 : 0);
                if (h == 0)
                    cp_async_ca_4_zfill(&s_sa[stg][kk][r],
                        vr ? (a.A_scales + static_cast<std::size_t>(gr) * l_blocks + blk) : a.A_scales, vr ? 4 : 0);
            }
            if (l_tid < 128)
            {
                const int bkk = l_tid >> 6, rem = l_tid & 63, bc = rem >> 1, bh = rem & 1;
                const int gc = cb + bc, bblk = blk0 + bkk;
                const bool vc = (gc < l_N) && (bblk < l_blocks);
                cp_async_cg_16_zfill_128(&s_bg[stg][bkk][bc][((bc & 1) ^ bh) * 4],
                    vc ? (a.w_payload + (static_cast<std::size_t>(bblk) * l_N + gc) * 32u + bh * 16) : a.w_payload,
                    vc ? 16 : 0);
                cp_async_cg_16_zfill_128(&s_bu[stg][bkk][bc][((bc & 1) ^ bh) * 4],
                    vc ? (a.w2_payload + (static_cast<std::size_t>(bblk) * l_N + gc) * 32u + bh * 16) : a.w2_payload,
                    vc ? 16 : 0);
            }
            if (l_tid < 16)
            {
                const int skk = l_tid >> 3, sq = l_tid & 7, sm = sq >> 2, so = (sq & 3) * 8;
                const int sblk = blk0 + skk, gc_s = cb + so;
                const uint16_t *sp = static_cast<const uint16_t *>(sm ? a.w2_scales : a.w_scales);
                auto *dsc = sm ? s_su : s_sg;
                const bool sc_al = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(sp) & 15u) == 0u);
                if (sblk < l_blocks && sc_al && gc_s + 7 < l_N)
                {
                    cp_async_cg_16_zfill_128(&dsc[stg][skk][so], sp + static_cast<std::size_t>(sblk) * l_N + gc_s, 16);
                }
                else
                {
#pragma unroll 1
                    for (int j = 0; j < 8; ++j)
                        dsc[stg][skk][so + j] = (sblk < l_blocks && gc_s + j < l_N)
                            ? __ldg(sp + static_cast<std::size_t>(sblk) * l_N + gc_s + j) : uint16_t{0};
                }
            }
            cp_async_commit();
        };

#pragma unroll 1
        for (;;)
        {
            if (static_cast<volatile int *>(sh.loop_state)[0] >= static_cast<volatile int *>(sh.loop_state)[1])
                break;
            if (localTid() == 0)
            {
                const int ct = sh.loop_state[0];
                const int tn_c = sh.loop_state[2];
                const int tm = ct / tn_c, tn = ct - tm * tn_c;
                sh.loop_state[3] = tm * 64;
                sh.loop_state[4] = tn * 32;
                sh.loop_state[5] = static_cast<int>(sh.args.w_blocks_per_row);
            }
            __syncthreads();
            const int nb0 = static_cast<volatile int *>(sh.loop_state)[5];
            const int n_pairs = (nb0 + 1) >> 1;
            float ac0[2][4] = {}, ac1[2][4] = {};

#pragma unroll 1
            for (int step = 0; step <= n_pairs; ++step)
            {
                if (step < n_pairs)
                    issue_2k(step & 1, step << 1);
                if (step > 0)
                {
                    const int pi = step - 1;
                    const int cur = pi & 1;
                    const int blk0 = pi << 1;
                    const int nb = static_cast<volatile int *>(sh.loop_state)[5];
                    const int l_tid = get_tid();
                    const int warp = l_tid >> 5, lane = l_tid & 31;
                    const int wm  = warp >> 2;
                    const int mat = (warp >> 1) & 1;
                    const int wn  = warp & 1;
                    const int r0 = wm * 32 + (lane >> 2);
                    const int r1 = r0 + 8;
                    const int c0 = wn * 16 + (lane & 3) * 2;
                    const int row_ld = wm * 32 + (lane & 15);
                    const int swz_a = ((row_ld & 1) ^ (lane >> 4)) * 4;
                    const int col_ld_off = lane & 7;
                    const int bhalf_ld = (lane >> 3) & 1;
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk)
                    {
                        if (kk == 0 || blk0 + 1 < nb)
                        {
                            uint32_t af0[4], af1[4], bf0[2], bf1[2];
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][row_ld][swz_a]))));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][row_ld + 16][swz_a]))));
                            auto *sb_cur = mat ? s_bu[cur][kk] : s_bg[cur][kk];
                            const uint16_t *sc_cur = mat ? s_su[cur][kk] : s_sg[cur][kk];
                            const int bc0 = wn * 16 + col_ld_off;
                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                : "=r"(bf0[0]), "=r"(bf0[1])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sb_cur[bc0][((bc0 & 1) ^ bhalf_ld) * 4]))));
                            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                                : "=r"(bf1[0]), "=r"(bf1[1])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&sb_cur[bc0 + 8][(((bc0 + 8) & 1) ^ bhalf_ld) * 4]))));
                            const uint32_t sp0 = *reinterpret_cast<const uint32_t *>(&sc_cur[c0]);
                            const uint32_t sp1 = *reinterpret_cast<const uint32_t *>(&sc_cur[c0 + 8]);
                            const float2 ws0 = __half22float2(*reinterpret_cast<const __half2 *>(&sp0));
                            const float2 ws1 = __half22float2(*reinterpret_cast<const __half2 *>(&sp1));
                            const float sa00 = s_sa[cur][kk][r0],      sa01 = s_sa[cur][kk][r1];
                            const float sa10 = s_sa[cur][kk][r0 + 16], sa11 = s_sa[cur][kk][r1 + 16];
                            int32_t d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
                            int32_t d2[4] = {0, 0, 0, 0}, d3[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(d0, af0, bf0);
                            mma_m16n8k32_s8(d1, af0, bf1);
                            mma_m16n8k32_s8(d2, af1, bf0);
                            mma_m16n8k32_s8(d3, af1, bf1);
                            ac0[0][0] = device_fp32_contract::add(ac0[0][0], device_native_quantised_contract::singleScaleBlock(d0[0], ws0.x, sa00));
                            ac0[0][1] = device_fp32_contract::add(ac0[0][1], device_native_quantised_contract::singleScaleBlock(d0[1], ws0.y, sa00));
                            ac0[0][2] = device_fp32_contract::add(ac0[0][2], device_native_quantised_contract::singleScaleBlock(d0[2], ws0.x, sa01));
                            ac0[0][3] = device_fp32_contract::add(ac0[0][3], device_native_quantised_contract::singleScaleBlock(d0[3], ws0.y, sa01));
                            ac0[1][0] = device_fp32_contract::add(ac0[1][0], device_native_quantised_contract::singleScaleBlock(d1[0], ws1.x, sa00));
                            ac0[1][1] = device_fp32_contract::add(ac0[1][1], device_native_quantised_contract::singleScaleBlock(d1[1], ws1.y, sa00));
                            ac0[1][2] = device_fp32_contract::add(ac0[1][2], device_native_quantised_contract::singleScaleBlock(d1[2], ws1.x, sa01));
                            ac0[1][3] = device_fp32_contract::add(ac0[1][3], device_native_quantised_contract::singleScaleBlock(d1[3], ws1.y, sa01));
                            ac1[0][0] = device_fp32_contract::add(ac1[0][0], device_native_quantised_contract::singleScaleBlock(d2[0], ws0.x, sa10));
                            ac1[0][1] = device_fp32_contract::add(ac1[0][1], device_native_quantised_contract::singleScaleBlock(d2[1], ws0.y, sa10));
                            ac1[0][2] = device_fp32_contract::add(ac1[0][2], device_native_quantised_contract::singleScaleBlock(d2[2], ws0.x, sa11));
                            ac1[0][3] = device_fp32_contract::add(ac1[0][3], device_native_quantised_contract::singleScaleBlock(d2[3], ws0.y, sa11));
                            ac1[1][0] = device_fp32_contract::add(ac1[1][0], device_native_quantised_contract::singleScaleBlock(d3[0], ws1.x, sa10));
                            ac1[1][1] = device_fp32_contract::add(ac1[1][1], device_native_quantised_contract::singleScaleBlock(d3[1], ws1.y, sa10));
                            ac1[1][2] = device_fp32_contract::add(ac1[1][2], device_native_quantised_contract::singleScaleBlock(d3[2], ws1.x, sa11));
                            ac1[1][3] = device_fp32_contract::add(ac1[1][3], device_native_quantised_contract::singleScaleBlock(d3[3], ws1.y, sa11));
                        }
                    }
                }
                if (step < n_pairs)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
            __syncthreads();
            {
                const int l_tid = get_tid();
                const int warp = l_tid >> 5, lane = l_tid & 31;
                const int wm  = warp >> 2;
                const int mat = (warp >> 1) & 1;
                const int wn  = warp & 1;
                const int r0 = wm * 32 + (lane >> 2);
                const int c0 = wn * 16 + (lane & 3) * 2;
                const int m_off = mat * 64;
#pragma unroll 1
                for (int half = 0; half < 2; ++half)
                {
                    const int r_base = half * 16 + r0;
                    s_gt[m_off + r_base][c0]          = (half == 0) ? ac0[0][0] : ac1[0][0];
                    s_gt[m_off + r_base][c0 + 1]      = (half == 0) ? ac0[0][1] : ac1[0][1];
                    s_gt[m_off + r_base + 8][c0]      = (half == 0) ? ac0[0][2] : ac1[0][2];
                    s_gt[m_off + r_base + 8][c0 + 1]  = (half == 0) ? ac0[0][3] : ac1[0][3];
                    s_gt[m_off + r_base][c0 + 8]      = (half == 0) ? ac0[1][0] : ac1[1][0];
                    s_gt[m_off + r_base][c0 + 9]      = (half == 0) ? ac0[1][1] : ac1[1][1];
                    s_gt[m_off + r_base + 8][c0 + 8]  = (half == 0) ? ac0[1][2] : ac1[1][2];
                    s_gt[m_off + r_base + 8][c0 + 9]  = (half == 0) ? ac0[1][3] : ac1[1][3];
                }
            }
            __syncthreads();
            {
                const int l_tid = get_tid();
                const int warp = l_tid >> 5, lane = l_tid & 31;
                const int l_M = sh.args.M, l_N = sh.args.w_n;
                const int rb = sh.loop_state[3], cb = sh.loop_state[4];
                const int blocks_n = l_N >> 5;
                const int b_base = cb >> 5;
                int8_t *dst_c = sh.args.ep_q8_codes;
                float *dst_s = sh.args.ep_ptr0;
                int16_t *dst_sm = sh.args.ep_q8_sums;
                if (b_base < blocks_n)
                {
#pragma unroll 1
                    for (int r = warp; r < 64; r += 8)
                    {
                        const int gr = rb + r;
                        if (gr < l_M)
                        {
                            const float gv = s_gt[r][lane];
                            const float uv = s_gt[64 + r][lane];
                            const float yv = (cb + lane < l_N) ? ((gv / (1.0f + expf(-gv))) * uv) : 0.0f;
                            const std::size_t q_blk = static_cast<std::size_t>(gr) * blocks_n + b_base;
                            quantizeWarp32BlockQ8<true>(
                                yv,
                                dst_c + q_blk * 32u,
                                dst_s + q_blk,
                                dst_sm ? (dst_sm + q_blk * 4u) : nullptr,
                                static_cast<unsigned>(lane),
                                false);
                        }
                    }
                }
            }
            if (localTid() == 0)
                sh.loop_state[0] = sh.loop_state[0] + sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }
} // namespace llaminar2::cuda::retained_prefill
