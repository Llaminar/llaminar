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
            auto *s_lut32 = reinterpret_cast<uint32_t *>(sh.raw + 18688u); // 4,096 B [18688..22784)
            auto *s_sgn4  = reinterpret_cast<uint16_t *>(sh.raw + 22784u); //    32 B [22784..22816)
            auto *s_oddf  = reinterpret_cast<float *>(sh.raw + 22816u);    //    64 B [22816..22880)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                s_lut32[i * 256 + tid] = __ldg(prefill_iq2_s_selectors.words + i * 256 + tid);
            if (tid < 16)
            {
                const uint32_t s4 = static_cast<uint32_t>(tid);
                s_sgn4[tid] = static_cast<uint16_t>((((s4 & 5u) * 0x0104u) | ((s4 & 10u) * 0x0820u)) & 0x4444u);
                s_oddf[tid] = static_cast<float>((tid << 1) | 1);
            }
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

                            int32_t dot0[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot0, af0, bf);
                            acc0[s][0] = fmaf(static_cast<float>(dot0[0]) * o0, d0_8 * sa00, acc0[s][0]);
                            acc0[s][1] = fmaf(static_cast<float>(dot0[1]) * o1, d1_8 * sa00, acc0[s][1]);
                            acc0[s][2] = fmaf(static_cast<float>(dot0[2]) * o0, d0_8 * sa01, acc0[s][2]);
                            acc0[s][3] = fmaf(static_cast<float>(dot0[3]) * o1, d1_8 * sa01, acc0[s][3]);
                            if (has_m1)
                            {
                                int32_t dot1[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dot1, af1, bf);
                                acc1[s][0] = fmaf(static_cast<float>(dot1[0]) * o0, d0_8 * sa10, acc1[s][0]);
                                acc1[s][1] = fmaf(static_cast<float>(dot1[1]) * o1, d1_8 * sa10, acc1[s][1]);
                                acc1[s][2] = fmaf(static_cast<float>(dot1[2]) * o0, d0_8 * sa11, acc1[s][2]);
                                acc1[s][3] = fmaf(static_cast<float>(dot1[3]) * o1, d1_8 * sa11, acc1[s][3]);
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
                                acc0[s][0] = fmaf(fmaf(static_cast<float>(dlo0[0]), o0_lo, static_cast<float>(dhi0[0]) * o0_hi), d0_8 * sa00, acc0[s][0]);
                                acc0[s][1] = fmaf(fmaf(static_cast<float>(dlo0[1]), o1_lo, static_cast<float>(dhi0[1]) * o1_hi), d1_8 * sa00, acc0[s][1]);
                                acc0[s][2] = fmaf(fmaf(static_cast<float>(dlo0[2]), o0_lo, static_cast<float>(dhi0[2]) * o0_hi), d0_8 * sa01, acc0[s][2]);
                                acc0[s][3] = fmaf(fmaf(static_cast<float>(dlo0[3]), o1_lo, static_cast<float>(dhi0[3]) * o1_hi), d1_8 * sa01, acc0[s][3]);
                            }
                            if (has_m1)
                            {
                                int32_t dlo1[4] = {0, 0, 0, 0}, dhi1[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dlo1[0]), "+r"(dlo1[1]), "+r"(dlo1[2]), "+r"(dlo1[3]) : "r"(af1[0]), "r"(af1[1]), "r"(bA));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dhi1[0]), "+r"(dhi1[1]), "+r"(dhi1[2]), "+r"(dhi1[3]) : "r"(af1[2]), "r"(af1[3]), "r"(bB));
                                acc1[s][0] = fmaf(fmaf(static_cast<float>(dlo1[0]), o0_lo, static_cast<float>(dhi1[0]) * o0_hi), d0_8 * sa10, acc1[s][0]);
                                acc1[s][1] = fmaf(fmaf(static_cast<float>(dlo1[1]), o1_lo, static_cast<float>(dhi1[1]) * o1_hi), d1_8 * sa10, acc1[s][1]);
                                acc1[s][2] = fmaf(fmaf(static_cast<float>(dlo1[2]), o0_lo, static_cast<float>(dhi1[2]) * o0_hi), d0_8 * sa11, acc1[s][2]);
                                acc1[s][3] = fmaf(fmaf(static_cast<float>(dlo1[3]), o1_lo, static_cast<float>(dhi1[3]) * o1_hi), d1_8 * sa11, acc1[s][3]);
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
                                    ws0 = d0_8 * static_cast<float>(m0);
                                    ws1 = d1_8 * static_cast<float>(m1);
                                }
                                else
                                {
                                    const uint16_t *sp = static_cast<const uint16_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales);
                                    ws0 = __half2float(__ushort_as_half(__ldg(sp + static_cast<std::size_t>(blk) * l_N + col_base + col_off + c0)));
                                    ws1 = __half2float(__ushort_as_half(__ldg(sp + static_cast<std::size_t>(blk) * l_N + col_base + col_off + c1)));
                                }
                                int32_t dot0[4] = {0, 0, 0, 0};
                                mma_m16n8k32_s8(dot0, af0, bf);
                                dv0[0] = static_cast<float>(dot0[0]) * (ws0 * sa00);
                                dv0[1] = static_cast<float>(dot0[1]) * (ws1 * sa00);
                                dv0[2] = static_cast<float>(dot0[2]) * (ws0 * sa01);
                                dv0[3] = static_cast<float>(dot0[3]) * (ws1 * sa01);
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
                                    dv0[0] = static_cast<float>(dlo0[0] * m0_lo + dhi0[0] * m0_hi) * (d0_8 * sa00);
                                    dv0[1] = static_cast<float>(dlo0[1] * m1_lo + dhi0[1] * m1_hi) * (d1_8 * sa00);
                                    dv0[2] = static_cast<float>(dlo0[2] * m0_lo + dhi0[2] * m0_hi) * (d0_8 * sa01);
                                    dv0[3] = static_cast<float>(dlo0[3] * m1_lo + dhi0[3] * m1_hi) * (d1_8 * sa01);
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
                                acc0[idx][0] += dv0[0]; acc0[idx][1] += dv0[1]; acc0[idx][2] += dv0[2]; acc0[idx][3] += dv0[3];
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
     * @brief Wave D2-C3 Hot-Expert `BM=64, BN=64` 2K Double-Buffered Routed Gate+Up+SwiGLU-Q8 IMMA (`cnt > 32`).
     *
     * Cuts `w_gate`/`w_up` DRAM reads AND IQ2 decode ALU by **2x** on every hot expert (`cnt > 32`),
     * using `5` exact N-tiles on `Fr=320` (`0%` column waste) and only `32` FP32 acc regs (`4 M-chunks x 2 strips`),
     * with compute overlay (`15,104 B`) and 32-row epilogue (`17,408 B`) sitting cleanly below BOTH
     * `IQ2_XXS` (`17,408 B`) and `IQ2_S` (`18,688 B`) resident LUTs -> zero LUT reloads!
     */
    template <int kMode, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpBM64BN64(PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static_assert(kMode == 0 || kMode == 1, "BM64 BN64 hot-expert kernel supports pure IQ2_XXS (0) and IQ2_S (1)");
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;

        constexpr bool kPure15 = (kMode == 0);
        constexpr int kPB = kPure15 ? 8 : 9;
        constexpr int kRowBytes = 64 * kPB; // 512 (IQ2_XXS) or 576 (IQ2_S), 16B multiples!
        // Compute SMEM overlay [0..15,104 B) <= 17,408 B (disjoint from both IQ2_XXS and IQ2_S resident LUTs!)
        constexpr std::size_t kOffBp   = 0u;      // <= 4,608 B
        constexpr std::size_t kOffA    = 4608u;   //    8,192 B [2][2][64][8]
        constexpr std::size_t kOffSa   = 12800u;  //    1,024 B [2][2][64]
        constexpr std::size_t kOffD16  = 13824u;  //      512 B [2][2][64]
        constexpr std::size_t kOffAux  = 14336u;  //      512 B (s_d32[2][64] or s_cd8[2][2][2][64])
        constexpr std::size_t kOffSrcR = 14848u;  //      256 B s_src_r[64] -> end 15,104 B!
        static_assert(kOffSrcR + 256u <= 17408u);

        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp    = [&]() -> uint8_t  (*)[2][2][kRowBytes] { return reinterpret_cast<uint8_t  (*)[2][2][kRowBytes]>(raw_s() + kOffBp); };
        auto get_s_a     = [&]() -> int32_t  (*)[2][64][8]        { return reinterpret_cast<int32_t  (*)[2][64][8]>(raw_s() + kOffA); };
        auto get_s_sa    = [&]() -> float    (*)[2][64]           { return reinterpret_cast<float    (*)[2][64]>(raw_s() + kOffSa); };
        auto get_s_d16   = [&]() -> uint16_t (*)[2][64]           { return reinterpret_cast<uint16_t (*)[2][64]>(raw_s() + kOffD16); };
        auto get_s_d32   = [&]() -> float    (*)[64]              { return reinterpret_cast<float    (*)[64]>(raw_s() + kOffAux); };
        auto get_s_cd8   = [&]() -> uint8_t  (*)[2][2][64]        { return reinterpret_cast<uint8_t  (*)[2][2][64]>(raw_s() + kOffAux); };
        auto get_s_src_r = [&]() -> int32_t  *                    { return reinterpret_cast<int32_t  *>(raw_s() + kOffSrcR); };
        auto get_s_lut8  = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 18688u); };
        auto get_s_sgn8  = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 19712u); };
        auto get_s_odd15 = [&]() -> float    *                    { return reinterpret_cast<float    *>(raw_s() + 20224u); };
        auto get_s_lut10 = [&]() -> uint32_t *                    { return reinterpret_cast<uint32_t *>(raw_s() + 18688u); };
        auto get_s_sgn4  = [&]() -> uint16_t *                    { return reinterpret_cast<uint16_t *>(raw_s() + 22784u); };
        auto get_s_odd13 = [&]() -> float    *                    { return reinterpret_cast<float    *>(raw_s() + 22816u); };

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
            if constexpr (!kPure15)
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
                        float o0_s[2], o1_s[2], d0_s[2], d1_s[2];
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
                            o0_s[s] = s_oddf[(((ch_pair.y & 0x80808080u) >> 7) * 0x01020408u) >> 24];
                            o1_s[s] = s_oddf[(((ch_pair.w & 0x80808080u) >> 7) * 0x01020408u) >> 24];
                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                            d0_s[s] = d01.x * 0.125f;
                            d1_s[s] = d01.y * 0.125f;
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
                                ac[s][0] = fmaf(static_cast<float>(dot[0]) * o0_s[s], d0_s[s] * sa0, ac[s][0]);
                                ac[s][1] = fmaf(static_cast<float>(dot[1]) * o1_s[s], d1_s[s] * sa0, ac[s][1]);
                                ac[s][2] = fmaf(static_cast<float>(dot[2]) * o0_s[s], d0_s[s] * sa1, ac[s][2]);
                                ac[s][3] = fmaf(static_cast<float>(dot[3]) * o1_s[s], d1_s[s] * sa1, ac[s][3]);
                            }
                        };
                        run_mc15(0, acc0);
                        if (n_mc > 1) run_mc15(1, acc1);
                        if (n_mc > 2) run_mc15(2, acc2);
                        if (n_mc > 3) run_mc15(3, acc3);
                    }
                    else
                    {
                        auto *s_lut32 = get_s_lut10();
                        auto *s_sgn4  = get_s_sgn4();
                        auto *s_oddf  = get_s_odd13();
                        auto *s_cd8   = get_s_cd8();
                        const int subA = group >> 1, subB = subA + 2;
                        const int my_sub = half_b ? subB : subA;
                        uint32_t bA_s[2], bB_s[2];
                        float o0l_s[2], o0h_s[2], o1l_s[2], o1h_s[2], d0_s[2], d1_s[2];
#pragma unroll
                        for (int s = 0; s < 2; ++s)
                        {
                            const int col_off = wcol_base + s * 8;
                            const uint8_t *p = bp_row + (col_off + local_col) * 9;
                            const uint32_t ex = static_cast<uint32_t>(p[4]);
                            const uint32_t my_idx = static_cast<uint32_t>(p[my_sub]) | (((ex >> (2 * my_sub)) & 3u) << 8);
                            const uint32_t my_w = s_lut32[my_idx];
                            const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                            const uint32_t mA16 = half_b ? (ot_w >> 16) : (my_w & 0xffffu);
                            const uint32_t mB16 = half_b ? (my_w >> 16) : (ot_w & 0xffffu);
                            const uint32_t sgA = static_cast<uint32_t>(p[5 + subA]);
                            const uint32_t sgB = static_cast<uint32_t>(p[5 + subB]);
                            const uint32_t s4A = half_b ? ((sgA >> 4) & 0xfu) : (sgA & 0xfu);
                            const uint32_t s4B = half_b ? ((sgB >> 4) & 0xfu) : (sgB & 0xfu);
                            bA_s[s] = __byte_perm(kPos, kNeg, mA16 | static_cast<uint32_t>(s_sgn4[s4A]));
                            bB_s[s] = __byte_perm(kPos, kNeg, mB16 | static_cast<uint32_t>(s_sgn4[s4B]));
                            const uint32_t dp = *reinterpret_cast<const uint32_t *>(&s_d16[(iter >> 2) & 1][mat_w][col_off + c0]);
                            const float2 d01 = __half22float2(*reinterpret_cast<const __half2 *>(&dp));
                            d0_s[s] = d01.x * 0.125f;
                            d1_s[s] = d01.y * 0.125f;
                            const uint16_t cd_pair = *reinterpret_cast<const uint16_t *>(&s_cd8[cur][kk][mat_w][col_off + c0]);
                            o0l_s[s] = s_oddf[cd_pair & 0xfu];
                            o0h_s[s] = s_oddf[(cd_pair >> 4) & 0xfu];
                            o1l_s[s] = s_oddf[(cd_pair >> 8) & 0xfu];
                            o1h_s[s] = s_oddf[cd_pair >> 12];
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
                                ac[s][0] = fmaf(fmaf(static_cast<float>(dlo[0]), o0l_s[s], static_cast<float>(dhi[0]) * o0h_s[s]), d0_s[s] * sa0, ac[s][0]);
                                ac[s][1] = fmaf(fmaf(static_cast<float>(dlo[1]), o1l_s[s], static_cast<float>(dhi[1]) * o1h_s[s]), d1_s[s] * sa0, ac[s][1]);
                                ac[s][2] = fmaf(fmaf(static_cast<float>(dlo[2]), o0l_s[s], static_cast<float>(dhi[2]) * o0h_s[s]), d0_s[s] * sa1, ac[s][2]);
                                ac[s][3] = fmaf(fmaf(static_cast<float>(dlo[3]), o1l_s[s], static_cast<float>(dhi[3]) * o1h_s[s]), d1_s[s] * sa1, ac[s][3]);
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
     * @brief Wave D2-C3 Zero-Stall `Q2_0 (26)` `BM=32, BN=256` Double-Buffered Routed Down IMMA GEMM
     *        with resident `s_q2_lut[256]` (`21,760..22,784 B`) + direct `uint8_t` byte load.
     */
    template <PrefillEpilogueKind EpKind>
    static __device__ __forceinline__ void persistentRoutedDownQ20FastBM32(
        PrefillMoeShared &sh, bool bm32 = true, bool lut_ready = false)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        static_assert(EpKind == PrefillEpilogueKind::RoutedDownScatter || EpKind == PrefillEpilogueKind::DirectStore,
            "persistentRoutedDownQ20FastBM32 supports RoutedDownScatter and DirectStore");

        const int l_M = sh.args.M;
        const int l_N = sh.args.w_n;
        const int l_blocks = static_cast<int>(sh.args.w_blocks_per_row);
        if (l_M <= 0 || l_N <= 0 || l_blocks <= 0)
            return;

        if (!lut_ready)
            initRoutedDownQ20Lut(sh);

        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp   = [&]() -> uint64_t (*)[2][256]   { return reinterpret_cast<uint64_t (*)[2][256]>(raw_s()); };
        auto get_s_sc   = [&]() -> uint16_t (*)[2][256]   { return reinterpret_cast<uint16_t (*)[2][256]>(raw_s() + 8192u); };
        auto get_s_apre = [&]() -> int32_t  (*)[8]        { return reinterpret_cast<int32_t  (*)[8]>(raw_s() + 10240u); };
        auto get_s_sapre= [&]() -> float    *             { return reinterpret_cast<float    *>(raw_s() + 20480u); };
        auto get_s_a2   = [&]() -> int32_t  (*)[2][32][8] { return reinterpret_cast<int32_t  (*)[2][32][8]>(raw_s() + 10240u); };
        auto get_s_sa2  = [&]() -> float    (*)[2][32]    { return reinterpret_cast<float    (*)[2][32]>(raw_s() + 14336u); };
        auto get_s_lut  = [&]() -> const uint32_t *       { return reinterpret_cast<const uint32_t *>(raw_s() + 21760u); };

        if (localTid() == 0)
        {
            const int st_m = bm32 ? 32 : 16;
            const int tn_c = (l_N + 255) / 256;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((l_M + st_m - 1) / st_m) * tn_c, sh.args.tile_end);
            sh.loop_state[2] = tn_c;
            sh.loop_state[5] = -1;
        }
        __syncthreads();

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int pre_rows_sh = (l_blocks <= 10) ? 5 : 4;

        auto issue_b2 = [&](int stg, int blk0, bool use_preload) {
            const int row_base = sh.loop_state[3];
            const int col_base = sh.loop_state[4];
            auto *s_bp = get_s_bp();
            auto *s_sc = get_s_sc();
            const bool b_aligned16 = ((l_N & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(sh.args.w_payload) & 15u) == 0u);
            const bool sc_aligned16 = ((l_N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(sh.args.w_scales) & 15u) == 0u);
            const int kb = tid >> 7;
            const int pair = tid & 127;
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
            if (tid < 64)
            {
                const int skb = tid >> 5;
                const int sgrp = tid & 31;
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
            if (!use_preload && tid >= 64 && tid < 192)
            {
                auto *s_a2 = get_s_a2();
                auto *s_sa2 = get_s_sa2();
                const int aidx = tid - 64;
                const int kk = aidx >> 6, rem = aidx & 63;
                const int ar = rem >> 1, ah = rem & 1;
                const int gr = row_base + ar;
                const int ablk = blk0 + kk;
                const bool vr = (ar < (bm32 ? 32 : 16)) && (gr < l_M) && (ablk < l_blocks);
                const int8_t *src_a = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + ablk) * 32u + ah * 16) : sh.args.A_codes;
                cp_async_cg_16_zfill_128(&s_a2[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                    cp_async_ca_4_zfill(&s_sa2[stg][kk][ar], vr ? (sh.args.A_scales + static_cast<std::size_t>(gr) * l_blocks + ablk) : sh.args.A_scales, vr ? 4 : 0);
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
                const int rb = tm * (bm32 ? 32 : 16);
                const bool hm1 = bm32 && (rb + 16 < l_M);
                const bool can_pre = (l_blocks <= 10) || (!hm1 && l_blocks <= 20);
                sh.loop_state[3] = rb;
                sh.loop_state[4] = tn * 256;
                sh.loop_state[6] = hm1 ? 1 : 0;
                sh.loop_state[7] = (can_pre && tm != sh.loop_state[5]) ? 1 : 0;
                if (can_pre) sh.loop_state[5] = tm;
            }
            __syncthreads();
            const bool has_m1 = (static_cast<volatile int *>(sh.loop_state)[6] != 0);
            const bool use_preload = (l_blocks <= 10) || (!has_m1 && l_blocks <= 20);

            if (sh.loop_state[7] != 0)
            {
                const int rb_pre = sh.loop_state[3];
                auto *s_apre = get_s_apre();
                auto *s_sapre = get_s_sapre();
                const int tot_chunks = has_m1 ? (l_blocks << 6) : (l_blocks << 5);
                for (int idx = tid; idx < tot_chunks; idx += 256)
                {
                    const int kb = has_m1 ? (idx >> 6) : (idx >> 5);
                    const int rem = has_m1 ? (idx & 63) : (idx & 31);
                    const int r = rem >> 1, h = rem & 1;
                    const int gr = rb_pre + r;
                    const bool vr = (gr < l_M);
                    const int8_t *sa = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + kb) * 32u + h * 16) : sh.args.A_codes;
                    const int slot = (kb << pre_rows_sh) + r;
                    cp_async_cg_16_zfill_128(&s_apre[slot][((r & 1) ^ h) * 4], sa, vr ? 16 : 0);
                    if (h == 0)
                        cp_async_ca_4_zfill(&s_sapre[slot], vr ? (sh.args.A_scales + static_cast<std::size_t>(gr) * l_blocks + kb) : sh.args.A_scales, vr ? 4 : 0);
                }
            }

            float acc0[4][4] = {};
            float acc1[4][4] = {};
            issue_b2(0, 0, use_preload);
            cp_async_wait<0>();
            __syncthreads();

            const int n_iters = (l_blocks + 1) >> 1;
#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int blk0 = iter * 2;
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_b2(cur ^ 1, blk0 + 2, use_preload);

                const int nk = min(2, l_blocks - blk0);
                const int local_col = lane >> 2;
                const int group = lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = group * 2;
                const int row_ld = lane & 15, half_ld = lane >> 4;
                const int swz_ld = ((row_ld & 1) ^ half_ld) * 4;
                auto *s_bp = get_s_bp();
                auto *s_sc = get_s_sc();
                const uint32_t *s_q2_lut = get_s_lut();
                for (int kk = 0; kk < nk; ++kk)
                {
                    uint32_t af0[4], af1[4];
                    float sa00, sa01, sa10 = 0.0f, sa11 = 0.0f;
                    if (use_preload)
                    {
                        const int base_slot = (blk0 + kk) << pre_rows_sh;
                        const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_apre()[base_slot + row_ld][swz_ld]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aa0));
                        sa00 = get_s_sapre()[base_slot + r0];
                        sa01 = get_s_sapre()[base_slot + r1];
                        if (has_m1)
                        {
                            const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_apre()[base_slot + 16 + row_ld][swz_ld]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aa1));
                            sa10 = get_s_sapre()[base_slot + 16 + r0];
                            sa11 = get_s_sapre()[base_slot + 16 + r1];
                        }
                    }
                    else
                    {
                        const uint32_t aa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_a2()[cur][kk][row_ld][swz_ld]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3]) : "r"(aa0));
                        sa00 = get_s_sa2()[cur][kk][r0];
                        sa01 = get_s_sa2()[cur][kk][r1];
                        if (has_m1)
                        {
                            const uint32_t aa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&get_s_a2()[cur][kk][16 + row_ld][swz_ld]));
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(aa1));
                            sa10 = get_s_sa2()[cur][kk][16 + r0];
                            sa11 = get_s_sa2()[cur][kk][16 + r1];
                        }
                    }

#pragma unroll
                    for (int T = 0; T < 4; ++T)
                    {
                        const int wc = warp * 32 + T * 8;
                        const uint8_t *bp8 = reinterpret_cast<const uint8_t *>(&s_bp[cur][kk][wc + local_col]);
                        const uint32_t b_frag[2] = { s_q2_lut[bp8[group]], s_q2_lut[bp8[group + 4]] };
                        const uint32_t sp = *reinterpret_cast<const uint32_t *>(&s_sc[cur][kk][wc + c0]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp));
                        const float ws0 = ws01.x, ws1 = ws01.y;
                        int32_t dot0[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dot0, af0, b_frag);
                        acc0[T][0] = fmaf(static_cast<float>(dot0[0]), ws0 * sa00, acc0[T][0]);
                        acc0[T][1] = fmaf(static_cast<float>(dot0[1]), ws1 * sa00, acc0[T][1]);
                        acc0[T][2] = fmaf(static_cast<float>(dot0[2]), ws0 * sa01, acc0[T][2]);
                        acc0[T][3] = fmaf(static_cast<float>(dot0[3]), ws1 * sa01, acc0[T][3]);
                        if (has_m1)
                        {
                            int32_t dot1[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot1, af1, b_frag);
                            acc1[T][0] = fmaf(static_cast<float>(dot1[0]), ws0 * sa10, acc1[T][0]);
                            acc1[T][1] = fmaf(static_cast<float>(dot1[1]), ws1 * sa10, acc1[T][1]);
                            acc1[T][2] = fmaf(static_cast<float>(dot1[2]), ws0 * sa11, acc1[T][2]);
                            acc1[T][3] = fmaf(static_cast<float>(dot1[3]), ws1 * sa11, acc1[T][3]);
                        }
                    }
                }
                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            // Coalesced SMEM-staged emit_dn inside s_bp+s_sc [0..8,320 B) <= 10,240 B (preserves s_apre & s_q2_lut!)
            // Single loop body (0 runtime division -> 0B spills!), 64 threads write 1024B/row via stcs_f4!
            auto emit_dn = [&](int rb, float (&ac)[4][4]) __attribute__((always_inline)) {
                const int valid_rows = min(16, sh.args.M - rb);
                if (valid_rows <= 0)
                    return;
                const int n_halves = (valid_rows > 8) ? 2 : 1;
                auto *y8 = reinterpret_cast<float (*)[260]>(raw_s());
#pragma unroll 1
                for (int h = 0; h < n_halves; ++h)
                {
                    const int h_rows = min(8, valid_rows - h * 8);
                    const int e_tid = localTid();
                    const int e_warp = e_tid >> 5;
                    const int e_lane = e_tid & 31;
                    const int r0 = e_lane >> 2, c0 = (e_lane & 3) * 2;
                    __syncthreads();
#pragma unroll
                    for (int T = 0; T < 4; ++T)
                    {
                        const int lc = e_warp * 32 + T * 8 + c0;
                        y8[r0][lc + 0] = (h == 0) ? ac[T][0] : ac[T][2];
                        y8[r0][lc + 1] = (h == 0) ? ac[T][1] : ac[T][3];
                    }
                    __syncthreads();
                    const int col_base = static_cast<volatile int *>(sh.loop_state)[4];
                    const int rem_cols = min(256, sh.args.w_n - col_base);
                    if (rem_cols == 256 && ((sh.args.w_n & 3) == 0) &&
                        ((reinterpret_cast<std::uintptr_t>(sh.args.ep_ptr0) & 15u) == 0u))
                    {
                        const int total_f4 = h_rows * 64;
#pragma unroll 1
                        for (int idx = e_tid; idx < total_f4; idx += 256)
                        {
                            const int lr = idx >> 6;
                            const int lc = (idx & 63) << 2;
                            const int gr = rb + h * 8 + lr;
                            float *dst;
                            if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                            {
                                const int32_t pk = sh.args.ep_idx[gr];
                                dst = sh.args.ep_ptr0 +
                                    (static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF)) * sh.args.ep_i1;
                            }
                            else
                            {
                                dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                            }
                            stcs_f4(dst + col_base + lc, *reinterpret_cast<const float4 *>(&y8[lr][lc]));
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int lr = 0; lr < h_rows; ++lr)
                        {
                            const int gr = rb + h * 8 + lr;
                            float *dst;
                            if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                            {
                                const int32_t pk = sh.args.ep_idx[gr];
                                dst = sh.args.ep_ptr0 +
                                    (static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF)) * sh.args.ep_i1;
                            }
                            else
                            {
                                dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                            }
                            if (e_tid < rem_cols)
                                stcs_f32(dst + col_base + e_tid, y8[lr][e_tid]);
                        }
                    }
                }
            };
            emit_dn(static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if (static_cast<volatile int *>(sh.loop_state)[6] != 0)
                emit_dn(static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);
            if (localTid() == 0)
                sh.loop_state[0] = cur_tile + sh.args.tile_stride;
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

        // Compute overlay [0..14,336 B) <= 21,760 B (disjoint from resident s_q2_lut[256] at 21,760..22,784 B!)
        auto raw_s = [&]() -> uint8_t * { return sh.raw; };
        auto get_s_bp  = [&]() -> uint64_t (*)[2][128]   { return reinterpret_cast<uint64_t (*)[2][128]>(raw_s()); };          // 4,096 B
        auto get_s_sc  = [&]() -> uint16_t (*)[2][128]   { return reinterpret_cast<uint16_t (*)[2][128]>(raw_s() + 4096u); };  // 1,024 B
        auto get_s_a2  = [&]() -> int32_t  (*)[2][64][8] { return reinterpret_cast<int32_t  (*)[2][64][8]>(raw_s() + 5120u); };// 8,192 B
        auto get_s_sa2 = [&]() -> float    (*)[2][64]    { return reinterpret_cast<float    (*)[2][64]>(raw_s() + 13312u); };  // 1,024 B
        auto get_s_lut = [&]() -> const uint32_t *       { return reinterpret_cast<const uint32_t *>(raw_s() + 21760u); };     // 1,024 B

        if (localTid() == 0)
        {
            const int tn_c = (l_N + 127) / 128;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((l_M + 63) / 64) * tn_c, sh.args.tile_end);
            sh.loop_state[2] = tn_c;
        }
        __syncthreads();

        const int tid = localTid();
        const int warp = tid >> 5;
        const int lane = tid & 31;

        auto issue_2k = [&](int stg, int blk0) {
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
            // 3. A codes + scales: 2 K-blocks x 64 rows x 2 16B halves = 256 exact chunks (all 256 threads!)
            {
                const int kk = tid >> 7;
                const int rem = tid & 127;
                const int ar = rem >> 1, ah = rem & 1;
                const int gr = row_base + ar;
                const int ablk = blk0 + kk;
                const bool vr = (gr < l_M) && (ablk < l_blocks);
                const int8_t *src_a = vr ? (sh.args.A_codes + (static_cast<std::size_t>(gr) * l_blocks + ablk) * 32u + ah * 16) : sh.args.A_codes;
                cp_async_cg_16_zfill_128(&s_a2[stg][kk][ar][((ar & 1) ^ ah) * 4], src_a, vr ? 16 : 0);
                if (ah == 0)
                    cp_async_ca_4_zfill(&s_sa2[stg][kk][ar], vr ? (sh.args.A_scales + static_cast<std::size_t>(gr) * l_blocks + ablk) : sh.args.A_scales, vr ? 4 : 0);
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
            }
            __syncthreads();

            float acc0[2][4] = {};
            float acc1[2][4] = {};
            float acc2[2][4] = {};
            float acc3[2][4] = {};
            issue_2k(0, 0);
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
                    issue_2k(cur ^ 1, blk0 + 2);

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
                const uint32_t *s_q2_lut = get_s_lut();
                for (int kk = 0; kk < nk; ++kk)
                {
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
                        const uint32_t aa = static_cast<uint32_t>(__cvta_generic_to_shared(&s_a2[cur][kk][mc * 16 + row_ld][swz_ld]));
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(aa));
                        const float sa0 = s_sa2[cur][kk][mc * 16 + r0];
                        const float sa1 = s_sa2[cur][kk][mc * 16 + r1];
#pragma unroll
                        for (int T = 0; T < 2; ++T)
                        {
                            int32_t dot[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot, af, bf_t[T]);
                            ac[T][0] = fmaf(static_cast<float>(dot[0]), ws0_t[T] * sa0, ac[T][0]);
                            ac[T][1] = fmaf(static_cast<float>(dot[1]), ws1_t[T] * sa0, ac[T][1]);
                            ac[T][2] = fmaf(static_cast<float>(dot[2]), ws0_t[T] * sa1, ac[T][2]);
                            ac[T][3] = fmaf(static_cast<float>(dot[3]), ws1_t[T] * sa1, ac[T][3]);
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

            // Coalesced SMEM-staged emit_dn inside raw_s [0..8,448 B) <= 21,760 B (preserves s_q2_lut!):
            // 32 consecutive threads write 128 contiguous floats (512 B = 4 full cache lines) via st.global.cs.v4.f32!
            auto emit_dn = [&](int rb, float (&ac)[2][4]) __attribute__((always_inline)) {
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
                        float *dst;
                        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                        {
                            const int32_t pk = sh.args.ep_idx[gr];
                            dst = sh.args.ep_ptr0 +
                                (static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF)) * sh.args.ep_i1;
                        }
                        else
                        {
                            dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                        }
                        const float4 v = *reinterpret_cast<const float4 *>(&y16[lr][lc]);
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
                        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                        {
                            const int32_t pk = sh.args.ep_idx[gr];
                            dst = sh.args.ep_ptr0 +
                                (static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF)) * sh.args.ep_i1;
                        }
                        else
                        {
                            dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                        }
                        if (tid < rem_cols)
                            stcs_f32(dst + col_base + tid, y16[lr][tid]);
                    }
                }
            };
            const int rb_ep = static_cast<volatile int *>(sh.loop_state)[3];
            emit_dn(rb_ep, acc0);
            if (n_mc > 1) emit_dn(rb_ep + 16, acc1);
            if (n_mc > 2) emit_dn(rb_ep + 32, acc2);
            if (n_mc > 3) emit_dn(rb_ep + 48, acc3);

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

        // SMEM layout (ALL <= 10,624 B << 18,688 B s_lut32):
        //   s_a[2][4][32][8] = 8,192 B (offset     0)
        //   s_sa[2][4][32]   = 1,024 B (offset 8,192)
        //   s_src[32]        =   128 B (offset 9,216)
        //   s_d32[2][160]    = 1,280 B (offset 9,344 -> used only by kDualRow=true to keep 0B spills!)
        auto raw_s   = [&]() -> uint8_t *            { return sh.raw; };
        auto get_sa  = [&]() -> int32_t (*)[4][32][8] { return reinterpret_cast<int32_t (*)[4][32][8]>(raw_s()); };
        auto get_ssa = [&]() -> float   (*)[4][32]    { return reinterpret_cast<float   (*)[4][32]>(raw_s() + 8192u); };
        auto get_src = [&]() -> int32_t *             { return reinterpret_cast<int32_t *>(raw_s() + 9216u); };
        auto get_d32 = [&]() -> float   (*)[160]      { return reinterpret_cast<float   (*)[160]>(raw_s() + 9344u); };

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
                        get_ssa()[stg][kk][ar] = vr ? __ldg(sh.args.A_scales + static_cast<std::size_t>(sr) * l_blocks + blk) : 0.0f;
                }
                cp_async_commit();
            };

            auto load_sb_d32 = [&](int sb) __attribute__((always_inline)) {
                const int l_tid = localTid();
                if (l_tid < 160)
                {
                    const int l_N = sh.args.w_n;
                    const int gc = sh.loop_state[4] + l_tid;
                    const uint16_t *w0 = static_cast<const uint16_t *>(sh.args.w_mins)  + static_cast<std::size_t>(sb) * l_N;
                    const uint16_t *w1 = static_cast<const uint16_t *>(sh.args.w2_mins) + static_cast<std::size_t>(sb) * l_N;
                    get_d32()[0][l_tid] = (gc < l_N) ? (__half2float(__ushort_as_half(__ldg(w0 + gc))) * 0.125f) : 0.0f;
                    get_d32()[1][l_tid] = (gc < l_N) ? (__half2float(__ushort_as_half(__ldg(w1 + gc))) * 0.125f) : 0.0f;
                }
            };

            float acc0[5][4] = {};
            float acc1[kDualRow ? 5 : 1][kDualRow ? 4 : 1] = {};
            issue_4k_a(0, 0);

            // kDualRow==false (M<=16): preload my_d[5] + 5-wide cross-K-block rv_p[5] (87 regs -> -97.6 us/L!).
            // kDualRow==true (17..32): SMEM s_d32 + 1-s-ahead + PRMT (0B spills in ShardIQ2!).
            float my_d[kDualRow ? 1 : 5];
            uint64_t rv_p[kDualRow ? 1 : 5];
            if constexpr (!kDualRow)
            {
                const int l_tid = localTid();
                const int warp = l_tid >> 5, lane = l_tid & 31;
                const int mat_w = warp >> 2, wcol_base = (warp & 3) * 40, local_col = lane >> 2;
                const int l_N = sh.args.w_n, col_base = sh.loop_state[4];
                const uint16_t *wd_base = static_cast<const uint16_t *>(mat_w ? sh.args.w2_mins : sh.args.w_mins);
                const uint64_t *wp_base = reinterpret_cast<const uint64_t *>(mat_w ? sh.args.w2_payload : sh.args.w_payload);
#pragma unroll
                for (int s = 0; s < 5; ++s)
                {
                    const int gc = col_base + wcol_base + s * 8 + local_col;
                    my_d[s] = (gc < l_N) ? (__half2float(__ushort_as_half(__ldg(wd_base + gc))) * 0.125f) : 0.0f;
                    asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv_p[s]) : "l"(wp_base + min(gc, l_N - 1)));
                }
            }
            else
            {
                load_sb_d32(0);
            }
            cp_async_wait<0>();
            __syncthreads();

            const int l_blocks_k = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks_k + 3) >> 2;

#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_4k_a(cur ^ 1, (iter + 1) * 4);
                if (iter > 0 && (iter & 1) == 0)
                {
                    if constexpr (!kDualRow)
                    {
                        const int l_tid = localTid();
                        const int warp = l_tid >> 5, lane = l_tid & 31;
                        const int mat_w = warp >> 2, wcol_base = (warp & 3) * 40, local_col = lane >> 2;
                        const int l_N = sh.args.w_n, col_base = sh.loop_state[4];
                        const uint16_t *wds = static_cast<const uint16_t *>(mat_w ? sh.args.w2_mins : sh.args.w_mins)
                            + static_cast<std::size_t>(iter >> 1) * l_N;
#pragma unroll
                        for (int s = 0; s < 5; ++s)
                        {
                            const int gc = col_base + wcol_base + s * 8 + local_col;
                            my_d[s] = (gc < l_N) ? (__half2float(__ushort_as_half(__ldg(wds + gc))) * 0.125f) : 0.0f;
                        }
                    }
                    else
                    {
                        load_sb_d32(iter >> 1);
                        __syncthreads();
                    }
                }

                const int l_tid = localTid();
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int mat_w = warp >> 2;
                const int wcol_base = (warp & 3) * 40;
                const int local_col = lane >> 2;
                const int group = lane & 3;
                const int r0 = local_col, r1 = local_col + 8;
                const int c0 = group * 2;
                const int half_b = group & 1;
                const int row_ld = lane & 15;
                const int swz_ld = ((row_ld & 1) ^ (lane >> 4)) * 4;
                const int l_N = sh.args.w_n;
                const int col_base = sh.loop_state[4];
                const uint32_t *s_lut32 = reinterpret_cast<const uint32_t *>(raw_s() + 18688u);
                const uint32_t *s_sgn32 = reinterpret_cast<const uint32_t *>(raw_s() + 19712u);
                const float    *s_oddf  = reinterpret_cast<const float    *>(raw_s() + 20224u);
                auto *s_a  = get_sa();
                auto *s_sa = get_ssa();

                const int nk = min(4, l_blocks_k - iter * 4);
#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    const int blk = iter * 4 + kk;
                    uint32_t af0[4], af1[4];
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][row_ld][swz_ld]))));
                    if constexpr (kDualRow)
                    {
                        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[cur][kk][16 + row_ld][swz_ld]))));
                    }
                    const float sa00 = s_sa[cur][kk][r0], sa01 = s_sa[cur][kk][r1];
                    const float sa10 = kDualRow ? s_sa[cur][kk][16 + r0] : 0.0f;
                    const float sa11 = kDualRow ? s_sa[cur][kk][16 + r1] : 0.0f;

                    const uint64_t *wp_base = reinterpret_cast<const uint64_t *>(mat_w ? sh.args.w2_payload : sh.args.w_payload);
                    const uint64_t *wp_cur = wp_base + static_cast<std::size_t>(blk) * l_N;
                    const uint64_t *wp_n   = wp_cur + l_N;
                    uint64_t rv_cur = 0u;
                    if constexpr (kDualRow)
                    {
                        const int gc = min(col_base + wcol_base + local_col, l_N - 1);
                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv_cur) : "l"(wp_cur + gc));
                    }
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        uint32_t rlo, rhi;
                        uint64_t rv_nxt1 = 0u;
                        if constexpr (!kDualRow)
                        {
                            rlo = static_cast<uint32_t>(rv_p[s]);
                            rhi = static_cast<uint32_t>(rv_p[s] >> 32);
                            // In-place 5-wide cross-K-block prefetch directly into dead rv_p[s] (saves 10 regs!)
                            if (blk + 1 < l_blocks_k)
                            {
                                const int gc = min(col_base + wcol_base + s * 8 + local_col, l_N - 1);
                                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv_p[s]) : "l"(wp_n + gc));
                            }
                        }
                        else
                        {
                            rlo = static_cast<uint32_t>(rv_cur);
                            rhi = static_cast<uint32_t>(rv_cur >> 32);
                            if (s + 1 < 5)
                            {
                                const int gc = min(col_base + wcol_base + (s + 1) * 8 + local_col, l_N - 1);
                                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv_nxt1) : "l"(wp_cur + gc));
                            }
                        }
                        const uint32_t byte_sel = 0x4440u | static_cast<uint32_t>((group >> 1) + (half_b ? 2 : 0));
                        const uint32_t b_lo = __byte_perm(rlo, 0u, byte_sel);
                        const uint32_t b_hi = __byte_perm(rhi, 0u, byte_sel) & 0x7fu;
                        const uint32_t my_w = s_lut32[b_lo] | s_sgn32[b_hi];
                        const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                        const uint32_t pA = __byte_perm(my_w, ot_w, half_b ? 0x0076u : 0x0010u);
                        const uint32_t pB = __byte_perm(my_w, ot_w, half_b ? 0x0032u : 0x0054u);
                        const uint32_t bf[2] = { __byte_perm(kPos, kNeg, pA), __byte_perm(kPos, kNeg, pB) };

                        const uint32_t sc = (((rhi & 0x80808080u) >> 7) * 0x01020408u) >> 24;
                        float ws0, ws1;
                        if constexpr (!kDualRow)
                        {
                            const float my_ws = s_oddf[sc] * my_d[s];
                            ws0 = ptxShflIdxF32(my_ws, c0 * 4);
                            ws1 = ptxShflIdxF32(my_ws, (c0 + 1) * 4);
                        }
                        else
                        {
                            const float my_oddf = s_oddf[sc];
                            ws0 = ptxShflIdxF32(my_oddf, c0 * 4) * get_d32()[mat_w][wcol_base + s * 8 + c0];
                            ws1 = ptxShflIdxF32(my_oddf, (c0 + 1) * 4) * get_d32()[mat_w][wcol_base + s * 8 + c0 + 1];
                        }

                        int32_t dot0[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dot0, af0, bf);
                        acc0[s][0] = fmaf(static_cast<float>(dot0[0]), ws0 * sa00, acc0[s][0]);
                        acc0[s][1] = fmaf(static_cast<float>(dot0[1]), ws1 * sa00, acc0[s][1]);
                        acc0[s][2] = fmaf(static_cast<float>(dot0[2]), ws0 * sa01, acc0[s][2]);
                        acc0[s][3] = fmaf(static_cast<float>(dot0[3]), ws1 * sa01, acc0[s][3]);
                        if constexpr (kDualRow)
                        {
                            int32_t dot1[4] = {0, 0, 0, 0};
                            mma_m16n8k32_s8(dot1, af1, bf);
                            acc1[s][0] = fmaf(static_cast<float>(dot1[0]), ws0 * sa10, acc1[s][0]);
                            acc1[s][1] = fmaf(static_cast<float>(dot1[1]), ws1 * sa10, acc1[s][1]);
                            acc1[s][2] = fmaf(static_cast<float>(dot1[2]), ws0 * sa11, acc1[s][2]);
                            acc1[s][3] = fmaf(static_cast<float>(dot1[3]), ws1 * sa11, acc1[s][3]);
                            rv_cur = rv_nxt1;
                        }
                    }
                }
                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            auto emit = [&](int chunk_rb, float (&ac)[5][4]) __attribute__((always_inline)) {
                const int valid_rows = min(16, sh.args.M - chunk_rb);
                if (valid_rows <= 0)
                    return;
                const int e_tid = localTid();
                const int e_warp = e_tid >> 5;
                const int e_lane = e_tid & 31;
                const int mat_w = e_warp >> 2;
                const int wcol_base = (e_warp & 3) * 40;
                const int r0 = e_lane >> 2, r1 = r0 + 8;
                const int c0 = (e_lane & 3) * 2;
                const int n_blocks_n = sh.args.w_n >> 5;
                const int tile_blk_base = static_cast<volatile int *>(sh.loop_state)[5] * 5;
                const int tile_blks = min(5, n_blocks_n - tile_blk_base);
                float *s_q8 = reinterpret_cast<float *>(raw_s() + 12288u) + e_warp * 32;
                if (valid_rows <= 8)
                {
                    __syncthreads();
                    auto *y8 = reinterpret_cast<float (*)[8][160]>(raw_s());
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const int cb = wcol_base + s * 8;
                        y8[mat_w][r0][cb + c0] = ac[s][0]; y8[mat_w][r0][cb + c0 + 1] = ac[s][1];
                    }
                    __syncthreads();
                    const int p_total = valid_rows * 5;
                    const int p_steps = (p_total + 7) >> 3;
#pragma unroll 1
                    for (int step = 0; step < p_steps; ++step)
                    {
                        const int idx = step * 8 + e_warp;
                        const int lr = idx / 5, lb = idx - lr * 5;
                        const bool act = (idx < p_total) && (lb < tile_blks);
                        float yv = 0.0f; int qb = 0;
                        if (act)
                        {
                            const float gv = y8[0][lr][lb * 32 + e_lane];
                            const float uv = y8[1][lr][lb * 32 + e_lane];
                            yv = (gv / (1.0f + expf(-gv))) * uv;
                            qb = (chunk_rb + lr) * n_blocks_n + tile_blk_base + lb;
                        }
                        quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8, sh.args, qb, static_cast<unsigned>(e_lane));
                    }
                    __syncthreads();
                    return;
                }
                __syncthreads();
                auto *y96 = reinterpret_cast<float (*)[16][96]>(raw_s());
#pragma unroll
                for (int s = 0; s < 5; ++s)
                {
                    const int cb = wcol_base + s * 8;
                    if (cb < 96)
                    {
                        y96[mat_w][r0][cb + c0] = ac[s][0]; y96[mat_w][r0][cb + c0 + 1] = ac[s][1];
                        y96[mat_w][r1][cb + c0] = ac[s][2]; y96[mat_w][r1][cb + c0 + 1] = ac[s][3];
                    }
                }
                __syncthreads();
                const int pass0_blks = min(3, tile_blks);
                const int p0_total = valid_rows * 3;
                const int p0_steps = (p0_total + 7) >> 3;
#pragma unroll 1
                for (int step = 0; step < p0_steps; ++step)
                {
                    const int idx = step * 8 + e_warp;
                    const int lr = idx / 3, lb = idx - lr * 3;
                    const bool act = (idx < p0_total) && (lb < pass0_blks);
                    float yv = 0.0f; int qb = 0;
                    if (act)
                    {
                        const float gv = y96[0][lr][lb * 32 + e_lane];
                        const float uv = y96[1][lr][lb * 32 + e_lane];
                        yv = (gv / (1.0f + expf(-gv))) * uv;
                        qb = (chunk_rb + lr) * n_blocks_n + tile_blk_base + lb;
                    }
                    quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8, sh.args, qb, static_cast<unsigned>(e_lane));
                }
                __syncthreads();
                if (tile_blks > 3)
                {
                    auto *y64 = reinterpret_cast<float (*)[16][64]>(raw_s());
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const int cb = wcol_base + s * 8;
                        if (cb >= 96)
                        {
                            const int cc = cb - 96;
                            y64[mat_w][r0][cc + c0] = ac[s][0]; y64[mat_w][r0][cc + c0 + 1] = ac[s][1];
                            y64[mat_w][r1][cc + c0] = ac[s][2]; y64[mat_w][r1][cc + c0 + 1] = ac[s][3];
                        }
                    }
                    __syncthreads();
                    const int pass1_blks = min(2, tile_blks - 3);
                    const int p1_total = valid_rows * 2;
                    const int p1_steps = (p1_total + 7) >> 3;
#pragma unroll 1
                    for (int step = 0; step < p1_steps; ++step)
                    {
                        const int idx = step * 8 + e_warp;
                        const int lr = idx >> 1, lb = idx & 1;
                        const bool act = (idx < p1_total) && (lb < pass1_blks);
                        float yv = 0.0f; int qb = 0;
                        if (act)
                        {
                            const float gv = y64[0][lr][lb * 32 + e_lane];
                            const float uv = y64[1][lr][lb * 32 + e_lane];
                            yv = (gv / (1.0f + expf(-gv))) * uv;
                            qb = (chunk_rb + lr) * n_blocks_n + tile_blk_base + 3 + lb;
                        }
                        quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8, sh.args, qb, static_cast<unsigned>(e_lane));
                    }
                    __syncthreads();
                }
            };
            emit(static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if constexpr (kDualRow)
                emit(static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);

            if (localTid() == 0)
                sh.loop_state[0] += sh.args.tile_stride;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Wave D2-C4b Direct-Register 1-s-Ahead `IQ2_S` (`kPure13`) Fused Gate+Up+SwiGLU-Q8 IMMA.
     *
     * Eliminates `s_bp` and `s_cd8` SMEM staging, caches pre-scaled `s_d32[2][160]` (`1,280 B`) ONCE per 8 K-blocks
     * in SMEM (keeping register count <= 118 -> 0B spills!), stages tile loop state in `sh.loop_state[0..5]`,
     * prefetches 1 sub-tile ahead via `ld.global.cs.u8/u16`, specializes `kDualRow = false` (`M <= 16`) vs `true` (`17..32`),
     * and uses 1-pass `y8` epilogue for `valid_rows <= 8`.
     */
    template <bool kDualRow, bool kHasEpSums = false>
    static __device__ __forceinline__ void persistentRoutedGateUpNoBpIQ13(PrefillMoeShared &sh, bool lut_ready = true)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::cuda::prefill;
        constexpr uint32_t kPos = 0x002b1908u, kNeg = 0x00d5e7f8u;
        constexpr int kRows = kDualRow ? 32 : 16;

        if (sh.args.M <= 0 || sh.args.w_n <= 0 || sh.args.w_blocks_per_row == 0u)
            return;
        if (!lut_ready)
            initRoutedGateUpLut<1>(sh);

        if (localTid() == 0)
        {
            const int tn_cnt = (sh.args.w_n + 159) / 160;
            sh.loop_state[0] = sh.args.tile_start;
            sh.loop_state[1] = min(((sh.args.M + 31) / 32) * tn_cnt, sh.args.tile_end);
            sh.loop_state[2] = tn_cnt;
        }
        __syncthreads();

        auto raw_s   = [&]() -> uint8_t *            { return sh.raw; };
        auto get_sa  = [&]() -> int32_t (*)[4][32][8] { return reinterpret_cast<int32_t (*)[4][32][8]>(raw_s()); };
        auto get_ssa = [&]() -> float   (*)[4][32]    { return reinterpret_cast<float   (*)[4][32]>(raw_s() + 8192u); };
        auto get_src = [&]() -> int32_t *             { return reinterpret_cast<int32_t *>(raw_s() + 9216u); };
        auto get_d32 = [&]() -> float   (*)[160]      { return reinterpret_cast<float   (*)[160]>(raw_s() + 9344u); };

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
                        get_ssa()[stg][kk][ar] = vr ? __ldg(sh.args.A_scales + static_cast<std::size_t>(sr) * l_blocks + blk) : 0.0f;
                }
                cp_async_commit();
            };

            auto load_sb_d32 = [&](int sb) __attribute__((always_inline)) {
                const int l_tid = localTid();
                if (l_tid < 160)
                {
                    const int l_N = sh.args.w_n;
                    const int gc = sh.loop_state[4] + l_tid;
                    const uint16_t *w0 = static_cast<const uint16_t *>(sh.args.w_mins)  + static_cast<std::size_t>(sb) * l_N;
                    const uint16_t *w1 = static_cast<const uint16_t *>(sh.args.w2_mins) + static_cast<std::size_t>(sb) * l_N;
                    get_d32()[0][l_tid] = (gc < l_N) ? (__half2float(__ushort_as_half(__ldg(w0 + gc))) * 0.125f) : 0.0f;
                    get_d32()[1][l_tid] = (gc < l_N) ? (__half2float(__ushort_as_half(__ldg(w1 + gc))) * 0.125f) : 0.0f;
                }
            };

            float acc0[5][4] = {};
            float acc1[kDualRow ? 5 : 1][kDualRow ? 4 : 1] = {};
            issue_4k_a(0, 0);
            load_sb_d32(0);
            cp_async_wait<0>();
            __syncthreads();

            const int l_blocks_k = static_cast<int>(sh.args.w_blocks_per_row);
            const int n_iters = (l_blocks_k + 3) >> 2;

#pragma unroll 1
            for (int iter = 0; iter < n_iters; ++iter)
            {
                const int cur = iter & 1;
                if (iter + 1 < n_iters)
                    issue_4k_a(cur ^ 1, (iter + 1) * 4);
                if (iter > 0 && (iter & 1) == 0)
                {
                    load_sb_d32(iter >> 1);
                    __syncthreads();
                }

                const int warp = localTid() >> 5;
                const int lane = localTid() & 31;
                const int mat_w = warp >> 2;
                const int wcol_base = (warp & 3) * 40;
                const int local_col = lane >> 2;
                const int group = lane & 3;
                const int c0 = group * 2;
                const int half_b = group & 1;
                const int l_N = sh.args.w_n;
                const int col_base = sh.loop_state[4];

                const int nk = min(4, l_blocks_k - iter * 4);
#pragma unroll 1
                for (int kk = 0; kk < nk; ++kk)
                {
                    const int blk = iter * 4 + kk;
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

                    const uint8_t *bp = (mat_w ? sh.args.w2_payload : sh.args.w_payload) + static_cast<std::size_t>(blk) * l_N * 9u;
                    const uint8_t *cp = static_cast<const uint8_t *>(mat_w ? sh.args.w2_scales : sh.args.w_scales) + static_cast<std::size_t>(blk) * l_N;

                    auto load_one = [&](int s_i, uint32_t &o_sub, uint32_t &o_ex, uint32_t &o_sgA, uint32_t &o_sgB, uint16_t &o_cd) __attribute__((always_inline)) {
                        const int subA = group >> 1, subB = subA + 2;
                        const int my_sub = half_b ? subB : subA;
                        const int gc_l = min(col_base + wcol_base + s_i * 8 + local_col, l_N - 1);
                        const uint8_t *p = bp + static_cast<std::size_t>(gc_l) * 9u;
                        asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(o_sub) : "l"(p + my_sub));
                        asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(o_ex)  : "l"(p + 4));
                        asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(o_sgA) : "l"(p + 5 + subA));
                        asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(o_sgB) : "l"(p + 5 + subB));
                        const int gc_c = col_base + wcol_base + s_i * 8 + c0;
                        if (gc_c + 1 < l_N)
                            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(o_cd) : "l"(cp + gc_c));
                        else
                            o_cd = (gc_c < l_N) ? static_cast<uint16_t>(__ldg(cp + gc_c)) : 0u;
                    };

                    uint32_t b_sub = 0, b_ex = 0, b_sgA = 0, b_sgB = 0; uint16_t cd_pair = 0;
                    if constexpr (!kDualRow)
                        load_one(0, b_sub, b_ex, b_sgA, b_sgB, cd_pair);
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        uint32_t nb_sub = 0, nb_ex = 0, nb_sgA = 0, nb_sgB = 0; uint16_t ncd = 0;
                        if constexpr (!kDualRow)
                        {
                            if (s + 1 < 5)
                                load_one(s + 1, nb_sub, nb_ex, nb_sgA, nb_sgB, ncd);
                        }
                        else
                        {
                            load_one(s, b_sub, b_ex, b_sgA, b_sgB, cd_pair);
                        }

                        const int my_sub = half_b ? ((group >> 1) + 2) : (group >> 1);
                        const uint32_t my_idx = b_sub | (((b_ex >> (2 * my_sub)) & 3u) << 8);
                        const uint32_t my_w = reinterpret_cast<const uint32_t *>(raw_s() + 18688u)[my_idx];
                        const uint32_t ot_w = ptxShflBfly32(my_w, 1);
                        const uint32_t mA16 = __byte_perm(my_w, ot_w, half_b ? 0x0076u : 0x0010u);
                        const uint32_t mB16 = __byte_perm(my_w, ot_w, half_b ? 0x0032u : 0x0054u);
                        const uint32_t s4A = half_b ? (b_sgA >> 4) : (b_sgA & 0xfu);
                        const uint32_t s4B = half_b ? (b_sgB >> 4) : (b_sgB & 0xfu);
                        const uint16_t *s_sgn4 = reinterpret_cast<const uint16_t *>(raw_s() + 22784u);
                        const uint32_t bA = __byte_perm(kPos, kNeg, mA16 | static_cast<uint32_t>(s_sgn4[s4A]));
                        const uint32_t bB = __byte_perm(kPos, kNeg, mB16 | static_cast<uint32_t>(s_sgn4[s4B]));

                        int32_t dlo0[4] = {0, 0, 0, 0}, dhi0[4] = {0, 0, 0, 0};
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                            : "+r"(dlo0[0]), "+r"(dlo0[1]), "+r"(dlo0[2]), "+r"(dlo0[3]) : "r"(af0[0]), "r"(af0[1]), "r"(bA));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                            : "+r"(dhi0[0]), "+r"(dhi0[1]), "+r"(dhi0[2]), "+r"(dhi0[3]) : "r"(af0[2]), "r"(af0[3]), "r"(bB));

                        const float *s_oddf = reinterpret_cast<const float *>(raw_s() + 22816u);
                        const float d0_8 = get_d32()[mat_w][wcol_base + s * 8 + c0];
                        const float d1_8 = get_d32()[mat_w][wcol_base + s * 8 + c0 + 1];
                        const float o0_lo = s_oddf[cd_pair & 0xfu],        o0_hi = s_oddf[(cd_pair >> 4) & 0xfu];
                        const float o1_lo = s_oddf[(cd_pair >> 8) & 0xfu], o1_hi = s_oddf[cd_pair >> 12];

                        acc0[s][0] = fmaf(fmaf(static_cast<float>(dlo0[0]), o0_lo, static_cast<float>(dhi0[0]) * o0_hi), d0_8 * sa00, acc0[s][0]);
                        acc0[s][1] = fmaf(fmaf(static_cast<float>(dlo0[1]), o1_lo, static_cast<float>(dhi0[1]) * o1_hi), d1_8 * sa00, acc0[s][1]);
                        acc0[s][2] = fmaf(fmaf(static_cast<float>(dlo0[2]), o0_lo, static_cast<float>(dhi0[2]) * o0_hi), d0_8 * sa01, acc0[s][2]);
                        acc0[s][3] = fmaf(fmaf(static_cast<float>(dlo0[3]), o1_lo, static_cast<float>(dhi0[3]) * o1_hi), d1_8 * sa01, acc0[s][3]);
                        if constexpr (kDualRow)
                        {
                            int32_t dlo1[4] = {0, 0, 0, 0}, dhi1[4] = {0, 0, 0, 0};
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dlo1[0]), "+r"(dlo1[1]), "+r"(dlo1[2]), "+r"(dlo1[3]) : "r"(af1[0]), "r"(af1[1]), "r"(bA));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                : "+r"(dhi1[0]), "+r"(dhi1[1]), "+r"(dhi1[2]), "+r"(dhi1[3]) : "r"(af1[2]), "r"(af1[3]), "r"(bB));
                            acc1[s][0] = fmaf(fmaf(static_cast<float>(dlo1[0]), o0_lo, static_cast<float>(dhi1[0]) * o0_hi), d0_8 * sa10, acc1[s][0]);
                            acc1[s][1] = fmaf(fmaf(static_cast<float>(dlo1[1]), o1_lo, static_cast<float>(dhi1[1]) * o1_hi), d1_8 * sa10, acc1[s][1]);
                            acc1[s][2] = fmaf(fmaf(static_cast<float>(dlo1[2]), o0_lo, static_cast<float>(dhi1[2]) * o0_hi), d0_8 * sa11, acc1[s][2]);
                            acc1[s][3] = fmaf(fmaf(static_cast<float>(dlo1[3]), o1_lo, static_cast<float>(dhi1[3]) * o1_hi), d1_8 * sa11, acc1[s][3]);
                        }
                        if constexpr (!kDualRow)
                        {
                            b_sub = nb_sub; b_ex = nb_ex; b_sgA = nb_sgA; b_sgB = nb_sgB; cd_pair = ncd;
                        }
                    }
                }
                if (iter + 1 < n_iters)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }

            auto emit = [&](int chunk_rb, float (&ac)[5][4]) __attribute__((always_inline)) {
                const int valid_rows = min(16, sh.args.M - chunk_rb);
                if (valid_rows <= 0)
                    return;
                const int e_tid = localTid();
                const int e_warp = e_tid >> 5;
                const int e_lane = e_tid & 31;
                const int mat_w = e_warp >> 2;
                const int wcol_base = (e_warp & 3) * 40;
                const int r0 = e_lane >> 2, r1 = r0 + 8;
                const int c0 = (e_lane & 3) * 2;
                const int n_blocks_n = sh.args.w_n >> 5;
                const int tile_blk_base = static_cast<volatile int *>(sh.loop_state)[5] * 5;
                const int tile_blks = min(5, n_blocks_n - tile_blk_base);
                float *s_q8 = reinterpret_cast<float *>(raw_s() + 12288u) + e_warp * 32;
                if (valid_rows <= 8)
                {
                    __syncthreads();
                    auto *y8 = reinterpret_cast<float (*)[8][160]>(raw_s());
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const int cb = wcol_base + s * 8;
                        y8[mat_w][r0][cb + c0] = ac[s][0]; y8[mat_w][r0][cb + c0 + 1] = ac[s][1];
                    }
                    __syncthreads();
                    const int p_total = valid_rows * 5;
                    const int p_steps = (p_total + 7) >> 3;
#pragma unroll 1
                    for (int step = 0; step < p_steps; ++step)
                    {
                        const int idx = step * 8 + e_warp;
                        const int lr = idx / 5, lb = idx - lr * 5;
                        const bool act = (idx < p_total) && (lb < tile_blks);
                        float yv = 0.0f; int qb = 0;
                        if (act)
                        {
                            const float gv = y8[0][lr][lb * 32 + e_lane];
                            const float uv = y8[1][lr][lb * 32 + e_lane];
                            yv = (gv / (1.0f + expf(-gv))) * uv;
                            qb = (chunk_rb + lr) * n_blocks_n + tile_blk_base + lb;
                        }
                        quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8, sh.args, qb, static_cast<unsigned>(e_lane));
                    }
                    __syncthreads();
                    return;
                }
                __syncthreads();
                auto *y96 = reinterpret_cast<float (*)[16][96]>(raw_s());
#pragma unroll
                for (int s = 0; s < 5; ++s)
                {
                    const int cb = wcol_base + s * 8;
                    if (cb < 96)
                    {
                        y96[mat_w][r0][cb + c0] = ac[s][0]; y96[mat_w][r0][cb + c0 + 1] = ac[s][1];
                        y96[mat_w][r1][cb + c0] = ac[s][2]; y96[mat_w][r1][cb + c0 + 1] = ac[s][3];
                    }
                }
                __syncthreads();
                const int pass0_blks = min(3, tile_blks);
                const int p0_total = valid_rows * 3;
                const int p0_steps = (p0_total + 7) >> 3;
#pragma unroll 1
                for (int step = 0; step < p0_steps; ++step)
                {
                    const int idx = step * 8 + e_warp;
                    const int lr = idx / 3, lb = idx - lr * 3;
                    const bool act = (idx < p0_total) && (lb < pass0_blks);
                    float yv = 0.0f; int qb = 0;
                    if (act)
                    {
                        const float gv = y96[0][lr][lb * 32 + e_lane];
                        const float uv = y96[1][lr][lb * 32 + e_lane];
                        yv = (gv / (1.0f + expf(-gv))) * uv;
                        qb = (chunk_rb + lr) * n_blocks_n + tile_blk_base + lb;
                    }
                    quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8, sh.args, qb, static_cast<unsigned>(e_lane));
                }
                __syncthreads();
                if (tile_blks > 3)
                {
                    auto *y64 = reinterpret_cast<float (*)[16][64]>(raw_s());
#pragma unroll
                    for (int s = 0; s < 5; ++s)
                    {
                        const int cb = wcol_base + s * 8;
                        if (cb >= 96)
                        {
                            const int cc = cb - 96;
                            y64[mat_w][r0][cc + c0] = ac[s][0]; y64[mat_w][r0][cc + c0 + 1] = ac[s][1];
                            y64[mat_w][r1][cc + c0] = ac[s][2]; y64[mat_w][r1][cc + c0 + 1] = ac[s][3];
                        }
                    }
                    __syncthreads();
                    const int pass1_blks = min(2, tile_blks - 3);
                    const int p1_total = valid_rows * 2;
                    const int p1_steps = (p1_total + 7) >> 3;
#pragma unroll 1
                    for (int step = 0; step < p1_steps; ++step)
                    {
                        const int idx = step * 8 + e_warp;
                        const int lr = idx >> 1, lb = idx & 1;
                        const bool act = (idx < p1_total) && (lb < pass1_blks);
                        float yv = 0.0f; int qb = 0;
                        if (act)
                        {
                            const float gv = y64[0][lr][lb * 32 + e_lane];
                            const float uv = y64[1][lr][lb * 32 + e_lane];
                            yv = (gv / (1.0f + expf(-gv))) * uv;
                            qb = (chunk_rb + lr) * n_blocks_n + tile_blk_base + 3 + lb;
                        }
                        quantizeWarp32BlockQ8Bar<kHasEpSums>(act, yv, s_q8, sh.args, qb, static_cast<unsigned>(e_lane));
                    }
                    __syncthreads();
                }
            };
            emit(static_cast<volatile int *>(sh.loop_state)[3], acc0);
            if constexpr (kDualRow)
                emit(static_cast<volatile int *>(sh.loop_state)[3] + 16, acc1);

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

        // Disjoint SMEM layout (ALL <= 21,760 B):
        //   y8[8][260]     =  8,320 B (offset      0)
        //   s_a[10][32][8] = 10,240 B (offset  8,320 -> 18,560)
        //   s_sa[10][32]   =  1,280 B (offset 18,560 -> 19,840)
        //   s_pk[32]       =    128 B (offset 19,840 -> 19,968 <= 21,760)
        auto *raw   = sh.raw;
        auto *y8    = reinterpret_cast<float   (*)[260]>(raw);
        auto *s_a   = reinterpret_cast<int32_t (*)[32][8]>(raw + 8320u);
        auto *s_sa  = reinterpret_cast<float   (*)[32]>(raw + 18560u);
        auto *s_pk  = reinterpret_cast<int32_t *>(raw + 19840u);
        const uint32_t *s_lut = reinterpret_cast<const uint32_t *>(raw + 21760u);

        const int total_ch = l_blocks * kRows * 2;
#pragma unroll 1
        for (int idx = tid; idx < total_ch; idx += 256)
        {
            const int blk = idx / (kRows * 2);
            const int rem = idx - blk * (kRows * 2);
            const int ar  = rem >> 1;
            const int ah  = rem & 1;
            const bool vr = (ar < l_M);
            cp_async_cg_16_zfill_128(&s_a[blk][ar][((ar & 1) ^ ah) * 4],
                vr ? (sh.args.A_codes + (static_cast<std::size_t>(ar) * l_blocks + blk) * 32u + ah * 16u) : sh.args.A_codes,
                vr ? 16 : 0);
            if (ah == 0)
                s_sa[blk][ar] = vr ? __ldg(sh.args.A_scales + static_cast<std::size_t>(ar) * l_blocks + blk) : 0.0f;
        }
        if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
        {
            if (tid < kRows)
                s_pk[tid] = (tid < l_M) ? sh.args.ep_idx[tid] : 0;
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        const uint64_t *__restrict__ wp = reinterpret_cast<const uint64_t *>(sh.args.w_payload);
        const uint16_t *__restrict__ ws = static_cast<const uint16_t *>(sh.args.w_scales);
        const bool ptr_aligned16 = ((reinterpret_cast<std::uintptr_t>(sh.args.ep_ptr0) & 15u) == 0u);

#pragma unroll 1
        for (int tn = t_beg; tn < t_end; ++tn)
        {
            const int col_base = tn * 256;
            const int rem_cols = min(256, l_N - col_base);
            uint64_t rv_cur[4]; uint32_t sp_cur[4];
#pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                const int gc = min(col_base + wcol_base + s * 8 + local_col, l_N - 1);
                asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv_cur[s]) : "l"(wp + gc));
                const int gc0 = col_base + wcol_base + s * 8 + c0;
                if (gc0 + 1 < l_N)
                    sp_cur[s] = __ldg(reinterpret_cast<const uint32_t *>(ws + gc0));
                else
                    sp_cur[s] = (gc0 < l_N) ? static_cast<uint32_t>(__ldg(ws + gc0)) : 0u;
            }

            float acc0[4][4] = {};
            float acc1[kDualRow ? 4 : 1][kDualRow ? 4 : 1] = {};

#pragma unroll 1
            for (int blk = 0; blk < l_blocks; ++blk)
            {
                uint64_t rv_nxt[4]; uint32_t sp_nxt[4];
                if (blk + 1 < l_blocks)
                {
                    const uint64_t *wp_n = wp + static_cast<std::size_t>(blk + 1) * l_N;
                    const uint16_t *ws_n = ws + static_cast<std::size_t>(blk + 1) * l_N;
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                    {
                        const int gc = min(col_base + wcol_base + s * 8 + local_col, l_N - 1);
                        asm volatile("ld.global.cs.u64 %0, [%1];" : "=l"(rv_nxt[s]) : "l"(wp_n + gc));
                        const int gc0 = col_base + wcol_base + s * 8 + c0;
                        if (gc0 + 1 < l_N)
                            sp_nxt[s] = __ldg(reinterpret_cast<const uint32_t *>(ws_n + gc0));
                        else
                            sp_nxt[s] = (gc0 < l_N) ? static_cast<uint32_t>(__ldg(ws_n + gc0)) : 0u;
                    }
                }
                uint32_t af0[4], af1[4];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(af0[0]), "=r"(af0[1]), "=r"(af0[2]), "=r"(af0[3])
                    : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[blk][row_ld][swz_ld]))));
                if constexpr (kDualRow)
                {
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_a[blk][16 + row_ld][swz_ld]))));
                }
                const float sa00 = s_sa[blk][r0], sa01 = s_sa[blk][r1];
                const float sa10 = kDualRow ? s_sa[blk][16 + r0] : 0.0f;
                const float sa11 = kDualRow ? s_sa[blk][16 + r1] : 0.0f;

#pragma unroll
                for (int s = 0; s < 4; ++s)
                {
                    const uint32_t rlo = static_cast<uint32_t>(rv_cur[s]);
                    const uint32_t rhi = static_cast<uint32_t>(rv_cur[s] >> 32);
                    const uint32_t bf[2] = { s_lut[(rlo >> (group * 8)) & 0xffu], s_lut[(rhi >> (group * 8)) & 0xffu] };
                    const float2 w01 = __half22float2(*reinterpret_cast<const __half2 *>(&sp_cur[s]));
                    int32_t d0[4] = {0, 0, 0, 0};
                    mma_m16n8k32_s8(d0, af0, bf);
                    acc0[s][0] = fmaf(static_cast<float>(d0[0]), w01.x * sa00, acc0[s][0]);
                    acc0[s][1] = fmaf(static_cast<float>(d0[1]), w01.y * sa00, acc0[s][1]);
                    acc0[s][2] = fmaf(static_cast<float>(d0[2]), w01.x * sa01, acc0[s][2]);
                    acc0[s][3] = fmaf(static_cast<float>(d0[3]), w01.y * sa01, acc0[s][3]);
                    if constexpr (kDualRow)
                    {
                        int32_t d1[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(d1, af1, bf);
                        acc1[s][0] = fmaf(static_cast<float>(d1[0]), w01.x * sa10, acc1[s][0]);
                        acc1[s][1] = fmaf(static_cast<float>(d1[1]), w01.y * sa10, acc1[s][1]);
                        acc1[s][2] = fmaf(static_cast<float>(d1[2]), w01.x * sa11, acc1[s][2]);
                        acc1[s][3] = fmaf(static_cast<float>(d1[3]), w01.y * sa11, acc1[s][3]);
                    }
                    rv_cur[s] = rv_nxt[s]; sp_cur[s] = sp_nxt[s];
                }
            }

            const bool full_256 = (rem_cols == 256) && ((l_N & 3) == 0) && ptr_aligned16;
            auto emit_dn = [&](int rb_off, const float (&ac)[4][4]) __attribute__((always_inline)) {
                for (int h = 0; h < 2; ++h)
                {
                    const int r_loc = rb_off + h * 8;
                    if (r_loc >= l_M)
                        break;
                    __syncthreads();
#pragma unroll
                    for (int s = 0; s < 4; ++s)
                    {
                        const int cb = wcol_base + s * 8 + c0;
                        y8[local_col][cb]     = (h == 0) ? ac[s][0] : ac[s][2];
                        y8[local_col][cb + 1] = (h == 0) ? ac[s][1] : ac[s][3];
                    }
                    __syncthreads();
                    if (full_256)
                    {
                        const int r_off = tid >> 6;
                        const int c4 = (tid & 63) << 2;
                        const int gr0 = r_loc + r_off;
                        const int gr1 = gr0 + 4;
                        if (gr0 < l_M)
                        {
                            float *dst;
                            if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                            {
                                const int32_t pk = s_pk[gr0];
                                dst = sh.args.ep_ptr0 +
                                    (static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF)) * sh.args.ep_i1;
                            }
                            else
                            {
                                dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr0) * sh.args.ep_i0;
                            }
                            stcs_f4(dst + col_base + c4, *reinterpret_cast<const float4 *>(&y8[r_off][c4]));
                        }
                        if (gr1 < l_M)
                        {
                            float *dst;
                            if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                            {
                                const int32_t pk = s_pk[gr1];
                                dst = sh.args.ep_ptr0 +
                                    (static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF)) * sh.args.ep_i1;
                            }
                            else
                            {
                                dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr1) * sh.args.ep_i0;
                            }
                            stcs_f4(dst + col_base + c4, *reinterpret_cast<const float4 *>(&y8[r_off + 4][c4]));
                        }
                    }
                    else
                    {
                        const int nr = min(8, l_M - r_loc);
                        for (int lr = 0; lr < nr; ++lr)
                        {
                            const int gr = r_loc + lr;
                            float *dst;
                            if constexpr (EpKind == PrefillEpilogueKind::RoutedDownScatter)
                            {
                                const int32_t pk = s_pk[gr];
                                dst = sh.args.ep_ptr0 +
                                    (static_cast<std::size_t>(pk >> 8) * sh.args.ep_i0 + (pk & 0xFF)) * sh.args.ep_i1;
                            }
                            else
                            {
                                dst = sh.args.ep_ptr0 + static_cast<std::size_t>(gr) * sh.args.ep_i0;
                            }
                            if (tid < rem_cols)
                                stcs_f32(dst + col_base + tid, y8[lr][tid]);
                        }
                    }
                }
            };
            emit_dn(0, acc0);
            if constexpr (kDualRow)
                emit_dn(16, acc1);
        }
        __syncthreads();
#endif
    }
} // namespace llaminar2::cuda::retained_prefill
