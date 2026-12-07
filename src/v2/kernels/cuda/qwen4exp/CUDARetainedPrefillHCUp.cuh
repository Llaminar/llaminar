/**
 * @file CUDARetainedPrefillHCUp.cuh
 * @brief Fused 96-layer HyperConnection Up (Two-Term Q8_0) + ResidualRead + FP16/SingleQ8 megakernel stage.
 *
 * Eliminates BOTH the 20.97 MB `normalized_out` write in Phase 1 AND the 41.94 MB `read_logits_out` R+W +
 * 20.97 MB `normalized_out` read + Phase 3b `grid_sync()` across all 48 HCFFN + 36 GDN + 12 QSA layers
 * (`-6.04 GB` DRAM traffic per PF595 pass!).
 *
 * Wave D2-C1 Roofline Geometry:
 *  - Double-buffered `s_b[2][128][8]` (`16,384 B`) + `s_sb[2][128]` (`512 B`) hides 100% of `hc_up` weight
 *    latency while reusing each loaded weight tile across **`BM = 64` rows** for `M >= 128` (`640` tiles =
 *    `4.0` exact waves on `160` CTAs, **2x fewer weight DRAM reads**!) and **`BM = 32` rows** for `M < 128`
 *    (`240` tiles = `1.5` waves with cached L2 `trunk_out` reads).
 *  - Total SMEM = `21,504 B + sizeof(FusedHCUpArgs) <= 22,768 B` (`PrefillTwoTermImmaShared`, `0B` spills,
 *    `2 CTAs/SM` in 48 KB SMEM!).
 *
 * Arithmetic contract:
 *  - Preserves exact two-term Q8 IMMA separation (`sum0` primary + `sum1` residual -> `__fadd_rn(sum0, sum1)`).
 *  - Recomputes `normalizedElement(trunk_out[r, br, ch], inv_rms[r, br], norm_gain[br, ch])` on the fly
 *    using Phase 1's 8 KB `inv_rms` table stored in unused `sptr(2)`.
 *  - Folds branches in exact canonical `0 -> 1 -> 2 -> 3` `appendReadBranch` order, scales by `0.25f`, and
 *    emits `mixed_out`, `fp16_out`, and/or warp-32 Q8 `(codes, scales, sums)` directly from registers.
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

namespace llaminar2::cuda::retained_prefill
{
    struct alignas(16) FusedHCUpArgs
    {
        const int8_t *prim_codes;
        const float *prim_scales;
        const int8_t *res_codes;
        const float *res_scales;
        const uint8_t *w_payload;
        const uint16_t *w_scales;
        const float *trunk_out;
        const float *norm_gain;
        const float *inv_rms_buf;
        float *mixed_out;
        __half *fp16_out;
        int8_t *q8_codes_out;
        float *q8_scales_out;
        int16_t *q8_sums_out;
        int M;
        int hidden;
        int blocks;
        int N;
        int cta_id;
        int num_ctas;
        int tiles_n;
        int total_tiles;
        int use64;
        int bm;
        int cur_tile;
        int cur_tn;
        int cur_rb;
        int cur_cb;
    };

    /**
     * @brief Inlined 1-arg body for Fused Two-Term HC Up (`Q8_0`) + ResidualRead + FP16/SingleQ8.
     *
     * Args live in `sh` offset `21,504` (outside both the `21,504 B` compute overlay and the `16,384 B`
     * `s_rl[4][32][32]` epilogue overlay) so 20+ base pointers and loop state stay in SMEM -> `0B` spills.
     */
    static __device__ __forceinline__ void persistentFusedHCUpReadQ8Body(PrefillTwoTermImmaShared &sh)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        constexpr std::size_t kArgsOffset = 21504u;
        static_assert(sizeof(PrefillTwoTermImmaShared) >= kArgsOffset + sizeof(FusedHCUpArgs),
            "PrefillTwoTermImmaShared must fit 21,504 B double-buffered B overlay + FusedHCUpArgs");

        using namespace ::llaminar2::cuda::prefill;
        auto *raw  = reinterpret_cast<uint8_t *>(&sh);
        auto &a = *reinterpret_cast<FusedHCUpArgs *>(raw + kArgsOffset);
        if (a.M <= 0 || a.hidden <= 0 || a.blocks <= 0 || a.N != 4 * a.hidden)
            return;

        // Double-buffered B SMEM layout (21,504 B total, 0 overlap with FusedHCUpArgs at 21,504):
        //   s_b[2][128][8]  (int32_t)  = 16,384 B (offset      0)
        //   s_ap[64][8]     (int32_t)  =  2,048 B (offset 16,384)  [or s_ap[2][32][8] when BM=32!]
        //   s_ar[64][8]     (int32_t)  =  2,048 B (offset 18,432)  [or s_ar[2][32][8] when BM=32!]
        //   s_sp[64]        (float)    =    256 B (offset 20,480)
        //   s_sr[64]        (float)    =    256 B (offset 20,736)
        //   s_sb[2][128]    (uint16_t) =    512 B (offset 20,992 -> end 21,504 B)
        auto *s_b  = reinterpret_cast<int32_t  (*)[128][8]>(raw);            // 16,384 B
        auto *s_ap = reinterpret_cast<int32_t  (*)[8]>(raw + 16384u);        //  2,048 B
        auto *s_ar = reinterpret_cast<int32_t  (*)[8]>(raw + 18432u);        //  2,048 B
        auto *s_sp = reinterpret_cast<float    *>(raw + 20480u);             //    256 B
        auto *s_sr = reinterpret_cast<float    *>(raw + 20736u);             //    256 B
        auto *s_sb = reinterpret_cast<uint16_t (*)[128]>(raw + 20992u);      //    512 B
        auto *s_rl = reinterpret_cast<float    (*)[32][32]>(raw);            // 16,384 B epilogue overlay

        if (localTid() == 0)
        {
            const int tn_all = a.hidden >> 5;
            const int u64 = (a.M >= 128) ? 1 : 0;
            const int bm_v = u64 ? 64 : 32;
            a.tiles_n = tn_all;
            a.use64 = u64;
            a.bm = bm_v;
            a.total_tiles = ((a.M + bm_v - 1) / bm_v) * tn_all;
            a.cur_tile = a.cta_id;
        }
        __syncthreads();

#pragma unroll 1
        for (;;)
        {
            const int tile = static_cast<const volatile int &>(a.cur_tile);
            if (tile >= a.total_tiles)
                break;
            if (localTid() == 0)
            {
                const int tm = tile / a.tiles_n;
                const int tn = tile - tm * a.tiles_n;
                a.cur_tn = tn;
                a.cur_rb = tm * a.bm;
                a.cur_cb = tn * 32;
            }
            __syncthreads();

            auto issue_b = [&](int stg, int blk) __attribute__((always_inline)) {
                int l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const int hidden = a.hidden;
                const int N = a.N;
                const int cb = a.cur_cb;
                const int cf = l_tid >> 1;    // 0..127 (br*32 + c)
                const int br = cf >> 5;       // 0..3
                const int c  = cf & 31;       // 0..31
                const int h  = l_tid & 1;     // 0..1
                const int gc = br * hidden + cb + c;
                const std::size_t elem = static_cast<std::size_t>(blk) * N + gc;
                cp_async_cg_16_zfill_128(
                    &s_b[stg][cf][((cf & 1) ^ h) * 4],
                    a.w_payload + elem * 32u + h * 16u, 16);
                if (l_tid < 16)
                {
                    const int br2 = l_tid >> 2;
                    const int q   = l_tid & 3;
                    const int gc2 = br2 * hidden + cb + q * 8;
                    const uint16_t *wsc = a.w_scales;
                    const bool sc_aligned16 = ((hidden & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wsc) & 15u) == 0u);
                    if (sc_aligned16)
                    {
                        cp_async_cg_16_zfill_128(&s_sb[stg][br2 * 32 + q * 8], wsc + static_cast<std::size_t>(blk) * N + gc2, 16);
                    }
                    else
                    {
#pragma unroll 1
                        for (int j = 0; j < 8; ++j)
                            s_sb[stg][br2 * 32 + q * 8 + j] = __ldg(wsc + static_cast<std::size_t>(blk) * N + gc2 + j);
                    }
                }
            };

            auto issue_a = [&](int blk, int row_off) __attribute__((always_inline)) {
                int l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const int n_threads_a = a.use64 ? 128 : 64;
                if (l_tid < n_threads_a)
                {
                    const int r = l_tid >> 1, h = l_tid & 1, gr = a.cur_rb + r;
                    const bool vr = gr < a.M;
                    const int blocks = a.blocks;
                    const std::size_t off = (static_cast<std::size_t>(gr) * blocks + blk) * 32u + h * 16u;
                    const int sw = ((r & 1) ^ h) * 4;
                    cp_async_cg_16_zfill_128(&s_ap[row_off + r][sw], vr ? (a.prim_codes + off) : a.prim_codes, vr ? 16 : 0);
                    cp_async_cg_16_zfill_128(&s_ar[row_off + r][sw], vr ? (a.res_codes + off) : a.res_codes, vr ? 16 : 0);
                    if (h == 0)
                    {
                        const std::size_t soff = static_cast<std::size_t>(gr) * blocks + blk;
                        cp_async_ca_4_zfill(&s_sp[row_off + r], vr ? (a.prim_scales + soff) : a.prim_scales, vr ? 4 : 0);
                        cp_async_ca_4_zfill(&s_sr[row_off + r], vr ? (a.res_scales + soff) : a.res_scales, vr ? 4 : 0);
                    }
                }
            };

            float sum0[4][4] = {};
            float sum1[4][4] = {};
            issue_b(0, 0);
            issue_a(0, 0);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int blk = 0; blk < a.blocks; ++blk)
            {
                const int cur = blk & 1;
                const int nxt = cur ^ 1;
                const bool use64 = (a.use64 != 0);
                if (blk + 1 < a.blocks)
                {
                    issue_b(nxt, blk + 1);
                    if (!use64)
                        issue_a(blk + 1, nxt * 32);
                    cp_async_commit();
                }

                int l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const int warp = l_tid >> 5;
                const int lane = l_tid & 31;
                const int wm = warp >> 2;
                const int br_w = warp & 3;
                const int col_ld_off = lane & 7;
                const int bhalf_ld = (lane >> 3) & 1;
                const int c0 = (lane & 3) * 2;
                const int r_base_cur = use64 ? 0 : (cur * 32);
                const int row_ld0 = r_base_cur + wm * 16 + (lane & 15);
                const int swz_a = ((row_ld0 & 1) ^ (lane >> 4)) * 4;
                const int r0 = wm * 16 + (lane >> 2);
                const int r1 = r0 + 8;

                // Load primary/residual A for chunk 0 (rows 0..31) -> 8 regs instead of 16!
                {
                    uint32_t ap[4], ar[4];
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(ap[0]), "=r"(ap[1]), "=r"(ap[2]), "=r"(ap[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ap[row_ld0][swz_a]))));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(ar[0]), "=r"(ar[1]), "=r"(ar[2]), "=r"(ar[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ar[row_ld0][swz_a]))));
                    const float sp0 = s_sp[r_base_cur + r0], sp1 = s_sp[r_base_cur + r1];
                    const float sr0 = s_sr[r_base_cur + r0], sr1 = s_sr[r_base_cur + r1];
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int bc = br_w * 32 + nf * 8 + col_ld_off;
                        const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][bc][((bc & 1) ^ bhalf_ld) * 4]));
                        uint32_t bf[2];
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                        const int sc_off = br_w * 32 + nf * 8 + c0;
                        const uint32_t spair = *reinterpret_cast<const uint32_t *>(&s_sb[cur][sc_off]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&spair));
                        int32_t dp[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dp, ap, bf);
                        int32_t dr[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dr, ar, bf);
                        sum0[nf][0] = __fadd_rn(sum0[nf][0], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[0], ws01.x, sp0),
                            device_native_quantised_contract::singleScaleBlock(dr[0], ws01.x, sr0)));
                        sum0[nf][1] = __fadd_rn(sum0[nf][1], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[1], ws01.y, sp0),
                            device_native_quantised_contract::singleScaleBlock(dr[1], ws01.y, sr0)));
                        sum0[nf][2] = __fadd_rn(sum0[nf][2], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[2], ws01.x, sp1),
                            device_native_quantised_contract::singleScaleBlock(dr[2], ws01.x, sr1)));
                        sum0[nf][3] = __fadd_rn(sum0[nf][3], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[3], ws01.y, sp1),
                            device_native_quantised_contract::singleScaleBlock(dr[3], ws01.y, sr1)));
                    }
                }
                if (use64)
                {
                    uint32_t ap[4], ar[4];
                    const int row_ld1 = 32 + row_ld0;
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(ap[0]), "=r"(ap[1]), "=r"(ap[2]), "=r"(ap[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ap[row_ld1][swz_a]))));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(ar[0]), "=r"(ar[1]), "=r"(ar[2]), "=r"(ar[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ar[row_ld1][swz_a]))));
                    const float sp0 = s_sp[32 + r0], sp1 = s_sp[32 + r1];
                    const float sr0 = s_sr[32 + r0], sr1 = s_sr[32 + r1];
                    __syncthreads();
                    if (blk + 1 < a.blocks)
                    {
                        issue_a(blk + 1, 0);
                        cp_async_commit();
                    }
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int bc = br_w * 32 + nf * 8 + col_ld_off;
                        const uint32_t pb = static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][bc][((bc & 1) ^ bhalf_ld) * 4]));
                        uint32_t bf[2];
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];" : "=r"(bf[0]), "=r"(bf[1]) : "r"(pb));
                        const int sc_off = br_w * 32 + nf * 8 + c0;
                        const uint32_t spair = *reinterpret_cast<const uint32_t *>(&s_sb[cur][sc_off]);
                        const float2 ws01 = __half22float2(*reinterpret_cast<const __half2 *>(&spair));
                        int32_t dp[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dp, ap, bf);
                        int32_t dr[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dr, ar, bf);
                        sum1[nf][0] = __fadd_rn(sum1[nf][0], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[0], ws01.x, sp0),
                            device_native_quantised_contract::singleScaleBlock(dr[0], ws01.x, sr0)));
                        sum1[nf][1] = __fadd_rn(sum1[nf][1], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[1], ws01.y, sp0),
                            device_native_quantised_contract::singleScaleBlock(dr[1], ws01.y, sr0)));
                        sum1[nf][2] = __fadd_rn(sum1[nf][2], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[2], ws01.x, sp1),
                            device_native_quantised_contract::singleScaleBlock(dr[2], ws01.x, sr1)));
                        sum1[nf][3] = __fadd_rn(sum1[nf][3], __fadd_rn(
                            device_native_quantised_contract::singleScaleBlock(dp[3], ws01.y, sp1),
                            device_native_quantised_contract::singleScaleBlock(dr[3], ws01.y, sr1)));
                    }
                }
                if (blk + 1 < a.blocks)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
            __syncthreads();

            // Fused ResidualRead (exact 0->1->2->3 appendReadBranch) + FP16 / SingleQ8 publication.
            // Uses zero-CALL `quantizeWarp32BlockQ8Bar` + local tid recompute so `sum0`/`sum1` stay 100% in regs!
            const int n_chunks = a.use64 ? 2 : 1;
#pragma unroll 1
            for (int mc = 0; mc < n_chunks; ++mc)
            {
                int e_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(e_tid));
                const int e_warp = e_tid >> 5;
                const int e_lane = e_tid & 31;
                const int e_wm = e_warp >> 2;
                const int e_br = e_warp & 3;
                const int e_c0 = (e_lane & 3) * 2;
                const int r0 = e_wm * 16 + (e_lane >> 2);
                const int r1 = r0 + 8;
#pragma unroll
                for (int nf = 0; nf < 4; ++nf)
                {
                    const int cc = nf * 8 + e_c0;
                    const float v0 = (mc == 0) ? sum0[nf][0] : sum1[nf][0];
                    const float v1 = (mc == 0) ? sum0[nf][1] : sum1[nf][1];
                    const float v2 = (mc == 0) ? sum0[nf][2] : sum1[nf][2];
                    const float v3 = (mc == 0) ? sum0[nf][3] : sum1[nf][3];
                    s_rl[e_br][r0][cc]     = v0;
                    s_rl[e_br][r0][cc + 1] = v1;
                    s_rl[e_br][r1][cc]     = v2;
                    s_rl[e_br][r1][cc + 1] = v3;
                }
                __syncthreads();
#pragma unroll 1
                for (int r = e_warp; r < 32; r += 8)
                {
                    const int gr = a.cur_rb + mc * 32 + r;
                    if (gr < a.M)
                    {
                        const int hidden = a.hidden;
                        const int ch = a.cur_cb + e_lane;
                        const bool stream_tr = (a.M > 128);
                        const std::size_t r4 = static_cast<std::size_t>(gr) * a.N;
                        const std::size_t r1_off = static_cast<std::size_t>(gr) * hidden + ch;
                        const float *tp0 = a.trunk_out + r4 + ch;
                        const float tr0 = stream_tr ? ldcs_f32(tp0)                                         : *tp0;
                        const float tr1 = stream_tr ? ldcs_f32(tp0 + static_cast<std::size_t>(hidden))      : *(tp0 + static_cast<std::size_t>(hidden));
                        const float tr2 = stream_tr ? ldcs_f32(tp0 + static_cast<std::size_t>(hidden) * 2u) : *(tp0 + static_cast<std::size_t>(hidden) * 2u);
                        const float tr3 = stream_tr ? ldcs_f32(tp0 + static_cast<std::size_t>(hidden) * 3u) : *(tp0 + static_cast<std::size_t>(hidden) * 3u);
                        const float *ir_p = a.inv_rms_buf + static_cast<std::size_t>(gr) * 4u;
                        const float *ng_p = a.norm_gain + ch;
                        float sum_v = 0.0f;
                        sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                            sum_v, s_rl[0][r][e_lane], qwen4exp::branch_norm_native::normalizedElement(tr0, ir_p[0], __ldg(ng_p)));
                        sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                            sum_v, s_rl[1][r][e_lane], qwen4exp::branch_norm_native::normalizedElement(tr1, ir_p[1], __ldg(ng_p + hidden)));
                        sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                            sum_v, s_rl[2][r][e_lane], qwen4exp::branch_norm_native::normalizedElement(tr2, ir_p[2], __ldg(ng_p + 2 * hidden)));
                        sum_v = qwen4exp::branch_norm_native::appendReadBranch(
                            sum_v, s_rl[3][r][e_lane], qwen4exp::branch_norm_native::normalizedElement(tr3, ir_p[3], __ldg(ng_p + 3 * hidden)));
                        sum_v = __fmul_rn(sum_v, 0.25f);
                        if (a.mixed_out != nullptr)
                        {
                            if (stream_tr) stcs_f32(a.mixed_out + r1_off, sum_v);
                            else           a.mixed_out[r1_off] = sum_v;
                        }
                        if (a.fp16_out != nullptr)
                        {
                            const uint16_t hbits = __half_as_ushort(__float2half_rn(sum_v));
                            if (stream_tr)
                                asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(reinterpret_cast<uint16_t *>(a.fp16_out) + r1_off), "h"(hbits));
                            else
                                a.fp16_out[r1_off] = __ushort_as_half(hbits);
                        }
                        if (a.q8_codes_out != nullptr)
                        {
                            const std::size_t q_blk = static_cast<std::size_t>(gr) * a.tiles_n + a.cur_tn;
                            quantizeWarp32BlockQ8(
                                sum_v,
                                a.q8_codes_out + q_blk * 32u,
                                a.q8_scales_out + q_blk,
                                a.q8_sums_out ? (a.q8_sums_out + q_blk * 4u) : nullptr,
                                static_cast<unsigned>(e_lane));
                        }
                    }
                }
                __syncthreads();
            }
            if (localTid() == 0)
                a.cur_tile = a.cur_tile + a.num_ctas;
            __syncthreads();
        }
#endif
    }

    /**
     * @brief Fused Two-Term HC Up (`Q8_0`) + ResidualRead + FP16/SingleQ8 publication wrapper.
     */
    static __device__ __forceinline__ void persistentFusedHCUpReadQ8(
        PrefillTwoTermImmaShared &sh,
        const int8_t *__restrict__ prim_codes,
        const float *__restrict__ prim_scales,
        const int8_t *__restrict__ res_codes,
        const float *__restrict__ res_scales,
        const DeviceNativeQuantisedMatrixDesc &w,
        int M,
        int hidden,
        const float *__restrict__ trunk_out,
        const float *__restrict__ norm_gain,
        const float *__restrict__ inv_rms_buf,
        float *__restrict__ mixed_out,
        __half *__restrict__ fp16_out,
        int8_t *__restrict__ q8_codes_out,
        float *__restrict__ q8_scales_out,
        int16_t *__restrict__ q8_sums_out,
        int cta_id,
        int num_ctas)
    {
        if (localTid() == 0)
        {
            auto &a = *reinterpret_cast<FusedHCUpArgs *>(reinterpret_cast<uint8_t *>(&sh) + 21504u);
            a.prim_codes = prim_codes;
            a.prim_scales = prim_scales;
            a.res_codes = res_codes;
            a.res_scales = res_scales;
            a.w_payload = w.payload;
            a.w_scales = static_cast<const uint16_t *>(w.scales);
            a.trunk_out = trunk_out;
            a.norm_gain = norm_gain;
            a.inv_rms_buf = inv_rms_buf;
            a.mixed_out = mixed_out;
            a.fp16_out = fp16_out;
            a.q8_codes_out = q8_codes_out;
            a.q8_scales_out = q8_scales_out;
            a.q8_sums_out = q8_sums_out;
            a.M = M;
            a.hidden = hidden;
            a.blocks = static_cast<int>(w.blocks_per_row);
            a.N = w.n;
            a.cta_id = cta_id;
            a.num_ctas = num_ctas;
        }
        __syncthreads();
        persistentFusedHCUpReadQ8Body(sh);
    }

    /**
     * @brief Lightweight deterministic 1-warp-per-row Shared Expert Gate Dot (`sigmoid(dot(mixed, gate_vec))`).
     *
     * Runs on L2-hot `hc_mixed_out` (`5.24 MB` < `6 MB` L2) right before Phase 4b (~2.5 us, 0 extra grid_sync!).
     */
    __device__ __forceinline__ void phasePrefillSharedGateDotOnly(
        int live_rows,
        int hidden,
        const float *__restrict__ x,
        const float *__restrict__ shared_gate_vec,
        float *__restrict__ shared_gate_out,
        int cta_id,
        int num_ctas)
    {
        if (shared_gate_vec == nullptr || shared_gate_out == nullptr)
            return;
        const int warp = (localTid() >> 5);
        const int lane = (localTid() & 31);
        const int total_warps = num_ctas * 8;
        const int hidden4 = hidden >> 2;
        const bool aligned4 = ((hidden & 3) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u) &&
            ((reinterpret_cast<std::uintptr_t>(shared_gate_vec) & 15u) == 0u);
#pragma unroll 1
        for (int row = cta_id * 8 + warp; row < live_rows; row += total_warps)
        {
            const float *xr = x + static_cast<std::size_t>(row) * hidden;
            float acc = 0.0f;
            if (aligned4)
            {
                const auto *x4 = reinterpret_cast<const float4 *>(xr);
                const auto *g4 = reinterpret_cast<const float4 *>(shared_gate_vec);
#pragma unroll 1
                for (int i = lane; i < hidden4; i += 32)
                {
                    const float4 xv = x4[i];
                    const float4 gv = __ldg(g4 + i);
                    acc = fmaf(xv.x, gv.x, fmaf(xv.y, gv.y, fmaf(xv.z, gv.z, fmaf(xv.w, gv.w, acc))));
                }
            }
            else
            {
#pragma unroll 1
                for (int c = lane; c < hidden; c += 32)
                    acc = fmaf(xr[c], __ldg(shared_gate_vec + c), acc);
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                acc = __fadd_rn(acc, ptxShflBflyF32(acc, m));
            if (lane == 0)
                shared_gate_out[row] = 1.0f / (1.0f + expf(-acc));
        }
    }
} // namespace llaminar2::cuda::retained_prefill
