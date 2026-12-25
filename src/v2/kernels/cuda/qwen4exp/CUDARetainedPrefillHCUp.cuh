/**
 * @file CUDARetainedPrefillHCUp.cuh
 * @brief Fused 96-layer HyperConnection Up (Two-Term Q8_0) + ResidualRead + FP16/SingleQ8 megakernel stage.
 *
 * Eliminates BOTH the 20.97 MB `normalized_out` write in Phase 1 AND the 41.94 MB `read_logits_out` R+W +
 * 20.97 MB `normalized_out` read + Phase 3b `grid_sync()` across all 48 HCFFN + 36 GDN + 12 QSA layers
 * (`-6.04 GB` DRAM traffic per PF595 pass!).
 *
 * Wave D2-C1 / PF-M2v5 Roofline Geometry:
 *  - Double-buffered `s_b[2][128][8]` (`8,192 B`) + `s_ap/s_ar` (`8,192 B`) + `s_sp/s_sr/s_sb` (`1,536 B`)
 *    hides 100% of `hc_up` weight latency while reusing each loaded weight tile across **`BM = 64` rows**
 *    for `M > 64` (`640` tiles at `M=512`, `160` tiles = `1.0` wave at `M=83`) and **`BM = 32` rows** for `M <= 64`.
 *  - Read-only 1-arg `FusedHCUpArgs` pocket at `sh + 21,504 B` (written ONCE before the tile loop) kills
 *    all caller `sptr(2..8)` live ranges before `sum0`/`sum1` (`0B` spills across ALL 40 prefill kernels!),
 *    while contiguous per-CTA `(tn, tm)` column-major partitioning (`[t_beg, t_end)`) removes per-tile
 *    `if (tid==0)` SMEM updates (`9 -> 5 BAR.SYNC`), keeps each 40 KB `hc_up` column tile hot in the exact
 *    same SM's L1/L2 across sibling CTAs, and explicit `ld.global` / `st.global` PTX removes generic `LD.E/ST.E`
 *    with branch-free 4B-packed Q8 stores (`0 BRA.DIV` stubs, `-10..-13 us/L`, `0-ULP`!).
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
        const void *w_mins;
        const float *trunk_out;
        const float *norm_gain;
        const float *inv_rms_buf;
        float *mixed_out;
        int8_t *q8_codes_out;
        float *q8_scales_out;
        int16_t *q8_sums_out;
        int M;
        int hidden;
        int blocks;
        int N;
        int tiles_n;
        int tiles_m;
        int t_beg;
        int t_end;
        int bm;
        uint32_t flags; ///< bit0=use64, bit1=sc_al16, bit2=stream_tr, bit3=use128
        uint32_t w_meta_layout;
    };

    /** @brief Separate mutable 2-slot SMEM handshake so `FusedHCUpArgs` stays 100% read-only (0 per-blk int-div!). */
    struct alignas(16) FusedHCUpCtrl
    {
        int tile_a;
        int tn_a;
        int rb_a;
        int tile_e;
        int tn_e;
        int rb_e;
        int mc_a;
        int mc_b;
    };

    template <uint8_t CB = 19u>
    static __device__ __forceinline__ void persistentFusedHCUpReadQ8Body(PrefillTwoTermImmaShared &sh)
    {
        static_assert(CB == 19u || CB == 4u || CB == 8u, "persistentFusedHCUpReadQ8Body supports Q8_0 (19), Q6_K (8), and IQ4_NL (4)");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda::prefill;
        constexpr std::size_t kCtrlOff = 21504u + 192u;
        static_assert(sizeof(FusedHCUpArgs) <= 192u && kCtrlOff + sizeof(FusedHCUpCtrl) <= sizeof(PrefillTwoTermImmaShared),
            "FusedHCUpArgs + FusedHCUpCtrl must fit in tail of PrefillTwoTermImmaShared (21504..22768)");

        uint8_t *raw = reinterpret_cast<uint8_t *>(&sh);
        const volatile FusedHCUpArgs &va = *reinterpret_cast<const volatile FusedHCUpArgs *>(raw + 21504u);
        auto &cm = *reinterpret_cast<FusedHCUpCtrl *>(raw + kCtrlOff);
        const volatile FusedHCUpCtrl &vc = cm;
        auto rdPtr = []<typename T>(T *const volatile &p) __attribute__((always_inline)) -> T * {
            std::uintptr_t v;
            asm volatile("ld.shared.u64 %0, [%1];"
                : "=l"(v)
                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(const_cast<const void *>(reinterpret_cast<const volatile void *>(&p))))));
            return reinterpret_cast<T *>(v);
        };
        auto *s_b     = reinterpret_cast<int32_t  (*)[128][8]>(raw);            // 8,192 B (XOR swizzled 16B)
        auto *s_ap    = reinterpret_cast<int32_t  (*)[64][8]>(raw + 8192u);     // 4,096 B (XOR swizzled 16B)
        auto *s_ar    = reinterpret_cast<int32_t  (*)[64][8]>(raw + 12288u);    // 4,096 B
        auto *s_sp    = reinterpret_cast<float    (*)[64]>(raw + 16384u);       //   512 B
        auto *s_sr    = reinterpret_cast<float    (*)[64]>(raw + 16896u);       //   512 B
        auto *s_sb    = reinterpret_cast<uint16_t (*)[128]>(raw + 17408u);      //   512 B (CB=19/4)
        auto *s_sb_lo = reinterpret_cast<float    (*)[128]>(raw + 17408u);      // 1,024 B (CB=8 dual-scale lo)
        auto *s_sb_hi = reinterpret_cast<float    (*)[128]>(raw + 18432u);      // 1,024 B (CB=8 dual-scale hi)
        auto *s_rl    = reinterpret_cast<float    (*)[32][32]>(raw);            // 16,384 B epilogue overlay
        (void)s_sb; (void)s_sb_lo; (void)s_sb_hi;

#pragma unroll 1
        for (;;)
        {
            if (vc.tile_a >= va.t_end)
                break;

            auto issue_b = [&](int stg, int blk) __attribute__((always_inline)) {
                int l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const int cb = vc.tn_a * 32;
                const int hidden = va.hidden;
                const int N = va.N;
                if constexpr (CB == 19u)
                {
                    const int cf = l_tid >> 1;    // 0..127 (br*32 + c)
                    const int br = cf >> 5;       // 0..3
                    const int c  = cf & 31;       // 0..31
                    const int h  = l_tid & 1;     // 0..1
                    const int gc = br * hidden + cb + c;
                    cp_async_cg_16_zfill_128(
                        &s_b[stg][cf][((cf & 1) ^ h) * 4],
                        rdPtr(va.w_payload) + (static_cast<std::size_t>(blk) * N + gc) * 32u + h * 16u, 16);
                    if (l_tid < 128)
                    {
                        const int br2 = l_tid >> 5;
                        const int c2  = l_tid & 31;
                        s_sb[stg][l_tid] = __ldg(
                            rdPtr(va.w_scales) + static_cast<std::size_t>(blk) * N + br2 * hidden + cb + c2);
                    }
                }
                else if constexpr (CB == 8u)
                {
                    // Q6_K (CB=8, 24B/blk): threads 0..127 decode 128 columns into XOR-swizzled s_b (disjoint from issue_a on 128..255!)
                    if (l_tid < 128)
                    {
                        using namespace ::llaminar2::cuda_native_quantised;
                        using namespace ::llaminar2::native_quantised_scale;
                        const int cf = l_tid;
                        const int br = cf >> 5;
                        const int c  = cf & 31;
                        const int gc = br * hidden + cb + c;
                        const std::size_t elem = static_cast<std::size_t>(blk) * N + gc;
                        const uint2 *p2 = reinterpret_cast<const uint2 *>(rdPtr(va.w_payload) + elem * 24u);
                        const uint2 q0 = __ldg(p2 + 0u);
                        const uint2 q1 = __ldg(p2 + 1u);
                        const uint2 qh = __ldg(p2 + 2u);
                        const int sw0 = (cf & 1) * 4;
                        const int sw1 = sw0 ^ 4;
                        *reinterpret_cast<uint4 *>(&s_b[stg][cf][sw0]) = make_uint4(
                            q6k_decode_4_signed(q0.x & 0x0F0F0F0Fu, (qh.x >> 0) & 0xFFu),
                            q6k_decode_4_signed(q0.y & 0x0F0F0F0Fu, (qh.x >> 8) & 0xFFu),
                            q6k_decode_4_signed(q1.x & 0x0F0F0F0Fu, (qh.x >> 16) & 0xFFu),
                            q6k_decode_4_signed(q1.y & 0x0F0F0F0Fu, (qh.x >> 24) & 0xFFu));
                        *reinterpret_cast<uint4 *>(&s_b[stg][cf][sw1]) = make_uint4(
                            q6k_decode_4_signed((q0.x >> 4) & 0x0F0F0F0Fu, (qh.y >> 0) & 0xFFu),
                            q6k_decode_4_signed((q0.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 8) & 0xFFu),
                            q6k_decode_4_signed((q1.x >> 4) & 0x0F0F0F0Fu, (qh.y >> 16) & 0xFFu),
                            q6k_decode_4_signed((q1.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 24) & 0xFFu));

                        DeviceNativeQuantisedMatrixDesc wd{};
                        wd.scales = rdPtr(va.w_scales);
                        wd.mins = rdPtr(va.w_mins);
                        wd.n = N;
                        wd.blocks_per_row = static_cast<uint32_t>(va.blocks);
                        wd.codebook_id = 8u;
                        wd.metadata_layout = static_cast<uint8_t>(va.w_meta_layout);
                        const auto mp = metadataPlanes(wd);
                        const auto meta = loadBlockMetadata<8>(mp, blockMajorAddress(mp, blk, gc, N));
                        const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        s_sb_lo[stg][cf] = ds.low;
                        s_sb_hi[stg][cf] = ds.high;
                    }
                }
                else
                {
                    // IQ4_NL (CB=4): threads 0..127 decode 128 columns into XOR-swizzled s_b (disjoint from issue_a on 128..255!)
                    if (l_tid < 128)
                    {
                        const int cf = l_tid;
                        const int br = cf >> 5;
                        const int c  = cf & 31;
                        const int gc = br * hidden + cb + c;
                        const uint8_t *wp = rdPtr(va.w_payload) + (static_cast<std::size_t>(blk) * N + gc) * 16u;
                        uint4 w4;
                        if ((reinterpret_cast<std::uintptr_t>(wp) & 15u) == 0u)
                        {
                            w4 = __ldg(reinterpret_cast<const uint4 *>(wp));
                        }
                        else
                        {
                            const auto *p32 = reinterpret_cast<const uint32_t *>(wp);
                            w4 = make_uint4(__ldg(p32 + 0), __ldg(p32 + 1), __ldg(p32 + 2), __ldg(p32 + 3));
                        }
                        uint32_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<4>(w4.x, lo0, hi0);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<4>(w4.y, lo1, hi1);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<4>(w4.z, lo2, hi2);
                        ::llaminar2::cuda_native_quantised::nibble_lut_decode_word<4>(w4.w, lo3, hi3);
                        const int sw0 = (cf & 1) * 4;
                        const int sw1 = sw0 ^ 4;
                        *reinterpret_cast<uint4 *>(&s_b[stg][cf][sw0]) = make_uint4(lo0, lo1, lo2, lo3);
                        *reinterpret_cast<uint4 *>(&s_b[stg][cf][sw1]) = make_uint4(hi0, hi1, hi2, hi3);
                        s_sb[stg][cf] = __ldg(rdPtr(va.w_scales) + static_cast<std::size_t>(blk) * N + gc);
                    }
                }
            };
            auto issue_a = [&](int astg, int blk, int row_off) __attribute__((always_inline)) {
                int l_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                const uint32_t fl = va.flags;
                const int n_threads_a = ((fl & 1u) != 0u) ? 128 : 64;
                const int a_off = (CB == 19u) ? 0 : 128;
                const int at = l_tid - a_off;
                if (at >= 0 && at < n_threads_a)
                {
                    const int r = at >> 1, ah = at & 1, gr = vc.rb_a + row_off + r;
                    const bool vr = gr < va.M;
                    const int blocks = va.blocks;
                    const std::size_t off = (static_cast<std::size_t>(gr) * blocks + blk) * 32u + ah * 16u;
                    const int sw = ((r & 1) ^ ah) * 4;
                    const int8_t *pc = rdPtr(va.prim_codes);
                    const int8_t *rc = rdPtr(va.res_codes);
                    const uint32_t dp = static_cast<uint32_t>(__cvta_generic_to_shared(&s_ap[astg][r][sw]));
                    const uint32_t dr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_ar[astg][r][sw]));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dp), "l"(vr ? (pc + off) : pc), "r"(vr ? 16 : 0));
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dr), "l"(vr ? (rc + off) : rc), "r"(vr ? 16 : 0));
                    if (ah == 0)
                    {
                        const std::size_t soff = static_cast<std::size_t>(gr) * blocks + blk;
                        const float *ps = rdPtr(va.prim_scales);
                        const float *rs = rdPtr(va.res_scales);
                        cp_async_ca_4_zfill(&s_sp[astg][r], vr ? (ps + soff) : ps, vr ? 4 : 0);
                        cp_async_ca_4_zfill(&s_sr[astg][r], vr ? (rs + soff) : rs, vr ? 4 : 0);
                    }
                }
            };

            float sum0[4][4] = {};
            float sum1[4][4] = {};
            float sum2[4][4] = {};
            float sum3[4][4] = {};
            issue_b(0, 0);
            issue_a(0, 0, 0);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

#pragma unroll 1
            for (int blk = 0; blk < va.blocks; ++blk)
            {
                const int cur = blk & 1;
                const bool use128 = (CB == 19u) && ((va.flags & 8u) != 0u);
                if (use128)
                {
                    issue_a(1, blk, 64);
                    cp_async_commit();
                }
                else if (blk + 1 < va.blocks)
                {
                    issue_b(cur ^ 1, blk + 1);
                    issue_a(cur ^ 1, blk + 1, 0);
                    cp_async_commit();
                }

                // Hoist B matrix fragments ONCE per K-block across all 2/4 row chunks; read FP16 scales from SMEM
                // per nf (-8 live regs across do_chunk -> strict 0B spills across all GDN/QSA/HCFFN modes, 0-ULP!).
                uint32_t bf_all[4][2];
                {
                    int l_tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                    const int warp = l_tid >> 5;
                    const int lane = l_tid & 31;
                    const int br_w = warp & 3;
                    const int col_ld_off = lane & 7;
                    const int bhalf_ld = (lane >> 3) & 1;
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const int bc = br_w * 32 + nf * 8 + col_ld_off;
                        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];"
                            : "=r"(bf_all[nf][0]), "=r"(bf_all[nf][1])
                            : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_b[cur][bc][((bc & 1) ^ bhalf_ld) * 4]))));
                    }
                }

                auto do_chunk = [&](int astg, int ro, float (&sm)[4][4], float (&sm_r)[4][4]) __attribute__((always_inline)) {
                    int l_tid;
                    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l_tid));
                    const int warp = l_tid >> 5;
                    const int lane = l_tid & 31;
                    const int wm = warp >> 2;
                    const int br_w = warp & 3;
                    const int c0 = (lane & 3) * 2;
                    const int row_ld0 = wm * 16 + (lane & 15);
                    const int swz_a = ((row_ld0 & 1) ^ (lane >> 4)) * 4;
                    const int r0 = wm * 16 + (lane >> 2);
                    const int r1 = r0 + 8;

                    if constexpr (CB == 8u)
                    {
                        {
                            uint32_t ap[4];
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(ap[0]), "=r"(ap[1]), "=r"(ap[2]), "=r"(ap[3])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ap[astg][ro + row_ld0][swz_a]))));
                            const float sp0 = s_sp[astg][ro + r0], sp1 = s_sp[astg][ro + r1];
#pragma unroll
                            for (int nf = 0; nf < 4; ++nf)
                            {
                                const int sc_c = br_w * 32 + nf * 8 + c0;
                                const float2 wlo = *reinterpret_cast<const float2 *>(&s_sb_lo[cur][sc_c]);
                                const float2 whi = *reinterpret_cast<const float2 *>(&s_sb_hi[cur][sc_c]);
                                int32_t dpl[4] = {0, 0, 0, 0}, dph[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dpl[0]), "+r"(dpl[1]), "+r"(dpl[2]), "+r"(dpl[3]) : "r"(ap[0]), "r"(ap[1]), "r"(bf_all[nf][0]));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(dph[0]), "+r"(dph[1]), "+r"(dph[2]), "+r"(dph[3]) : "r"(ap[2]), "r"(ap[3]), "r"(bf_all[nf][1]));
                                sm[nf][0] = __fadd_rn(sm[nf][0], device_native_quantised_contract::dualScaleBlock(dpl[0], dph[0], wlo.x, whi.x, sp0));
                                sm[nf][1] = __fadd_rn(sm[nf][1], device_native_quantised_contract::dualScaleBlock(dpl[1], dph[1], wlo.y, whi.y, sp0));
                                sm[nf][2] = __fadd_rn(sm[nf][2], device_native_quantised_contract::dualScaleBlock(dpl[2], dph[2], wlo.x, whi.x, sp1));
                                sm[nf][3] = __fadd_rn(sm[nf][3], device_native_quantised_contract::dualScaleBlock(dpl[3], dph[3], wlo.y, whi.y, sp1));
                            }
                        }
                        {
                            uint32_t ar[4];
                            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                                : "=r"(ar[0]), "=r"(ar[1]), "=r"(ar[2]), "=r"(ar[3])
                                : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ar[astg][ro + row_ld0][swz_a]))));
                            const float sr0 = s_sr[astg][ro + r0], sr1 = s_sr[astg][ro + r1];
#pragma unroll
                            for (int nf = 0; nf < 4; ++nf)
                            {
                                const int sc_c = br_w * 32 + nf * 8 + c0;
                                const float2 wlo = *reinterpret_cast<const float2 *>(&s_sb_lo[cur][sc_c]);
                                const float2 whi = *reinterpret_cast<const float2 *>(&s_sb_hi[cur][sc_c]);
                                int32_t drl[4] = {0, 0, 0, 0}, drh[4] = {0, 0, 0, 0};
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(drl[0]), "+r"(drl[1]), "+r"(drl[2]), "+r"(drl[3]) : "r"(ar[0]), "r"(ar[1]), "r"(bf_all[nf][0]));
                                asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                                    : "+r"(drh[0]), "+r"(drh[1]), "+r"(drh[2]), "+r"(drh[3]) : "r"(ar[2]), "r"(ar[3]), "r"(bf_all[nf][1]));
                                sm_r[nf][0] = __fadd_rn(sm_r[nf][0], device_native_quantised_contract::dualScaleBlock(drl[0], drh[0], wlo.x, whi.x, sr0));
                                sm_r[nf][1] = __fadd_rn(sm_r[nf][1], device_native_quantised_contract::dualScaleBlock(drl[1], drh[1], wlo.y, whi.y, sr0));
                                sm_r[nf][2] = __fadd_rn(sm_r[nf][2], device_native_quantised_contract::dualScaleBlock(drl[2], drh[2], wlo.x, whi.x, sr1));
                                sm_r[nf][3] = __fadd_rn(sm_r[nf][3], device_native_quantised_contract::dualScaleBlock(drl[3], drh[3], wlo.y, whi.y, sr1));
                            }
                        }
                        return;
                    }

                    uint32_t ap[4], ar[4];
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(ap[0]), "=r"(ap[1]), "=r"(ap[2]), "=r"(ap[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ap[astg][ro + row_ld0][swz_a]))));
                    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(ar[0]), "=r"(ar[1]), "=r"(ar[2]), "=r"(ar[3])
                        : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&s_ar[astg][ro + row_ld0][swz_a]))));
                    const float sp0 = s_sp[astg][ro + r0], sp1 = s_sp[astg][ro + r1];
                    const float sr0 = s_sr[astg][ro + r0], sr1 = s_sr[astg][ro + r1];
#pragma unroll
                    for (int nf = 0; nf < 4; ++nf)
                    {
                        const uint32_t spair = *reinterpret_cast<const uint32_t *>(&s_sb[cur][br_w * 32 + nf * 8 + c0]);
                        const float2 ws = __half22float2(*reinterpret_cast<const __half2 *>(&spair));
                        int32_t dp[4] = {0, 0, 0, 0};
                        int32_t dr[4] = {0, 0, 0, 0};
                        mma_m16n8k32_s8(dp, ap, bf_all[nf]);
                        mma_m16n8k32_s8(dr, ar, bf_all[nf]);
                        if constexpr (CB == 4u)
                        {
                            // Exact 0-ULP separate primary/residual fold matching dispatchTwoTermImmaGemmAll19<4>!
                            sm[nf][0]   = __fadd_rn(sm[nf][0],   device_native_quantised_contract::singleScaleBlock(dp[0], ws.x, sp0));
                            sm[nf][1]   = __fadd_rn(sm[nf][1],   device_native_quantised_contract::singleScaleBlock(dp[1], ws.y, sp0));
                            sm[nf][2]   = __fadd_rn(sm[nf][2],   device_native_quantised_contract::singleScaleBlock(dp[2], ws.x, sp1));
                            sm[nf][3]   = __fadd_rn(sm[nf][3],   device_native_quantised_contract::singleScaleBlock(dp[3], ws.y, sp1));
                            sm_r[nf][0] = __fadd_rn(sm_r[nf][0], device_native_quantised_contract::singleScaleBlock(dr[0], ws.x, sr0));
                            sm_r[nf][1] = __fadd_rn(sm_r[nf][1], device_native_quantised_contract::singleScaleBlock(dr[1], ws.y, sr0));
                            sm_r[nf][2] = __fadd_rn(sm_r[nf][2], device_native_quantised_contract::singleScaleBlock(dr[2], ws.x, sr1));
                            sm_r[nf][3] = __fadd_rn(sm_r[nf][3], device_native_quantised_contract::singleScaleBlock(dr[3], ws.y, sr1));
                        }
                        else
                        {
                            sm[nf][0] = __fadd_rn(sm[nf][0], __fadd_rn(
                                device_native_quantised_contract::singleScaleBlock(dp[0], ws.x, sp0),
                                device_native_quantised_contract::singleScaleBlock(dr[0], ws.x, sr0)));
                            sm[nf][1] = __fadd_rn(sm[nf][1], __fadd_rn(
                                device_native_quantised_contract::singleScaleBlock(dp[1], ws.y, sp0),
                                device_native_quantised_contract::singleScaleBlock(dr[1], ws.y, sr0)));
                            sm[nf][2] = __fadd_rn(sm[nf][2], __fadd_rn(
                                device_native_quantised_contract::singleScaleBlock(dp[2], ws.x, sp1),
                                device_native_quantised_contract::singleScaleBlock(dr[2], ws.x, sr1)));
                            sm[nf][3] = __fadd_rn(sm[nf][3], __fadd_rn(
                                device_native_quantised_contract::singleScaleBlock(dp[3], ws.y, sp1),
                                device_native_quantised_contract::singleScaleBlock(dr[3], ws.y, sr1)));
                        }
                    }
                };
                const int astg0 = use128 ? 0 : cur;
                do_chunk(astg0, 0, sum0, sum2);
                if ((va.flags & 1u) != 0u)
                    do_chunk(astg0, 32, sum1, sum3);
                if constexpr (CB == 19u)
                {
                    if (use128)
                    {
                        cp_async_wait<0>();
                        __syncthreads();
                        if (blk + 1 < va.blocks)
                        {
                            issue_b(cur ^ 1, blk + 1);
                            issue_a(0, blk + 1, 0);
                            cp_async_commit();
                        }
                        do_chunk(1, 0, sum2, sum2);
                        do_chunk(1, 32, sum3, sum3);
                    }
                }
                if (blk + 1 < va.blocks)
                {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
            // Wait for all warps to finish reading s_b/s_sb/s_ap/s_ar on the final K-block before reusing SMEM!
            __syncthreads();
            // Race-free 2-slot SMEM handshake + zero-reg SMEM staging for norm_gain[4][32] & inv_rms[32] (`-5.12 us/L`!)
            {
                const int lt = localTid();
                if (lt == 0)
                    cm.mc_a = 0;
                if (lt < 128)
                {
                    const int br = lt >> 5;
                    const int cc = lt & 31;
                    const int hidden_c = va.hidden;
                    const int ch_g = vc.tn_a * 32 + cc;
                    reinterpret_cast<float (*)[32]>(raw + 18688u)[br][cc] = (ch_g < hidden_c)
                        ? __ldg(rdPtr(va.norm_gain) + static_cast<std::size_t>(br) * hidden_c + ch_g)
                        : 0.0f;
                }
            }
            __syncthreads();

#pragma unroll 1
            for (;;)
            {
                int e_tid;
                asm volatile("mov.u32 %0, %%tid.x;" : "=r"(e_tid));
                const int mc_s = vc.mc_a;
                if (e_tid == 0)
                {
                    cm.mc_b = mc_s;
                    cm.tile_e = cm.tile_a;
                    cm.tn_e = cm.tn_a;
                    cm.rb_e = cm.rb_a;
                }
                if (e_tid < 32)
                {
                    const int gr_i = vc.rb_a + mc_s * 32 + e_tid;
                    reinterpret_cast<float4 *>(raw + 18176u)[e_tid] = (gr_i < va.M)
                        ? *reinterpret_cast<const float4 *>(rdPtr(va.inv_rms_buf) + static_cast<std::size_t>(gr_i) * 4u)
                        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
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
                    const int c0s = cc ^ ((r0 & 3) * 8);
                    const int c1s = cc ^ ((r1 & 3) * 8);
                    float v0, v1, v2, v3;
                    if constexpr (CB == 4u || CB == 8u)
                    {
                        v0 = device_fp32_contract::add((mc_s == 0) ? sum0[nf][0] : sum1[nf][0], (mc_s == 0) ? sum2[nf][0] : sum3[nf][0]);
                        v1 = device_fp32_contract::add((mc_s == 0) ? sum0[nf][1] : sum1[nf][1], (mc_s == 0) ? sum2[nf][1] : sum3[nf][1]);
                        v2 = device_fp32_contract::add((mc_s == 0) ? sum0[nf][2] : sum1[nf][2], (mc_s == 0) ? sum2[nf][2] : sum3[nf][2]);
                        v3 = device_fp32_contract::add((mc_s == 0) ? sum0[nf][3] : sum1[nf][3], (mc_s == 0) ? sum2[nf][3] : sum3[nf][3]);
                    }
                    else
                    {
                        v0 = (mc_s == 0) ? sum0[nf][0] : ((mc_s == 1) ? sum1[nf][0] : ((mc_s == 2) ? sum2[nf][0] : sum3[nf][0]));
                        v1 = (mc_s == 0) ? sum0[nf][1] : ((mc_s == 1) ? sum1[nf][1] : ((mc_s == 2) ? sum2[nf][1] : sum3[nf][1]));
                        v2 = (mc_s == 0) ? sum0[nf][2] : ((mc_s == 1) ? sum1[nf][2] : ((mc_s == 2) ? sum2[nf][2] : sum3[nf][2]));
                        v3 = (mc_s == 0) ? sum0[nf][3] : ((mc_s == 1) ? sum1[nf][3] : ((mc_s == 2) ? sum2[nf][3] : sum3[nf][3]));
                    }
                    *reinterpret_cast<float2 *>(&s_rl[e_br][r0][c0s]) = make_float2(v0, v1);
                    *reinterpret_cast<float2 *>(&s_rl[e_br][r1][c1s]) = make_float2(v2, v3);
                }
                __syncthreads();

                // Single compact epilogue loop: SMEM-staged norm_gain/inv_rms + 1-row trunk pipeline + per-warp BarDyn Q8!
                const int mc_e = vc.mc_b;
                const uint32_t fl = va.flags;
                const int mc_lim = ((fl & 8u) != 0u) ? 4 : (((fl & 1u) != 0u) ? 2 : 1);
                if (e_tid == 0)
                {
                    const int mc_next = mc_e + 1;
                    cm.mc_a = mc_next;
                    if (mc_next >= mc_lim)
                    {
                        cm.tile_a = cm.tile_e + 1;
                        const int next_rb = cm.rb_e + va.bm;
                        if (next_rb < va.tiles_m * va.bm)
                        {
                            cm.tn_a = cm.tn_e;
                            cm.rb_a = next_rb;
                        }
                        else
                        {
                            cm.tn_a = cm.tn_e + 1;
                            cm.rb_a = 0;
                        }
                    }
                }
                auto *s_qmax = reinterpret_cast<float  (*)[32]>(raw + 16384u);
                auto *s_q8   = reinterpret_cast<int8_t (*)[32]>(raw + 17408u);
                const int tn = vc.tn_e;
                const int hidden_c = va.hidden;
                const int ch = tn * 32 + e_lane;
                const int gr0 = vc.rb_e + mc_e * 32 + e_warp;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                if (gr0 < va.M)
                {
                    const float *tp = rdPtr(va.trunk_out) + static_cast<std::size_t>(gr0) * va.N + ch;
                    t0 = ldcs_f32(tp);
                    t1 = ldcs_f32(tp + hidden_c);
                    t2 = ldcs_f32(tp + static_cast<std::size_t>(hidden_c) * 2u);
                    t3 = ldcs_f32(tp + static_cast<std::size_t>(hidden_c) * 3u);
                }
#pragma unroll 1
                for (int it = 0; it < 4; ++it)
                {
                    const int r = e_warp + it * 8;
                    const int gr = vc.rb_e + mc_e * 32 + r;
                    const bool active = (gr < va.M);
                    float nt0 = 0.0f, nt1 = 0.0f, nt2 = 0.0f, nt3 = 0.0f;
                    if (it + 1 < 4 && (gr + 8) < va.M)
                    {
                        const float *tp = rdPtr(va.trunk_out) + static_cast<std::size_t>(gr + 8) * va.N + ch;
                        nt0 = ldcs_f32(tp);
                        nt1 = ldcs_f32(tp + hidden_c);
                        nt2 = ldcs_f32(tp + static_cast<std::size_t>(hidden_c) * 2u);
                        nt3 = ldcs_f32(tp + static_cast<std::size_t>(hidden_c) * 3u);
                    }
                    float sv = 0.0f;
                    if (active)
                    {
                        const int ls = e_lane ^ ((r & 3) * 8);
                        const float4 irv = reinterpret_cast<const float4 *>(raw + 18176u)[r];
                        const auto *ng_s = reinterpret_cast<const float (*)[32]>(raw + 18688u);
                        sv = qwen4exp::branch_norm_native::appendReadBranch(
                            sv, s_rl[0][r][ls], qwen4exp::branch_norm_native::normalizedElement(t0, irv.x, ng_s[0][e_lane]));
                        sv = qwen4exp::branch_norm_native::appendReadBranch(
                            sv, s_rl[1][r][ls], qwen4exp::branch_norm_native::normalizedElement(t1, irv.y, ng_s[1][e_lane]));
                        sv = qwen4exp::branch_norm_native::appendReadBranch(
                            sv, s_rl[2][r][ls], qwen4exp::branch_norm_native::normalizedElement(t2, irv.z, ng_s[2][e_lane]));
                        sv = qwen4exp::branch_norm_native::appendReadBranch(
                            sv, s_rl[3][r][ls], qwen4exp::branch_norm_native::normalizedElement(t3, irv.w, ng_s[3][e_lane]));
                        sv = __fmul_rn(sv, 0.25f);
                        float *mix_p = rdPtr(va.mixed_out);
                        if (mix_p != nullptr)
                        {
                            float *mp = mix_p + static_cast<std::size_t>(gr) * hidden_c + ch;
                            if ((va.flags & 4u) != 0u) stcs_f32(mp, sv);
                            else                       asm volatile("st.global.f32 [%0], %1;" :: "l"(mp), "f"(sv));
                        }
                    }
                    int8_t *qc_p = rdPtr(va.q8_codes_out);
                    if (qc_p != nullptr)
                    {
                        const std::size_t q_blk = active ? (static_cast<std::size_t>(gr) * va.tiles_n + tn) : 0u;
                        int16_t *qs_sum = rdPtr(va.q8_sums_out);
                        quantizeWarp32BlockQ8WarpBar<true, false>(
                            active,
                            sv,
                            s_qmax,
                            s_q8,
                            qc_p + q_blk * 32u,
                            rdPtr(va.q8_scales_out) + q_blk,
                            qs_sum ? (qs_sum + q_blk * 4u) : nullptr,
                            static_cast<unsigned>(e_warp),
                            static_cast<unsigned>(e_lane));
                    }
                    t0 = nt0; t1 = nt1; t2 = nt2; t3 = nt3;
                }
                __syncthreads();
                if (vc.mc_a >= mc_lim)
                    break;
            }
        }
#endif
    }

    /**
     * @brief Fused Two-Term HC Up (`Q8_0` or `IQ4_NL`) + ResidualRead + SingleQ8 publication wrapper (`0-ULP` exact).
     */
    template <uint8_t CB = 19u>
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
        int8_t *__restrict__ q8_codes_out,
        float *__restrict__ q8_scales_out,
        int16_t *__restrict__ q8_sums_out,
        int cta_id,
        int num_ctas)
    {
        static_assert(CB == 19u || CB == 4u || CB == 8u, "persistentFusedHCUpReadQ8 supports Q8_0 (19), Q6_K (8), and IQ4_NL (4)");
        if (M <= 0 || hidden <= 0 || w.blocks_per_row == 0u || w.n <= 0 || num_ctas <= 0)
            return;
        if (localTid() == 0)
        {
            auto &a = *reinterpret_cast<FusedHCUpArgs *>(reinterpret_cast<uint8_t *>(&sh) + 21504u);
            const auto *wsc = static_cast<const uint16_t *>(w.scales);
            const bool use128 = (CB == 19u) && (M >= 256);
            const bool use64 = (M > 64);
            const int bm = use128 ? 128 : (use64 ? 64 : 32);
            const int tn_all = hidden >> 5;
            const int tm_all = (M + bm - 1) / bm;
            const int total = tm_all * tn_all;
            const bool sc_al = ((hidden & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(wsc) & 15u) == 0u);
            const int t_beg = (cta_id * total) / num_ctas;
            a.prim_codes = prim_codes;
            a.prim_scales = prim_scales;
            a.res_codes = res_codes;
            a.res_scales = res_scales;
            a.w_payload = w.payload;
            a.w_scales = wsc;
            a.w_mins = w.mins;
            a.trunk_out = trunk_out;
            a.norm_gain = norm_gain;
            a.inv_rms_buf = inv_rms_buf;
            a.mixed_out = mixed_out;
            a.q8_codes_out = q8_codes_out;
            a.q8_scales_out = q8_scales_out;
            a.q8_sums_out = q8_sums_out;
            a.M = M;
            a.hidden = hidden;
            a.blocks = static_cast<int>(w.blocks_per_row);
            a.N = w.n;
            a.tiles_n = tn_all;
            a.tiles_m = tm_all;
            a.t_beg = t_beg;
            a.t_end = ((cta_id + 1) * total) / num_ctas;
            a.bm = bm;
            a.flags = (use64 ? 1u : 0u) | (sc_al ? 2u : 0u) | ((M > 128) ? 4u : 0u) | (use128 ? 8u : 0u);
            a.w_meta_layout = static_cast<uint32_t>(w.metadata_layout);
            auto &cm = *reinterpret_cast<FusedHCUpCtrl *>(reinterpret_cast<uint8_t *>(&sh) + 21504u + 192u);
            const int tn0 = t_beg / tm_all;
            cm.tile_a = t_beg;
            cm.tn_a = tn0;
            cm.rb_a = (t_beg - tn0 * tm_all) * bm;
        }
        __syncthreads();
        persistentFusedHCUpReadQ8Body<CB>(sh);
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
