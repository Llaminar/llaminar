/**
 * @file CUDAGroupedVerifierHCFFNRoofline.cuh
 * @brief Roofline 32-col Dual Gate+Up+SwiGLU-Q8 (`DP4A` `r_cnt <= 4` + 1-PASS `ldmatrix` IMMA `r_cnt >= 5`),
 *        Zero-Barrier Independent-Warp `32`-col `Q5_1`/`Q5_K` Routed Down (`WARP32_0BAR`),
 *        1-PASS `256`-col `Q8_0` IMMA Routed Down, and `128`-col Coalesced Pipelined Routed Down
 *        helpers for `CUDAGroupedVerifierHCFFN` (`M = 1..16`, strict 0-ULP, 0B spills).
 *
 * Eliminates the separate FP32 Gate/Up DRAM round-trip, standalone Phase 3b SwiGLU-Q8 pre-pass,
 * and 1 full `grid.sync()` per layer across `ShardQ45a`, `ShardQ45b`, `ShardQ6`, `ShardIQa`,
 * `ShardIQb`, `ShardIQd`, and `ShardHomA1`, precomputes L1-hot `act_sums` (hidden in Phase 2b)
 * and inline `rt_q8_asum` (free in Phase 3a quantization), upgrades `r_cnt >= 5` on `ShardQ45a`
 * and `ShardQ45b` to 1-PASS `ldmatrix` IMMA for both Gate+Up and Routed Down, and runs `Q5_1`
 * Routed Down with zero CTA barriers across 1,280 independent warps (`2xLDG.128` contiguous
 * 128B-aligned loads + `gcd(5,32)==1` bank-conflict-free SMEM deinterleave).
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaminar2::cuda::grouped_verifier_hc_ffn
{
    namespace roofline_detail
    {
        __device__ __forceinline__ unsigned readTidFresh()
        {
#if defined(__CUDA_ARCH__)
            unsigned t;
            asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
            return t;
#else
            return threadIdx.x;
#endif
        }

        struct alignas(16) GvDualGuArgs
        {
            const DeviceNativeQuantisedMatrixDesc *wg;
            const DeviceNativeQuantisedMatrixDesc *wu;
            const std::int32_t *packed_rows;
            const int8_t *act_codes;
            const float *act_scales;
            const std::int16_t *act_sums;
            int8_t *rt_q8_c;
            float *rt_q8_s;
            std::int16_t *rt_q8_asum;
            const uint32_t *smem_iq3_lut;
            unsigned kb;
            unsigned bps;
            unsigned col_base32;
            unsigned start_row;
            unsigned rt_tiles32;
            unsigned blk_idx;
            int r_cnt;
        };
        static_assert(sizeof(GvDualGuArgs) <= 128u);

        /**
         * @brief Exact 0-ULP Q8_0 32-element block quantization matching `verifierQuantizeBlock32`
         *        with optional `int16_t` block byte-sum publication (`rt_q8_asum`) and optional
         *        Q2_0 4x4 inner transpose (when `AllowTransQ20 && dst_asum != nullptr`).
         */
        template <bool AllowTransQ20 = false>
        static __device__ __forceinline__ void quantBlock32OptAsum(
            float val,
            int8_t *__restrict__ dst_codes,
            float *__restrict__ dst_scale,
            std::int16_t *__restrict__ dst_asum,
            unsigned lane)
        {
            float amax = fabsf(val);
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
            const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
            const float inv = 1.0f / scale;
            if (lane == 0u)
                *dst_scale = scale;
            const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, val * inv))));
            if constexpr (AllowTransQ20)
            {
                const unsigned dst_lane = (dst_asum != nullptr)
                    ? ((lane & 16u) | ((lane & 3u) << 2) | ((lane >> 2) & 3u))
                    : lane;
                dst_codes[dst_lane] = static_cast<int8_t>(q);
            }
            else
            {
                dst_codes[lane] = static_cast<int8_t>(q);
            }
            if (dst_asum != nullptr)
            {
                int32_t qs = q;
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1)
                    qs += __shfl_xor_sync(0xffffffffu, qs, mask);
                if (lane == 0u)
                    *dst_asum = static_cast<std::int16_t>(qs);
            }
        }

        /**
         * @brief Single-CTA precomputation of L1-hot `int16_t` 32-element Q8 activation byte sums
         *        (`live_rows * (hidden / 32)` entries) into dead `scratch_off[1]` during Phase 2b.
         */
        static __device__ __noinline__ void precomputeVerifierActSums(
            const int8_t *__restrict__ act_codes,
            std::int16_t *__restrict__ act_sums,
            int live_rows,
            int hidden)
        {
            const unsigned total_blks = static_cast<unsigned>(live_rows) * static_cast<unsigned>(hidden >> 5);
            const unsigned tid = readTidFresh();
#pragma unroll 1
            for (unsigned bi = tid; bi < total_blks; bi += 256u)
            {
                const int4 *a4 = reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(bi) * 32u);
                const int4 al = __ldg(a4);
                const int4 ah = __ldg(a4 + 1);
                int32_t s = __dp4a(al.x, 0x01010101, 0);
                s = __dp4a(al.y, 0x01010101, s);
                s = __dp4a(al.z, 0x01010101, s);
                s = __dp4a(al.w, 0x01010101, s);
                s = __dp4a(ah.x, 0x01010101, s);
                s = __dp4a(ah.y, 0x01010101, s);
                s = __dp4a(ah.z, 0x01010101, s);
                s = __dp4a(ah.w, 0x01010101, s);
                act_sums[bi] = static_cast<std::int16_t>(s);
            }
        }

        struct alignas(16) GvDown128Args
        {
            const DeviceNativeQuantisedMatrixDesc *w;
            const std::int32_t *packed_rows;
            const int8_t *rt_q8_c;
            const float *rt_q8_s;
            float *dst_out;
            unsigned col_base128;
            unsigned row_base;
            int r_cnt;
            int dst_stride_n;
            int top_k;
        };
        static_assert(sizeof(GvDown128Args) <= 128u);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        static __device__ __forceinline__ constexpr uint32_t iq3ApplySigns(uint32_t grid, uint32_t nibble)
        {
            const uint32_t low_bits = ((nibble & 0x0fu) * 0x00204081u) & 0x01010101u;
            return (grid ^ (low_bits * 0xffu)) + low_bits;
        }
#endif

        /**
         * @brief Fused 32-col Dual Gate+Up+SwiGLU-Q8 DP4A engine for `1 <= r_cnt <= 4`, `kb <= 16` (0-ULP!).
         *
         * Uses `sh.proj8.partials32[2][16][4][32]` (`[0..16,384 B)`, disjoint from `sh.dp16.iq2_lut`
         * at `22,016 B`), accumulates each K-partition in exact ascending block order with 1-block-ahead
         * weight prefetching and coalesced 6b/12b code-plane loads, reduces across `p = 0..kb-1` in
         * exact ascending order, and quantizes SwiGLU directly into `rt_q8_c`/`rt_q8_s`.
         */
        template <uint8_t CB, bool PrimaryOnly = true, bool UsePrecomputedSums = false, bool PublishRtAsum = false, bool AllowTransQ20 = false>
        static __device__ __forceinline__ void gvLargeQuantDualGateUpDp4a32(
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            auto &sh = *sh_ptr;
            const auto *a_ptr = reinterpret_cast<const GvDualGuArgs *>(
                reinterpret_cast<const unsigned char *>(sh_ptr) + 23040u);
            static_assert(sizeof(sh.proj8.partials32) <= 22016u,
                          "partials32 must remain disjoint from sh.dp16.iq2_lut");

            const DeviceNativeQuantisedMatrixDesc &wg = *a_ptr->wg;
            const DeviceNativeQuantisedMatrixDesc &wu = *a_ptr->wu;
            const unsigned kb = a_ptr->kb;
            const unsigned bps = a_ptr->bps;
            const unsigned col_base32 = a_ptr->col_base32;
            const int r_cnt = a_ptr->r_cnt;
            const std::int32_t *__restrict__ packed_rows = a_ptr->packed_rows;
            const int8_t *__restrict__ act_codes = a_ptr->act_codes;
            const float *__restrict__ act_scales = a_ptr->act_scales;
            const std::int16_t *__restrict__ act_sums = a_ptr->act_sums;
            const uint32_t *__restrict__ smem_iq3_lut = a_ptr->smem_iq3_lut;
            (void)act_sums;

            const unsigned tf = readTidFresh();
            const unsigned warp = tf >> 5;
            const unsigned lane = tf & 31u;
            const unsigned n = static_cast<unsigned>(wg.n);
            const unsigned blocks = static_cast<unsigned>(wg.blocks_per_row);
            const unsigned K = blocks * 32u;
            const unsigned col = col_base32 + lane;
            const bool valid_col = (col < n);

            uint32_t sr_pack = 0u;
#pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                if (r < r_cnt)
                    sr_pack |= (static_cast<uint32_t>(__ldg(packed_rows + r) >> 8) & 0xFFu) << (r * 8);
            }

            auto run_form = [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                if constexpr ((CB == 0u || CB == 5u || CB == 24u) && PrimaryOnly)
                {
                    // Fused single-pass Gate+Up (1x activation loads, 2x DRAM MLP) + 1-blk-ahead uint4 pipeline (0B spills!).
                    const auto *g_u4 = reinterpret_cast<const uint4 *>(wg.payload);
                    const auto *u_u4 = reinterpret_cast<const uint4 *>(wu.payload);
#pragma unroll 1
                    for (unsigned p = warp; p < kb; p += 8u)
                    {
                        const unsigned b0 = p * bps;
                        const unsigned b1 = min(blocks, b0 + bps);
                        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                        if (valid_col && b0 < b1)
                        {
                            uint32_t sb_blk_g = ~0u, sb_blk_u = ~0u;
                            uint32_t sb_raw_g = 0u, sb_raw_u = 0u;
                            (void)sb_blk_g; (void)sb_blk_u; (void)sb_raw_g; (void)sb_raw_u;
                            std::size_t elem = static_cast<std::size_t>(b0) * n + col;
                            uint4 vg_c = grouped_verifier::ldGlobalCsU4(g_u4 + elem);
                            uint4 vu_c = grouped_verifier::ldGlobalCsU4(u_u4 + elem);
                            uint16_t gs_c = 0u, us_c = 0u;
                            (void)gs_c; (void)us_c;
                            if constexpr (CB == 0u)
                            {
                                gs_c = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(wg.scales) + elem);
                                us_c = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(wu.scales) + elem);
                            }
                            auto dp_u4 = [](const uint4 &v, const int4 &al, const int4 &ah) __attribute__((always_inline)) -> int32_t {
                                int32_t d = 0;
                                const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
                                const int32_t alo[4] = {al.x, al.y, al.z, al.w};
                                const int32_t ahi[4] = {ah.x, ah.y, ah.z, ah.w};
#pragma unroll
                                for (int g = 0; g < 4; ++g)
                                {
                                    uint32_t lo = 0u, hi = 0u;
                                    if constexpr (CB == 0u)
                                    {
                                        lo = __vsub4(raw[g] & 0x0F0F0F0Fu, 0x08080808u);
                                        hi = __vsub4((raw[g] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                    }
                                    else if constexpr (CB == 5u)
                                    {
                                        lo = raw[g] & 0x0F0F0F0Fu;
                                        hi = (raw[g] >> 4) & 0x0F0F0F0Fu;
                                    }
                                    else
                                    {
                                        nibble_lut_decode_word<CB>(raw[g], lo, hi);
                                    }
                                    d = __dp4a(static_cast<int32_t>(lo), alo[g], d);
                                    d = __dp4a(static_cast<int32_t>(hi), ahi[g], d);
                                }
                                return d;
                            };
#pragma unroll 1
                            for (unsigned b = b0; b < b1; ++b)
                            {
                                uint4 vg_n{}, vu_n{};
                                uint16_t gs_n = 0u, us_n = 0u;
                                (void)gs_n; (void)us_n;
                                if (b + 1u < b1)
                                {
                                    const std::size_t en = elem + n;
                                    vg_n = grouped_verifier::ldGlobalCsU4(g_u4 + en);
                                    vu_n = grouped_verifier::ldGlobalCsU4(u_u4 + en);
                                    if constexpr (CB == 0u)
                                    {
                                        gs_n = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(wg.scales) + en);
                                        us_n = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(wu.scales) + en);
                                    }
                                }
                                grouped_verifier::DecodedVerifierBlockScale wsg{}, wsu{};
                                if constexpr (CB == 5u || CB == 24u)
                                {
                                    {
                                        const auto mp_g = metadataPlanes(wg);
                                        const uint32_t cg = ::llaminar2::native_quantised_superblock::loadCode<CB>(
                                            mp_g.primary, elem, mp_g.code_bit_shift);
                                        const uint32_t sbg = (b + mp_g.superblock_phase) >> 3;
                                        if (sbg != sb_blk_g)
                                        {
                                            sb_blk_g = sbg;
                                            sb_raw_g = ::llaminar2::native_quantised_superblock::loadSuperblock<CB>(
                                                mp_g.secondary, static_cast<std::size_t>(sbg) * n + col);
                                        }
                                        const auto mg = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(cg, sb_raw_g);
                                        wsg = grouped_verifier::decodeBlockScaleOnce<CB>(mg.primary, mg.secondary, 0u, 0u);
                                    }
                                    {
                                        const auto mp_u = metadataPlanes(wu);
                                        const uint32_t cu = ::llaminar2::native_quantised_superblock::loadCode<CB>(
                                            mp_u.primary, elem, mp_u.code_bit_shift);
                                        const uint32_t sbu = (b + mp_u.superblock_phase) >> 3;
                                        if (sbu != sb_blk_u)
                                        {
                                            sb_blk_u = sbu;
                                            sb_raw_u = ::llaminar2::native_quantised_superblock::loadSuperblock<CB>(
                                                mp_u.secondary, static_cast<std::size_t>(sbu) * n + col);
                                        }
                                        const auto mu = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(cu, sb_raw_u);
                                        wsu = grouped_verifier::decodeBlockScaleOnce<CB>(mu.primary, mu.secondary, 0u, 0u);
                                    }
                                }
                                else
                                {
                                    wsg = grouped_verifier::decodeBlockScaleOnce<CB>(gs_c, 0u, 0u, 0u);
                                    wsu = grouped_verifier::decodeBlockScaleOnce<CB>(us_c, 0u, 0u, 0u);
                                }
                                auto step_r = [&](unsigned sr, float &ga, float &ua) __attribute__((always_inline)) {
                                    const int4 *a4 = reinterpret_cast<const int4 *>(
                                        act_codes + static_cast<std::size_t>(sr) * K + b * 32u);
                                    const int4 al = __ldg(a4);
                                    const int4 ah = __ldg(a4 + 1);
                                    const float asc = __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b);
                                    const int32_t dg = dp_u4(vg_c, al, ah);
                                    const int32_t du = dp_u4(vu_c, al, ah);
                                    if constexpr (CB == 5u)
                                    {
                                        int32_t sm = 0;
                                        if constexpr (UsePrecomputedSums)
                                        {
                                            sm = static_cast<int32_t>(__ldg(act_sums + static_cast<std::size_t>(sr) * blocks + b));
                                        }
                                        else
                                        {
                                            sm = __dp4a(al.w, 0x01010101, __dp4a(al.z, 0x01010101,
                                                 __dp4a(al.y, 0x01010101, __dp4a(al.x, 0x01010101, 0))));
                                            sm = __dp4a(ah.w, 0x01010101, __dp4a(ah.z, 0x01010101,
                                                 __dp4a(ah.y, 0x01010101, __dp4a(ah.x, 0x01010101, sm))));
                                        }
                                        ga = __fadd_rn(ga, device_native_quantised_contract::accumulate(
                                            device_native_quantised_contract::singleScaleBlock(dg, wsg.s_lo, asc),
                                            device_native_quantised_contract::singleScaleCorrection(sm, wsg.s_hi, asc)));
                                        ua = __fadd_rn(ua, device_native_quantised_contract::accumulate(
                                            device_native_quantised_contract::singleScaleBlock(du, wsu.s_lo, asc),
                                            device_native_quantised_contract::singleScaleCorrection(sm, wsu.s_hi, asc)));
                                    }
                                    else
                                    {
                                        ga = __fadd_rn(ga, device_native_quantised_contract::singleScaleBlock(dg, wsg.s_lo, asc));
                                        ua = __fadd_rn(ua, device_native_quantised_contract::singleScaleBlock(du, wsu.s_lo, asc));
                                    }
                                };
                                step_r(sr_pack & 0xFFu, g0, u0);
                                if (r_cnt > 1)
                                {
                                    step_r((sr_pack >> 8) & 0xFFu, g1, u1);
                                    if (r_cnt > 2)
                                    {
                                        step_r((sr_pack >> 16) & 0xFFu, g2, u2);
                                        if (r_cnt > 3)
                                            step_r((sr_pack >> 24) & 0xFFu, g3, u3);
                                    }
                                }
                                elem += n;
                                vg_c = vg_n; vu_c = vu_n;
                                gs_c = gs_n; us_c = us_n;
                            }
                        }
                        sh.proj8.partials32[0][p][0][lane] = g0;
                        sh.proj8.partials32[1][p][0][lane] = u0;
                        if (r_cnt > 1) { sh.proj8.partials32[0][p][1][lane] = g1; sh.proj8.partials32[1][p][1][lane] = u1; }
                        if (r_cnt > 2) { sh.proj8.partials32[0][p][2][lane] = g2; sh.proj8.partials32[1][p][2][lane] = u2; }
                        if (r_cnt > 3) { sh.proj8.partials32[0][p][3][lane] = g3; sh.proj8.partials32[1][p][3][lane] = u3; }
                    }
                    return;
                }
                else
#endif
                {
#pragma unroll 1
                for (unsigned gu = 0u; gu < 2u; ++gu)
                {
                    const DeviceNativeQuantisedMatrixDesc &w_cur = (gu == 0u) ? wg : wu;
                    const auto mp_cur = metadataPlanes(w_cur);
#pragma unroll 1
                    for (unsigned p = warp; p < kb; p += 8u)
                    {
                        const unsigned b0 = p * bps;
                        const unsigned b1 = min(blocks, b0 + bps);
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        if (b0 < b1)
                        {
                            std::size_t sb_idx = ~std::size_t{0};
                            uint32_t sb_raw = 0u;
                            (void)sb_idx;
                            (void)sb_raw;
                            auto eval_row = [&](const int32_t (&ww)[8], unsigned sr, unsigned b,
                                                const grouped_verifier::DecodedVerifierBlockScale &ws)
                                __attribute__((always_inline)) -> float {
                                if constexpr (UsePrecomputedSums && (CB == 5u || CB == 7u))
                                {
                                    const int4 *a4 = reinterpret_cast<const int4 *>(
                                        act_codes + static_cast<std::size_t>(sr) * K + b * 32u);
                                    const int4 al = __ldg(a4);
                                    const int4 ah = __ldg(a4 + 1);
                                    int32_t d = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                    d = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, d))));
                                    const float asc = __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b);
                                    const int32_t sm = static_cast<int32_t>(
                                        __ldg(act_sums + static_cast<std::size_t>(sr) * blocks + b));
                                    return device_native_quantised_contract::accumulate(
                                        device_native_quantised_contract::singleScaleBlock(d, ws.s_lo, asc),
                                        device_native_quantised_contract::singleScaleCorrection(sm, ws.s_hi, asc));
                                }
                                else
                                {
                                    return grouped_verifier::evalDirectBlockContribution<CB>(
                                        ww,
                                        act_codes + static_cast<std::size_t>(sr) * K + b * 32u,
                                        __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b),
                                        ws);
                                }
                            };
                            auto accum_all_rows = [&](const int32_t (&ww)[8], unsigned b,
                                                      const grouped_verifier::DecodedVerifierBlockScale &ws)
                                __attribute__((always_inline)) {
                                acc0 = __fadd_rn(acc0, eval_row(ww, sr_pack & 0xFFu, b, ws));
                                if (r_cnt > 1)
                                {
                                    acc1 = __fadd_rn(acc1, eval_row(ww, (sr_pack >> 8) & 0xFFu, b, ws));
                                    if (r_cnt > 2)
                                    {
                                        acc2 = __fadd_rn(acc2, eval_row(ww, (sr_pack >> 16) & 0xFFu, b, ws));
                                        if (r_cnt > 3)
                                            acc3 = __fadd_rn(acc3, eval_row(ww, (sr_pack >> 24) & 0xFFu, b, ws));
                                    }
                                }
                            };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                            if constexpr ((CB == 0u || CB == 4u || CB == 5u || CB == 24u) && PrimaryOnly)
                            {
                                // Zero-extra-reg L2-prefetched 16B coalesced uint4 path (0B spills across all shards!)
                                if (valid_col)
                                {
                                    const auto *w_u4 = reinterpret_cast<const uint4 *>(w_cur.payload);
                                    std::size_t elem = static_cast<std::size_t>(b0) * n + col;
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        if (b + 1u < b1)
                                        {
                                            const auto *pf_p = w_u4 + elem + n;
                                            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_p));
                                        }
                                        const uint4 v = grouped_verifier::ldGlobalCsU4(w_u4 + elem);
                                        int32_t ww[8];
                                        const uint32_t raw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                                        for (int g = 0; g < 4; ++g)
                                        {
                                            uint32_t lo = 0u, hi = 0u;
                                            if constexpr (CB == 0u)
                                            {
                                                lo = __vsub4(raw[g] & 0x0F0F0F0Fu, 0x08080808u);
                                                hi = __vsub4((raw[g] >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                            }
                                            else if constexpr (CB == 5u)
                                            {
                                                lo = raw[g] & 0x0F0F0F0Fu;
                                                hi = (raw[g] >> 4) & 0x0F0F0F0Fu;
                                            }
                                            else
                                            {
                                                nibble_lut_decode_word<CB>(raw[g], lo, hi);
                                            }
                                            ww[g] = static_cast<int32_t>(lo);
                                            ww[g + 4] = static_cast<int32_t>(hi);
                                        }
                                        grouped_verifier::DecodedVerifierBlockScale ws{};
                                        if constexpr (CB == 5u || CB == 24u)
                                        {
                                            const uint32_t c_v = ::llaminar2::native_quantised_superblock::loadCode<CB>(
                                                mp_cur.primary, elem, mp_cur.code_bit_shift);
                                            const std::size_t sb_i = static_cast<std::size_t>((b + mp_cur.superblock_phase) >> 3) * n + col;
                                            if (sb_i != sb_idx)
                                            {
                                                sb_idx = sb_i;
                                                sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<CB>(mp_cur.secondary, sb_i);
                                            }
                                            const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(c_v, sb_raw);
                                            ws = grouped_verifier::decodeBlockScaleOnce<CB>(meta.primary, meta.secondary, 0u, 0u);
                                        }
                                        else
                                        {
                                            const uint16_t sc_v = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w_cur.scales) + elem);
                                            ws = grouped_verifier::decodeBlockScaleOnce<CB>(sc_v, 0u, 0u, 0u);
                                        }
                                        accum_all_rows(ww, b, ws);
                                        elem += n;
                                    }
                                }
                            }
                            else if constexpr (CB == 12u && PrimaryOnly)
                            {
                                // Zero-extra-reg L2-prefetched IQ3_XXS (12 B/col, SMEM LUT, 0B spills!)
                                if (valid_col)
                                {
                                    std::size_t elem = static_cast<std::size_t>(b0) * n + col;
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        if (b + 1u < b1)
                                        {
                                            const auto *pf_p = w_cur.payload + (elem + n) * 12u;
                                            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_p));
                                        }
                                        const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w_cur.payload + elem * 12u);
                                        const uint32_t idx0 = grouped_verifier::ldGlobalCsU32(p32);
                                        const uint32_t idx1 = grouped_verifier::ldGlobalCsU32(p32 + 1);
                                        const uint32_t sraw = grouped_verifier::ldGlobalCsU32(p32 + 2);
                                        const uint32_t in_code = grouped_verifier::extractTopBits4(sraw);
                                        const uint32_t low_s = sraw & 0x7f7f7f7fu;
                                        uint32_t par = low_s ^ (low_s >> 4);
                                        par ^= (par >> 2);
                                        par ^= (par >> 1);
                                        const uint32_t signs = low_s | ((par & 0x01010101u) << 7);
                                        int32_t ww[8];
#pragma unroll
                                        for (int g = 0; g < 8; ++g)
                                        {
                                            const uint32_t idx = (((g < 4) ? idx0 : idx1) >> (8 * (g & 3))) & 0xffu;
                                            const uint32_t gval = smem_iq3_lut ? smem_iq3_lut[idx] : __ldg(d_iq3xxs_grid + idx);
                                            ww[g] = static_cast<int32_t>(
                                                iq3ApplySigns(gval, (signs >> (4 * g)) & 0xfu));
                                        }
                                        const std::size_t sb_i = static_cast<std::size_t>((b + mp_cur.superblock_phase) >> 3) * n + col;
                                        if (sb_i != sb_idx)
                                        {
                                            sb_idx = sb_i;
                                            sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<12>(mp_cur.secondary, sb_i);
                                        }
                                        const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<12>(in_code, sb_raw);
                                        const auto ws = grouped_verifier::decodeBlockScaleOnce<12>(meta.primary, meta.secondary, 0u, 0u);
                                        accum_all_rows(ww, b, ws);
                                        elem += n;
                                    }
                                }
                            }
                            else if constexpr (CB == 11u && PrimaryOnly)
                            {
                                if (valid_col)
                                {
                                    std::size_t elem = static_cast<std::size_t>(b0) * n + col;
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        const uint8_t *pp = w_cur.payload + elem * 13u;
                                        const uint32_t hi8 = __ldg(pp + 8);
                                        int32_t ww[8];
#pragma unroll
                                        for (int g = 0; g < 8; ++g)
                                        {
                                            const uint32_t idx = static_cast<uint32_t>(__ldg(pp + g)) | (((hi8 >> g) & 1u) << 8);
                                            const uint32_t sb = __ldg(pp + 9 + (g >> 1));
                                            const uint32_t gval = smem_iq3_lut ? smem_iq3_lut[idx] : __ldg(d_iq3s_grid + idx);
                                            ww[g] = static_cast<int32_t>(iq3ApplySigns(gval, (g & 1) ? (sb >> 4) : (sb & 0xfu)));
                                        }
                                        const uint32_t code = ::llaminar2::native_quantised_superblock::loadCode<11>(
                                            mp_cur.primary, elem, mp_cur.code_bit_shift);
                                        const std::size_t sb_i = static_cast<std::size_t>((b + mp_cur.superblock_phase) >> 3) * n + col;
                                        if (sb_i != sb_idx)
                                        {
                                            sb_idx = sb_i;
                                            sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<11>(mp_cur.secondary, sb_i);
                                        }
                                        const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<11>(code, sb_raw);
                                        const auto ws = grouped_verifier::decodeBlockScaleOnce<11>(meta.primary, meta.secondary, 0u, 0u);
                                        accum_all_rows(ww, b, ws);
                                        elem += n;
                                    }
                                }
                            }
                            else if constexpr (CB == 19u && PrimaryOnly)
                            {
                                // 1-block-ahead pipelined Q8_0 (32 B/col = 2 x uint4, verified 0B spills!)
                                if (valid_col)
                                {
                                    std::size_t elem = static_cast<std::size_t>(b0) * n + col;
                                    const uint4 *w_u4 = reinterpret_cast<const uint4 *>(w_cur.payload);
                                    const uint16_t *w_sc = static_cast<const uint16_t *>(w_cur.scales);
                                    uint4 lo_c = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u);
                                    uint4 hi_c = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u + 1u);
                                    uint16_t sc_c = grouped_verifier::ldGlobalCsU16(w_sc + elem);
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        uint4 lo_n{}, hi_n{};
                                        uint16_t sc_n = 0u;
                                        if (b + 1u < b1)
                                        {
                                            const std::size_t en = elem + n;
                                            lo_n = grouped_verifier::ldGlobalCsU4(w_u4 + en * 2u);
                                            hi_n = grouped_verifier::ldGlobalCsU4(w_u4 + en * 2u + 1u);
                                            sc_n = grouped_verifier::ldGlobalCsU16(w_sc + en);
                                        }
                                        int32_t ww[8] = {
                                            static_cast<int32_t>(lo_c.x), static_cast<int32_t>(lo_c.y),
                                            static_cast<int32_t>(lo_c.z), static_cast<int32_t>(lo_c.w),
                                            static_cast<int32_t>(hi_c.x), static_cast<int32_t>(hi_c.y),
                                            static_cast<int32_t>(hi_c.z), static_cast<int32_t>(hi_c.w)
                                        };
                                        grouped_verifier::DecodedVerifierBlockScale ws{};
                                        ws.s_lo = __half2float(__ushort_as_half(sc_c));
                                        accum_all_rows(ww, b, ws);
                                        elem += n;
                                        lo_c = lo_n; hi_c = hi_n; sc_c = sc_n;
                                    }
                                }
                            }
                            else if constexpr (CB == 8u && PrimaryOnly)
                            {
                                // Register-accumulated L2-prefetched Q6_K (0 extra prefetch regs -> 0B spills, 0 SMEM RMW!)
                                if (valid_col)
                                {
                                    std::size_t elem = static_cast<std::size_t>(b0) * n + col;
                                    const uint16_t *cp16 = static_cast<const uint16_t *>(mp_cur.primary);
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        if (b + 1u < b1)
                                        {
                                            const auto *pf_p = w_cur.payload + (elem + n) * 24u;
                                            asm volatile("prefetch.global.L2 [%0];" :: "l"(pf_p));
                                        }
                                        const uint2 *p2 = reinterpret_cast<const uint2 *>(w_cur.payload + elem * 24u);
                                        const uint2 q0 = grouped_verifier::ldGlobalCsU2(p2);
                                        const uint2 q1 = grouped_verifier::ldGlobalCsU2(p2 + 1);
                                        const uint2 qh = grouped_verifier::ldGlobalCsU2(p2 + 2);
                                        const uint16_t cd = grouped_verifier::ldGlobalCsU16(cp16 + elem);
                                        int32_t ww[8];
                                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
                                        for (int g = 0; g < 4; ++g)
                                        {
                                            const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                                            const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                                            ww[g]     = static_cast<int32_t>(q6k_decode_4_signed(raw[g] & 0x0F0F0F0Fu, qhl));
                                            ww[g + 4] = static_cast<int32_t>(q6k_decode_4_signed((raw[g] >> 4) & 0x0F0F0F0Fu, qhh));
                                        }
                                        const std::size_t sb_i = static_cast<std::size_t>((b + mp_cur.superblock_phase) >> 3) * n + col;
                                        if (sb_i != sb_idx)
                                        {
                                            sb_idx = sb_i;
                                            sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<8>(mp_cur.secondary, sb_i);
                                        }
                                        const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<8>(cd, sb_raw);
                                        const auto ws = grouped_verifier::decodeBlockScaleOnce<8>(meta.primary, meta.secondary, 0u, 0u);
                                        accum_all_rows(ww, b, ws);
                                        elem += n;
                                    }
                                }
                            }
                            else
#endif
                            if (valid_col)
                            {
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                {
                                    int32_t ww[8];
                                    grouped_verifier::DecodedVerifierBlockScale ws;
                                    grouped_verifier::decodeSingleColBlockWordsAs<CB, kForm>(
                                        w_cur, mp_cur, b, col, ww, ws, smem_iq3_lut, &sb_idx, &sb_raw);
                                    accum_all_rows(ww, b, ws);
                                }
                            }
                        }
                        sh.proj8.partials32[gu][p][0][lane] = acc0;
                        if (r_cnt > 1) sh.proj8.partials32[gu][p][1][lane] = acc1;
                        if (r_cnt > 2) sh.proj8.partials32[gu][p][2][lane] = acc2;
                        if (r_cnt > 3) sh.proj8.partials32[gu][p][3][lane] = acc3;
                    }
                }
                }
            };

            if constexpr (PrimaryOnly)
            {
                run_form(std::integral_constant<
                    NativeQuantisedMetadataReadForm,
                    grouped_verifier::verifierPrimaryMetadataForm<CB>()>{});
            }
            else
            {
                grouped_verifier::withVerifierMetadataForm<CB, false>(metadataPlanes(wg), run_form);
            }

            __syncthreads();
            if (static_cast<int>(warp) < r_cnt)
            {
                float y = 0.0f;
                if (valid_col)
                {
                    float gv = 0.0f, uv = 0.0f;
#pragma unroll 1
                    for (unsigned p = 0u; p < kb; ++p)
                    {
                        gv = __fadd_rn(gv, sh.proj8.partials32[0][p][warp][lane]);
                        uv = __fadd_rn(uv, sh.proj8.partials32[1][p][warp][lane]);
                    }
                    y = (gv / (1.0f + expf(-gv))) * uv;
                }
                const std::size_t bi = static_cast<std::size_t>(a_ptr->start_row + warp) * a_ptr->rt_tiles32 + a_ptr->blk_idx;
                if constexpr (PublishRtAsum)
                {
                    quantBlock32OptAsum<AllowTransQ20>(
                        y,
                        a_ptr->rt_q8_c + bi * 32u,
                        a_ptr->rt_q8_s + bi,
                        a_ptr->rt_q8_asum ? (a_ptr->rt_q8_asum + bi) : nullptr,
                        lane);
                }
                else
                {
                    grouped_verifier::verifierQuantizeBlock32(y, a_ptr->rt_q8_c + bi * 32u, a_ptr->rt_q8_s + bi, lane);
                }
            }
            __syncthreads();
        }

        /**
         * @brief 128-col (`20` tiles/expert on H=2560, `2` lanes/col `ld.global.cs`) `bps == 1` Routed Down
         *        for `1 <= r_cnt <= 4` (strict 0-ULP, 0B spills!).
         *
         * Supports `Q4_0 (0)`, `IQ4_NL (4)`, `Q4_K (5)`, `Q5_0 (6)`, `Q5_1/Q5_K (7)`, `Q6_K (8)`,
         * `Q8_0 (19)`, and `Q2_0 (26)`. Doubles active CTA parallelism vs 256-col, pipelines
         * `ld.global.cs` weight loads 1-block-ahead on `Q2_0`/`Q8_0`/`Q5_1 PerBlock`/`Q4_0`, caches
         * superblock metadata on `Q4_K`/`Q5_K`/`Q6_K`, and amortizes weight decodes across `r = 0..r_cnt-1`.
         */
        template <uint8_t CB, bool PrimaryOnly = true>
        static __device__ __forceinline__ void gvDirectDownCoalesced128PreQ8(
            const GvDown128Args *a_ptr,
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            static_assert(CB == 0u || CB == 4u || CB == 5u || CB == 6u ||
                          CB == 7u || CB == 8u || CB == 11u || CB == 19u || CB == 24u || CB == 26u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using Traits = CodebookTraits<CB>;
            constexpr bool kNeedsSums = Traits::is_asymmetric;

            auto &sh = *sh_ptr;
            const DeviceNativeQuantisedMatrixDesc &w = *a_ptr->w;
            const unsigned col_base128 = a_ptr->col_base128;
            const int r_cnt = a_ptr->r_cnt;
            const std::int32_t *__restrict__ packed_rows = a_ptr->packed_rows;
            const int8_t *__restrict__ rt_q8_c = a_ptr->rt_q8_c;
            const float *__restrict__ rt_q8_s = a_ptr->rt_q8_s;
            const unsigned row_base = a_ptr->row_base;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);

            static_assert(sizeof(sh.dn_f32) <= 5632u && sizeof(sh) >= 7744u,
                          "s_dst_slot/s_acc staging must sit disjointly after sh.dn_f32");
            auto dst_slot_ref = [&](unsigned r) __attribute__((always_inline)) -> std::size_t & {
                return reinterpret_cast<std::size_t *>(reinterpret_cast<unsigned char *>(&sh) + 5632u)[r];
            };
            auto acc_ref = [&](unsigned w_i, unsigned hl, int r) __attribute__((always_inline)) -> float & {
                return reinterpret_cast<float (*)[16][4]>(reinterpret_cast<unsigned char *>(&sh) + 5696u)[w_i][hl][r];
            };

            // Stage r_cnt (<= 4) rows of pre-quantized SwiGLU-Q8 into sh.dn_f32 (<= 5,632 B)
            {
                const unsigned tid_st = readTidFresh();
                const unsigned total_blks = static_cast<unsigned>(r_cnt) * blocks;
#pragma unroll 1
                for (unsigned bi = tid_st; bi < total_blks; bi += 256u)
                {
                    const unsigned ri = bi / blocks;
                    const unsigned b = bi - ri * blocks;
                    const std::size_t g_blk = static_cast<std::size_t>(row_base + ri) * blocks + b;
                    const int4 *src4 = reinterpret_cast<const int4 *>(rt_q8_c + g_blk * 32u);
                    int4 *dst4 = reinterpret_cast<int4 *>(sh.dn_f32.codes[ri] + b * 32u);
                    const int4 lo = __ldg(src4);
                    const int4 hi = __ldg(src4 + 1);
                    dst4[0] = lo;
                    dst4[1] = hi;
                    sh.dn_f32.scales[ri][b] = __ldg(rt_q8_s + g_blk);
                    if constexpr (kNeedsSums)
                    {
                        sh.dn_f32.s0[ri][b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn_f32.s1[ri][b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn_f32.s2[ri][b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn_f32.s3[ri][b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
                if (tid_st < static_cast<unsigned>(r_cnt))
                {
                    const int32_t pk = __ldg(packed_rows + tid_st);
                    dst_slot_ref(tid_st) = static_cast<std::size_t>(pk >> 8) * static_cast<unsigned>(a_ptr->top_k) +
                                           static_cast<unsigned>(pk & 0xFF);
                }
            }
            __syncthreads();

            // bps == 1 needs ONLY 4 accumulator regs (no part[4]!), so keep acc[4] in registers on all
            // hot production codebooks and use SMEM acc only for r_cnt>1 on Q6_K/IQ4_NL/Q5_0 (0B spills!).
            constexpr bool kRegAccum = (CB == 26u || CB == 19u || CB == 7u || CB == 0u);
            const unsigned tid = readTidFresh();
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned half_lane = lane >> 1;
            const unsigned half = lane & 1u;
            const unsigned col = col_base128 + warp * 16u + half_lane;
            const bool valid_col = (col < n);

            grouped_verifier::withVerifierMetadataForm<CB, PrimaryOnly>(metadataPlanes(w), [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
                float acc[kRegAccum ? 4 : 1] = {};
                if constexpr (!kRegAccum)
                {
                    if (r_cnt > 1 && half == 0u)
                    {
#pragma unroll 1
                        for (int r = 0; r < r_cnt; ++r)
                            acc_ref(warp, half_lane, r) = 0.0f;
                    }
                }

                auto accum_row = [&](int r, float term) __attribute__((always_inline)) {
                    if constexpr (kRegAccum)
                    {
                        acc[r] = __fadd_rn(acc[r], term);
                    }
                    else
                    {
                        if (r_cnt == 1)
                            acc[0] = __fadd_rn(acc[0], term);
                        else
                            acc_ref(warp, half_lane, r) = __fadd_rn(acc_ref(warp, half_lane, r), term);
                    }
                };

                if constexpr (CB == 26u)
                {
                    const auto *w_u32 = reinterpret_cast<const uint32_t *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                        const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                        const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                        return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
                    };
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint32_t w_cur = grouped_verifier::ldGlobalCsU32(w_u32 + elem * 2u + half);
                        uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t w_nxt = 0u;
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_nxt = elem + n;
                                w_nxt = grouped_verifier::ldGlobalCsU32(w_u32 + e_nxt * 2u + half);
                                if (half == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            const int32_t q0 = expand_q2_0(w_cur & 0xffu);
                            const int32_t q1 = expand_q2_0((w_cur >> 8) & 0xffu);
                            const int32_t q2 = expand_q2_0((w_cur >> 16) & 0xffu);
                            const int32_t q3 = expand_q2_0((w_cur >> 24) & 0xffu);
                            const float ws = (half == 0u) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const int4 av = reinterpret_cast<const int4 *>(sh.dn_f32.codes[r])[b * 2u + half];
                                    int32_t d = __dp4a(q3, av.w, __dp4a(q2, av.z, __dp4a(q1, av.y, __dp4a(q0, av.x, 0))));
                                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                                    if (half == 0u)
                                        accum_row(r, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn_f32.scales[r][b]));
                                }
                            }
                            elem += n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 19u)
                {
                    const auto *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint4 w_cur = grouped_verifier::ldGlobalCsU4(w_u4 + elem * 2u + half);
                        uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint4 w_nxt{};
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_nxt = elem + n;
                                w_nxt = grouped_verifier::ldGlobalCsU4(w_u4 + e_nxt * 2u + half);
                                if (half == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            const float ws = (half == 0u) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const int4 av = reinterpret_cast<const int4 *>(sh.dn_f32.codes[r])[b * 2u + half];
                                    int32_t d = __dp4a(static_cast<int32_t>(w_cur.w), av.w,
                                                       __dp4a(static_cast<int32_t>(w_cur.z), av.z,
                                                              __dp4a(static_cast<int32_t>(w_cur.y), av.y,
                                                                     __dp4a(static_cast<int32_t>(w_cur.x), av.x, 0))));
                                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                                    if (half == 0u)
                                        accum_row(r, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn_f32.scales[r][b]));
                                }
                            }
                            elem += n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 0u)
                {
                    const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint2 w_cur = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 2u + half);
                        uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint2 w_nxt{};
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_nxt = elem + n;
                                w_nxt = grouped_verifier::ldGlobalCsU2(w_u2 + e_nxt * 2u + half);
                                if (half == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            const uint32_t l0 = (((w_cur.x & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const uint32_t h0 = ((((w_cur.x >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const uint32_t l1 = (((w_cur.y & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const uint32_t h1 = ((((w_cur.y >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u) - 0x08080808u) ^ 0x80808080u;
                            const float ws = (half == 0u) ? __half2float(__ushort_as_half(sc_cur)) : 0.0f;
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const auto *a_i2 = reinterpret_cast<const int2 *>(sh.dn_f32.codes[r]);
                                    const int2 av_lo = a_i2[b * 4u + half];
                                    const int2 av_hi = a_i2[b * 4u + 2u + half];
                                    int32_t d = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                                       __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                                              __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                                     __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                                    if (half == 0u)
                                        accum_row(r, device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn_f32.scales[r][b]));
                                }
                            }
                            elem += n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 7u && kForm == NativeQuantisedMetadataReadForm::PerBlock)
                {
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    const auto *w_mins   = static_cast<const uint16_t *>(w.mins);
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        const uint32_t *p32_0 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                        uint32_t ql0_cur = grouped_verifier::ldGlobalCsU32(p32_0 + half * 2u);
                        uint32_t ql1_cur = grouped_verifier::ldGlobalCsU32(p32_0 + half * 2u + 1u);
                        uint32_t qh_cur  = (half == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 4) : 0u;
                        const unsigned g0 = half * 2u;
                        const unsigned g1 = g0 + 1u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t ql0_nxt = 0u, ql1_nxt = 0u, qh_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const uint32_t *p32_n = reinterpret_cast<const uint32_t *>(w.payload + (elem + n) * 20u);
                                ql0_nxt = grouped_verifier::ldGlobalCsU32(p32_n + half * 2u);
                                ql1_nxt = grouped_verifier::ldGlobalCsU32(p32_n + half * 2u + 1u);
                                if (half == 0u)
                                    qh_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 4);
                            }
                            const uint16_t sc_cur = (half == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
                            const uint16_t mn_cur = (half == 0u && w_mins != nullptr) ? grouped_verifier::ldGlobalCsU16(w_mins + elem) : 0u;
                            const uint32_t qh = __shfl_sync(0xffffffffu, qh_cur, lane & ~1u);
                            const uint32_t l0 = (ql0_cur & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u)) & 0xFu);
                            const uint32_t h0 = ((ql0_cur >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u + 16u)) & 0xFu);
                            const uint32_t l1 = (ql1_cur & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u)) & 0xFu);
                            const uint32_t h1 = ((ql1_cur >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u + 16u)) & 0xFu);
                            const auto ws = (half == 0u)
                                ? grouped_verifier::decodeBlockScaleOnce<7>(sc_cur, mn_cur, 0u, uint16_t{0})
                                : grouped_verifier::DecodedVerifierBlockScale{};
#pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                if (r < r_cnt)
                                {
                                    const auto *a_i2 = reinterpret_cast<const int2 *>(sh.dn_f32.codes[r]);
                                    const int2 av_lo = a_i2[b * 4u + half];
                                    const int2 av_hi = a_i2[b * 4u + 2u + half];
                                    int32_t dl = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                                        __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                                               __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                                      __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                                    dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                    if (half == 0u)
                                    {
                                        accum_row(r,
                                            grouped_verifier::evalReducedTermsPreDecoded<7>(
                                                dl, 0, sh.dn_f32.scales[r][b], ws,
                                                static_cast<int32_t>(sh.dn_f32.s0[r][b]),
                                                static_cast<int32_t>(sh.dn_f32.s1[r][b]),
                                                static_cast<int32_t>(sh.dn_f32.s2[r][b]),
                                                static_cast<int32_t>(sh.dn_f32.s3[r][b])));
                                    }
                                }
                            }
                            elem += n;
                            ql0_cur = ql0_nxt;
                            ql1_cur = ql1_nxt;
                            qh_cur  = qh_nxt;
                        }
                    }
                }
                else
                {
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
                    (void)cached_sb_idx;
                    (void)cached_sb_raw;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        grouped_verifier::DecodedVerifierBlockScale ws{};
                        if (half == 0u && valid_col)
                        {
                            const auto mp_loc = metadataPlanes(w);
                            const auto addr = blockMajorAddress(mp_loc, b, col, n);
                            const auto meta = grouped_verifier::loadVerifierBlockMetadataCached<CB, kForm>(
                                mp_loc, addr, 0u, cached_sb_idx, cached_sb_raw);
                            ws = grouped_verifier::decodeBlockScaleOnce<CB>(
                                meta.primary, meta.secondary, meta.emin, uint16_t{0});
                        }

                        uint32_t l0 = 0u, h0 = 0u, l1 = 0u, h1 = 0u;
                        if constexpr (CB == 4u || CB == 24u)
                        {
                            const uint2 w_cur = valid_col
                                ? grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + elem * 16u) + half)
                                : make_uint2(0u, 0u);
                            nibble_lut_decode_word<CB>(w_cur.x, l0, h0);
                            nibble_lut_decode_word<CB>(w_cur.y, l1, h1);
                        }
                        else if constexpr (CB == 11u)
                        {
                            if (valid_col)
                            {
                                const uint8_t *pp = w.payload + elem * 13u;
                                const uint32_t hi8 = __ldg(pp + 8);
                                const unsigned g_lo = half * 2u;
                                const uint32_t s_lo = __ldg(pp + 9 + half);
                                l0 = iq3ApplySigns(__ldg(d_iq3s_grid + (static_cast<uint32_t>(__ldg(pp + g_lo)) | (((hi8 >> g_lo) & 1u) << 8))), s_lo & 0xfu);
                                l1 = iq3ApplySigns(__ldg(d_iq3s_grid + (static_cast<uint32_t>(__ldg(pp + g_lo + 1u)) | (((hi8 >> (g_lo + 1u)) & 1u) << 8))), (s_lo >> 4) & 0xfu);
                                const uint32_t s_hi = __ldg(pp + 11 + half);
                                const unsigned g_hi = 4u + g_lo;
                                h0 = iq3ApplySigns(__ldg(d_iq3s_grid + (static_cast<uint32_t>(__ldg(pp + g_hi)) | (((hi8 >> g_hi) & 1u) << 8))), s_hi & 0xfu);
                                h1 = iq3ApplySigns(__ldg(d_iq3s_grid + (static_cast<uint32_t>(__ldg(pp + g_hi + 1u)) | (((hi8 >> (g_hi + 1u)) & 1u) << 8))), (s_hi >> 4) & 0xfu);
                            }
                        }
                        else if constexpr (CB == 5u)
                        {
                            const uint2 w_cur = valid_col
                                ? grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + elem * 16u) + half)
                                : make_uint2(0u, 0u);
                            l0 = w_cur.x & 0x0F0F0F0Fu;
                            h0 = (w_cur.x >> 4) & 0x0F0F0F0Fu;
                            l1 = w_cur.y & 0x0F0F0F0Fu;
                            h1 = (w_cur.y >> 4) & 0x0F0F0F0Fu;
                        }
                        else if constexpr (CB == 7u || CB == 6u)
                        {
                            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                            const uint32_t ql0 = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + half * 2u) : 0u;
                            const uint32_t ql1 = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + half * 2u + 1u) : 0u;
                            uint32_t qh = (valid_col && half == 0u) ? grouped_verifier::ldGlobalCsU32(p32 + 4) : 0u;
                            qh = __shfl_sync(0xffffffffu, qh, lane & ~1u);
                            const unsigned g0 = half * 2u;
                            const unsigned g1 = g0 + 1u;
                            l0 = (ql0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u)) & 0xFu);
                            h0 = ((ql0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g0 * 4u + 16u)) & 0xFu);
                            l1 = (ql1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u)) & 0xFu);
                            h1 = ((ql1 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (g1 * 4u + 16u)) & 0xFu);
                            if constexpr (CB == 6u)
                            {
                                l0 = __vsub4(l0, 0x10101010u); h0 = __vsub4(h0, 0x10101010u);
                                l1 = __vsub4(l1, 0x10101010u); h1 = __vsub4(h1, 0x10101010u);
                            }
                        }
                        else // CB == 8u (Q6_K)
                        {
                            const uint2 *p2 = reinterpret_cast<const uint2 *>(w.payload + elem * 24u);
                            const uint2 ql = valid_col ? grouped_verifier::ldGlobalCsU2(p2 + half) : make_uint2(0u, 0u);
                            uint2 qh = (valid_col && half == 0u) ? grouped_verifier::ldGlobalCsU2(p2 + 2) : make_uint2(0u, 0u);
                            qh.x = __shfl_sync(0xffffffffu, qh.x, lane & ~1u);
                            qh.y = __shfl_sync(0xffffffffu, qh.y, lane & ~1u);
                            const unsigned sh0 = half * 16u;
                            l0 = q6k_decode_4_signed(ql.x & 0x0F0F0F0Fu, (qh.x >> sh0) & 0xFFu);
                            h0 = q6k_decode_4_signed((ql.x >> 4) & 0x0F0F0F0Fu, (qh.y >> sh0) & 0xFFu);
                            l1 = q6k_decode_4_signed(ql.y & 0x0F0F0F0Fu, (qh.x >> (sh0 + 8u)) & 0xFFu);
                            h1 = q6k_decode_4_signed((ql.y >> 4) & 0x0F0F0F0Fu, (qh.y >> (sh0 + 8u)) & 0xFFu);
                        }

#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < r_cnt)
                            {
                                const auto *a_i2 = reinterpret_cast<const int2 *>(sh.dn_f32.codes[r]);
                                const int2 av_lo = a_i2[b * 4u + half];
                                const int2 av_hi = a_i2[b * 4u + 2u + half];
                                int32_t dl = 0, dh = 0;
                                if constexpr (CB == 8u)
                                {
                                    dl = __dp4a(static_cast<int32_t>(l1), av_lo.y, __dp4a(static_cast<int32_t>(l0), av_lo.x, 0));
                                    dh = __dp4a(static_cast<int32_t>(h1), av_hi.y, __dp4a(static_cast<int32_t>(h0), av_hi.x, 0));
                                    dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                    dh += __shfl_xor_sync(0xffffffffu, dh, 1);
                                }
                                else
                                {
                                    dl = __dp4a(static_cast<int32_t>(h1), av_hi.y,
                                                __dp4a(static_cast<int32_t>(h0), av_hi.x,
                                                       __dp4a(static_cast<int32_t>(l1), av_lo.y,
                                                              __dp4a(static_cast<int32_t>(l0), av_lo.x, 0))));
                                    dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                                }
                                if (half == 0u && valid_col)
                                {
                                    accum_row(r,
                                        grouped_verifier::evalReducedTermsPreDecoded<CB>(
                                            dl, dh, sh.dn_f32.scales[r][b], ws,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s0[r][b]) : 0,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s1[r][b]) : 0,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s2[r][b]) : 0,
                                            kNeedsSums ? static_cast<int32_t>(sh.dn_f32.s3[r][b]) : 0));
                                }
                            }
                        }
                    }
                }

                if (half == 0u && valid_col)
                {
                    float *dst_out = a_ptr->dst_out;
                    const unsigned dst_stride = static_cast<unsigned>(a_ptr->dst_stride_n);
                    if constexpr (kRegAccum)
                    {
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                        {
                            if (r < r_cnt)
                                dst_out[dst_slot_ref(static_cast<unsigned>(r)) * dst_stride + col] = acc[r];
                        }
                    }
                    else
                    {
#pragma unroll 1
                        for (int r = 0; r < r_cnt; ++r)
                        {
                            const float out_v = (r_cnt == 1) ? acc[0] : acc_ref(warp, half_lane, r);
                            dst_out[dst_slot_ref(static_cast<unsigned>(r)) * dst_stride + col] = out_v;
                        }
                    }
                }
                __syncthreads();
            });
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        /**
         * @brief 1-PASS `r_cnt = 1..16` Fused 32-col Dual Gate+Up+SwiGLU-Q8 `ldmatrix` IMMA
         *        (`CB in {0, 4, 5, 6, 7, 8, 12, 19, 24}`).
         *
         * Replaces the `4x16` serial Gate/Up fallback on `r_cnt >= 5` with a single weight pass over
         * all `r_cnt <= 16` rows using `verifierLdmatrixX4`/`X2` + `mmaM16N8K32` (single MMA for
         * single-scale/asymmetric codebooks, split lo/hi MMA for dual-scale `Q6_K`), zero FP32 DRAM
         * bounce, exact ascending K-partition `__fadd_rn` order (strict 0-ULP!), coalesced 6b/12b
         * code-plane & `24x uint4` `IQ3_XXS` loads, optional precomputed `act_sums`, and inline
         * `rt_q8_asum` publication.
         */
        template <uint8_t CB, bool AllowTransQ20 = false>
        static __device__ __forceinline__ void gvDual32LdmTmmaSwiGLU(
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            static_assert(CB == 0u || CB == 4u || CB == 5u || CB == 6u || CB == 7u ||
                          CB == 8u || CB == 11u || CB == 12u || CB == 19u || CB == 24u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using Traits = CodebookTraits<CB>;
            constexpr bool kNeedsSums = Traits::is_asymmetric;
            constexpr bool kDualScale = Traits::is_dual_scale;

            auto &sh = *sh_ptr;
            const auto *a_ptr = reinterpret_cast<const GvDualGuArgs *>(
                reinterpret_cast<const unsigned char *>(sh_ptr) + 23040u);
            // Disjoint staging after sh.ldm32.part [0..16,384) and before gv_phase3_args [23,040..):
            //   [16,384..18,432): float saved_gate[16][32]   (2,048 B, keeps 0 gate regs live across gu=1)
            //   [18,432..22,528): float ahB_smem[8][4][32]   (4,096 B, keeps ahB off regs when r_cnt > 8 -> 0B spills!)
            static_assert(sizeof(sh.ldm32) <= 16384u && sizeof(sh) >= 22528u,
                          "saved_gate + ahB_smem staging must sit cleanly in [16384..22528)");
            auto *saved_gate = reinterpret_cast<float (*)[32]>(
                reinterpret_cast<unsigned char *>(&sh) + 16384u);
            auto *ahB_smem = reinterpret_cast<float (*)[4][32]>(
                reinterpret_cast<unsigned char *>(&sh) + 18432u);

            const bool restore_iq3_lut = (CB == 12u) && (a_ptr->r_cnt > 8);

#pragma unroll 1
            for (unsigned gu = 0u; gu < 2u; ++gu)
            {
                const unsigned tf = readTidFresh();
                const unsigned warp = tf >> 5;
                const unsigned lane = tf & 31u;
                const DeviceNativeQuantisedMatrixDesc &w = (gu == 0u) ? *a_ptr->wg : *a_ptr->wu;
                const unsigned kb = a_ptr->kb;
                const unsigned bps = a_ptr->bps;
                const unsigned col_base32 = a_ptr->col_base32;
                const int r_cnt = a_ptr->r_cnt;
                const unsigned n = static_cast<unsigned>(w.n);
                const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
                const unsigned col = col_base32 + lane;
                const bool valid_col = (col < n);
                const bool has_hi = (r_cnt > 8);
                const bool has_col_hi = (col_base32 + 16u < n);

                float o0 = 0.0f, o1 = 0.0f;
#pragma unroll 1
                for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
                {
                    const unsigned chunk = min(8u, kb - p_base);
                    const bool active_w = (warp < chunk);
                    const unsigned b_begin = (p_base + warp) * bps;
                    float alA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float ahA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float alB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (active_w && has_hi && has_col_hi)
                    {
                        ahB_smem[warp][0][lane] = 0.0f;
                        ahB_smem[warp][1][lane] = 0.0f;
                        ahB_smem[warp][2][lane] = 0.0f;
                        ahB_smem[warp][3][lane] = 0.0f;
                    }
                    if (active_w)
                    {
                        std::size_t sb_idx = ~std::size_t{0};
                        uint32_t sb_raw = 0u;
                        const unsigned b_end = min(blocks, b_begin + bps);
#pragma unroll 1
                        for (unsigned b = b_begin; b < b_end; ++b)
                        {
                            if (static_cast<int>(lane) < r_cnt)
                            {
                                const unsigned my_sr = static_cast<unsigned>(__ldg(a_ptr->packed_rows + lane) >> 8);
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(
                                    a_ptr->act_codes + static_cast<std::size_t>(my_sr) * (blocks * 32u) + b * 32u);
                                sh.ldm32.s.a_u4[warp][lane][0u ^ (lane & 1u)] = __ldg(a4);
                                sh.ldm32.s.a_u4[warp][lane][1u ^ (lane & 1u)] = __ldg(a4 + 1);
                                sh.ldm32.s.a_sc[warp][lane] = __ldg(a_ptr->act_scales + static_cast<std::size_t>(my_sr) * blocks + b);
                                if constexpr (kNeedsSums)
                                    sh.ldm32.s.a_sm[warp][lane] = __ldg(a_ptr->act_sums + static_cast<std::size_t>(my_sr) * blocks + b);
                            }
                            else if (lane < 16u)
                            {
                                sh.ldm32.s.a_sc[warp][lane] = 0.0f;
                                if constexpr (kNeedsSums)
                                    sh.ldm32.s.a_sm[warp][lane] = 0;
                            }

                            if (valid_col)
                            {
                                // Keep NativeQuantisedMetadataPlanes strictly scoped inside weight decode
                                // so its 3x64b pointers are 100% dead before IMMA (0B spills!).
                                const auto mp = metadataPlanes(w);
                                if constexpr (CB == 5u)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                    const uint4 v = grouped_verifier::ldGlobalCsU4(reinterpret_cast<const uint4 *>(w.payload) + elem);
                                    sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(
                                        v.x & 0x0F0F0F0Fu, v.y & 0x0F0F0F0Fu,
                                        v.z & 0x0F0F0F0Fu, v.w & 0x0F0F0F0Fu);
                                    sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(
                                        (v.x >> 4) & 0x0F0F0F0Fu, (v.y >> 4) & 0x0F0F0F0Fu,
                                        (v.z >> 4) & 0x0F0F0F0Fu, (v.w >> 4) & 0x0F0F0F0Fu);
                                    const uint32_t c_v = ::llaminar2::native_quantised_superblock::loadCode<5>(
                                        mp.primary, elem, mp.code_bit_shift);
                                    const std::size_t sb_i = static_cast<std::size_t>((b + mp.superblock_phase) >> 3) * n + col;
                                    if (sb_i != sb_idx)
                                    {
                                        sb_idx = sb_i;
                                        sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<5>(mp.secondary, sb_i);
                                    }
                                    const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<5>(c_v, sb_raw);
                                    const auto ws = grouped_verifier::decodeBlockScaleOnce<5>(meta.primary, meta.secondary, 0u, 0u);
                                    sh.ldm32.s.w_slo[warp][lane] = ws.s_lo;
                                    sh.ldm32.s.w_shi[warp][lane] = ws.s_hi;
                                }
                                else if constexpr (CB == 24u)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                    const uint4 v = grouped_verifier::ldGlobalCsU4(reinterpret_cast<const uint4 *>(w.payload) + elem);
                                    uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
                                    nibble_lut_decode_word<24>(v.x, l0, h0);
                                    nibble_lut_decode_word<24>(v.y, l1, h1);
                                    nibble_lut_decode_word<24>(v.z, l2, h2);
                                    nibble_lut_decode_word<24>(v.w, l3, h3);
                                    sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(l0, l1, l2, l3);
                                    sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(h0, h1, h2, h3);
                                    const uint32_t c_v = ::llaminar2::native_quantised_superblock::loadCode<24>(
                                        mp.primary, elem, mp.code_bit_shift);
                                    const std::size_t sb_i = static_cast<std::size_t>((b + mp.superblock_phase) >> 3) * n + col;
                                    if (sb_i != sb_idx)
                                    {
                                        sb_idx = sb_i;
                                        sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<24>(mp.secondary, sb_i);
                                    }
                                    const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<24>(c_v, sb_raw);
                                    const auto ws = grouped_verifier::decodeBlockScaleOnce<24>(meta.primary, meta.secondary, 0u, 0u);
                                    sh.ldm32.s.w_slo[warp][lane] = ws.s_lo;
                                }
                                else if constexpr (CB == 12u)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + elem * 12u);
                                    const uint32_t idx0 = grouped_verifier::ldGlobalCsU32(p32);
                                    const uint32_t idx1 = grouped_verifier::ldGlobalCsU32(p32 + 1);
                                    const uint32_t sraw = grouped_verifier::ldGlobalCsU32(p32 + 2);
                                    const uint32_t in_code = grouped_verifier::extractTopBits4(sraw);
                                    const uint32_t low_s = sraw & 0x7f7f7f7fu;
                                    uint32_t par = low_s ^ (low_s >> 4);
                                    par ^= (par >> 2);
                                    par ^= (par >> 1);
                                    const uint32_t signs = low_s | ((par & 0x01010101u) << 7);
                                    sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + (idx0 & 0xffu)), signs & 0xfu),
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + ((idx0 >> 8) & 0xffu)), (signs >> 4) & 0xfu),
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + ((idx0 >> 16) & 0xffu)), (signs >> 8) & 0xfu),
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + ((idx0 >> 24) & 0xffu)), (signs >> 12) & 0xfu));
                                    sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + (idx1 & 0xffu)), (signs >> 16) & 0xfu),
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + ((idx1 >> 8) & 0xffu)), (signs >> 20) & 0xfu),
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + ((idx1 >> 16) & 0xffu)), (signs >> 24) & 0xfu),
                                        iq3ApplySigns(__ldg(d_iq3xxs_grid + ((idx1 >> 24) & 0xffu)), (signs >> 28) & 0xfu));
                                    const std::size_t sb_i = static_cast<std::size_t>((b + mp.superblock_phase) >> 3) * n + col;
                                    if (sb_i != sb_idx)
                                    {
                                        sb_idx = sb_i;
                                        sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<12>(mp.secondary, sb_i);
                                    }
                                    const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<12>(in_code, sb_raw);
                                    const auto ws = grouped_verifier::decodeBlockScaleOnce<12>(meta.primary, meta.secondary, 0u, 0u);
                                    sh.ldm32.s.w_slo[warp][lane] = ws.s_lo;
                                }
                                else if constexpr (CB == 8u)
                                {
                                    const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                    const uint2 *p2 = reinterpret_cast<const uint2 *>(w.payload + elem * 24u);
                                    const uint2 q0 = grouped_verifier::ldGlobalCsU2(p2);
                                    const uint2 q1 = grouped_verifier::ldGlobalCsU2(p2 + 1);
                                    const uint2 qh = grouped_verifier::ldGlobalCsU2(p2 + 2);
                                    sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(
                                        q6k_decode_4_signed(q0.x & 0x0F0F0F0Fu, (qh.x >> 0) & 0xFFu),
                                        q6k_decode_4_signed(q0.y & 0x0F0F0F0Fu, (qh.x >> 8) & 0xFFu),
                                        q6k_decode_4_signed(q1.x & 0x0F0F0F0Fu, (qh.x >> 16) & 0xFFu),
                                        q6k_decode_4_signed(q1.y & 0x0F0F0F0Fu, (qh.x >> 24) & 0xFFu));
                                    sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(
                                        q6k_decode_4_signed((q0.x >> 4) & 0x0F0F0F0Fu, (qh.y >> 0) & 0xFFu),
                                        q6k_decode_4_signed((q0.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 8) & 0xFFu),
                                        q6k_decode_4_signed((q1.x >> 4) & 0x0F0F0F0Fu, (qh.y >> 16) & 0xFFu),
                                        q6k_decode_4_signed((q1.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 24) & 0xFFu));
                                    const uint16_t cd = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(mp.primary) + elem);
                                    const std::size_t sb_i = static_cast<std::size_t>((b + mp.superblock_phase) >> 3) * n + col;
                                    if (sb_i != sb_idx)
                                    {
                                        sb_idx = sb_i;
                                        sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<8>(mp.secondary, sb_i);
                                    }
                                    const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<8>(cd, sb_raw);
                                    const auto ws = grouped_verifier::decodeBlockScaleOnce<8>(meta.primary, meta.secondary, 0u, 0u);
                                    sh.ldm32.s.w_slo[warp][lane] = ws.s_lo;
                                    sh.ldm32.s.w_shi[warp][lane] = ws.s_hi;
                                }
                                else
                                {
                                    int32_t ww[8];
                                    grouped_verifier::DecodedVerifierBlockScale ws;
                                    grouped_verifier::decodeSingleColBlockWordsAs<CB, grouped_verifier::verifierPrimaryMetadataForm<CB>()>(
                                        w, mp, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                    sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(
                                        static_cast<uint32_t>(ww[0]), static_cast<uint32_t>(ww[1]),
                                        static_cast<uint32_t>(ww[2]), static_cast<uint32_t>(ww[3]));
                                    sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(
                                        static_cast<uint32_t>(ww[4]), static_cast<uint32_t>(ww[5]),
                                        static_cast<uint32_t>(ww[6]), static_cast<uint32_t>(ww[7]));
                                    sh.ldm32.s.w_slo[warp][lane] = ws.s_lo;
                                    if constexpr (kNeedsSums || kDualScale)
                                        sh.ldm32.s.w_shi[warp][lane] = ws.s_hi;
                                }
                            }
                            else
                            {
                                sh.ldm32.s.w_slo[warp][lane] = 0.0f;
                                if constexpr (kNeedsSums || kDualScale)
                                    sh.ldm32.s.w_shi[warp][lane] = 0.0f;
                            }
                            __syncwarp(0xffffffffu);

                            const unsigned lr_l = lane >> 2;
                            const unsigned rc0_l = (lane & 3u) * 2u;
                            const unsigned rc1_l = rc0_l + 1u;
                            const uint32_t wA_addr = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.ldm32.s.w_u4[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]));
                            const uint32_t aL_addr = static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.ldm32.s.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));

                            auto run_half = [&](uint32_t w_addr, unsigned c_off, float (&al)[4], float (&ah)[4], bool use_smem_hi)
                                __attribute__((always_inline)) {
                                uint32_t wa[4];
                                grouped_verifier::verifierLdmatrixX4(wa, w_addr);
                                auto eval_mma_into = [&](uint32_t ab_addr, unsigned r_off, auto add_fn) __attribute__((always_inline)) {
                                    uint32_t xb[2];
                                    grouped_verifier::verifierLdmatrixX2(xb, ab_addr);
                                    if constexpr (kDualScale)
                                    {
                                        const uint32_t x0[2] = {xb[0], 0u};
                                        int32_t d[4] = {0, 0, 0, 0};
                                        grouped_verifier::mmaM16N8K32(d, wa, x0);
                                        const float ws0_lo = sh.ldm32.s.w_slo[warp][c_off + lr_l];
                                        const float ws1_lo = sh.ldm32.s.w_slo[warp][c_off + lr_l + 8u];
                                        const float pl0 = __fmul_rn(ws0_lo, static_cast<float>(d[0]));
                                        const float pl1 = __fmul_rn(ws0_lo, static_cast<float>(d[1]));
                                        const float pl2 = __fmul_rn(ws1_lo, static_cast<float>(d[2]));
                                        const float pl3 = __fmul_rn(ws1_lo, static_cast<float>(d[3]));
                                        const uint32_t x1[2] = {0u, xb[1]};
                                        d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
                                        grouped_verifier::mmaM16N8K32(d, wa, x1);
                                        const float ws0_hi = sh.ldm32.s.w_shi[warp][c_off + lr_l];
                                        const float ws1_hi = sh.ldm32.s.w_shi[warp][c_off + lr_l + 8u];
                                        const float sc0 = sh.ldm32.s.a_sc[warp][r_off + rc0_l];
                                        const float sc1 = sh.ldm32.s.a_sc[warp][r_off + rc1_l];
                                        add_fn(
                                            __fmul_rn(sc0, __fadd_rn(pl0, __fmul_rn(ws0_hi, static_cast<float>(d[0])))),
                                            __fmul_rn(sc1, __fadd_rn(pl1, __fmul_rn(ws0_hi, static_cast<float>(d[1])))),
                                            __fmul_rn(sc0, __fadd_rn(pl2, __fmul_rn(ws1_hi, static_cast<float>(d[2])))),
                                            __fmul_rn(sc1, __fadd_rn(pl3, __fmul_rn(ws1_hi, static_cast<float>(d[3])))));
                                    }
                                    else
                                    {
                                        int32_t dl[4] = {0, 0, 0, 0};
                                        grouped_verifier::mmaM16N8K32(dl, wa, xb);
                                        grouped_verifier::DecodedVerifierBlockScale ws0{}, ws1{};
                                        ws0.s_lo = sh.ldm32.s.w_slo[warp][c_off + lr_l];
                                        ws1.s_lo = sh.ldm32.s.w_slo[warp][c_off + lr_l + 8u];
                                        if constexpr (kNeedsSums)
                                        {
                                            ws0.s_hi = sh.ldm32.s.w_shi[warp][c_off + lr_l];
                                            ws1.s_hi = sh.ldm32.s.w_shi[warp][c_off + lr_l + 8u];
                                        }
                                        const float sc0 = sh.ldm32.s.a_sc[warp][r_off + rc0_l];
                                        const float sc1 = sh.ldm32.s.a_sc[warp][r_off + rc1_l];
                                        const int32_t s0 = kNeedsSums ? static_cast<int32_t>(sh.ldm32.s.a_sm[warp][r_off + rc0_l]) : 0;
                                        const int32_t s1 = kNeedsSums ? static_cast<int32_t>(sh.ldm32.s.a_sm[warp][r_off + rc1_l]) : 0;
                                        add_fn(
                                            grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[0], 0, sc0, ws0, s0, 0, 0, 0),
                                            grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[1], 0, sc1, ws0, s1, 0, 0, 0),
                                            grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[2], 0, sc0, ws1, s0, 0, 0, 0),
                                            grouped_verifier::evalReducedTermsPreDecoded<CB>(dl[3], 0, sc1, ws1, s1, 0, 0, 0));
                                    }
                                };
                                eval_mma_into(aL_addr, 0u, [&](float t0, float t1, float t2, float t3) __attribute__((always_inline)) {
                                    al[0] = __fadd_rn(al[0], t0); al[1] = __fadd_rn(al[1], t1);
                                    al[2] = __fadd_rn(al[2], t2); al[3] = __fadd_rn(al[3], t3);
                                });
                                if (has_hi)
                                {
                                    eval_mma_into(aL_addr + 256u, 8u, [&](float t0, float t1, float t2, float t3) __attribute__((always_inline)) {
                                        if (use_smem_hi)
                                        {
                                            ahB_smem[warp][0][lane] = __fadd_rn(ahB_smem[warp][0][lane], t0);
                                            ahB_smem[warp][1][lane] = __fadd_rn(ahB_smem[warp][1][lane], t1);
                                            ahB_smem[warp][2][lane] = __fadd_rn(ahB_smem[warp][2][lane], t2);
                                            ahB_smem[warp][3][lane] = __fadd_rn(ahB_smem[warp][3][lane], t3);
                                        }
                                        else
                                        {
                                            ah[0] = __fadd_rn(ah[0], t0); ah[1] = __fadd_rn(ah[1], t1);
                                            ah[2] = __fadd_rn(ah[2], t2); ah[3] = __fadd_rn(ah[3], t3);
                                        }
                                    });
                                }
                            };
                            run_half(wA_addr, 0u, alA, ahA, false);
                            if (has_col_hi)
                                run_half(wA_addr + 512u, 16u, alB, ahA, true);
                            __syncwarp(0xffffffffu);
                        }
                    }
                    __syncthreads();
                    if (active_w)
                    {
                        const unsigned lr_l = lane >> 2;
                        const unsigned rc0_l = (lane & 3u) * 2u;
                        const unsigned rc1_l = rc0_l + 1u;
                        sh.ldm32.part[warp][rc0_l][lr_l]      = alA[0];
                        sh.ldm32.part[warp][rc1_l][lr_l]      = alA[1];
                        sh.ldm32.part[warp][rc0_l][lr_l + 8u] = alA[2];
                        sh.ldm32.part[warp][rc1_l][lr_l + 8u] = alA[3];
                        if (has_hi)
                        {
                            sh.ldm32.part[warp][rc0_l + 8u][lr_l]      = ahA[0];
                            sh.ldm32.part[warp][rc1_l + 8u][lr_l]      = ahA[1];
                            sh.ldm32.part[warp][rc0_l + 8u][lr_l + 8u] = ahA[2];
                            sh.ldm32.part[warp][rc1_l + 8u][lr_l + 8u] = ahA[3];
                        }
                        if (has_col_hi)
                        {
                            sh.ldm32.part[warp][rc0_l][16u + lr_l] = alB[0];
                            sh.ldm32.part[warp][rc1_l][16u + lr_l] = alB[1];
                            sh.ldm32.part[warp][rc0_l][24u + lr_l] = alB[2];
                            sh.ldm32.part[warp][rc1_l][24u + lr_l] = alB[3];
                            if (has_hi)
                            {
                                sh.ldm32.part[warp][rc0_l + 8u][16u + lr_l] = ahB_smem[warp][0][lane];
                                sh.ldm32.part[warp][rc1_l + 8u][16u + lr_l] = ahB_smem[warp][1][lane];
                                sh.ldm32.part[warp][rc0_l + 8u][24u + lr_l] = ahB_smem[warp][2][lane];
                                sh.ldm32.part[warp][rc1_l + 8u][24u + lr_l] = ahB_smem[warp][3][lane];
                            }
                        }
                    }
                    __syncthreads();
                    if (valid_col)
                    {
                        if (static_cast<int>(warp) < r_cnt)
                        {
#pragma unroll
                            for (unsigned po = 0u; po < 8u; ++po)
                                if (po < chunk)
                                    o0 = __fadd_rn(o0, sh.ldm32.part[po][warp][lane]);
                        }
                        if (static_cast<int>(warp + 8u) < r_cnt)
                        {
#pragma unroll
                            for (unsigned po = 0u; po < 8u; ++po)
                                if (po < chunk)
                                    o1 = __fadd_rn(o1, sh.ldm32.part[po][warp + 8u][lane]);
                        }
                    }
                    __syncthreads();
                }

                if (gu == 0u)
                {
                    if (valid_col)
                    {
                        if (static_cast<int>(warp) < r_cnt)
                            saved_gate[warp][lane] = o0;
                        if (static_cast<int>(warp + 8u) < r_cnt)
                            saved_gate[warp + 8u][lane] = o1;
                    }
                    __syncthreads();
                }
                else
                {
                    if (static_cast<int>(warp) < r_cnt)
                    {
                        float y0 = 0.0f;
                        if (valid_col)
                        {
                            const float g0 = saved_gate[warp][lane];
                            y0 = (g0 / (1.0f + expf(-g0))) * o0;
                        }
                        const std::size_t bi0 = static_cast<std::size_t>(a_ptr->start_row + warp) * a_ptr->rt_tiles32 + a_ptr->blk_idx;
                        quantBlock32OptAsum<AllowTransQ20>(
                            y0, a_ptr->rt_q8_c + bi0 * 32u, a_ptr->rt_q8_s + bi0,
                            a_ptr->rt_q8_asum ? (a_ptr->rt_q8_asum + bi0) : nullptr, lane);
                    }
                    if (static_cast<int>(warp + 8u) < r_cnt)
                    {
                        float y1 = 0.0f;
                        if (valid_col)
                        {
                            const float g1 = saved_gate[warp + 8u][lane];
                            y1 = (g1 / (1.0f + expf(-g1))) * o1;
                        }
                        const std::size_t bi1 = static_cast<std::size_t>(a_ptr->start_row + warp + 8u) * a_ptr->rt_tiles32 + a_ptr->blk_idx;
                        quantBlock32OptAsum<AllowTransQ20>(
                            y1, a_ptr->rt_q8_c + bi1 * 32u, a_ptr->rt_q8_s + bi1,
                            a_ptr->rt_q8_asum ? (a_ptr->rt_q8_asum + bi1) : nullptr, lane);
                    }
                    if constexpr (CB == 12u)
                    {
                        if (restore_iq3_lut)
                        {
                            const unsigned tid_r = readTidFresh();
                            sh.dp16.iq2_lut[tid_r] = __ldg(d_iq3xxs_grid + tid_r);
                        }
                    }
                    __syncthreads();
                }
            }
        }

        /** @brief CTA-constant SMEM args (<= 128 B in `gv_phase3_args`) for `gvSharedTile32LdmTmma<CB>`. */
        struct alignas(16) GvSharedTileArgs
        {
            DeviceNativeQuantisedMatrixDesc w;
            const int8_t *act_codes;
            const float *act_scales;
            float *output;
            unsigned kb;
            unsigned bps;
            unsigned col_base32;
            int live_rows;
        };
        static_assert(sizeof(GvSharedTileArgs) <= 128u);

        /**
         * @brief Lean ~88-reg 0B-spill 32-col `ldmatrix` IMMA tile for Phase 2a Shared Gate/Up
         *        (`CB == 19` Q8_0 coalesced 512B `ld.global.cg.v4.u32` + L2 prefetch; `CB == 8` Q6_K dual-scale).
         */
        template <uint8_t CB>
        static __device__ __forceinline__ void gvSharedTile32LdmTmma(
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            static_assert(CB == 8u || CB == 19u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            auto &sh = *sh_ptr;
            const auto *a_ptr = reinterpret_cast<const GvSharedTileArgs *>(
                reinterpret_cast<const unsigned char *>(sh_ptr) + 23040u);
            auto *ahB_smem = reinterpret_cast<float (*)[4][32]>(
                reinterpret_cast<unsigned char *>(&sh) + 16384u);
            auto *out_smem = reinterpret_cast<float (*)[32]>(
                reinterpret_cast<unsigned char *>(&sh) + 20480u);
            static_assert(sizeof(sh.ldm32) <= 16384u && sizeof(sh) >= 22528u,
                          "ahB_smem + out_smem for gvSharedTile32LdmTmma must fit cleanly in [16384..22528)");

            if (a_ptr->col_base32 >= static_cast<unsigned>(a_ptr->w.n))
                return;

            {
                const unsigned tf0 = readTidFresh();
                const unsigned w0 = tf0 >> 5;
                const unsigned l0 = tf0 & 31u;
                out_smem[w0][l0] = 0.0f;
                out_smem[w0 + 8u][l0] = 0.0f;
            }
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < a_ptr->kb; p_base += 8u)
            {
                const unsigned tf = readTidFresh();
                const unsigned warp = tf >> 5;
                const unsigned lane = tf & 31u;
                const unsigned n = static_cast<unsigned>(a_ptr->w.n);
                const unsigned blocks = static_cast<unsigned>(a_ptr->w.blocks_per_row);
                const unsigned col_base32 = a_ptr->col_base32;
                const int live_rows = a_ptr->live_rows;
                const unsigned col = col_base32 + lane;
                const bool valid_col = (col < n);
                const bool has_hi = (live_rows > 8);
                const bool has_col_hi = (col_base32 + 16u < n);
                const unsigned chunk = min(8u, a_ptr->kb - p_base);
                const bool active_w = (warp < chunk);
                const unsigned bps = a_ptr->bps;
                const unsigned b_begin = (p_base + warp) * bps;
                float alA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ahA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float alB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (active_w && has_hi && has_col_hi)
                {
                    ahB_smem[warp][0][lane] = 0.0f;
                    ahB_smem[warp][1][lane] = 0.0f;
                    ahB_smem[warp][2][lane] = 0.0f;
                    ahB_smem[warp][3][lane] = 0.0f;
                }
                if (active_w)
                {
                    uint32_t sb_grp_cached = 0xFFFFFFFFu;
                    uint32_t sb_raw = 0u;
                    (void)sb_grp_cached;
                    (void)sb_raw;
                    const unsigned b_end = min(blocks, b_begin + bps);
                    const bool full_tile = (col_base32 + 32u <= n);
                    if constexpr (CB == 19u)
                    {
                        if (full_tile)
                        {
                            const unsigned pf_bk = b_begin + 1u + (lane >> 3);
                            if (pf_bk < b_end)
                            {
                                const auto *pf_p = a_ptr->w.payload +
                                    (static_cast<std::size_t>(pf_bk) * n + col_base32) * 32u + (lane & 7u) * 128u;
                                asm volatile("prefetch.global.L2 [%0];\n" :: "l"(pf_p));
                            }
                        }
                    }
#pragma unroll 1
                    for (unsigned b = b_begin; b < b_end; ++b)
                    {
                        if constexpr (CB == 19u)
                        {
                            const auto &w = a_ptr->w;
                            const auto *w_sc16 = static_cast<const uint16_t *>(w.scales);
                            uint4 cwl = make_uint4(0u, 0u, 0u, 0u), cwh = make_uint4(0u, 0u, 0u, 0u);
                            uint16_t cws = 0u;
                            if (full_tile)
                            {
                                const std::size_t base_e = static_cast<std::size_t>(b) * n + col_base32;
                                const auto *wp = reinterpret_cast<const uint4 *>(w.payload + base_e * 32u);
                                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwl.x), "=r"(cwl.y), "=r"(cwl.z), "=r"(cwl.w) : "l"(wp + lane));
                                asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwh.x), "=r"(cwh.y), "=r"(cwh.z), "=r"(cwh.w) : "l"(wp + lane + 32u));
                                asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(cws) : "l"(w_sc16 + base_e + lane));
                            }
                            else if (valid_col)
                            {
                                const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                const auto *wp = reinterpret_cast<const uint4 *>(w.payload + elem * 32u);
                                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwl.x), "=r"(cwl.y), "=r"(cwl.z), "=r"(cwl.w) : "l"(wp));
                                asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                                             : "=r"(cwh.x), "=r"(cwh.y), "=r"(cwh.z), "=r"(cwh.w) : "l"(wp + 1));
                                asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(cws) : "l"(w_sc16 + elem));
                            }
                            if (static_cast<int>(lane) < live_rows)
                            {
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(
                                    a_ptr->act_codes + static_cast<std::size_t>(lane) * (blocks * 32u) + b * 32u);
                                sh.ldm32.s.a_u4[warp][lane][0u ^ (lane & 1u)] = __ldg(a4);
                                sh.ldm32.s.a_u4[warp][lane][1u ^ (lane & 1u)] = __ldg(a4 + 1);
                                sh.ldm32.s.a_sc[warp][lane] = __ldg(a_ptr->act_scales + static_cast<std::size_t>(lane) * blocks + b);
                            }
                            else if (lane < 16u)
                            {
                                sh.ldm32.s.a_sc[warp][lane] = 0.0f;
                            }
                            if (full_tile)
                            {
                                const unsigned c_lo = lane >> 1;
                                const unsigned sw_lo = (lane & 1u) ^ (c_lo & 1u);
                                sh.ldm32.s.w_u4[warp][c_lo][sw_lo] = cwl;
                                sh.ldm32.s.w_u4[warp][16u + c_lo][sw_lo] = cwh;
                            }
                            else
                            {
                                sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = cwl;
                                sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = cwh;
                            }
                            sh.ldm32.s.w_slo[warp][lane] = valid_col ? __half2float(__ushort_as_half(cws)) : 0.0f;
                        }
                        else // CB == 8u (Q6_K)
                        {
                            if (static_cast<int>(lane) < live_rows)
                            {
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(
                                    a_ptr->act_codes + static_cast<std::size_t>(lane) * (blocks * 32u) + b * 32u);
                                sh.ldm32.s.a_u4[warp][lane][0u ^ (lane & 1u)] = __ldg(a4);
                                sh.ldm32.s.a_u4[warp][lane][1u ^ (lane & 1u)] = __ldg(a4 + 1);
                                sh.ldm32.s.a_sc[warp][lane] = __ldg(a_ptr->act_scales + static_cast<std::size_t>(lane) * blocks + b);
                            }
                            else if (lane < 16u)
                            {
                                sh.ldm32.s.a_sc[warp][lane] = 0.0f;
                            }

                            if (valid_col)
                            {
                                const auto &w = a_ptr->w;
                                const auto mp = metadataPlanes(w);
                                const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                                const uint2 *p2 = reinterpret_cast<const uint2 *>(w.payload + elem * 24u);
                                const uint2 q0 = grouped_verifier::ldGlobalCsU2(p2);
                                const uint2 q1 = grouped_verifier::ldGlobalCsU2(p2 + 1);
                                const uint2 qh = grouped_verifier::ldGlobalCsU2(p2 + 2);
                                sh.ldm32.s.w_u4[warp][lane][0u ^ (lane & 1u)] = make_uint4(
                                    q6k_decode_4_signed(q0.x & 0x0F0F0F0Fu, (qh.x >> 0) & 0xFFu),
                                    q6k_decode_4_signed(q0.y & 0x0F0F0F0Fu, (qh.x >> 8) & 0xFFu),
                                    q6k_decode_4_signed(q1.x & 0x0F0F0F0Fu, (qh.x >> 16) & 0xFFu),
                                    q6k_decode_4_signed(q1.y & 0x0F0F0F0Fu, (qh.x >> 24) & 0xFFu));
                                sh.ldm32.s.w_u4[warp][lane][1u ^ (lane & 1u)] = make_uint4(
                                    q6k_decode_4_signed((q0.x >> 4) & 0x0F0F0F0Fu, (qh.y >> 0) & 0xFFu),
                                    q6k_decode_4_signed((q0.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 8) & 0xFFu),
                                    q6k_decode_4_signed((q1.x >> 4) & 0x0F0F0F0Fu, (qh.y >> 16) & 0xFFu),
                                    q6k_decode_4_signed((q1.y >> 4) & 0x0F0F0F0Fu, (qh.y >> 24) & 0xFFu));
                                const uint16_t cd = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(mp.primary) + elem);
                                const uint32_t sb_grp = (b + mp.superblock_phase) >> 3;
                                if (sb_grp != sb_grp_cached)
                                {
                                    sb_grp_cached = sb_grp;
                                    sb_raw = ::llaminar2::native_quantised_superblock::loadSuperblock<8>(
                                        mp.secondary, static_cast<std::size_t>(sb_grp) * n + col);
                                }
                                const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<8>(cd, sb_raw);
                                const auto ws = grouped_verifier::decodeBlockScaleOnce<8>(meta.primary, meta.secondary, 0u, 0u);
                                sh.ldm32.s.w_slo[warp][lane] = ws.s_lo;
                                sh.ldm32.s.w_shi[warp][lane] = ws.s_hi;
                            }
                            else
                            {
                                sh.ldm32.s.w_slo[warp][lane] = 0.0f;
                                sh.ldm32.s.w_shi[warp][lane] = 0.0f;
                            }
                        }
                        __syncwarp(0xffffffffu);

                        auto run_half_sh = [&](unsigned c_off, float (&al)[4], float (&ah)[4], bool use_smem_hi)
                            __attribute__((always_inline)) {
                            const unsigned lr_l = lane >> 2;
                            const unsigned rc0_l = (lane & 3u) * 2u;
                            uint32_t wa[4];
                            grouped_verifier::verifierLdmatrixX4(
                                wa,
                                static_cast<uint32_t>(__cvta_generic_to_shared(
                                    &sh.ldm32.s.w_u4[warp][c_off + (lane & 15u)][(lane >> 4) ^ (lane & 1u)])));
                            auto eval_sh_into = [&](unsigned r_off, auto add_fn) __attribute__((always_inline)) {
                                uint32_t xb[2];
                                grouped_verifier::verifierLdmatrixX2(
                                    xb,
                                    static_cast<uint32_t>(__cvta_generic_to_shared(
                                        &sh.ldm32.s.a_u4[warp][r_off + (lane & 7u)][((lane >> 3) & 1u) ^ (lane & 1u)])));
                                if constexpr (CB == 19u)
                                {
                                    int32_t dl[4] = {0, 0, 0, 0};
                                    grouped_verifier::mmaM16N8K32(dl, wa, xb);
                                    const float ws0 = sh.ldm32.s.w_slo[warp][c_off + lr_l];
                                    const float ws1 = sh.ldm32.s.w_slo[warp][c_off + lr_l + 8u];
                                    const float sc0 = sh.ldm32.s.a_sc[warp][r_off + rc0_l];
                                    const float sc1 = sh.ldm32.s.a_sc[warp][r_off + rc0_l + 1u];
                                    add_fn(
                                        device_native_quantised_contract::singleScaleBlock(dl[0], ws0, sc0),
                                        device_native_quantised_contract::singleScaleBlock(dl[1], ws0, sc1),
                                        device_native_quantised_contract::singleScaleBlock(dl[2], ws1, sc0),
                                        device_native_quantised_contract::singleScaleBlock(dl[3], ws1, sc1));
                                }
                                else
                                {
                                    const uint32_t x0[2] = {xb[0], 0u};
                                    int32_t d[4] = {0, 0, 0, 0};
                                    grouped_verifier::mmaM16N8K32(d, wa, x0);
                                    const float ws0_lo = sh.ldm32.s.w_slo[warp][c_off + lr_l];
                                    const float ws1_lo = sh.ldm32.s.w_slo[warp][c_off + lr_l + 8u];
                                    const float pl0 = __fmul_rn(ws0_lo, static_cast<float>(d[0]));
                                    const float pl1 = __fmul_rn(ws0_lo, static_cast<float>(d[1]));
                                    const float pl2 = __fmul_rn(ws1_lo, static_cast<float>(d[2]));
                                    const float pl3 = __fmul_rn(ws1_lo, static_cast<float>(d[3]));
                                    const uint32_t x1[2] = {0u, xb[1]};
                                    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
                                    grouped_verifier::mmaM16N8K32(d, wa, x1);
                                    const float ws0_hi = sh.ldm32.s.w_shi[warp][c_off + lr_l];
                                    const float ws1_hi = sh.ldm32.s.w_shi[warp][c_off + lr_l + 8u];
                                    const float sc0 = sh.ldm32.s.a_sc[warp][r_off + rc0_l];
                                    const float sc1 = sh.ldm32.s.a_sc[warp][r_off + rc0_l + 1u];
                                    add_fn(
                                        __fmul_rn(sc0, __fadd_rn(pl0, __fmul_rn(ws0_hi, static_cast<float>(d[0])))),
                                        __fmul_rn(sc1, __fadd_rn(pl1, __fmul_rn(ws0_hi, static_cast<float>(d[1])))),
                                        __fmul_rn(sc0, __fadd_rn(pl2, __fmul_rn(ws1_hi, static_cast<float>(d[2])))),
                                        __fmul_rn(sc1, __fadd_rn(pl3, __fmul_rn(ws1_hi, static_cast<float>(d[3])))));
                                }
                            };
                            eval_sh_into(0u, [&](float t0, float t1, float t2, float t3) __attribute__((always_inline)) {
                                al[0] = __fadd_rn(al[0], t0); al[1] = __fadd_rn(al[1], t1);
                                al[2] = __fadd_rn(al[2], t2); al[3] = __fadd_rn(al[3], t3);
                            });
                            if (has_hi)
                            {
                                eval_sh_into(8u, [&](float t0, float t1, float t2, float t3) __attribute__((always_inline)) {
                                    if (use_smem_hi)
                                    {
                                        ahB_smem[warp][0][lane] = __fadd_rn(ahB_smem[warp][0][lane], t0);
                                        ahB_smem[warp][1][lane] = __fadd_rn(ahB_smem[warp][1][lane], t1);
                                        ahB_smem[warp][2][lane] = __fadd_rn(ahB_smem[warp][2][lane], t2);
                                        ahB_smem[warp][3][lane] = __fadd_rn(ahB_smem[warp][3][lane], t3);
                                    }
                                    else
                                    {
                                        ah[0] = __fadd_rn(ah[0], t0); ah[1] = __fadd_rn(ah[1], t1);
                                        ah[2] = __fadd_rn(ah[2], t2); ah[3] = __fadd_rn(ah[3], t3);
                                    }
                                });
                            }
                        };
                        run_half_sh(0u, alA, ahA, false);
                        if (has_col_hi)
                            run_half_sh(16u, alB, ahA, true);
                        __syncwarp(0xffffffffu);
                    }
                }
                __syncthreads();
                if (active_w)
                {
                    const unsigned lr_l = lane >> 2;
                    const unsigned rc0_l = (lane & 3u) * 2u;
                    const unsigned rc1_l = rc0_l + 1u;
                    sh.ldm32.part[warp][rc0_l][lr_l]      = alA[0];
                    sh.ldm32.part[warp][rc1_l][lr_l]      = alA[1];
                    sh.ldm32.part[warp][rc0_l][lr_l + 8u] = alA[2];
                    sh.ldm32.part[warp][rc1_l][lr_l + 8u] = alA[3];
                    if (has_hi)
                    {
                        sh.ldm32.part[warp][rc0_l + 8u][lr_l]      = ahA[0];
                        sh.ldm32.part[warp][rc1_l + 8u][lr_l]      = ahA[1];
                        sh.ldm32.part[warp][rc0_l + 8u][lr_l + 8u] = ahA[2];
                        sh.ldm32.part[warp][rc1_l + 8u][lr_l + 8u] = ahA[3];
                    }
                    if (has_col_hi)
                    {
                        sh.ldm32.part[warp][rc0_l][16u + lr_l] = alB[0];
                        sh.ldm32.part[warp][rc1_l][16u + lr_l] = alB[1];
                        sh.ldm32.part[warp][rc0_l][24u + lr_l] = alB[2];
                        sh.ldm32.part[warp][rc1_l][24u + lr_l] = alB[3];
                        if (has_hi)
                        {
                            sh.ldm32.part[warp][rc0_l + 8u][16u + lr_l] = ahB_smem[warp][0][lane];
                            sh.ldm32.part[warp][rc1_l + 8u][16u + lr_l] = ahB_smem[warp][1][lane];
                            sh.ldm32.part[warp][rc0_l + 8u][24u + lr_l] = ahB_smem[warp][2][lane];
                            sh.ldm32.part[warp][rc1_l + 8u][24u + lr_l] = ahB_smem[warp][3][lane];
                        }
                    }
                }
                __syncthreads();
                if (valid_col)
                {
                    if (static_cast<int>(warp) < live_rows)
                    {
                        float s0 = out_smem[warp][lane];
#pragma unroll
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk)
                                s0 = __fadd_rn(s0, sh.ldm32.part[po][warp][lane]);
                        out_smem[warp][lane] = s0;
                    }
                    if (static_cast<int>(warp + 8u) < live_rows)
                    {
                        float s1 = out_smem[warp + 8u][lane];
#pragma unroll
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk)
                                s1 = __fadd_rn(s1, sh.ldm32.part[po][warp + 8u][lane]);
                        out_smem[warp + 8u][lane] = s1;
                    }
                }
                __syncthreads();
            }
            {
                const unsigned tf = readTidFresh();
                const unsigned warp = tf >> 5;
                const unsigned lane = tf & 31u;
                const unsigned n = static_cast<unsigned>(a_ptr->w.n);
                const unsigned col = a_ptr->col_base32 + lane;
                const int live_rows = a_ptr->live_rows;
                if (col < n)
                {
                    float *dst_out = a_ptr->output;
                    if (static_cast<int>(warp) < live_rows)
                        dst_out[static_cast<std::size_t>(warp) * n + col] = out_smem[warp][lane];
                    if (static_cast<int>(warp + 8u) < live_rows)
                        dst_out[static_cast<std::size_t>(warp + 8u) * n + col] = out_smem[warp + 8u][lane];
                }
            }
        }

        /** @brief Private 2,304 B per-warp SMEM union (`8 x 2,304 B = 18,432 B <= VerifierProjectShared`) for zero-barrier 32-col Down. */
        union alignas(16) WarpDown32Smem
        {
            struct
            {
                uint4 w_u4[32][2];      // 1,024 B (also overlays raw_p[160] = 640 B for Q5_0/Q5_1!)
                float w_slo[32];        //   128 B
                float w_shi[32];        //   128 B
                float hi_acc[2][4][32]; // 1,024 B (bytes [1280..2304): disjoint from tr[0..7] [0..1024); 0B spills!)
            } s;
            float tr[16][32];           // 2,048 B (per-warp SMEM transpose -> 100% coalesced 32-lane stores!)
        };
        static_assert(sizeof(WarpDown32Smem) == 2304u);
        static_assert(sizeof(WarpDown32Smem) * 8u <= sizeof(grouped_verifier::VerifierProjectShared));

        /** @brief CTA-constant SMEM context (<= 128 B in `gv_phase3_args`) for Column-Owned 16-col Fused Down+Fold (0B spills!). */
        struct alignas(16) GvColDownFoldCtx
        {
            const unsigned char *down_desc_base;
            const std::int32_t *ctrs;
            const std::int32_t *active_experts;
            const std::uint32_t *expert_counts;
            const std::uint32_t *expert_offsets;
            const int8_t *rt_q8_c;
            const float *rt_q8_s;
            const std::int16_t *rt_q8_asum;
            const float *routing_weights;
            const float *shared_output;
            const float *sh_gate;
            float *routed_out;
            float *combined_out;
            std::uint32_t down_desc_stride;
            int hidden;
            int live_rows;
            int top_k;
        };
        static_assert(sizeof(GvColDownFoldCtx) <= 128u);

        /**
         * @brief Column-Owned 16-col Fused Routed Down compute body (`CB in {0, 4, 6, 7, 19}`).
         *
         * Evaluates all active experts for the current 16-column slice `*col_base_sm` directly into
         * SMEM `partials[r][slot][c16]`. Outer slice loop, `partials` zeroing, and fixed-order SMEM
         * RouteFold + Combine live ONCE in the caller so dual-CB shards never duplicate loop/epilogue code.
         */
        template <uint8_t CB>
        static __device__ __forceinline__ void gvColOwnedDownSlice16Body(
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            static_assert(CB == 0u || CB == 4u || CB == 6u || CB == 7u || CB == 19u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using namespace ::llaminar2::device_native_quantised_contract;
            constexpr bool kHasAsum = (CB == 7u);

            const auto *ctx = reinterpret_cast<const GvColDownFoldCtx *>(
                reinterpret_cast<const unsigned char *>(sh_ptr) + 23040u);
            auto &partials = sh_ptr->q20_fold.partials;
            auto &next_ae = sh_ptr->q20_fold.next_ae;
            auto *raw_q5 = reinterpret_cast<uint32_t (*)[80]>(
                reinterpret_cast<unsigned char *>(sh_ptr) + 16400u);
            auto *col_base_sm = reinterpret_cast<const volatile unsigned *>(
                reinterpret_cast<const unsigned char *>(sh_ptr) + 21520u);
            static_assert(offsetof(grouped_verifier::VerifierProjectShared, q20_fold) == 0u &&
                          sizeof(sh_ptr->q20_fold) <= 16400u &&
                          16400u + 16u * 80u * sizeof(uint32_t) <= 21520u &&
                          21520u + sizeof(unsigned) <= 23040u,
                          "partials + next_ae + raw_q5 + col_base_sm + GvColDownFoldCtx must fit cleanly without overlap");

            {
                {
                    const unsigned col_base = *col_base_sm;
                    const unsigned tid = readTidFresh();
                    const unsigned hw_id = tid >> 4;
                    const unsigned c16 = tid & 15u;
                    const unsigned hmask = (tid & 16u) ? 0xffff0000u : 0x0000ffffu;
                    const unsigned hroot = tid & 16u;
                    const unsigned col = col_base + c16;
                    unsigned ae = hw_id;
#pragma unroll 1
                    while (static_cast<int>(ae) < ctx->ctrs[0])
                    {
                        const std::int32_t eid = __ldg(ctx->active_experts + ae);
                        const int r_cnt = static_cast<int>(__ldg(ctx->expert_counts + eid));
                        const unsigned row_base = static_cast<unsigned>(__ldg(ctx->expert_offsets + eid));
                        const DeviceNativeQuantisedMatrixDesc &w = *reinterpret_cast<const DeviceNativeQuantisedMatrixDesc *>(
                            ctx->down_desc_base + static_cast<std::size_t>(eid) * ctx->down_desc_stride);
                        const unsigned n = static_cast<unsigned>(w.n);
                        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);

                        if (col_base < n && blocks > 0u)
                        {
                            const bool valid_col = (col < n);
                            bool fast_aligned = ((reinterpret_cast<std::uintptr_t>(w.payload) & 15u) == 0u) && (col_base + 16u <= n);
                            if constexpr (CB == 7u)
                            {
                                fast_aligned = fast_aligned &&
                                    (metadataPlanes(w).representation == NativeQuantisedMetadataRepresentation::PerBlockPlanes) &&
                                    ((n & 3u) == 0u);
                            }
                            else if constexpr (CB == 6u)
                            {
                                fast_aligned = fast_aligned && ((n & 3u) == 0u);
                            }

                            if (!fast_aligned)
                            {
                                const auto mp = metadataPlanes(w);
#pragma unroll 1
                                for (int r0 = 0; r0 < r_cnt; r0 += 4)
                                {
                                    const int rsub = min(4, r_cnt - r0);
                                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                                    if (valid_col)
                                    {
                                        std::size_t sb_idx = ~std::size_t{0};
                                        uint32_t sb_raw = 0u;
                                        (void)sb_idx;
                                        (void)sb_raw;
#pragma unroll 1
                                        for (unsigned b = 0u; b < blocks; ++b)
                                        {
                                            int32_t ww[8];
                                            grouped_verifier::DecodedVerifierBlockScale ws;
                                            if constexpr (CB == 7u)
                                            {
                                                if (mp.representation == NativeQuantisedMetadataRepresentation::SuperblockCoded)
                                                    grouped_verifier::decodeSingleColBlockWordsAs<7, grouped_verifier::verifierPrimaryMetadataForm<7>()>(
                                                        w, mp, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                                else
                                                    grouped_verifier::decodeSingleColBlockWordsAs<7, NativeQuantisedMetadataReadForm::PerBlock>(
                                                        w, mp, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                            }
                                            else
                                            {
                                                grouped_verifier::decodeSingleColBlockWordsAs<CB, NativeQuantisedMetadataReadForm::PerBlock>(
                                                    w, mp, b, col, ww, ws, nullptr, &sb_idx, &sb_raw);
                                            }
                                            auto ev_fb = [&](int r) __attribute__((always_inline)) -> float {
                                                const std::size_t gb = static_cast<std::size_t>(row_base + static_cast<unsigned>(r0 + r)) * blocks + b;
                                                const int4 *a4 = reinterpret_cast<const int4 *>(ctx->rt_q8_c + gb * 32u);
                                                const int4 al = __ldg(a4), ah = __ldg(a4 + 1);
                                                int32_t d = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                                d = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, d))));
                                                const float asc = __ldg(ctx->rt_q8_s + gb);
                                                if constexpr (kHasAsum)
                                                {
                                                    return accumulate(
                                                        singleScaleBlock(d, ws.s_lo, asc),
                                                        singleScaleCorrection(static_cast<int32_t>(__ldg(ctx->rt_q8_asum + gb)), ws.s_hi, asc));
                                                }
                                                else
                                                {
                                                    return singleScaleBlock(d, ws.s_lo, asc);
                                                }
                                            };
                                            a0 = __fadd_rn(a0, ev_fb(0));
                                            if (rsub > 1) a1 = __fadd_rn(a1, ev_fb(1));
                                            if (rsub > 2) a2 = __fadd_rn(a2, ev_fb(2));
                                            if (rsub > 3) a3 = __fadd_rn(a3, ev_fb(3));
                                        }
                                        const std::int32_t *pk_p = ctx->ctrs + 8;
                                        auto st_fb = [&](int r, float val) __attribute__((always_inline)) {
                                            const std::int32_t pk = __ldg(pk_p + row_base + static_cast<unsigned>(r0 + r));
                                            partials[pk >> 8][pk & 0xff][c16] = val;
                                        };
                                        st_fb(0, a0);
                                        if (rsub > 1) st_fb(1, a1);
                                        if (rsub > 2) st_fb(2, a2);
                                        if (rsub > 3) st_fb(3, a3);
                                    }
                                }
                            }
                            else
                            {
                                const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                                const auto *w_mins = static_cast<const uint16_t *>(w.mins);
#pragma unroll 1
                                for (int r0 = 0; r0 < r_cnt; r0 += 4)
                                {
                                    const int rsub = min(4, r_cnt - r0);
                                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                                    auto ev_dp = [&](unsigned b, int32_t l0, int32_t l1, int32_t l2, int32_t l3,
                                                     int32_t h0, int32_t h1, int32_t h2, int32_t h3,
                                                     float w_slo, float w_shi) __attribute__((always_inline)) {
                                        auto ev = [&](int r) __attribute__((always_inline)) -> float {
                                            const std::size_t gb = static_cast<std::size_t>(row_base + static_cast<unsigned>(r0 + r)) * blocks + b;
                                            const int4 *a4 = reinterpret_cast<const int4 *>(ctx->rt_q8_c + gb * 32u);
                                            const int4 al = __ldg(a4), ah = __ldg(a4 + 1);
                                            int32_t d = __dp4a(l3, al.w, __dp4a(l2, al.z, __dp4a(l1, al.y, __dp4a(l0, al.x, 0))));
                                            d = __dp4a(h3, ah.w, __dp4a(h2, ah.z, __dp4a(h1, ah.y, __dp4a(h0, ah.x, d))));
                                            const float asc = __ldg(ctx->rt_q8_s + gb);
                                            if constexpr (kHasAsum)
                                            {
                                                return accumulate(
                                                    singleScaleBlock(d, w_slo, asc),
                                                    singleScaleCorrection(static_cast<int32_t>(__ldg(ctx->rt_q8_asum + gb)), w_shi, asc));
                                            }
                                            else
                                            {
                                                return singleScaleBlock(d, w_slo, asc);
                                            }
                                        };
                                        a0 = __fadd_rn(a0, ev(0));
                                        if (rsub > 1) a1 = __fadd_rn(a1, ev(1));
                                        if (rsub > 2) a2 = __fadd_rn(a2, ev(2));
                                        if (rsub > 3) a3 = __fadd_rn(a3, ev(3));
                                    };

                                    if constexpr (CB == 0u || CB == 4u)
                                    {
                                        const uint4 *w_u4 = reinterpret_cast<const uint4 *>(w.payload);
                                        uint4 v0_c = grouped_verifier::ldGlobalCsU4(w_u4 + col);
                                        uint16_t sc_c = grouped_verifier::ldGlobalCsU16(w_scales + col);
#pragma unroll 1
                                        for (unsigned b = 0u; b < blocks; ++b)
                                        {
                                            uint4 v0_n = make_uint4(0u, 0u, 0u, 0u);
                                            uint16_t sc_n = 0u;
                                            if (b + 1u < blocks)
                                            {
                                                const std::size_t e_n = static_cast<std::size_t>(b + 1u) * n + col;
                                                v0_n = grouped_verifier::ldGlobalCsU4(w_u4 + e_n);
                                                sc_n = grouped_verifier::ldGlobalCsU16(w_scales + e_n);
                                            }
                                            uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
                                            if constexpr (CB == 4u)
                                            {
                                                nibble_lut_decode_word<4>(v0_c.x, l0, h0);
                                                nibble_lut_decode_word<4>(v0_c.y, l1, h1);
                                                nibble_lut_decode_word<4>(v0_c.z, l2, h2);
                                                nibble_lut_decode_word<4>(v0_c.w, l3, h3);
                                            }
                                            else
                                            {
                                                l0 = __vsub4(v0_c.x & 0x0F0F0F0Fu, 0x08080808u); h0 = __vsub4((v0_c.x >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                                l1 = __vsub4(v0_c.y & 0x0F0F0F0Fu, 0x08080808u); h1 = __vsub4((v0_c.y >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                                l2 = __vsub4(v0_c.z & 0x0F0F0F0Fu, 0x08080808u); h2 = __vsub4((v0_c.z >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                                l3 = __vsub4(v0_c.w & 0x0F0F0F0Fu, 0x08080808u); h3 = __vsub4((v0_c.w >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                                            }
                                            ev_dp(b, static_cast<int32_t>(l0), static_cast<int32_t>(l1), static_cast<int32_t>(l2), static_cast<int32_t>(l3),
                                                     static_cast<int32_t>(h0), static_cast<int32_t>(h1), static_cast<int32_t>(h2), static_cast<int32_t>(h3),
                                                     __half2float(__ushort_as_half(sc_c)), 0.0f);
                                            v0_c = v0_n; sc_c = sc_n;
                                        }
                                    }
                                    else if constexpr (CB == 6u || CB == 7u)
                                    {
                                        const uint4 *p4_0 = reinterpret_cast<const uint4 *>(w.payload + static_cast<std::size_t>(col_base) * 20u);
                                        uint4 v0_c = grouped_verifier::ldGlobalCsU4(p4_0 + c16);
                                        uint4 v1_c = (c16 < 4u) ? grouped_verifier::ldGlobalCsU4(p4_0 + 16u + c16) : make_uint4(0u, 0u, 0u, 0u);
                                        uint16_t sc_c = grouped_verifier::ldGlobalCsU16(w_scales + col);
                                        uint16_t mn_c = (kHasAsum && w_mins != nullptr) ? grouped_verifier::ldGlobalCsU16(w_mins + col) : 0u;
#pragma unroll 1
                                        for (unsigned b = 0u; b < blocks; ++b)
                                        {
                                            reinterpret_cast<uint4 *>(raw_q5[hw_id])[c16] = v0_c;
                                            if (c16 < 4u) reinterpret_cast<uint4 *>(raw_q5[hw_id])[16u + c16] = v1_c;
                                            const uint16_t sc_cur = sc_c;
                                            const uint16_t mn_cur = mn_c;
                                            __syncwarp(hmask);
                                            const uint32_t *m5 = raw_q5[hw_id] + c16 * 5u;
                                            const uint32_t ql0 = m5[0], ql1 = m5[1], ql2 = m5[2], ql3 = m5[3], qh = m5[4];
                                            __syncwarp(hmask);
                                            if (b + 1u < blocks)
                                            {
                                                const std::size_t ebn = static_cast<std::size_t>(b + 1u) * n;
                                                const uint4 *p4n = reinterpret_cast<const uint4 *>(w.payload + (ebn + col_base) * 20u);
                                                v0_c = grouped_verifier::ldGlobalCsU4(p4n + c16);
                                                if (c16 < 4u) v1_c = grouped_verifier::ldGlobalCsU4(p4n + 16u + c16);
                                                sc_c = grouped_verifier::ldGlobalCsU16(w_scales + ebn + col);
                                                if constexpr (kHasAsum)
                                                    if (w_mins != nullptr) mn_c = grouped_verifier::ldGlobalCsU16(w_mins + ebn + col);
                                            }
                                            uint32_t l0 = (ql0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 0u) & 0xFu);
                                            uint32_t h0 = ((ql0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 16u) & 0xFu);
                                            uint32_t l1 = (ql1 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 4u) & 0xFu);
                                            uint32_t h1 = ((ql1 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 20u) & 0xFu);
                                            uint32_t l2 = (ql2 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 8u) & 0xFu);
                                            uint32_t h2 = ((ql2 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 24u) & 0xFu);
                                            uint32_t l3 = (ql3 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 12u) & 0xFu);
                                            uint32_t h3 = ((ql3 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> 28u) & 0xFu);
                                            if constexpr (CB == 6u)
                                            {
                                                l0 = __vsub4(l0, 0x10101010u); h0 = __vsub4(h0, 0x10101010u);
                                                l1 = __vsub4(l1, 0x10101010u); h1 = __vsub4(h1, 0x10101010u);
                                                l2 = __vsub4(l2, 0x10101010u); h2 = __vsub4(h2, 0x10101010u);
                                                l3 = __vsub4(l3, 0x10101010u); h3 = __vsub4(h3, 0x10101010u);
                                            }
                                            const auto ws = grouped_verifier::decodeBlockScaleOnce<CB>(sc_cur, mn_cur, 0u, 0u);
                                            ev_dp(b, static_cast<int32_t>(l0), static_cast<int32_t>(l1), static_cast<int32_t>(l2), static_cast<int32_t>(l3),
                                                     static_cast<int32_t>(h0), static_cast<int32_t>(h1), static_cast<int32_t>(h2), static_cast<int32_t>(h3),
                                                     ws.s_lo, ws.s_hi);
                                        }
                                    }
                                    else // CB == 19u
                                    {
#pragma unroll 1
                                        for (unsigned b = 0u; b < blocks; ++b)
                                        {
                                            const std::size_t eb = static_cast<std::size_t>(b) * n + col;
                                            const uint4 *p4 = reinterpret_cast<const uint4 *>(w.payload + eb * 32u);
                                            if (b + 1u < blocks)
                                            {
                                                const uint8_t *pf = w.payload + (eb + n) * 32u;
                                                asm volatile("prefetch.global.L1 [%0];" :: "l"(pf));
                                            }
                                            const uint4 v0_c = grouped_verifier::ldGlobalCsU4(p4);
                                            const uint4 v1_c = grouped_verifier::ldGlobalCsU4(p4 + 1);
                                            const uint16_t sc_c = grouped_verifier::ldGlobalCsU16(w_scales + eb);
                                            ev_dp(b, static_cast<int32_t>(v0_c.x), static_cast<int32_t>(v0_c.y), static_cast<int32_t>(v0_c.z), static_cast<int32_t>(v0_c.w),
                                                     static_cast<int32_t>(v1_c.x), static_cast<int32_t>(v1_c.y), static_cast<int32_t>(v1_c.z), static_cast<int32_t>(v1_c.w),
                                                     __half2float(__ushort_as_half(sc_c)), 0.0f);
                                        }
                                    }
                                    const std::int32_t *pk_p = ctx->ctrs + 8;
                                    auto st_sm = [&](int r, float val) __attribute__((always_inline)) {
                                        const std::int32_t pk = __ldg(pk_p + row_base + static_cast<unsigned>(r0 + r));
                                        partials[pk >> 8][pk & 0xff][c16] = val;
                                    };
                                    st_sm(0, a0);
                                    if (rsub > 1) st_sm(1, a1);
                                    if (rsub > 2) st_sm(2, a2);
                                    if (rsub > 3) st_sm(3, a3);
                                }
                            }
                        }

                        const unsigned na = (c16 == 0u) ? atomicAdd(&next_ae, 1u) : 0u;
                        ae = __shfl_sync(hmask, na, hroot);
                    }
                }
            }
        }

        // =====================================================================
        // Wave 2: 18xLDG.128 Coalesced SMEM-Deinterleaved IQ2_S (13) & IQ2_XS (14)
        //         Dual Gate+Up (r_cnt <= 4) & ldmatrix IMMA (r_cnt >= 5)
        // =====================================================================

        /**
         * @brief Compact single-copy 18xLDG.128 (CB=13/14) + uint2 (CB=15) `ldmatrix` IMMA 32-col IQ2 projection
         *        (`5 <= r_cnt <= 16`, uses `sh.ldm_iq2.lut_{xxs,xs,s}` + `verifierPrmtRaw`, 0B spills, 0-ULP!).
         */
        /** @brief Zero-accumulated m16n8k16.s8 IMMA (2x tensor-core throughput for dual-scale IQ2_S/XS halves). */
        static __device__ __forceinline__ void gvMmaM16N8K16Zero(
            int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5}, {%6}, {0,0,0,0};\n"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a0), "r"(a1), "r"(b0));
#else
            (void)a0; (void)a1; (void)b0;
            d[0] = d[1] = d[2] = d[3] = 0;
#endif
        }

        template <bool AllowAll>
        static __device__ __forceinline__ void gvIq2NineByte18Ldg128LdmTmma32Dyn(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned kb,
            unsigned bps,
            unsigned col_base32,
            int r_cnt,
            const std::int32_t *__restrict__ packed_rows,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            grouped_verifier::VerifierProjectShared &sh,
            float &o0,
            float &o1)
        {
            namespace sb = ::llaminar2::native_quantised_superblock;
            using namespace ::llaminar2::native_quantised_scale;
            const std::uint8_t cb = w.codebook_id;
            const unsigned tf = grouped_verifier::verifierReadTidFresh();
            const unsigned warp = tf >> 5;
            const unsigned lane = tf & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned K = blocks * 32u;
            const bool has_hi = (r_cnt > 8);
            const uint32_t kPos = grouped_verifier::verifierLoadImmReg<0x002b1908u>();
            constexpr uint32_t kNeg = 0x00d5e7f8u;

            auto dec_g = [&](uint32_t iw, uint32_t sw, uint32_t hlo, unsigned g, int32_t &lo, int32_t &hi)
                __attribute__((always_inline)) {
                uint32_t idx = (iw >> (8u * g)) & 0xffu;
                uint32_t sel;
                if (!AllowAll || cb == 13u)
                {
                    idx |= ((hlo >> (2u * g)) & 3u) << 8u;
                    sel = sh.ldm_iq2.lut_s[idx] |
                        __ldg(verifier_iq2_sign8_selectors.words + ((sw >> (8u * g)) & 0xffu));
                }
                else if (cb == 14u)
                {
                    idx |= ((hlo >> g) & 1u) << 8u;
                    sel = sh.ldm_iq2.lut_xs[idx] |
                        __ldg(verifier_iq2_sign7_selectors.words + ((sw >> (8u * g)) & 0x7fu));
                }
                else
                {
                    sel = sh.ldm_iq2.lut_xxs[idx] |
                        __ldg(verifier_iq2_sign7_selectors.words + ((sw >> (8u * g)) & 0x7fu));
                }
                lo = grouped_verifier::verifierPrmtRaw(kPos, kNeg, sel);
                hi = grouped_verifier::verifierPrmtRaw(kPos, kNeg, sel >> 16u);
            };

            o0 = 0.0f;
            o1 = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                const bool active_w = (warp < chunk);
                float alA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ahA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float alB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ahB[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (active_w)
                {
                    const unsigned b0 = (p_base + warp) * bps;
                    const unsigned b1 = min(blocks, b0 + bps);
                    const auto mp = metadataPlanes(w);
                    const auto *sec16_b = static_cast<const uint16_t *>(mp.secondary) + col_base32 + lane;
                    const unsigned sb_phase = mp.superblock_phase;
                    uint32_t sb_cached = 0xFFFFFFFFu;
                    uint32_t sbr_cached = 0u;

                    const uint32_t aL_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.ldm_iq2.s.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                    const uint32_t wA_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sh.ldm_iq2.s.w_u4[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]));

                    // Single-copy 1-ahead streaming payload + primary metadata prefetch:
                    // iteration `b == b0` primes `cur`, iterations `b0+1..b1` overlap `ldw(b)` with compute(`b-1`)!
                    uint2 v2_cur = make_uint2(0u, 0u);
                    uint4 raw_cur = make_uint4(0u, 0u, 0u, 0u);
                    uint32_t c13_cur = 0u;
#pragma unroll 1
                    for (unsigned b_it = b0; b_it <= b1; ++b_it)
                    {
                        uint2 v2_nxt = make_uint2(0u, 0u);
                        uint4 raw_nxt = make_uint4(0u, 0u, 0u, 0u);
                        uint32_t c13_nxt = 0u;
                        if (b_it < b1)
                        {
                            const std::size_t row_e = static_cast<std::size_t>(b_it) * n + col_base32;
                            if (AllowAll && cb == 15u)
                            {
                                v2_nxt = grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + (row_e + lane) * 8u));
                            }
                            else
                            {
                                if (lane < 18u)
                                    raw_nxt = grouped_verifier::ldGlobalCsU4(reinterpret_cast<const uint4 *>(w.payload + row_e * 9u) + lane);
                                if (!AllowAll || cb == 13u)
                                    c13_nxt = grouped_verifier::ldGlobalCsU8(reinterpret_cast<const uint8_t *>(mp.primary) + row_e + lane);
                            }
                        }
                        if (b_it > b0)
                        {
                            const unsigned b = b_it - 1u;
                            if (static_cast<int>(lane) < r_cnt)
                            {
                                const unsigned sr = static_cast<unsigned>(__ldg(packed_rows + lane) >> 8);
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(act_codes + static_cast<std::size_t>(sr) * K + b * 32u);
                                sh.ldm_iq2.s.a_u4[warp][lane][0u ^ (lane & 1u)] = __ldg(a4);
                                sh.ldm_iq2.s.a_u4[warp][lane][1u ^ (lane & 1u)] = __ldg(a4 + 1);
                                sh.ldm_iq2.s.a_sc[warp][lane] = __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b);
                            }
                            else if (lane < 16u)
                            {
                                sh.ldm_iq2.s.a_sc[warp][lane] = 0.0f;
                            }
                            {
                                uint32_t wi, sw, hlo = 0u, code = 0u;
                                if (AllowAll && cb == 15u)
                                {
                                    wi = v2_cur.x; sw = v2_cur.y;
                                    code = grouped_verifier::extractTopBits4(sw);
                                }
                                else
                                {
                                    auto *r4 = reinterpret_cast<uint4 *>(sh.ldm_iq2.s.w_u4[warp]);
                                    const auto *r32 = reinterpret_cast<const uint32_t *>(r4);
                                    if (lane < 18u)
                                        r4[lane] = raw_cur;
                                    __syncwarp(0xffffffffu);
                                    const unsigned w_idx = (lane * 9u) >> 2u;
                                    const unsigned sh_b = (lane & 3u) << 3u;
                                    const uint32_t r0 = r32[w_idx], r1 = r32[w_idx + 1u], r2 = r32[w_idx + 2u];
                                    __syncwarp(0xffffffffu);
                                    wi = __funnelshift_r(r0, r1, sh_b);
                                    hlo = (r1 >> sh_b) & 0xffu;
                                    sw = __funnelshift_rc(r1, r2, sh_b + 8u);
                                    code = (!AllowAll || cb == 13u) ? c13_cur : (grouped_verifier::extractTopBits4(sw) | ((hlo >> 4u) << 4u));
                                }
                                const unsigned csb = (b + sb_phase) >> 3u;
                                if (csb != sb_cached)
                                {
                                    sbr_cached = __ldg(sec16_b + static_cast<std::size_t>(csb) * n);
                                    sb_cached = csb;
                                }
                                grouped_verifier::DecodedVerifierBlockScale ws{};
                                if (AllowAll && cb == 15u)
                                {
                                    const auto meta = sb::decodeSuperblockMetadata<15>(code, sbr_cached);
                                    ws = grouped_verifier::decodeBlockScaleOnce<15>(meta.primary, meta.secondary, meta.emin, 0u);
                                }
                                else if (AllowAll && cb == 14u)
                                {
                                    const auto meta = sb::decodeSuperblockMetadata<14>(code, sbr_cached);
                                    ws = grouped_verifier::decodeBlockScaleOnce<14>(meta.primary, meta.secondary, meta.emin, 0u);
                                }
                                else
                                {
                                    const auto meta = sb::decodeSuperblockMetadata<13>(code, sbr_cached);
                                    ws = grouped_verifier::decodeBlockScaleOnce<13>(meta.primary, meta.secondary, meta.emin, 0u);
                                }
#pragma unroll 1
                                for (unsigned hg = 0u; hg < 2u; ++hg)
                                {
                                    int32_t w0, w1, w2, w3;
                                    dec_g(wi, sw, hlo, hg * 2u, w0, w1);
                                    dec_g(wi, sw, hlo, hg * 2u + 1u, w2, w3);
                                    sh.ldm_iq2.s.w_u4[warp][lane][hg ^ (lane & 1u)] = make_uint4(w0, w1, w2, w3);
                                }
                                sh.ldm_iq2.s.w_slo[warp][lane] = ws.s_lo;
                                if (!AllowAll || cb != 15u) sh.ldm_iq2.s.w_shi[warp][lane] = ws.s_hi;
                            }
                            __syncwarp(0xffffffffu);

                            auto run_half = [&](uint32_t wa_a, unsigned co, float (&al)[4], float (&ah)[4]) __attribute__((always_inline)) {
                                const unsigned lane_row = lane >> 2;
                                const unsigned r_c0 = (lane & 3u) * 2u;
                                uint32_t wa[4];
                                grouped_verifier::verifierLdmatrixX4(wa, wa_a);
                                grouped_verifier::DecodedVerifierBlockScale ws0{}, ws1{};
                                ws0.s_lo = sh.ldm_iq2.s.w_slo[warp][co + lane_row];
                                ws1.s_lo = sh.ldm_iq2.s.w_slo[warp][co + lane_row + 8u];
                                if (!AllowAll || cb != 15u)
                                {
                                    ws0.s_hi = sh.ldm_iq2.s.w_shi[warp][co + lane_row];
                                    ws1.s_hi = sh.ldm_iq2.s.w_shi[warp][co + lane_row + 8u];
                                }
                                auto dm = [&](uint32_t ab_addr, unsigned ro, float (&acc)[4]) __attribute__((always_inline)) {
                                    uint32_t xb[2];
                                    grouped_verifier::verifierLdmatrixX2(xb, ab_addr);
                                    int32_t dl[4] = {0, 0, 0, 0}, dh[4] = {0, 0, 0, 0};
                                    if (!AllowAll || cb != 15u)
                                    {
                                        // 2x m16n8k16.s8 IMMA (2x tensor-core throughput vs half-zero m16n8k32, 0-ULP!).
                                        gvMmaM16N8K16Zero(dl, wa[0], wa[1], xb[0]);
                                        gvMmaM16N8K16Zero(dh, wa[2], wa[3], xb[1]);
                                    }
                                    else
                                    {
                                        grouped_verifier::mmaM16N8K32(dl, wa, xb);
                                    }
                                    const float sc0 = sh.ldm_iq2.s.a_sc[warp][ro + r_c0];
                                    const float sc1 = sh.ldm_iq2.s.a_sc[warp][ro + r_c0 + 1u];
                                    if (!AllowAll || cb != 15u)
                                    {
                                        acc[0] = __fadd_rn(acc[0], grouped_verifier::evalReducedTermsPreDecoded<13>(dl[0], dh[0], sc0, ws0, 0, 0, 0, 0));
                                        acc[1] = __fadd_rn(acc[1], grouped_verifier::evalReducedTermsPreDecoded<13>(dl[1], dh[1], sc1, ws0, 0, 0, 0, 0));
                                        acc[2] = __fadd_rn(acc[2], grouped_verifier::evalReducedTermsPreDecoded<13>(dl[2], dh[2], sc0, ws1, 0, 0, 0, 0));
                                        acc[3] = __fadd_rn(acc[3], grouped_verifier::evalReducedTermsPreDecoded<13>(dl[3], dh[3], sc1, ws1, 0, 0, 0, 0));
                                    }
                                    else
                                    {
                                        acc[0] = __fadd_rn(acc[0], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[0], 0, sc0, ws0, 0, 0, 0, 0));
                                        acc[1] = __fadd_rn(acc[1], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[1], 0, sc1, ws0, 0, 0, 0, 0));
                                        acc[2] = __fadd_rn(acc[2], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[2], 0, sc0, ws1, 0, 0, 0, 0));
                                        acc[3] = __fadd_rn(acc[3], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[3], 0, sc1, ws1, 0, 0, 0, 0));
                                    }
                                };
                                dm(aL_addr, 0u, al);
                                if (has_hi) dm(aL_addr + 256u, 8u, ah);
                            };
                            run_half(wA_addr, 0u, alA, ahA);
                            run_half(wA_addr + 512u, 16u, alB, ahB);
                            __syncwarp(0xffffffffu);
                        }
                        v2_cur = v2_nxt;
                        raw_cur = raw_nxt;
                        c13_cur = c13_nxt;
                    }
                }
                __syncthreads();
                if (active_w)
                {
                    const unsigned lane_row = lane >> 2;
                    const unsigned r_c0 = (lane & 3u) * 2u;
                    sh.ldm_iq2.part[warp][r_c0][lane_row]           = alA[0];
                    sh.ldm_iq2.part[warp][r_c0 + 1u][lane_row]      = alA[1];
                    sh.ldm_iq2.part[warp][r_c0][lane_row + 8u]      = alA[2];
                    sh.ldm_iq2.part[warp][r_c0 + 1u][lane_row + 8u] = alA[3];
                    sh.ldm_iq2.part[warp][r_c0][16u + lane_row]      = alB[0];
                    sh.ldm_iq2.part[warp][r_c0 + 1u][16u + lane_row] = alB[1];
                    sh.ldm_iq2.part[warp][r_c0][24u + lane_row]      = alB[2];
                    sh.ldm_iq2.part[warp][r_c0 + 1u][24u + lane_row] = alB[3];
                    if (has_hi)
                    {
                        sh.ldm_iq2.part[warp][8u + r_c0][lane_row]           = ahA[0];
                        sh.ldm_iq2.part[warp][8u + r_c0 + 1u][lane_row]      = ahA[1];
                        sh.ldm_iq2.part[warp][8u + r_c0][lane_row + 8u]      = ahA[2];
                        sh.ldm_iq2.part[warp][8u + r_c0 + 1u][lane_row + 8u] = ahA[3];
                        sh.ldm_iq2.part[warp][8u + r_c0][16u + lane_row]      = ahB[0];
                        sh.ldm_iq2.part[warp][8u + r_c0 + 1u][16u + lane_row] = ahB[1];
                        sh.ldm_iq2.part[warp][8u + r_c0][24u + lane_row]      = ahB[2];
                        sh.ldm_iq2.part[warp][8u + r_c0 + 1u][24u + lane_row] = ahB[3];
                    }
                }
                __syncthreads();
                if (static_cast<int>(warp) < r_cnt)
                {
#pragma unroll 1
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) o0 = __fadd_rn(o0, sh.ldm_iq2.part[po][warp][lane]);
                }
                if (has_hi && static_cast<int>(warp + 8u) < r_cnt)
                {
#pragma unroll 1
                    for (unsigned po = 0u; po < 8u; ++po)
                        if (po < chunk) o1 = __fadd_rn(o1, sh.ldm_iq2.part[po][warp + 8u][lane]);
                }
                __syncthreads();
            }
        }

        /**
         * @brief 1-barrier 80-CTA fused Q8_0 Two-Term HC Up + HC Read (`0.25f`) + Q8 Quantize for `1 <= live_rows <= 16`
         *        (single-pass weight stream + overlaid `union { u; rl[4][16][32]; }` + EvenOdd SM spreading on >=160 CTAs, 0-ULP!).
         */
        static __device__ __forceinline__ void gvFastHCUpReadQ8Fused80(
            grouped_verifier::VerifierProjectShared &sh_proj,
            const DeviceNativeQuantisedMatrixDesc &w,
            int live_rows,
            const int8_t *__restrict__ prim_codes,
            const float *__restrict__ prim_scales,
            const int8_t *__restrict__ res_codes,
            const float *__restrict__ res_scales,
            const float *__restrict__ normalized_branches,
            float *__restrict__ read_logits_out,
            float *__restrict__ mixed_out,
            int8_t *__restrict__ q8_codes_out,
            float *__restrict__ q8_scales_out,
            unsigned cta_id,
            unsigned num_ctas)
        {
            union HCUpOverlay
            {
                struct
                {
                    alignas(16) uint4 ap[10][16][2];      // 5,120 B
                    alignas(16) uint4 ar[10][16][2];      // 5,120 B
                    alignas(16) float sp[10][16];         //   640 B
                    alignas(16) float sr[10][16];         //   640 B
                    alignas(16) uint4 wu[8][16][2];       // 4,096 B (total 15,616 B <= 23,552 B!)
                } u;
                alignas(16) float rl[4][16][32];          // 8,192 B (phase-exclusive after b=0..9 finishes!)
            };
            static_assert(sizeof(HCUpOverlay) <= sizeof(grouped_verifier::VerifierProjectShared),
                          "HCUpOverlay must fit inside VerifierProjectShared");
            (void)num_ctas;
            const unsigned n_up = static_cast<unsigned>(w.n);
            const unsigned H = n_up >> 2;
            const unsigned h_blks = H >> 5;
            const unsigned r_blks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned r_dim = r_blks << 5;
            if (cta_id >= h_blks)
                return;
            auto &ov = *reinterpret_cast<HCUpOverlay *>(&sh_proj);
            const unsigned blk = cta_id;
            const unsigned ch0 = blk * 32u;
            const unsigned tid = grouped_verifier::verifierReadTidFresh();
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tid));
            const unsigned lane = tid & 31u;
            const unsigned br = warp & 3u;
            const unsigned hi16 = warp >> 2;
            const unsigned col0 = br * H + ch0 + hi16 * 16u;
            const bool has_hi = (live_rows > 8);

            {
                const unsigned total_act_u4 = static_cast<unsigned>(live_rows) * (r_blks << 1);
#pragma unroll 1
                for (unsigned idx = tid; idx < total_act_u4; idx += 256u)
                {
                    const unsigned rb = idx >> 1;
                    const unsigned hh = idx & 1u;
                    const unsigned rr = (r_blks == 8u) ? (rb >> 3) : ((rb * 52429u) >> 19);
                    const unsigned bb = rb - rr * r_blks;
                    ov.u.ap[bb][rr][hh ^ (rr & 1u)] = __ldg(
                        reinterpret_cast<const uint4 *>(prim_codes + static_cast<std::size_t>(rr) * r_dim + bb * 32u) + hh);
                    ov.u.ar[bb][rr][hh ^ (rr & 1u)] = __ldg(
                        reinterpret_cast<const uint4 *>(res_codes + static_cast<std::size_t>(rr) * r_dim + bb * 32u) + hh);
                    if (hh == 0u)
                    {
                        ov.u.sp[bb][rr] = __ldg(prim_scales + static_cast<std::size_t>(rr) * r_blks + bb);
                        ov.u.sr[bb][rr] = __ldg(res_scales + static_cast<std::size_t>(rr) * r_blks + bb);
                    }
                }

                // Compute payload/scale offsets from `b` rather than holding two 64-bit pointers live (0B spills on ShardIQc!).
                uint4 w0 = grouped_verifier::ldGlobalCsU4(
                    reinterpret_cast<const uint4 *>(w.payload + static_cast<std::size_t>(col0) * 32u) + lane);
                uint16_t s0 = (lane < 16u)
                    ? grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + col0 + lane)
                    : 0u;
                __syncthreads();

                float pl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float ph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float rlA[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float rhA[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
                for (unsigned b = 0u; b < r_blks; ++b)
                {
                    const unsigned wc = lane >> 1;
                    const unsigned wh = lane & 1u;
                    const unsigned lr = lane >> 2;
                    const unsigned rc0 = (lane & 3u) * 2u;
                    const unsigned rc1 = rc0 + 1u;
                    ov.u.wu[warp][wc][wh ^ (wc & 1u)] = w0;
                    const float mw = (lane < 16u) ? __half2float(__ushort_as_half(s0)) : 0.0f;
                    const float ws0 = __shfl_sync(0xffffffffu, mw, lr);
                    const float ws1 = __shfl_sync(0xffffffffu, mw, lr + 8u);
                    if (b + 1u < r_blks)
                    {
                        const std::size_t nxt_e = static_cast<std::size_t>(b + 1u) * n_up + col0;
                        w0 = grouped_verifier::ldGlobalCsU4(
                            reinterpret_cast<const uint4 *>(w.payload + nxt_e * 32u) + lane);
                        if (lane < 16u)
                            s0 = grouped_verifier::ldGlobalCsU16(static_cast<const uint16_t *>(w.scales) + nxt_e + lane);
                    }
                    __syncwarp(0xffffffffu);

                    uint32_t wa[4], xb[2];
                    grouped_verifier::verifierLdmatrixX4(wa, static_cast<uint32_t>(__cvta_generic_to_shared(
                        &ov.u.wu[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)])));
                    {
                        const uint32_t ap_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &ov.u.ap[b][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                        grouped_verifier::verifierLdmatrixX2(xb, ap_addr);
                        int32_t d[4] = {0, 0, 0, 0};
                        grouped_verifier::mmaM16N8K32(d, wa, xb);
                        float a0 = ov.u.sp[b][rc0], a1 = ov.u.sp[b][rc1];
                        pl[0] = __fadd_rn(pl[0], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[0], ws0, a0));
                        pl[1] = __fadd_rn(pl[1], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[1], ws0, a1));
                        pl[2] = __fadd_rn(pl[2], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[2], ws1, a0));
                        pl[3] = __fadd_rn(pl[3], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[3], ws1, a1));
                        if (has_hi)
                        {
                            grouped_verifier::verifierLdmatrixX2(xb, ap_addr + 256u);
                            int32_t dh[4] = {0, 0, 0, 0};
                            grouped_verifier::mmaM16N8K32(dh, wa, xb);
                            a0 = ov.u.sp[b][8u + rc0]; a1 = ov.u.sp[b][8u + rc1];
                            ph[0] = __fadd_rn(ph[0], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[0], ws0, a0));
                            ph[1] = __fadd_rn(ph[1], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[1], ws0, a1));
                            ph[2] = __fadd_rn(ph[2], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[2], ws1, a0));
                            ph[3] = __fadd_rn(ph[3], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[3], ws1, a1));
                        }
                    }
                    {
                        const uint32_t ar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                            &ov.u.ar[b][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)]));
                        grouped_verifier::verifierLdmatrixX2(xb, ar_addr);
                        int32_t d[4] = {0, 0, 0, 0};
                        grouped_verifier::mmaM16N8K32(d, wa, xb);
                        float a0 = ov.u.sr[b][rc0], a1 = ov.u.sr[b][rc1];
                        rlA[0] = __fadd_rn(rlA[0], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[0], ws0, a0));
                        rlA[1] = __fadd_rn(rlA[1], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[1], ws0, a1));
                        rlA[2] = __fadd_rn(rlA[2], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[2], ws1, a0));
                        rlA[3] = __fadd_rn(rlA[3], ::llaminar2::device_native_quantised_contract::singleScaleBlock(d[3], ws1, a1));
                        if (has_hi)
                        {
                            grouped_verifier::verifierLdmatrixX2(xb, ar_addr + 256u);
                            int32_t dh[4] = {0, 0, 0, 0};
                            grouped_verifier::mmaM16N8K32(dh, wa, xb);
                            a0 = ov.u.sr[b][8u + rc0]; a1 = ov.u.sr[b][8u + rc1];
                            rhA[0] = __fadd_rn(rhA[0], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[0], ws0, a0));
                            rhA[1] = __fadd_rn(rhA[1], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[1], ws0, a1));
                            rhA[2] = __fadd_rn(rhA[2], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[2], ws1, a0));
                            rhA[3] = __fadd_rn(rhA[3], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dh[3], ws1, a1));
                        }
                    }
                    __syncwarp(0xffffffffu);
                }
                __syncthreads();

                const unsigned lr = lane >> 2;
                const unsigned rc0 = (lane & 3u) * 2u;
                const unsigned rc1 = rc0 + 1u;
                auto st_r = [&](unsigned r, float v0, float v1) __attribute__((always_inline)) {
                    if (static_cast<int>(r) < live_rows)
                    {
                        ov.rl[br][r][hi16 * 16u + lr] = v0;
                        ov.rl[br][r][hi16 * 16u + lr + 8u] = v1;
                        const std::size_t o = static_cast<std::size_t>(r) * n_up + col0 + lr;
                        asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(read_logits_out + o), "f"(v0));
                        asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(read_logits_out + o + 8u), "f"(v1));
                    }
                };
                st_r(rc0, ::llaminar2::device_fp32_contract::add(pl[0], rlA[0]), ::llaminar2::device_fp32_contract::add(pl[2], rlA[2]));
                st_r(rc1, ::llaminar2::device_fp32_contract::add(pl[1], rlA[1]), ::llaminar2::device_fp32_contract::add(pl[3], rlA[3]));
                if (has_hi)
                {
                    st_r(8u + rc0, ::llaminar2::device_fp32_contract::add(ph[0], rhA[0]), ::llaminar2::device_fp32_contract::add(ph[2], rhA[2]));
                    st_r(8u + rc1, ::llaminar2::device_fp32_contract::add(ph[1], rhA[1]), ::llaminar2::device_fp32_contract::add(ph[3], rhA[3]));
                }
                __syncthreads();
            }

#pragma unroll 1
            for (int r = static_cast<int>(warp); r < live_rows; r += 8)
            {
                const std::size_t r4 = static_cast<std::size_t>(r) * n_up + ch0 + lane;
                float sum = 0.0f;
#pragma unroll 1
                for (int b = 0; b < 4; ++b)
                    sum = ::llaminar2::qwen4exp::branch_norm_native::appendReadBranch(
                        sum, ov.rl[b][r][lane], __ldg(normalized_branches + r4 + static_cast<std::size_t>(b) * H));
                sum = __fmul_rn(sum, 0.25f);
                if (mixed_out != nullptr)
                    mixed_out[static_cast<std::size_t>(r) * H + ch0 + lane] = sum;
                const std::size_t qb = static_cast<std::size_t>(r) * h_blks + blk;
                grouped_verifier::verifierQuantizeBlock32(
                    sum, q8_codes_out + qb * 32u, q8_scales_out + qb, lane);
            }
        }

        /**
         * @brief 1-pass 2-ahead pipelined Dual Gate+Up `ldmatrix` IMMA for `IQ2_XXS` (`cb=15`, `5 <= r_cnt <= 16`).
         *
         * Eliminates the 2nd global `rt_g` round-trip, halves Q8 activation SMEM staging, hoists FP16 superblocks
         * per partition, and overlaps 2-ahead `ld.global.cs.v2.u32` weight loads (`35.52 -> 17.29 us`, `-18.23 us/L`,
         * strict 0-ULP!).
         */
        static __device__ __forceinline__ void gvIq2XxsDualImma32(
            const DeviceNativeQuantisedMatrixDesc &wg,
            const DeviceNativeQuantisedMatrixDesc &wu,
            unsigned kb,
            unsigned bps,
            unsigned col_base32,
            int r_cnt,
            const std::int32_t *__restrict__ packed_rows,
            const int8_t *__restrict__ act_codes,
            const float *__restrict__ act_scales,
            grouped_verifier::VerifierProjectShared &sh,
            float &g0,
            float &u0)
        {
            using namespace ::llaminar2::native_quantised_scale;
            const unsigned tf = grouped_verifier::verifierReadTidFresh();
            unsigned warp;
            asm volatile("shr.u32 %0, %1, 5;" : "=r"(warp) : "r"(tf));
            const unsigned lane = tf & 31u;
            const unsigned n = static_cast<unsigned>(wg.n);
            const unsigned blocks = static_cast<unsigned>(wg.blocks_per_row);
            const unsigned K = blocks * 32u;
            const bool valid_col = (col_base32 + lane < n);
            const uint32_t kPos = grouped_verifier::verifierLoadImmReg<0x002b1908u>();
            constexpr uint32_t kNeg = 0x00d5e7f8u;

            auto dec_g = [&](uint2 v, unsigned g, int32_t &lo, int32_t &hi) __attribute__((always_inline)) {
                const uint32_t sel = sh.ldm_iq2.lut_xxs[(v.x >> (8u * g)) & 0xffu] |
                    __ldg(verifier_iq2_sign7_selectors.words + ((v.y >> (8u * g)) & 0x7fu));
                lo = grouped_verifier::verifierPrmtRaw(kPos, kNeg, sel);
                hi = grouped_verifier::verifierPrmtRaw(kPos, kNeg, sel >> 16u);
            };

            g0 = 0.0f; u0 = 0.0f;
#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += 8u)
            {
                const unsigned chunk = min(8u, kb - p_base);
                const bool active_w = (warp < chunk);
                float glA[4] = {}, glB[4] = {}, ulA[4] = {}, ulB[4] = {};
                if (active_w)
                {
                    const unsigned b0 = (p_base + warp) * bps;
                    const unsigned b1 = min(blocks, b0 + bps);
                    if (b0 < b1)
                    {
                        uint32_t sb_meta = 0u, gsr01 = 0u, usr01 = 0u;
                        {
                            const auto mg = metadataPlanes(wg);
                            const auto mu = metadataPlanes(wu);
                            const unsigned gsbf = (b0 + mg.superblock_phase) >> 3u;
                            const unsigned usbf = (b0 + mu.superblock_phase) >> 3u;
                            sb_meta =
                                (gsbf & 0xffu) | ((usbf & 0xffu) << 8u) |
                                ((mg.superblock_phase & 7u) << 16u) | ((mu.superblock_phase & 7u) << 20u);
                            if (valid_col)
                            {
                                const unsigned gsbl = (b1 - 1u + mg.superblock_phase) >> 3u;
                                const unsigned usbl = (b1 - 1u + mu.superblock_phase) >> 3u;
                                const auto *gs16 = static_cast<const uint16_t *>(mg.secondary) + col_base32 + lane;
                                const auto *us16 = static_cast<const uint16_t *>(mu.secondary) + col_base32 + lane;
                                const uint32_t g0s = grouped_verifier::ldGlobalCsU16(gs16 + static_cast<std::size_t>(gsbf) * n);
                                const uint32_t g1s = (gsbl > gsbf) ? grouped_verifier::ldGlobalCsU16(gs16 + static_cast<std::size_t>(gsbf + 1u) * n) : g0s;
                                gsr01 = g0s | (g1s << 16u);
                                const uint32_t u0s = grouped_verifier::ldGlobalCsU16(us16 + static_cast<std::size_t>(usbf) * n);
                                const uint32_t u1s = (usbl > usbf) ? grouped_verifier::ldGlobalCsU16(us16 + static_cast<std::size_t>(usbf + 1u) * n) : u0s;
                                usr01 = u0s | (u1s << 16u);
                            }
                        }

                        uint2 w_cur = valid_col
                            ? grouped_verifier::ldGlobalCsU2(
                                reinterpret_cast<const uint2 *>(wg.payload) + static_cast<std::size_t>(b0) * n + col_base32 + lane)
                            : make_uint2(0u, 0u);

#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            if (static_cast<int>(lane) < r_cnt)
                            {
                                const unsigned sr = static_cast<unsigned>(__ldg(packed_rows + lane) >> 8);
                                const uint4 *a4 = reinterpret_cast<const uint4 *>(act_codes + static_cast<std::size_t>(sr) * K + b * 32u);
                                sh.ldm_iq2.s.a_u4[warp][lane][0u ^ (lane & 1u)] = __ldg(a4);
                                sh.ldm_iq2.s.a_u4[warp][lane][1u ^ (lane & 1u)] = __ldg(a4 + 1);
                                sh.ldm_iq2.s.a_sc[warp][lane] = __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b);
                            }
                            else if (lane < 8u)
                            {
                                sh.ldm_iq2.s.a_sc[warp][lane] = 0.0f;
                            }
                            const unsigned lane_row = lane >> 2;
                            const unsigned r_c0 = (lane & 3u) * 2u;
                            uint32_t xb[2];
                            __syncwarp(0xffffffffu);
                            grouped_verifier::verifierLdmatrixX2(xb, static_cast<uint32_t>(
                                __cvta_generic_to_shared(&sh.ldm_iq2.s.a_u4[warp][lane & 7u][((lane >> 3) & 1u) ^ (lane & 1u)])));
                            const float sc0 = sh.ldm_iq2.s.a_sc[warp][r_c0];
                            const float sc1 = sh.ldm_iq2.s.a_sc[warp][r_c0 + 1u];

                            auto run_side = [&](uint2 v2, uint16_t sbr,
                                                float (&alA)[4], float (&alB)[4]) __attribute__((always_inline)) {
#pragma unroll 1
                                for (unsigned q = 0u; q < 2u; ++q)
                                {
                                    int32_t w0, w1, w2, w3;
                                    dec_g(v2, q * 2u, w0, w1);
                                    dec_g(v2, q * 2u + 1u, w2, w3);
                                    sh.ldm_iq2.s.w_u4[warp][lane][q ^ (lane & 1u)] = make_uint4(w0, w1, w2, w3);
                                }
                                const float df = __half2float(__ushort_as_half(sbr));
                                sh.ldm_iq2.s.w_slo[warp][lane] = valid_col
                                    ? grouped_verifier::verifierIq2SafeScaleF32(df, grouped_verifier::extractTopBits4(v2.y) & 15u)
                                    : 0.0f;
                                __syncwarp(0xffffffffu);
                                const uint32_t wA_addr = static_cast<uint32_t>(
                                    __cvta_generic_to_shared(&sh.ldm_iq2.s.w_u4[warp][lane & 15u][(lane >> 4) ^ (lane & 1u)]));
                                auto half_m = [&](uint32_t wa_a, unsigned co, float (&acc)[4]) __attribute__((always_inline)) {
                                    uint32_t wa[4];
                                    grouped_verifier::verifierLdmatrixX4(wa, wa_a);
                                    grouped_verifier::DecodedVerifierBlockScale ws0{}, ws1{};
                                    ws0.s_lo = sh.ldm_iq2.s.w_slo[warp][co + lane_row];
                                    ws1.s_lo = sh.ldm_iq2.s.w_slo[warp][co + lane_row + 8u];
                                    int32_t dl[4] = {};
                                    grouped_verifier::mmaM16N8K32(dl, wa, xb);
                                    acc[0] = __fadd_rn(acc[0], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[0], 0, sc0, ws0, 0, 0, 0, 0));
                                    acc[1] = __fadd_rn(acc[1], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[1], 0, sc1, ws0, 0, 0, 0, 0));
                                    acc[2] = __fadd_rn(acc[2], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[2], 0, sc0, ws1, 0, 0, 0, 0));
                                    acc[3] = __fadd_rn(acc[3], grouped_verifier::evalReducedTermsPreDecoded<15>(dl[3], 0, sc1, ws1, 0, 0, 0, 0));
                                };
                                half_m(wA_addr, 0u, alA);
                                half_m(wA_addr + 512u, 16u, alB);
                                __syncwarp(0xffffffffu);
                            };
                            const uint2 g_v = w_cur;
                            if (valid_col)
                                w_cur = grouped_verifier::ldGlobalCsU2(
                                    reinterpret_cast<const uint2 *>(wu.payload) + static_cast<std::size_t>(b) * n + col_base32 + lane);
                            const uint16_t gs_cur = static_cast<uint16_t>(
                                (((b + ((sb_meta >> 16u) & 7u)) >> 3u) == (sb_meta & 0xffu)) ? (gsr01 & 0xffffu) : (gsr01 >> 16u));
                            run_side(g_v, gs_cur, glA, glB);

                            const uint2 u_v = w_cur;
                            if (valid_col && b + 1u < b1)
                                w_cur = grouped_verifier::ldGlobalCsU2(
                                    reinterpret_cast<const uint2 *>(wg.payload) + static_cast<std::size_t>(b + 1u) * n + col_base32 + lane);
                            const uint16_t us_cur = static_cast<uint16_t>(
                                (((b + ((sb_meta >> 20u) & 7u)) >> 3u) == ((sb_meta >> 8u) & 0xffu)) ? (usr01 & 0xffffu) : (usr01 >> 16u));
                            run_side(u_v, us_cur, ulA, ulB);
                        }
                    }
                }
                __syncthreads();
#pragma unroll 1
                for (unsigned rs = 0u; rs < 2u; ++rs)
                {
                    if (active_w)
                    {
                        const unsigned lane_row = lane >> 2;
                        const unsigned r_c0 = (lane & 3u) * 2u;
                        const float a0 = (rs == 0u) ? glA[0] : ulA[0];
                        const float a1 = (rs == 0u) ? glA[1] : ulA[1];
                        const float a2 = (rs == 0u) ? glA[2] : ulA[2];
                        const float a3 = (rs == 0u) ? glA[3] : ulA[3];
                        const float b0 = (rs == 0u) ? glB[0] : ulB[0];
                        const float b1 = (rs == 0u) ? glB[1] : ulB[1];
                        const float b2 = (rs == 0u) ? glB[2] : ulB[2];
                        const float b3 = (rs == 0u) ? glB[3] : ulB[3];
                        sh.ldm_iq2.part[warp][r_c0][lane_row]            = a0;
                        sh.ldm_iq2.part[warp][r_c0 + 1u][lane_row]       = a1;
                        sh.ldm_iq2.part[warp][r_c0][lane_row + 8u]       = a2;
                        sh.ldm_iq2.part[warp][r_c0 + 1u][lane_row + 8u]  = a3;
                        sh.ldm_iq2.part[warp][r_c0][16u + lane_row]      = b0;
                        sh.ldm_iq2.part[warp][r_c0 + 1u][16u + lane_row] = b1;
                        sh.ldm_iq2.part[warp][r_c0][24u + lane_row]      = b2;
                        sh.ldm_iq2.part[warp][r_c0 + 1u][24u + lane_row] = b3;
                    }
                    __syncthreads();
                    if (static_cast<int>(warp) < r_cnt)
                    {
                        float acc_o = (rs == 0u) ? g0 : u0;
#pragma unroll 1
                        for (unsigned po = 0u; po < 8u; ++po)
                            if (po < chunk) acc_o = __fadd_rn(acc_o, sh.ldm_iq2.part[po][warp][lane]);
                        if (rs == 0u) g0 = acc_o; else u0 = acc_o;
                    }
                    __syncthreads();
                }
            }
        }
#endif
    } // namespace roofline_detail
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn
