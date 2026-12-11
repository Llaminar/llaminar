/**
 * @file CUDAGroupedVerifierHCFFNRoofline.cuh
 * @brief Roofline 32-col Dual Gate+Up+SwiGLU-Q8 and 128-col Coalesced Pipelined Routed Down
 *        helpers for `CUDAGroupedVerifierHCFFN` (`M = 1..16`, strict 0-ULP, 0B spills).
 *
 * Eliminates the separate FP32 Gate/Up DRAM round-trip, the standalone Phase 3b SwiGLU-Q8
 * pre-pass, and 1 full `grid.sync()` per layer across Large-Quant and `Q4_0` shards
 * (`ShardQ45b`, `ShardQ6`, `ShardIQa`, `ShardIQb`, `ShardIQd`, `ShardHomA1`; `ShardQ45a`
 * retains the 256-col/16-col Multi-M path where `Q5_1` Down + `Q4_K` Gate/Up is already faster
 * on `sm_86`, while accelerating `M=1` via `CUDAGroupedVerifierHCFFNM1.cuh`), and doubles Routed
 * Down CTA parallelism (`128`-col, `2` lanes/col `ld.global.cs`, 1-block software pipelining,
 * superblock metadata caching) for `1 <= r_cnt <= 4` while preserving `256`-col IMMA for `r_cnt >= 5`.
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
            int8_t *rt_q8_c;
            float *rt_q8_s;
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

        /**
         * @brief Fused 32-col Dual Gate+Up+SwiGLU-Q8 DP4A engine for `1 <= r_cnt <= 4`, `kb <= 16` (0-ULP!).
         *
         * Uses `sh.proj8.partials32[2][16][4][32]` (`[0..16,384 B)`, disjoint from `sh.dp16.iq2_lut`
         * at `22,016 B`), accumulates each K-partition in exact ascending block order, reduces across
         * `p = 0..kb-1` in exact ascending order, and quantizes SwiGLU directly into `rt_q8_c`/`rt_q8_s`
         * with zero FP32 DRAM round-trip and zero separate SwiGLU-Q8 pre-pass.
         */
        template <uint8_t CB, bool PrimaryOnly = true>
        static __device__ __forceinline__ void gvLargeQuantDualGateUpDp4a32(
            const GvDualGuArgs *a_ptr,
            grouped_verifier::VerifierProjectShared *sh_ptr)
        {
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            auto &sh = *sh_ptr;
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
            const uint32_t *__restrict__ smem_iq3_lut = a_ptr->smem_iq3_lut;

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
                        if constexpr (CB == 8u)
                        {
                            if (r_cnt == 1)
                            {
                                float acc0 = 0.0f;
                                if (valid_col && b0 < b1)
                                {
                                    std::size_t sb_idx = ~std::size_t{0};
                                    uint32_t sb_raw = 0u;
                                    const unsigned sr0 = sr_pack & 0xFFu;
                                    const int8_t *ac0 = act_codes + static_cast<std::size_t>(sr0) * K;
                                    const float *as0 = act_scales + static_cast<std::size_t>(sr0) * blocks;
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        int32_t ww[8];
                                        grouped_verifier::DecodedVerifierBlockScale ws;
                                        grouped_verifier::decodeSingleColBlockWordsAs<8, kForm>(
                                            w_cur, mp_cur, b, col, ww, ws, smem_iq3_lut, &sb_idx, &sb_raw);
                                        acc0 = __fadd_rn(
                                            acc0,
                                            grouped_verifier::evalDirectBlockContribution<8>(
                                                ww, ac0 + b * 32u, __ldg(as0 + b), ws));
                                    }
                                }
                                sh.proj8.partials32[gu][p][0][lane] = acc0;
                            }
                            else
                            {
#pragma unroll 1
                                for (int r = 0; r < r_cnt; ++r)
                                    sh.proj8.partials32[gu][p][r][lane] = 0.0f;
                                if (valid_col && b0 < b1)
                                {
                                    std::size_t sb_idx = ~std::size_t{0};
                                    uint32_t sb_raw = 0u;
#pragma unroll 1
                                    for (unsigned b = b0; b < b1; ++b)
                                    {
                                        int32_t ww[8];
                                        grouped_verifier::DecodedVerifierBlockScale ws;
                                        grouped_verifier::decodeSingleColBlockWordsAs<8, kForm>(
                                            w_cur, mp_cur, b, col, ww, ws, smem_iq3_lut, &sb_idx, &sb_raw);
#pragma unroll 1
                                        for (int r = 0; r < r_cnt; ++r)
                                        {
                                            const unsigned sr = (sr_pack >> (r * 8)) & 0xFFu;
                                            sh.proj8.partials32[gu][p][r][lane] = __fadd_rn(
                                                sh.proj8.partials32[gu][p][r][lane],
                                                grouped_verifier::evalDirectBlockContribution<8>(
                                                    ww,
                                                    act_codes + static_cast<std::size_t>(sr) * K + b * 32u,
                                                    __ldg(act_scales + static_cast<std::size_t>(sr) * blocks + b),
                                                    ws));
                                        }
                                    }
                                }
                            }
                        }
                        else
                        {
                            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                            if (valid_col && b0 < b1)
                            {
                                std::size_t sb_idx = ~std::size_t{0};
                                uint32_t sb_raw = 0u;
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                {
                                    int32_t ww[8];
                                    grouped_verifier::DecodedVerifierBlockScale ws;
                                    grouped_verifier::decodeSingleColBlockWordsAs<CB, kForm>(
                                        w_cur, mp_cur, b, col, ww, ws, smem_iq3_lut, &sb_idx, &sb_raw);
                                    const unsigned sr0 = sr_pack & 0xFFu;
                                    acc0 = __fadd_rn(
                                        acc0,
                                        grouped_verifier::evalDirectBlockContribution<CB>(
                                            ww,
                                            act_codes + static_cast<std::size_t>(sr0) * K + b * 32u,
                                            __ldg(act_scales + static_cast<std::size_t>(sr0) * blocks + b),
                                            ws));
                                    if (r_cnt > 1)
                                    {
                                        const unsigned sr1 = (sr_pack >> 8) & 0xFFu;
                                        acc1 = __fadd_rn(
                                            acc1,
                                            grouped_verifier::evalDirectBlockContribution<CB>(
                                                ww,
                                                act_codes + static_cast<std::size_t>(sr1) * K + b * 32u,
                                                __ldg(act_scales + static_cast<std::size_t>(sr1) * blocks + b),
                                                ws));
                                        if (r_cnt > 2)
                                        {
                                            const unsigned sr2 = (sr_pack >> 16) & 0xFFu;
                                            acc2 = __fadd_rn(
                                                acc2,
                                                grouped_verifier::evalDirectBlockContribution<CB>(
                                                    ww,
                                                    act_codes + static_cast<std::size_t>(sr2) * K + b * 32u,
                                                    __ldg(act_scales + static_cast<std::size_t>(sr2) * blocks + b),
                                                    ws));
                                            if (r_cnt > 3)
                                            {
                                                const unsigned sr3 = (sr_pack >> 24) & 0xFFu;
                                                acc3 = __fadd_rn(
                                                    acc3,
                                                    grouped_verifier::evalDirectBlockContribution<CB>(
                                                        ww,
                                                        act_codes + static_cast<std::size_t>(sr3) * K + b * 32u,
                                                        __ldg(act_scales + static_cast<std::size_t>(sr3) * blocks + b),
                                                        ws));
                                            }
                                        }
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
            if (static_cast<int>(warp) < r_cnt && valid_col)
            {
                float gv = 0.0f, uv = 0.0f;
#pragma unroll 1
                for (unsigned p = 0u; p < kb; ++p)
                {
                    gv = __fadd_rn(gv, sh.proj8.partials32[0][p][warp][lane]);
                    uv = __fadd_rn(uv, sh.proj8.partials32[1][p][warp][lane]);
                }
                const float y = (gv / (1.0f + expf(-gv))) * uv;
                const std::size_t bi = static_cast<std::size_t>(a_ptr->start_row + warp) * a_ptr->rt_tiles32 + a_ptr->blk_idx;
                grouped_verifier::verifierQuantizeBlock32(y, a_ptr->rt_q8_c + bi * 32u, a_ptr->rt_q8_s + bi, lane);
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
                          CB == 7u || CB == 8u || CB == 19u || CB == 26u);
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
            constexpr bool kRegAccum = (CB == 26u || CB == 19u || CB == 7u || CB == 0u || CB == 5u);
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
                        uint32_t l0 = 0u, h0 = 0u, l1 = 0u, h1 = 0u;
                        if constexpr (CB == 4u)
                        {
                            const uint2 w_cur = valid_col
                                ? grouped_verifier::ldGlobalCsU2(reinterpret_cast<const uint2 *>(w.payload + elem * 16u) + half)
                                : make_uint2(0u, 0u);
                            nibble_lut_decode_word<4>(w_cur.x, l0, h0);
                            nibble_lut_decode_word<4>(w_cur.y, l1, h1);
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
    } // namespace roofline_detail
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn
