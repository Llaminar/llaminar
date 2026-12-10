/**
 * @file CUDAMappedGroupedVerifierHCFFNM1.cuh
 * @brief Dedicated <=80-reg (3 CTAs/SM = 240 CTAs) M=1 persistent cooperative CUDA TieredOverlay
 *        Continuation HC+MoE FFN megakernel (strict 0-ULP bit-identical to GeneralCompat!).
 *
 * Dispatched by `prepareCUDAMappedGroupedVerifierHCFFN` whenever `inv.row_capacity == 1` across
 * all specialized codebook shards (`ShardQ45a/b`, `ShardQ6`, `ShardIQa/b/c/d`, `ShardIQ2`,
 * `ShardIQ1`, `ShardHom*`), including whole-expert `Fr = 640` (`routed_down_k_partitions = 16`,
 * `bps = 2`) where homogeneous M=1 was previously ineligible!
 *
 * Key sm_86 roofline wins over the 128-reg 160-CTA multi-M kernel:
 * - <= 80 regs/thread & <= 11.3 KB SMEM -> 3 CTAs/SM (240 resident CTAs).
 * - Fused 1-sync HC Down + atomic Reduce/SiLU/TwoTerm and 1-sync 80-CTA HC Up + Read + Q8.
 * - Overlapped `Router || Shared GU` in Phase 2a, and 1-wave super-overlapped
 *   `DispatchMeta || DispatchHidden || RuntimeLedger || SharedDown || NonLocalZero` in Phase 2c
 *   (and Phase-1a-overlapped `NodeLocalBegin` on peer CUDA GPUs).
 * - 40-tile/expert (`64`-col, 4 lanes/col, 100%-coalesced `ld.global.cs`) `PartitionedBps` +
 *   fused `Preweighted` (`__fmul_rn`) Routed Down eliminating `Phase 3c` RMW and `grid.sync()`s
 *   (6 `grid.sync()`s on CUDA:0 vs 12 previously!).
 */
#pragma once

#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNM1.cuh"
#include "kernels/cuda/qwen4exp/CUDAMappedGroupedVerifierHCFFN.cuh"

namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
{
    namespace m1_mapped_detail
    {
        namespace gm1 = llaminar2::cuda::grouped_verifier_hc_ffn::m1_detail;
        namespace gv = llaminar2::cuda::grouped_verifier_hc_ffn::detail;

        /** @brief Stage SMEM args and invoke 1-CTA runtime route-ledger + M=1 histogram publisher. */
        __device__ __forceinline__ void invokePublishRuntimeLedgerSingleCta(
            void *args_smem,
            const MappedGroupedVerifierHCFFNInvocation &inv,
            const detail::MappedBankCache &bc,
            int live_rows) noexcept
        {
            if (inv.runtime_layer == nullptr || !inv.publish_runtime_route_ledger)
                return;
            if (threadIdx.x == 0u)
            {
                auto &a = *reinterpret_cast<protocol::RuntimeLedgerArgs *>(args_smem);
                a.rt = inv.runtime_layer;
                a.bank = bc.bank;
                a.local_mask = bc.local_mask;
                a.routing_indices_out = inv.routing_indices_out;
                a.routing_weights_out = inv.routing_weights_out;
                a.live_rows = live_rows;
                a.row_capacity = inv.row_capacity;
                a.top_k = inv.top_k;
                a.num_experts = inv.num_experts;
                a.flags =
                    (inv.filter_to_local_runtime_experts ? 1u : 0u) |
                    (inv.retain_routes_for_deferred_commit ? 2u : 0u) |
                    (inv.runtime_projection == MappedRuntimeProjectionKind::IntermediateShard ? 4u : 0u) |
                    (inv.collect_decode_histogram ? 8u : 0u);
            }
            __syncthreads();
            protocol::phaseMappedPublishRuntimeLedgerSingleCta(args_smem);
            __syncthreads();
        }

        /**
         * @brief M=1 64-col (`40` tiles/expert on H=2560, `4` lanes/col coalesced) `PartitionedBps` +
         *        fused `Preweighted` (`__fmul_rn`) Routed Down (strict 0-ULP, <= 64 regs!).
         *
         * Covers `Q2_0 (26)`, `Q8_0 (19)`, `Q5_1/Q5_K (7, PrimaryOnly=false)`, `Q5_0 (6)`,
         * `IQ4_NL (4)`, and `Q6_K (8)`. Scales cleanly from `n_act = 1` (`40` CTAs) through
         * `n_act = 6` (`240` CTAs = 1 exact full wave on RTX 3090!).
         */
        template <uint8_t CB, bool PrimaryOnly = true>
        __device__ __forceinline__ void m1MappedDirectDown64(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base64,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            unsigned kb,
            unsigned bps,
            const float *__restrict__ rw_ptr,
            gm1::VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out)
        {
            static_assert(CB == 26u || CB == 19u || CB == 7u || CB == 6u || CB == 4u || CB == 8u);
            using namespace ::llaminar2::cuda_native_quantised;
            using namespace ::llaminar2::native_quantised_scale;
            using Traits = CodebookTraits<CB>;
            constexpr bool kNeedsSums = Traits::is_asymmetric;

            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const std::size_t r_off = static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);

            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn1.codes + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn1.scales[b], lane);
                if constexpr (kNeedsSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0], hi = a4[1];
                        sh.dn1.s0[b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn1.s1[b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn1.s2[b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn1.s3[b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();

            const unsigned col_l = lane >> 2;
            const unsigned q4 = lane & 3u;
            const unsigned col = col_base64 + warp * 8u + col_l;
            const bool valid_col = (col < n);
            const unsigned bps_eff = max(1u, bps);

            auto fold_term = [&](float &acc, float &part, unsigned &rem, unsigned b, float term) __attribute__((always_inline)) {
                part = __fadd_rn(part, term);
                if (--rem == 0u || b + 1u == blocks)
                {
                    acc = __fadd_rn(acc, part);
                    part = 0.0f;
                    rem = bps_eff;
                }
            };

            grouped_verifier::withVerifierMetadataForm<CB, PrimaryOnly>(metadataPlanes(w), [&](auto form_tag) __attribute__((always_inline)) {
                constexpr auto kForm = form_tag.value;
                float acc = 0.0f;
                float part = 0.0f;
                unsigned rem = bps_eff;

                if constexpr (CB == 19u)
                {
                    const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    const auto *a_u2 = reinterpret_cast<const uint2 *>(sh.dn1.codes);
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint2 w_cur = grouped_verifier::ldGlobalCsU2(w_u2 + elem * 4u + q4);
                        uint16_t sc_cur = (q4 == 0u) ? grouped_verifier::ldGlobalCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint2 w_nxt{};
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const std::size_t e_nxt = elem + n;
                                w_nxt = grouped_verifier::ldGlobalCsU2(w_u2 + e_nxt * 4u + q4);
                                if (q4 == 0u)
                                    sc_nxt = grouped_verifier::ldGlobalCsU16(w_scales + e_nxt);
                            }
                            const uint2 av = a_u2[b * 4u + q4];
                            int32_t d = __dp4a(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(av.y),
                                               __dp4a(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(av.x), 0));
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            if (q4 == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(sc_cur));
                                fold_term(acc, part, rem, b,
                                          device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn1.scales[b]));
                            }
                            elem += n;
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                        }
                    }
                }
                else if constexpr (CB == 26u)
                {
                    const auto *w_u16 = reinterpret_cast<const uint16_t *>(w.payload);
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    const auto *a_u2 = reinterpret_cast<const uint2 *>(sh.dn1.codes);
                    auto expand_q2_0 = [](uint32_t byte) __attribute__((always_inline)) {
                        const uint32_t pairs = (byte | (byte << 4)) & 0x0f0fu;
                        const uint32_t sel = (pairs | (pairs << 2)) & 0x3333u;
                        return static_cast<int32_t>(__byte_perm(0x020100ffu, 0u, sel));
                    };
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        uint16_t w_cur = grouped_verifier::ldGlobalCsU16(w_u16 + elem * 4u + q4);
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint16_t w_nxt = 0u;
                            if (b + 1u < blocks)
                                w_nxt = grouped_verifier::ldGlobalCsU16(w_u16 + (elem + n) * 4u + q4);
                            const uint2 av = a_u2[b * 4u + q4];
                            int32_t d = __dp4a(expand_q2_0(w_cur & 0xffu), static_cast<int32_t>(av.x), 0);
                            d = __dp4a(expand_q2_0((w_cur >> 8) & 0xffu), static_cast<int32_t>(av.y), d);
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            if (q4 == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(grouped_verifier::ldGlobalCsU16(w_scales + elem)));
                                fold_term(acc, part, rem, b,
                                          device_native_quantised_contract::singleScaleBlock(d, ws, sh.dn1.scales[b]));
                            }
                            elem += n;
                            w_cur = w_nxt;
                        }
                    }
                }
                else if constexpr (CB == 7u && kForm == NativeQuantisedMetadataReadForm::PerBlock)
                {
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    const auto *w_mins   = static_cast<const uint16_t *>(w.mins);
                    const auto *a_i32    = reinterpret_cast<const int32_t *>(sh.dn1.codes);
                    if (blocks > 0u && valid_col)
                    {
                        std::size_t elem = static_cast<std::size_t>(col);
                        const uint32_t *p32_0 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                        uint32_t ql_cur = grouped_verifier::ldGlobalCsU32(p32_0 + q4);
                        uint32_t qh_cur = (q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32_0 + 4) : 0u;
#pragma unroll 1
                        for (unsigned b = 0u; b < blocks; ++b)
                        {
                            uint32_t ql_nxt = 0u, qh_nxt = 0u;
                            if (b + 1u < blocks)
                            {
                                const uint32_t *p32_n = reinterpret_cast<const uint32_t *>(w.payload + (elem + n) * 20u);
                                ql_nxt = grouped_verifier::ldGlobalCsU32(p32_n + q4);
                                if (q4 == 0u)
                                    qh_nxt = grouped_verifier::ldGlobalCsU32(p32_n + 4);
                            }
                            const uint32_t qh = __shfl_sync(0xffffffffu, qh_cur, lane & ~3u);
                            const uint32_t l0 = (ql_cur & 0x0F0F0F0Fu) |
                                                ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u)) & 0xFu);
                            const uint32_t h0 = ((ql_cur >> 4) & 0x0F0F0F0Fu) |
                                                ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u + 16u)) & 0xFu);
                            int32_t dl = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4],
                                                __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                            dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                            if (q4 == 0u)
                            {
                                const uint16_t sc = grouped_verifier::ldGlobalCsU16(w_scales + elem);
                                const uint16_t mn = (w_mins != nullptr) ? grouped_verifier::ldGlobalCsU16(w_mins + elem) : 0u;
                                const auto ws = grouped_verifier::decodeBlockScaleOnce<7>(sc, mn, 0u, uint16_t{0});
                                fold_term(acc, part, rem, b,
                                          grouped_verifier::evalReducedTermsPreDecoded<7>(
                                              dl, 0, sh.dn1.scales[b], ws,
                                              static_cast<int32_t>(sh.dn1.s0[b]),
                                              static_cast<int32_t>(sh.dn1.s1[b]),
                                              static_cast<int32_t>(sh.dn1.s2[b]),
                                              static_cast<int32_t>(sh.dn1.s3[b])));
                            }
                            elem += n;
                            ql_cur = ql_nxt;
                            qh_cur = qh_nxt;
                        }
                    }
                }
                else
                {
                    const auto *a_i32 = reinterpret_cast<const int32_t *>(sh.dn1.codes);
                    std::size_t cached_sb_idx = ~std::size_t{0};
                    uint32_t cached_sb_raw = 0u;
                    (void)cached_sb_idx;
                    (void)cached_sb_raw;
#pragma unroll 1
                    for (unsigned b = 0u; b < blocks; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        int32_t dl = 0, dh = 0;
                        if constexpr (CB == 4u)
                        {
                            const uint32_t wv = valid_col
                                ? grouped_verifier::ldGlobalCsU32(reinterpret_cast<const uint32_t *>(w.payload + elem * 16u) + q4)
                                : 0u;
                            uint32_t l0, h0;
                            nibble_lut_decode_word<4>(wv, l0, h0);
                            dl = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4],
                                        __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                            dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                        }
                        else if constexpr (CB == 7u || CB == 6u)
                        {
                            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + elem * 20u);
                            const uint32_t ql = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + q4) : 0u;
                            uint32_t qh = (valid_col && q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32 + 4) : 0u;
                            qh = __shfl_sync(0xffffffffu, qh, lane & ~3u);
                            uint32_t l0 = (ql & 0x0F0F0F0Fu) |
                                          ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u)) & 0xFu);
                            uint32_t h0 = ((ql >> 4) & 0x0F0F0F0Fu) |
                                          ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (q4 * 4u + 16u)) & 0xFu);
                            if constexpr (CB == 6u)
                            {
                                l0 = __vsub4(l0, 0x10101010u);
                                h0 = __vsub4(h0, 0x10101010u);
                            }
                            dl = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4],
                                        __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0));
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                            dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                        }
                        else // CB == 8u (Q6_K)
                        {
                            const uint32_t *p32 = reinterpret_cast<const uint32_t *>(w.payload + elem * 24u);
                            const uint32_t ql = valid_col ? grouped_verifier::ldGlobalCsU32(p32 + q4) : 0u;
                            uint32_t qh_lo = (valid_col && q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32 + 4) : 0u;
                            uint32_t qh_hi = (valid_col && q4 == 0u) ? grouped_verifier::ldGlobalCsU32(p32 + 5) : 0u;
                            qh_lo = __shfl_sync(0xffffffffu, qh_lo, lane & ~3u);
                            qh_hi = __shfl_sync(0xffffffffu, qh_hi, lane & ~3u);
                            const unsigned sh8 = q4 * 8u;
                            const uint32_t l0 = q6k_decode_4_signed(ql & 0x0F0F0F0Fu, (qh_lo >> sh8) & 0xFFu);
                            const uint32_t h0 = q6k_decode_4_signed((ql >> 4) & 0x0F0F0F0Fu, (qh_hi >> sh8) & 0xFFu);
                            dl = __dp4a(static_cast<int32_t>(l0), a_i32[b * 8u + q4], 0);
                            dh = __dp4a(static_cast<int32_t>(h0), a_i32[b * 8u + 4u + q4], 0);
                            dl += __shfl_xor_sync(0xffffffffu, dl, 1);
                            dl += __shfl_xor_sync(0xffffffffu, dl, 2);
                            dh += __shfl_xor_sync(0xffffffffu, dh, 1);
                            dh += __shfl_xor_sync(0xffffffffu, dh, 2);
                        }
                        if (q4 == 0u && valid_col)
                        {
                            const auto mp_loc = metadataPlanes(w);
                            const auto addr = blockMajorAddress(mp_loc, b, col, n);
                            const auto meta = grouped_verifier::loadVerifierBlockMetadataCached<CB, kForm>(
                                mp_loc, addr, 0u, cached_sb_idx, cached_sb_raw);
                            const auto ws = grouped_verifier::decodeBlockScaleOnce<CB>(
                                meta.primary, meta.secondary, meta.emin, uint16_t{0});
                            fold_term(acc, part, rem, b,
                                      grouped_verifier::evalReducedTermsPreDecoded<CB>(
                                          dl, dh, sh.dn1.scales[b], ws,
                                          kNeedsSums ? static_cast<int32_t>(sh.dn1.s0[b]) : 0,
                                          kNeedsSums ? static_cast<int32_t>(sh.dn1.s1[b]) : 0,
                                          kNeedsSums ? static_cast<int32_t>(sh.dn1.s2[b]) : 0,
                                          kNeedsSums ? static_cast<int32_t>(sh.dn1.s3[b]) : 0));
                        }
                    }
                }

                if (q4 == 0u && valid_col)
                {
                    if ((blocks + bps_eff - 1u) / bps_eff < kb)
                        acc = __fadd_rn(acc, 0.0f);
                    dst_row_out[col] = (rw_ptr != nullptr) ? __fmul_rn(__ldg(rw_ptr), acc) : acc;
                }
                __syncthreads();
            });
        }

        /** @brief M=1 256-col general `PartitionedBps` + fused `Preweighted` Down fallback for remaining codebooks. */
        template <PrefillHCFFNCodebookShard Shard>
        __device__ __forceinline__ void m1MappedDirectDown256Fallback(
            const DeviceNativeQuantisedMatrixDesc &w,
            unsigned col_base256,
            const float *__restrict__ g_f32,
            const float *__restrict__ u_f32,
            unsigned row_base,
            int inter_dim,
            unsigned kb,
            unsigned bps,
            const float *__restrict__ rw_ptr,
            gm1::VerifierHCFFNM1Shared &sh,
            float *__restrict__ dst_row_out)
        {
            constexpr bool kAllowSums = gv::shardNeedsActSums<Shard>();
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
            const unsigned bps_eff = max(1u, bps);
            const std::size_t r_off = static_cast<std::size_t>(row_base) * static_cast<unsigned>(inter_dim);

            for (unsigned b = warp; b < blocks; b += 8u)
            {
                const float g = __ldg(g_f32 + r_off + b * 32u + lane);
                const float u = __ldg(u_f32 + r_off + b * 32u + lane);
                const float y = (g / (1.0f + expf(-g))) * u;
                int8_t *dst_c = sh.dn1.codes + b * 32u;
                grouped_verifier::verifierQuantizeBlock32(y, dst_c, &sh.dn1.scales[b], lane);
                if constexpr (kAllowSums)
                {
                    __syncwarp();
                    if (lane == 0u)
                    {
                        const int4 *a4 = reinterpret_cast<const int4 *>(dst_c);
                        const int4 lo = a4[0], hi = a4[1];
                        sh.dn1.s0[b] = static_cast<int16_t>(__dp4a(lo.y, 0x01010101, __dp4a(lo.x, 0x01010101, 0)));
                        sh.dn1.s1[b] = static_cast<int16_t>(__dp4a(lo.w, 0x01010101, __dp4a(lo.z, 0x01010101, 0)));
                        sh.dn1.s2[b] = static_cast<int16_t>(__dp4a(hi.y, 0x01010101, __dp4a(hi.x, 0x01010101, 0)));
                        sh.dn1.s3[b] = static_cast<int16_t>(__dp4a(hi.w, 0x01010101, __dp4a(hi.z, 0x01010101, 0)));
                    }
                }
            }
            __syncthreads();

            const unsigned col = col_base256 + tid;
            if (col < n)
            {
                float acc = 0.0f;
                float part = 0.0f;
                unsigned rem = bps_eff;
#pragma unroll 1
                for (unsigned b = 0u; b < blocks; ++b)
                {
                    int32_t ww[8];
                    grouped_verifier::DecodedVerifierBlockScale ws;
                    const uint8_t mode = gv::dispatchDecodeSingleCol<Shard, true>(w, b, col, ww, ws);
                    const int4 *a4 = reinterpret_cast<const int4 *>(sh.dn1.codes + b * 32u);
                    const int4 al = a4[0], ah = a4[1];
                    const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                    const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                    const float term = grouped_verifier::evalReducedTermsByMode<kAllowSums>(
                        mode, dl, dh, sh.dn1.scales[b], ws,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s0[b]) : 0,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s1[b]) : 0,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s2[b]) : 0,
                        (kAllowSums && mode >= 2u) ? static_cast<int32_t>(sh.dn1.s3[b]) : 0);
                    part = __fadd_rn(part, term);
                    if (--rem == 0u || b + 1u == blocks)
                    {
                        acc = __fadd_rn(acc, part);
                        part = 0.0f;
                        rem = bps_eff;
                    }
                }
                if ((blocks + bps_eff - 1u) / bps_eff < kb)
                    acc = __fadd_rn(acc, 0.0f);
                dst_row_out[col] = (rw_ptr != nullptr) ? __fmul_rn(__ldg(rw_ptr), acc) : acc;
            }
            __syncthreads();
        }
    } // namespace m1_mapped_detail

    /**
     * @brief Dedicated <=80-reg (3 CTAs/SM = 240 CTAs) M=1 persistent cooperative CUDA TieredOverlay
     *        Continuation Region-1 HC+MoE FFN megakernel (strict 0-ULP!).
     */
    template <PrefillHCFFNCodebookShard Shard>
    __global__ __launch_bounds__(256, 3)
    void cudaMappedGroupedVerifierHCFFNM1Kernel(
        const __grid_constant__ MappedGroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : 1;
        if (live_rows < 0 || live_rows > 1)
            return;

        __shared__ m1_mapped_detail::gm1::VerifierHCFFNM1Shared sh;
        __shared__ detail::MappedBankCache mapped_bank_sh;
        static_assert(sizeof(sh.hc_norm) == 11264u, "sh.hc_norm overlay must hold protocol SMEM structs");

        auto grid = cooperative_groups::this_grid();

        if (threadIdx.x == 0u)
        {
            const DeviceMoEPlacementBank *b = detail::resolveMappedPlacementBank(inv.runtime_layer);
            mapped_bank_sh.bank = b;
            mapped_bank_sh.rt_exp = b ? b->experts : nullptr;
            mapped_bank_sh.local_mask = b ? b->local_compute_mask : inv.direct_local_mask;
        }
        __syncthreads();

        // Empty-bucket protocol path: keep remote followers and peer sparse lanes deadlock-free.
        if (live_rows == 0)
        {
            detail::invokePublishRuntimeLedger(&sh.hc_norm, inv, mapped_bank_sh, 0);
            if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                if (inv.dispatch_has_begin_original)
                {
                    protocol::phaseMappedDispatchBeginOriginal(
                        inv.dispatch_lanes, inv.dispatch_lane_count, &sh.hc_norm);
                    grid.sync();
                }
                protocol::phaseMappedDispatchAcquireStage0(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.hc_norm);
                protocol::phaseMappedDispatchMetadata(
                    inv.dispatch_lanes, inv.dispatch_lane_count, &sh.hc_norm);
                grid.sync();
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, inv.dispatch_lane_count);
            }
            if (inv.has_node_local_publish)
            {
                auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                    static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                grid.sync();
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
            }
            return;
        }

        // ---------------------------------------------------------------------
        // Phase 1a: 4-CTA HC Write + RMSNorm + Q8 || Peer NodeLocalBegin (Sync #1)
        // ---------------------------------------------------------------------
        {
            const unsigned tid = threadIdx.x;
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            if (cta_id == 0 && tid < 8u)
                reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[tid] = 0;
            const unsigned lr_blks = static_cast<unsigned>(inv.low_rank >> 5);
            if (cta_id == 0 && lr_blks <= static_cast<unsigned>(inv.num_experts))
            {
                auto *hd_done = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
                for (unsigned bi = tid; bi < lr_blks; bi += 256u)
                    hd_done[bi] = 0u;
            }
            if (inv.has_node_local_publish && num_ctas > 4 && cta_id == num_ctas - 1)
            {
                auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                    sb + inv.scratch_off[18]);
                protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
            }

            m1_mapped_detail::gm1::m1HCWriteNormQ8(
                sh, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]),
                reinterpret_cast<float *>(sb + inv.scratch_off[1]),
                cta_id, num_ctas);
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 1b: Fused HCDown + atomic Reduce/SiLU/TwoTerm || HC Injection (Sync #2)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const auto *norm_codes  = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[0]);
            const auto *norm_scales = reinterpret_cast<const float *>(sb + inv.scratch_off[1]);
            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);

            const bool has_float_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned aw_inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) / static_cast<unsigned>(inv.low_rank);
            const int hd_ctas = num_ctas - static_cast<int>(aw_inj_tasks);

            const bool hc_dn_iq4 =
                (Shard == PrefillHCFFNCodebookShard::ShardIQd) && (inv.hc_down.weights.codebook_id == 4u);
            const bool fuse_hc_down_reduce =
                ((inv.hc_down.weights.codebook_id == 19u) || hc_dn_iq4) &&
                ((inv.low_rank & 31) == 0) &&
                (static_cast<unsigned>(inv.low_rank >> 5) <= static_cast<unsigned>(inv.num_experts)) &&
                (static_cast<unsigned>(inv.hc_down.k_partitions) <= hd_slots0 + hd_slots1) &&
                (hd_ctas > 0);
            auto *hd_done = fuse_hc_down_reduce
                ? reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]) : nullptr;

            if (cta_id < hd_ctas)
            {
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if (inv.hc_down.weights.codebook_id == 4u)
                    {
                        m1_mapped_detail::gm1::m1HCDownIQ4NLPipelined(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                    else
                    {
                        m1_mapped_detail::gm1::m1HCDownQ8Pipelined(
                            inv.hc_down, norm_codes, norm_scales,
                            hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                            cta_id, hd_ctas,
                            hd_done, inv.hc_activated_down_out,
                            down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                    }
                }
                else
                {
                    m1_mapped_detail::gm1::m1HCDownQ8Pipelined(
                        inv.hc_down, norm_codes, norm_scales,
                        hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                        cta_id, hd_ctas,
                        hd_done, inv.hc_activated_down_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc);
                }
            }
            else
            {
                const unsigned task = static_cast<unsigned>(cta_id - hd_ctas);
                if (has_float_inj)
                {
                    m1_mapped_detail::gm1::m1FloatingInjCol(
                        inv.hc_normalized_out, inv.hc_injection.floating_weights,
                        static_cast<std::uint8_t>(inv.hc_injection.encoding),
                        inv.hc_injection_out, inv.hidden * 4, sh, static_cast<int>(task));
                }
                else if (has_quant_inj)
                {
                    if (inv.hc_injection_quant.weights.n <= 4)
                    {
                        m1_mapped_detail::gm1::m1QuantInjQ8Fast(inv.hc_injection_quant, norm_codes, norm_scales, sh);
                    }
                    else
                    {
                        m1_mapped_detail::gm1::m1Tile16Q8Coalesced(
                            inv.hc_injection_quant.weights,
                            static_cast<unsigned>(inv.hc_injection_quant.k_partitions),
                            static_cast<unsigned>(inv.hc_injection_quant.blocks_per_partition),
                            0u, norm_codes, norm_scales, sh, inv.hc_injection_quant.output, 0u);
                    }
                }
            }
            grid.sync();

            if (!fuse_hc_down_reduce)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    1, inv.low_rank, static_cast<unsigned>(inv.hc_down.k_partitions),
                    hd_slots0, inv.hc_read_logits_out, hd_slots1, inv.route_partials,
                    inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
                grid.sync();
            }
        }

        // ---------------------------------------------------------------------
        // Phase 1c: 1-Sync Fused 80-CTA HC Up + HC Read + Q8 (Sync #3)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const auto *down_p_codes = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[2]);
            const auto *down_p_sc    = reinterpret_cast<const float *>(sb + inv.scratch_off[3]);
            const auto *down_r_codes = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[4]);
            const auto *down_r_sc    = reinterpret_cast<const float *>(sb + inv.scratch_off[5]);
            auto *ffn_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *ffn_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);

            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if (inv.hc_up_weights.codebook_id == 4u)
                {
                    m1_mapped_detail::gm1::m1HCUpReadIQ4NLFused80(
                        inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_read_logits_out, inv.hc_mixed_out,
                        ffn_codes, ffn_scales, sh, cta_id, num_ctas);
                }
                else
                {
                    m1_mapped_detail::gm1::m1HCUpReadQ8Fused80(
                        inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                        inv.hc_read_logits_out, inv.hc_mixed_out,
                        ffn_codes, ffn_scales, sh, cta_id, num_ctas);
                }
            }
            else
            {
                m1_mapped_detail::gm1::m1HCUpReadQ8Fused80(
                    inv.hc_up_weights, inv.hidden, inv.hc_normalized_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_read_logits_out, inv.hc_mixed_out,
                    ffn_codes, ffn_scales, sh, cta_id, num_ctas);
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 2a: OVERLAPPED Router || Shared GU (Sync #4)
        // ---------------------------------------------------------------------
        {
            const int cta_id = detail::gv::readCtaIdFresh();
            const int num_ctas = static_cast<int>(gridDim.x);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const auto *ffn_codes  = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]);
            const auto *ffn_scales = reinterpret_cast<const float *>(sb + inv.scratch_off[7]);
            auto *router_logits    = reinterpret_cast<float *>(sb + inv.scratch_off[10]);

            const int sh_gu_tasks = has_shared ? ((inv.shared_intermediate >> 4) * 2) : 0;
            const bool overlap_sh = (sh_gu_tasks > 0) && (num_ctas > sh_gu_tasks);
            const unsigned sh_step = overlap_sh ? (static_cast<unsigned>(num_ctas) / static_cast<unsigned>(sh_gu_tasks)) : 1u;
            const unsigned u_cta = static_cast<unsigned>(cta_id);
            const bool is_sh_cta = overlap_sh && ((u_cta % sh_step) == 0u) &&
                                   ((u_cta / sh_step) < static_cast<unsigned>(sh_gu_tasks));

            if (!is_sh_cta)
            {
                const int rtr_num_ctas = overlap_sh ? (num_ctas - sh_gu_tasks) : num_ctas;
                const int rtr_cta_id = overlap_sh
                    ? (cta_id - static_cast<int>(min(static_cast<unsigned>(sh_gu_tasks), (u_cta / sh_step) + 1u)))
                    : cta_id;
                m1_mapped_detail::gm1::m1FloatRouterWarp(
                    inv.hc_mixed_out, inv.router_weights_alt.floating_weights,
                    static_cast<std::uint8_t>(inv.router_weights_alt.encoding),
                    router_logits, inv.num_experts, inv.hidden, rtr_cta_id, rtr_num_ctas);
            }

            int sh_init = sh_gu_tasks;
            int sh_stride = num_ctas;
            if (sh_gu_tasks > 0)
            {
                if (overlap_sh)
                {
                    if (is_sh_cta) sh_init = static_cast<int>(u_cta / sh_step);
                    sh_stride = sh_gu_tasks;
                }
                else
                {
                    sh_init = cta_id;
                }
            }
#pragma unroll 1
            for (int task = sh_init; task < sh_gu_tasks; task += sh_stride)
            {
                const int sh_gu_half = sh_gu_tasks >> 1;
                const bool is_up = (task >= sh_gu_half);
                const unsigned t = static_cast<unsigned>(is_up ? (task - sh_gu_half) : task);
                const auto &p_desc = is_up ? inv.shared_up : inv.shared_gate;
                float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[0]) +
                    (is_up ? static_cast<unsigned>(inv.shared_intermediate) : 0u);
                m1_mapped_detail::gm1::m1DispatchTile16<Shard, false>(
                    p_desc.weights, static_cast<unsigned>(p_desc.k_partitions),
                    static_cast<unsigned>(p_desc.blocks_per_partition),
                    t << 4, ffn_codes, ffn_scales, sh, dst_f32, 0u);
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 2b: 2-Stage 8-Warp Parallel Softmax + Top-K + Local Compaction (CTA 0, Sync #5)
        // ---------------------------------------------------------------------
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int cta_id = detail::gv::readCtaIdFresh();
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            auto *router_logits  = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
            const std::uint8_t *local_mask = mapped_bank_sh.local_mask;
            auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
            auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            auto *packed_src     = counters + 8;

            if (cta_id == 0)
            {
                if (inv.num_experts <= 512 && inv.top_k <= 16)
                {
                    const int e0 = static_cast<int>(tid);
                    const int e1 = e0 + 256;
                    float v0 = (e0 < inv.num_experts) ? router_logits[e0] : -INFINITY;
                    float v1 = (e1 < inv.num_experts) ? router_logits[e1] : -INFINITY;
                    float rmax = fmaxf(v0, v1);
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
#pragma unroll
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();
                    v0 = (e0 < inv.num_experts) ? expf(v0 - max_val) : 0.0f;
                    v1 = (e1 < inv.num_experts) ? expf(v1 - max_val) : 0.0f;
                    float rsum = v0 + v1;
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    float p0 = (e0 < inv.num_experts) ? (v0 * inv_sum) : -2.0f;
                    float p1 = (e1 < inv.num_experts) ? (v1 * inv_sum) : -2.0f;
                    __syncthreads();

                    const int tk = inv.top_k;
#pragma unroll 1
                    for (int k = 0; k < tk; ++k)
                    {
                        float bv = p0;
                        int32_t bi = e0;
                        if (p1 > bv || (p1 == bv && e1 < bi)) { bv = p1; bi = e1; }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u)
                        {
                            const unsigned dst = warp * static_cast<unsigned>(tk) + static_cast<unsigned>(k);
                            sh.router.cand_val[dst] = bv;
                            sh.router.cand_idx[dst] = bi;
                        }
                        if (e0 == bi) p0 = -2.0f;
                        if (e1 == bi) p1 = -2.0f;
                    }
                    __syncthreads();

                    if (warp == 0u)
                    {
                        const int n_cand = 8 * tk;
                        float cv[4];
                        int32_t ci[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            const int idx = static_cast<int>(lane) + i * 32;
                            cv[i] = (idx < n_cand) ? sh.router.cand_val[idx] : -2.0f;
                            ci[i] = (idx < n_cand) ? sh.router.cand_idx[idx] : inv.num_experts;
                        }
#pragma unroll 1
                        for (int k = 0; k < tk; ++k)
                        {
                            float bv = cv[0];
                            int32_t bi = ci[0];
#pragma unroll
                            for (int i = 1; i < 4; ++i)
                            {
                                if (cv[i] > bv || (cv[i] == bv && ci[i] < bi)) { bv = cv[i]; bi = ci[i]; }
                            }
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                            {
                                const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                            }
                            if (lane == 0u) { sh.router.top_val[k] = bv; sh.router.top_idx[k] = bi; }
#pragma unroll
                            for (int i = 0; i < 4; ++i)
                                if (ci[i] == bi) cv[i] = -2.0f;
                        }
                    }
                    __syncthreads();
                }
                else
                {
                    float rmax = -INFINITY;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        rmax = fmaxf(rmax, router_logits[e]);
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
#pragma unroll
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();
                    float rsum = 0.0f;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    {
                        const float pv = expf(router_logits[e] - max_val);
                        router_logits[e] = pv;
                        rsum += pv;
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        router_logits[e] *= inv_sum;
                    __syncthreads();
                    for (int k = 0; k < inv.top_k; ++k)
                    {
                        float bv = -1.0f;
                        int32_t bi = inv.num_experts;
                        for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        {
                            const float v = router_logits[e];
                            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                        }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                        __syncthreads();
                        if (tid == 0u)
                        {
                            float gv = -1.0f; int32_t gi = inv.num_experts;
                            for (int w = 0; w < 8; ++w)
                            {
                                if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                                { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                            }
                            sh.router.top_val[k] = gv;
                            sh.router.top_idx[k] = gi;
                            router_logits[gi] = -2.0f;
                        }
                        __syncthreads();
                    }
                }

                if (static_cast<int>(tid) < inv.top_k)
                {
                    const int32_t eid = sh.router.top_idx[tid];
                    float wv = sh.router.top_val[tid];
                    if (inv.norm_topk_prob)
                    {
                        float ts = 0.0f;
                        for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                        if (ts > 0.0f) wv /= ts;
                    }
                    inv.routing_indices_out[tid] = static_cast<float>(eid);
                    inv.routing_weights_out[tid] = wv;
                    sh.router.cand_idx[tid] = (local_mask == nullptr || __ldg(local_mask + eid) != 0u) ? 1 : 0;
                }
                __syncthreads();
                if (tid == 0u)
                {
                    int n_active = 0;
                    for (int slot = 0; slot < inv.top_k; ++slot)
                    {
                        if (sh.router.cand_idx[slot] != 0)
                        {
                            active_experts[n_active] = sh.router.top_idx[slot];
                            packed_src[n_active] = slot;
                            ++n_active;
                        }
                    }
                    counters[0] = n_active;
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 2c: 1-Wave Super-Overlapped Dispatch + RuntimeLedger + SharedDown + NonLocalZero
        // ---------------------------------------------------------------------
        auto run_shared_down_task = [&](int sh_task) __attribute__((always_inline)) {
            constexpr bool kAllowShQ6Down128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb);
            auto *sb = static_cast<unsigned char *>(inv.scratch);
            const float *sh_g = reinterpret_cast<const float *>(sb + inv.scratch_off[0]);
            const float *sh_u = sh_g + static_cast<unsigned>(inv.shared_intermediate);
            if (inv.shared_down.weights.codebook_id == 19u)
            {
                m1_mapped_detail::gm1::m1SharedQ8Down64FromF32(
                    inv.shared_down.weights, static_cast<unsigned>(sh_task) << 6,
                    sh_g, sh_u, inv.shared_output, sh);
            }
            else if constexpr (kAllowShQ6Down128)
            {
                if ((inv.shared_down.weights.codebook_id == 8u) && ((inv.hidden & 127) == 0))
                {
                    m1_mapped_detail::gm1::m1DirectDownCoalesced128<8, false>(
                        inv.shared_down.weights, static_cast<unsigned>(sh_task) << 7,
                        sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output, false);
                }
                else
                {
                    m1_mapped_detail::gm1::m1DispatchDirectDown<Shard, true>(
                        inv.shared_down.weights, static_cast<unsigned>(sh_task * 256),
                        sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output);
                }
            }
            else
            {
                m1_mapped_detail::gm1::m1DispatchDirectDown<Shard, true>(
                    inv.shared_down.weights, static_cast<unsigned>(sh_task * 256),
                    sh_g, sh_u, 0u, inv.shared_intermediate, sh, inv.shared_output);
            }
        };

        {
            constexpr bool kAllowShQ6Down128 =
                (Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                 Shard == PrefillHCFFNCodebookShard::ShardIQb);
            const bool has_shared = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
            const bool fast_sh_q8_dn = has_shared && (inv.shared_down.weights.codebook_id == 19u);
            const bool fast_sh_q6_dn = kAllowShQ6Down128 && has_shared &&
                (inv.shared_down.weights.codebook_id == 8u) && ((inv.hidden & 127) == 0);
            const int sh_dn_tasks = has_shared
                ? (fast_sh_q8_dn
                    ? static_cast<int>((static_cast<unsigned>(inv.hidden) + 63u) >> 6)
                    : (fast_sh_q6_dn
                        ? static_cast<int>((static_cast<unsigned>(inv.hidden) + 127u) >> 7)
                        : static_cast<int>((static_cast<unsigned>(inv.hidden) + 255u) >> 8)))
                : 0;
            if (threadIdx.x == 0u)
            {
                sh.loop_meta[6] = sh_dn_tasks;
                std::uint32_t pf = 0u;
                if (!has_shared) pf |= 1u;
                if (mapped_bank_sh.local_mask == nullptr) pf |= 2u;
                mapped_bank_sh.phase_flags = pf;
            }
            __syncthreads();

            if (inv.dispatch_lane_count > 0u && inv.dispatch_lanes != nullptr)
            {
                const int cta_id = detail::gv::readCtaIdFresh();
                const int num_ctas = static_cast<int>(gridDim.x);
                const std::uint32_t L = inv.dispatch_lane_count;
                const bool can_overlap_disp = protocol::canOverlapMappedDispatchMetaAndHidden(
                    inv.dispatch_lanes, L, 1, inv.dispatch_has_begin_original, inv.dispatch_uses_shared_physical_hidden);
                if (can_overlap_disp && num_ctas >= static_cast<int>(L) + 3)
                {
                    const int ledger_cta = static_cast<int>(L) + 1;
                    const int sh_base_cta = static_cast<int>(L) + 2;
                    const bool overlap_sh_dn = has_shared && (num_ctas >= sh_base_cta + sh_dn_tasks);
                    const int zero_base_cta = overlap_sh_dn ? (sh_base_cta + sh_dn_tasks) : sh_base_cta;
                    const bool overlap_zero = (mapped_bank_sh.local_mask != nullptr) && (num_ctas > zero_base_cta);

                    if (cta_id < static_cast<int>(L))
                    {
                        protocol::phaseMappedDispatchMetadata(inv.dispatch_lanes, L, &sh.hc_norm);
                    }
                    else if (cta_id == static_cast<int>(L))
                    {
                        protocol::phaseMappedDispatchHiddenSingleRow(inv.dispatch_lanes, L, 0u, &sh.hc_norm);
                    }
                    else if (cta_id == ledger_cta)
                    {
                        m1_mapped_detail::invokePublishRuntimeLedgerSingleCta(&sh.hc_norm, inv, mapped_bank_sh, 1);
                    }
                    else if (overlap_sh_dn && cta_id < sh_base_cta + sh_dn_tasks)
                    {
                        run_shared_down_task(cta_id - sh_base_cta);
                    }
                    else if (overlap_zero && cta_id >= zero_base_cta)
                    {
                        protocol::phaseMappedZeroNonLocalSlotsRange(
                            inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                            inv.top_k, inv.hidden, cta_id - zero_base_cta, num_ctas - zero_base_cta);
                    }
                    if (threadIdx.x == 0u)
                    {
                        if (overlap_sh_dn) mapped_bank_sh.phase_flags |= 1u;
                        if (overlap_zero) mapped_bank_sh.phase_flags |= 2u;
                    }
                    grid.sync();
                    if (cta_id == 0)
                        protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, L);
                }
                else
                {
                    detail::invokePublishRuntimeLedger(&sh.hc_norm, inv, mapped_bank_sh, 1);
                    if (inv.dispatch_has_begin_original)
                    {
                        protocol::phaseMappedDispatchBeginOriginal(inv.dispatch_lanes, L, &sh.hc_norm);
                        grid.sync();
                    }
                    protocol::phaseMappedDispatchAcquireStage0(inv.dispatch_lanes, L, &sh.hc_norm);
                    protocol::phaseMappedDispatchMetadata(inv.dispatch_lanes, L, &sh.hc_norm);
                    grid.sync();
                    protocol::phaseMappedDispatchHidden(inv.dispatch_lanes, L, 1, &sh.hc_norm);
                    grid.sync();
                    if (cta_id == 0)
                        protocol::phaseMappedDispatchReleaseTimelines(inv.dispatch_lanes, L);
                }
            }
            else
            {
                // Non-root peer (CUDA:1): publish runtime ledger on CTA 0, fold SharedDown + NonLocalZero into Phase 3a!
                if (detail::gv::readCtaIdFresh() == 0)
                    m1_mapped_detail::invokePublishRuntimeLedgerSingleCta(&sh.hc_norm, inv, mapped_bank_sh, 1);
            }
        }

        // ---------------------------------------------------------------------
        // Phase 3a: Dynamic Work-Stealing Routed Gate + Up (+ tail SharedDown/NonLocalZero if not yet done)
        // ---------------------------------------------------------------------
        {
            const unsigned tid = threadIdx.x;
            if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2)
            {
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 15)) != 0u)
                    grouped_verifier::stageVerifierIq2XxsLutNoSync(sh.dp16.iq2_xxs_lut, tid);
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 14)) != 0u)
                    grouped_verifier::stageVerifierIq2XsLutNoSync(sh.dp16.iq2_xs_lut, tid);
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 13)) != 0u)
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.dp16.iq2_s_lut, tid);
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                               Shard == PrefillHCFFNCodebookShard::ShardIQd)
            {
                if ((inv.routed_gate_up_codebook_mask & (1ULL << 13)) != 0u)
                    grouped_verifier::stageVerifierIq2SLutNoSync(sh.dp16.iq2_s_lut, tid);
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    if ((inv.routed_gate_up_codebook_mask & (1ULL << 12)) != 0u)
                        sh.dp16.iq2_xxs_lut[tid] = __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + tid);
                }
            }
            else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa)
            {
                sh.dp16.iq2_xxs_lut[tid] = __ldg(::llaminar2::cuda_native_quantised::d_iq3xxs_grid + tid);
            }

            if (tid == 0u)
            {
                auto *sb = static_cast<unsigned char *>(inv.scratch);
                const int n_act = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[0];
                const int rt_tiles16 = inv.routed_intermediate >> 4;
                const int total_gu = n_act * rt_tiles16 * 2;
                const int tail_sh = ((mapped_bank_sh.phase_flags & 1u) != 0u) ? 0 : sh.loop_meta[6];
                sh.loop_meta[0] = rt_tiles16 * 2;
                sh.loop_meta[1] = rt_tiles16;
                sh.loop_meta[2] = total_gu;
                sh.loop_meta[3] = n_act;
                sh.loop_meta[4] = detail::gv::readCtaIdFresh();
                sh.loop_meta[5] = total_gu + tail_sh;
            }
            __syncthreads();

#pragma unroll 1
            while (sh.loop_meta[4] < sh.loop_meta[5])
            {
                const int task = sh.loop_meta[4];
                if (task < sh.loop_meta[2])
                {
                    auto *sb = static_cast<unsigned char *>(inv.scratch);
                    const int per_exp = sh.loop_meta[0];
                    const int rt_tiles16 = sh.loop_meta[1];
                    const int ae = task / per_exp;
                    const int rem = task - ae * per_exp;
                    const bool is_up = (rem >= rt_tiles16);
                    const unsigned t16 = static_cast<unsigned>(is_up ? (rem - rt_tiles16) : rem);
                    const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                    const auto *rt_exp = mapped_bank_sh.rt_exp;
                    const DeviceNativeQuantisedMatrixDesc &w_cur = is_up
                        ? (rt_exp ? rt_exp[eid].up : inv.direct_up_descs[eid])
                        : (rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid]);
                    const std::size_t rt_half_off = is_up
                        ? (static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate))
                        : 0u;
                    float *dst_f32 = reinterpret_cast<float *>(sb + inv.scratch_off[17]) + rt_half_off;
                    const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                    const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                    m1_mapped_detail::gm1::m1DispatchTile16<Shard, true>(
                        w_cur, kb_rt, bps_rt, t16 << 4,
                        reinterpret_cast<const int8_t *>(sb + inv.scratch_off[6]),
                        reinterpret_cast<const float *>(sb + inv.scratch_off[7]),
                        sh, dst_f32, static_cast<unsigned>(ae));
                }
                else
                {
                    run_shared_down_task(task - sh.loop_meta[2]);
                }
                if (sh.loop_meta[5] <= static_cast<int>(gridDim.x))
                    break;
                __syncthreads();
                if (tid == 0u)
                {
                    auto *sb = static_cast<unsigned char *>(inv.scratch);
                    auto *gu_cursor = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[14]) + 4u;
                    sh.loop_meta[4] = static_cast<int>(gridDim.x) + static_cast<int>(atomicAdd(gu_cursor, 1u));
                }
                __syncthreads();
            }

            if ((mapped_bank_sh.phase_flags & 2u) == 0u)
            {
                protocol::phaseMappedZeroNonLocalSlotsRange(
                    inv.route_partials, inv.routing_indices_out, mapped_bank_sh.local_mask,
                    inv.top_k, inv.hidden, detail::gv::readCtaIdFresh(), static_cast<int>(gridDim.x));
            }
            if (sh.loop_meta[2] > 0 || inv.has_node_local_publish)
                grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3b: 64-col (`40` tiles/expert) PartitionedBps + Fused Preweighted Routed Down
        //           (ELIMINATES Phase 3c RMW & grid.sync() completely on CUDA:0!)
        // ---------------------------------------------------------------------
        {
            const int n_act = sh.loop_meta[3];
            const int gd = static_cast<int>(gridDim.x);
            const bool do_preweight = (inv.route_publication == MappedRoutePublicationMode::Preweighted);
            const unsigned kb_dn = static_cast<unsigned>(inv.routed_down_k_partitions);
            const unsigned blocks_dn = static_cast<unsigned>(inv.routed_intermediate >> 5);
            const unsigned bps_dn = (blocks_dn + kb_dn - 1u) / kb_dn;

            if (n_act > 0)
            {
                constexpr bool kCan64 =
                    (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                     Shard == PrefillHCFFNCodebookShard::ShardQ45b ||
                     Shard == PrefillHCFFNCodebookShard::ShardQ6 ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQb ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQc ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQd ||
                     Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                     Shard == PrefillHCFFNCodebookShard::ShardHomA2);

                bool use_64 = false;
                if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                              Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                {
                    use_64 = (inv.routed_down_codebook_mask != 0u) &&
                             ((inv.routed_down_codebook_mask & ~((1ULL << 7) | (1ULL << 19))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                {
                    use_64 = (inv.routed_down_codebook_mask != 0u) &&
                             ((inv.routed_down_codebook_mask & ~((1ULL << 8) | (1ULL << 19))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQb)
                {
                    use_64 = (inv.routed_down_codebook_mask != 0u) &&
                             ((inv.routed_down_codebook_mask & ~((1ULL << 4) | (1ULL << 6))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                   Shard == PrefillHCFFNCodebookShard::ShardIQc)
                {
                    use_64 = (inv.routed_down_codebook_mask != 0u) &&
                             ((inv.routed_down_codebook_mask & ~((1ULL << 26) | (1ULL << 4))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                {
                    use_64 = (inv.routed_down_codebook_mask != 0u) &&
                             ((inv.routed_down_codebook_mask & ~((1ULL << 26) | (1ULL << 4) | (1ULL << 6))) == 0u);
                }
                else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                {
                    use_64 = (inv.routed_down_codebook_mask == (1ULL << 26));
                }

                if (kCan64 && use_64 && ((inv.hidden & 63) == 0))
                {
                    const int d64 = inv.hidden >> 6;
                    const int total_64 = n_act * d64;
#pragma unroll 1
                    for (int task = detail::gv::readCtaIdFresh(); task < total_64; task += gd)
                    {
                        auto *sb = static_cast<unsigned char *>(inv.scratch);
                        const int ae = task / d64;
                        const unsigned col_b = static_cast<unsigned>(task - ae * d64) << 6;
                        const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                        const int32_t slot = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[8 + ae];
                        const auto *rt_exp = mapped_bank_sh.rt_exp;
                        const DeviceNativeQuantisedMatrixDesc &w_dn = rt_exp ? rt_exp[eid].down : inv.direct_down_descs[eid];
                        const std::size_t rt_half_floats =
                            static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate);
                        const float *g_v = reinterpret_cast<const float *>(sb + inv.scratch_off[17]);
                        const float *u_v = g_v + rt_half_floats;
                        float *dst_row_out = inv.route_partials + static_cast<std::size_t>(slot) * inv.hidden;
                        const float *rw_ptr = do_preweight ? (inv.routing_weights_out + slot) : nullptr;

                        if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ45a ||
                                      Shard == PrefillHCFFNCodebookShard::ShardQ45b)
                        {
                            if (w_dn.codebook_id == 19u)
                                m1_mapped_detail::m1MappedDirectDown64<19, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                            else
                                m1_mapped_detail::m1MappedDirectDown64<7, false>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardQ6)
                        {
                            if (w_dn.codebook_id == 19u)
                                m1_mapped_detail::m1MappedDirectDown64<19, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                            else
                                m1_mapped_detail::m1MappedDirectDown64<8, false>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQa ||
                                           Shard == PrefillHCFFNCodebookShard::ShardIQb)
                        {
                            if (w_dn.codebook_id == 4u)
                                m1_mapped_detail::m1MappedDirectDown64<4, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                            else
                                m1_mapped_detail::m1MappedDirectDown64<6, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQ2 ||
                                           Shard == PrefillHCFFNCodebookShard::ShardIQc)
                        {
                            if (w_dn.codebook_id == 26u)
                                m1_mapped_detail::m1MappedDirectDown64<26, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                            else
                                m1_mapped_detail::m1MappedDirectDown64<4, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardIQd)
                        {
                            if (w_dn.codebook_id == 26u)
                                m1_mapped_detail::m1MappedDirectDown64<26, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                            else if (w_dn.codebook_id == 4u)
                                m1_mapped_detail::m1MappedDirectDown64<4, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                            else
                                m1_mapped_detail::m1MappedDirectDown64<6, true>(
                                    w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                    kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                        }
                        else if constexpr (Shard == PrefillHCFFNCodebookShard::ShardHomA2)
                        {
                            m1_mapped_detail::m1MappedDirectDown64<26, true>(
                                w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                                kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                        }
                    }
                }
                else
                {
                    const int d256 = static_cast<int>((static_cast<unsigned>(inv.hidden) + 255u) >> 8);
                    const int total_256 = n_act * d256;
#pragma unroll 1
                    for (int task = detail::gv::readCtaIdFresh(); task < total_256; task += gd)
                    {
                        auto *sb = static_cast<unsigned char *>(inv.scratch);
                        const int ae = task / d256;
                        const unsigned col_b = static_cast<unsigned>(task - ae * d256) << 8;
                        const int32_t eid = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13])[ae];
                        const int32_t slot = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14])[8 + ae];
                        const auto *rt_exp = mapped_bank_sh.rt_exp;
                        const DeviceNativeQuantisedMatrixDesc &w_dn = rt_exp ? rt_exp[eid].down : inv.direct_down_descs[eid];
                        const std::size_t rt_half_floats =
                            static_cast<std::size_t>(inv.top_k) * static_cast<std::size_t>(inv.routed_intermediate);
                        const float *g_v = reinterpret_cast<const float *>(sb + inv.scratch_off[17]);
                        const float *u_v = g_v + rt_half_floats;
                        float *dst_row_out = inv.route_partials + static_cast<std::size_t>(slot) * inv.hidden;
                        const float *rw_ptr = do_preweight ? (inv.routing_weights_out + slot) : nullptr;
                        m1_mapped_detail::m1MappedDirectDown256Fallback<Shard>(
                            w_dn, col_b, g_v, u_v, static_cast<unsigned>(ae), inv.routed_intermediate,
                            kb_dn, bps_dn, rw_ptr, sh, dst_row_out);
                    }
                }
            }
        }

        // ---------------------------------------------------------------------
        // Phase 3c (Peer CUDA:1 only): Inline NodeLocalRoutePublish Payload + Finish
        // ---------------------------------------------------------------------
        if (inv.has_node_local_publish)
        {
            auto *nl_state = reinterpret_cast<protocol::NodeLocalPublishSharedState *>(
                static_cast<unsigned char *>(inv.scratch) + inv.scratch_off[18]);
            grid.sync();
            if (static_cast<int>(gridDim.x) <= 4)
            {
                if (detail::gv::readCtaIdFresh() == 0)
                    protocol::phaseMappedNodeLocalBegin(&inv.node_local_publish, nl_state);
                grid.sync();
            }
            protocol::phaseMappedNodeLocalPayload(
                &inv.node_local_publish,
                nl_state,
                static_cast<std::uint32_t>(inv.top_k),
                inv.node_local_publish_shared ? inv.shared_output : nullptr,
                1u);
            grid.sync();
            if (detail::gv::readCtaIdFresh() == 0)
                protocol::phaseMappedNodeLocalFinish(&inv.node_local_publish, nl_state);
        }
    }
} // namespace llaminar2::cuda::mapped_grouped_verifier_hc_ffn
