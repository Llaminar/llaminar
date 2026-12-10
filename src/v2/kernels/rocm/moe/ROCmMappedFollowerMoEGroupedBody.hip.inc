/**
 * @file ROCmMappedFollowerMoEGroupedBody.hip.inc
 * @brief Resident 256-thread (3 CTA/CU) ROCm mapped-overlay follower megakernel body for M=2..16 rows.
 *
 * Included by ROCmMappedFollowerMoEGroupedShard0.hip and ROCmMappedFollowerMoEGroupedShard1.hip.
 * Executes parallel all-CTA PCIe hidden read + Q8 quantize, expert-grouped (c <= 4) dynamic
 * work-stealing 32-col 2-in-flight `slc` L2-bypass Gate/Up + fused register SwiGLU->FastQ8Block48,
 * and expert-grouped (c <= 4) dynamic work-stealing 64-col 2-in-flight `slc` Down with strict
 * 0-ULP bitwise equivalence to M=1 serial execution.
 */
#pragma once

#include "ROCmMappedFollowerMoEGrouped.h"
#include "ROCmMappedFollowerMoEBody.hip.inc"

namespace llaminar2::rocm::mapped_follower_moe_grouped
{
    using namespace llaminar2::rocm::fast_full_hc_ffn;
    using namespace llaminar2::rocm::mapped_follower_moe;

    /**
     * @brief Exact 32-lane register Q8 block quantizer bit-identical to `fastQuantizeFourLds`.
     *
     * Runs across a 32-lane half-wave (`lane32 = lane & 31`) holding 32 consecutive SwiGLU values
     * and writes one `FastQ8Block48` directly to L2 scratch, eliminating FP32 intermediate writes
     * and redundant per-CTA Phase 2 re-quantization.
     */
    __device__ __forceinline__ void followerQuantize32WaveToGlobal(
        float val,
        unsigned lane32,
        FastQ8Block48 *dst_blk) noexcept
    {
        float m;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
        asm("v_max_f32_e64 %0, |%1|, |%1|" : "=v"(m) : "v"(val));
#else
        m = fabsf(val);
#endif
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            m = fmaxf(m, __shfl_xor(m, mask, 32));
        const float scale = device_q8_activation_contract::publishPositiveFiniteHalfScale(
            device_q8_activation_contract::boundedScale(m));
        const float inverse = fastPreparedScaleReciprocal(scale);
        const int q = device_q8_activation_contract::quantizePreparedInverse(val, inverse);
        const unsigned b0 = static_cast<unsigned>(static_cast<std::uint8_t>(q));
        const unsigned b1 = static_cast<unsigned>(static_cast<std::uint8_t>(__shfl_down(q, 1, 32)));
        const unsigned b2 = static_cast<unsigned>(static_cast<std::uint8_t>(__shfl_down(q, 2, 32)));
        const unsigned b3 = static_cast<unsigned>(static_cast<std::uint8_t>(__shfl_down(q, 3, 32)));
        int sum = q;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            sum += __shfl_xor(sum, mask, 32);
        auto *g_blk = asGlobal(dst_blk);
        if ((lane32 & 3u) == 0u)
        {
            const unsigned packed = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            reinterpret_cast<GlobalPtr<unsigned>>(g_blk->codes)[lane32 >> 2u] = packed;
        }
        if (lane32 == 0u)
        {
            g_blk->scale = scale;
            g_blk->sum = sum;
        }
    }

    /**
     * @brief Decode-once multi-row (`c = 1..MaxC`) exact RN block consumer for ALL 19 codebooks.
     *
     * Decodes each weight sub-group (and grid-LUT lookup) ONCE per block, then accumulates
     * `v_dot4_i32_i8` across all `active_c` grouped rows (`0` extra unpack VGPRs, `active_c`x
     * fewer unpack/LUT instructions, strict 0-ULP bitwise identity with `fastConsumeBlock`).
     */
    template<std::uint8_t CB, unsigned MaxC>
    __device__ __forceinline__ void followerConsumeBlockMultiRow(
        rocm_q8_residual::NativeDecoder &decoder,
        const FastBlockOperand<CB> &op,
        LdsPtr<const FastQ8Block48> q8_lds,
        unsigned blk,
        unsigned blocks_per_row,
        unsigned active_c,
        float (&acc)[MaxC])
    {
        if constexpr (MaxC == 1u)
        {
            fastConsumeBlock<CB>(decoder, op, q8_lds + blk, acc[0]);
            return;
        }
        else
        {
            using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
            if constexpr (Traits::is_dual_scale_asym || Traits::is_iq1_m || CB == 9u || CB == 16u)
            {
#pragma unroll 1
                for (unsigned r = 0u; r < active_c; ++r)
                    fastConsumeBlock<CB>(decoder, op, q8_lds + r * blocks_per_row + blk, acc[r]);
                return;
            }
            std::int32_t dot_lo[MaxC]{};
            std::int32_t dot_hi[MaxC]{};
            const bool has_r1 = (MaxC > 1u) && (active_c > 1u);

            if constexpr (MaxC == 2u)
            {
                // Preload 2x ds_read_b128 per row ONCE (4x fewer LDS reads than ds_read_b32, ZERO branch spaghetti!)
                const auto *a128_0 = reinterpret_cast<LdsPtr<const RawInt4>>((q8_lds + blk)->codes);
                const int4 a0_0 = ldsLoadInt4(a128_0, 0u);
                const int4 a0_1 = ldsLoadInt4(a128_0, 1u);
                const std::int32_t r0[8]{a0_0.x, a0_0.y, a0_0.z, a0_0.w, a0_1.x, a0_1.y, a0_1.z, a0_1.w};
                int4 a1_0{}, a1_1{};
                if (has_r1)
                {
                    const auto *a128_1 = reinterpret_cast<LdsPtr<const RawInt4>>((q8_lds + blocks_per_row + blk)->codes);
                    a1_0 = ldsLoadInt4(a128_1, 0u);
                    a1_1 = ldsLoadInt4(a128_1, 1u);
                }
                const std::int32_t r1[8]{a1_0.x, a1_0.y, a1_0.z, a1_0.w, a1_1.x, a1_1.y, a1_1.z, a1_1.w};

                if constexpr (CB == 19u)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 8u; ++g)
                    {
                        const std::int32_t wg = static_cast<std::int32_t>(op.words[g]);
                        dot_lo[0] = rocm_integer_contract::signedDot4(r0[g], wg, dot_lo[0]);
                        if (has_r1)
                            dot_lo[1] = rocm_integer_contract::signedDot4(r1[g], wg, dot_lo[1]);
                    }
                }
                else if constexpr (Traits::is_nibble_lut)
                {
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                    {
                        std::uint32_t lo = 0u, hi = 0u;
                        decoder.template nibble_lut_decode_word<CB>(op.words[g], lo, hi);
                        dot_lo[0] = rocm_integer_contract::signedDot4(r0[g], static_cast<std::int32_t>(lo), dot_lo[0]);
                        dot_lo[0] = rocm_integer_contract::signedDot4(r0[g + 4u], static_cast<std::int32_t>(hi), dot_lo[0]);
                        if (has_r1)
                        {
                            dot_lo[1] = rocm_integer_contract::signedDot4(r1[g], static_cast<std::int32_t>(lo), dot_lo[1]);
                            dot_lo[1] = rocm_integer_contract::signedDot4(r1[g + 4u], static_cast<std::int32_t>(hi), dot_lo[1]);
                        }
                    }
                }
                else if constexpr (Traits::is_iq3_grid)
                {
                    const std::uint64_t idx_bytes =
                        static_cast<std::uint64_t>(op.words[0]) |
                        (static_cast<std::uint64_t>(op.words[1]) << 32);
                    std::uint32_t signs32 = op.words[2];
                    std::uint32_t qh_byte = 0u;
                    if constexpr (CB == 11u)
                    {
                        qh_byte = op.words[2] & 0xFFu;
                        signs32 = (op.words[2] >> 8) | (op.words[3] << 24);
                    }
                    else
                    {
                        signs32 = rocm_native_metadata::restoreSignParityWord<12u>(signs32);
                    }
#pragma unroll
                    for (unsigned g = 0u; g < 8u; ++g)
                    {
                        int idx = static_cast<int>((idx_bytes >> (g * 8u)) & 0xFFu);
                        if constexpr (CB == 11u)
                            idx |= static_cast<int>((qh_byte >> g) & 1u) << 8;
                        const std::uint32_t grid4 = decoder.template iq3_grid_lookup<CB>(idx);
                        const std::uint8_t nibble = static_cast<std::uint8_t>((signs32 >> (g * 4u)) & 0x0Fu);
                        const std::int32_t wg = static_cast<std::int32_t>(decoder.iq_apply_signs_4(grid4, nibble));
                        dot_lo[0] = rocm_integer_contract::signedDot4(r0[g], wg, dot_lo[0]);
                        if (has_r1)
                            dot_lo[1] = rocm_integer_contract::signedDot4(r1[g], wg, dot_lo[1]);
                    }
                }
                else if constexpr (Traits::is_iq2_grid)
                {
                    std::uint32_t qh_byte = 0u;
                    std::uint32_t signs32 = op.words[1];
                    if constexpr (CB != 15u)
                    {
                        qh_byte = op.words[1] & 0xFFu;
                        signs32 = (op.words[1] >> 8) | (op.words[2] << 24);
                    }
                    signs32 = rocm_native_metadata::restoreSignParityWord<CB>(signs32);
#pragma unroll
                    for (unsigned l = 0u; l < 4u; ++l)
                    {
                        int idx = static_cast<int>((op.words[0] >> (l * 8u)) & 0xFFu);
                        if constexpr (CB == 13u)
                            idx |= static_cast<int>((qh_byte >> (2u * l)) & 0x3u) << 8;
                        else if constexpr (CB == 14u)
                            idx |= static_cast<int>((qh_byte >> l) & 0x1u) << 8;
                        const std::uint64_t grid8 = decoder.template iq2_grid_lookup<CB>(idx);
                        const std::uint8_t signs = static_cast<std::uint8_t>((signs32 >> (l * 8u)) & 0xFFu);
                        const std::int32_t w0 = static_cast<std::int32_t>(
                            decoder.iq_apply_signs_4(static_cast<std::uint32_t>(grid8), static_cast<std::uint8_t>(signs & 0x0Fu)));
                        const std::int32_t w1 = static_cast<std::int32_t>(
                            decoder.iq_apply_signs_4(static_cast<std::uint32_t>(grid8 >> 32), static_cast<std::uint8_t>(signs >> 4)));
                        if constexpr (Traits::is_dual_scale)
                        {
                            if (l < 2u)
                            {
                                dot_lo[0] = rocm_integer_contract::signedDot4(r0[l * 2u], w0, dot_lo[0]);
                                dot_lo[0] = rocm_integer_contract::signedDot4(r0[l * 2u + 1u], w1, dot_lo[0]);
                                if (has_r1)
                                {
                                    dot_lo[1] = rocm_integer_contract::signedDot4(r1[l * 2u], w0, dot_lo[1]);
                                    dot_lo[1] = rocm_integer_contract::signedDot4(r1[l * 2u + 1u], w1, dot_lo[1]);
                                }
                            }
                            else
                            {
                                dot_hi[0] = rocm_integer_contract::signedDot4(r0[l * 2u], w0, dot_hi[0]);
                                dot_hi[0] = rocm_integer_contract::signedDot4(r0[l * 2u + 1u], w1, dot_hi[0]);
                                if (has_r1)
                                {
                                    dot_hi[1] = rocm_integer_contract::signedDot4(r1[l * 2u], w0, dot_hi[1]);
                                    dot_hi[1] = rocm_integer_contract::signedDot4(r1[l * 2u + 1u], w1, dot_hi[1]);
                                }
                            }
                        }
                        else
                        {
                            dot_lo[0] = rocm_integer_contract::signedDot4(r0[l * 2u], w0, dot_lo[0]);
                            dot_lo[0] = rocm_integer_contract::signedDot4(r0[l * 2u + 1u], w1, dot_lo[0]);
                            if (has_r1)
                            {
                                dot_lo[1] = rocm_integer_contract::signedDot4(r1[l * 2u], w0, dot_lo[1]);
                                dot_lo[1] = rocm_integer_contract::signedDot4(r1[l * 2u + 1u], w1, dot_lo[1]);
                            }
                        }
                    }
                }
                else if constexpr (CB == 5u || CB == 0u || CB == 6u || CB == 7u || CB == 8u)
                {
                    const auto unpack_q6k_hi2 = [](std::uint32_t qh_byte) -> std::uint32_t {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        std::uint32_t m0, m1;
                        asm("v_mul_u32_u24 %0, %1, %2" : "=v"(m0) : "s"(0x00010010u), "v"(qh_byte));
                        asm("v_mul_u32_u24 %0, %1, %2" : "=v"(m1) : "s"(0x00400400u), "v"(qh_byte));
                        return (m0 & 0x00300030u) | (m1 & 0x30003000u);
#else
                        return ((qh_byte & 0x03u) << 4) | ((qh_byte & 0x0Cu) << 10) |
                               ((qh_byte & 0x30u) << 16) | ((qh_byte & 0xC0u) << 22);
#endif
                    };
#pragma unroll
                    for (unsigned g = 0u; g < 4u; ++g)
                    {
                        const std::uint32_t raw = op.words[g];
                        std::int32_t lo = 0, hi = 0;
                        if constexpr (CB == 5u)
                        {
                            lo = static_cast<std::int32_t>(raw & 0x0F0F0F0Fu);
                            hi = static_cast<std::int32_t>((raw >> 4) & 0x0F0F0F0Fu);
                        }
                        else if constexpr (CB == 0u)
                        {
                            lo = static_cast<std::int32_t>(decoder.__vsub4(raw & 0x0F0F0F0Fu, 0x08080808u));
                            hi = static_cast<std::int32_t>(decoder.__vsub4((raw >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                        }
                        else if constexpr (CB == 6u || CB == 7u)
                        {
                            const std::uint32_t qh_bits = op.words[4];
                            const std::uint32_t hb_lo = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u)) & 0xFu);
                            const std::uint32_t hb_hi = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u + 16u)) & 0xFu);
                            std::uint32_t lo_u = (raw & 0x0F0F0F0Fu) | hb_lo;
                            std::uint32_t hi_u = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                            if constexpr (CB == 6u)
                            {
                                lo_u = decoder.centered_sub_16(lo_u);
                                hi_u = decoder.centered_sub_16(hi_u);
                            }
                            lo = static_cast<std::int32_t>(lo_u);
                            hi = static_cast<std::int32_t>(hi_u);
                        }
                        else
                        {
                            const std::uint32_t lo_u = (raw & 0x0F0F0F0Fu) | unpack_q6k_hi2((op.words[4] >> (g * 8u)) & 0xFFu);
                            const std::uint32_t hi_u = ((raw >> 4) & 0x0F0F0F0Fu) | unpack_q6k_hi2((op.words[5] >> (g * 8u)) & 0xFFu);
                            lo = static_cast<std::int32_t>((lo_u + 0x60606060u) ^ 0x80808080u);
                            hi = static_cast<std::int32_t>((hi_u + 0x60606060u) ^ 0x80808080u);
                        }
                        dot_lo[0] = rocm_integer_contract::signedDot4(r0[g], lo, dot_lo[0]);
                        if constexpr (CB == 8u)
                            dot_hi[0] = rocm_integer_contract::signedDot4(r0[g + 4u], hi, dot_hi[0]);
                        else
                            dot_lo[0] = rocm_integer_contract::signedDot4(r0[g + 4u], hi, dot_lo[0]);
                        if (has_r1)
                        {
                            dot_lo[1] = rocm_integer_contract::signedDot4(r1[g], lo, dot_lo[1]);
                            if constexpr (CB == 8u)
                                dot_hi[1] = rocm_integer_contract::signedDot4(r1[g + 4u], hi, dot_hi[1]);
                            else
                                dot_lo[1] = rocm_integer_contract::signedDot4(r1[g + 4u], hi, dot_lo[1]);
                        }
                    }
                }
                else if constexpr (CB == kNativeQuantisedQ2_0Codebook)
                {
#pragma unroll
                    for (unsigned w = 0u; w < 2u; ++w)
                    {
                        const std::uint32_t word = op.words[w];
#pragma unroll
                        for (unsigned b = 0u; b < 4u; ++b)
                        {
                            const std::uint32_t bv = (word >> (b * 8u)) & 0xFFu;
                            const std::uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6) | ((bv & 0x30u) << 12) | ((bv & 0xC0u) << 18);
                            const std::int32_t q = static_cast<std::int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
                            dot_lo[0] = rocm_integer_contract::signedDot4(r0[w * 4u + b], q, dot_lo[0]);
                            if (has_r1)
                                dot_lo[1] = rocm_integer_contract::signedDot4(r1[w * 4u + b], q, dot_lo[1]);
                        }
                    }
                }
            }
            const std::uint16_t prim = op.primary();
            const std::uint16_t sec = op.secondary();
            auto fin_row = [&](unsigned r_idx, std::int32_t dlo, std::int32_t dhi, float &a_out) {
                auto q8_blk = q8_lds + r_idx * blocks_per_row + blk;
                float act_scale = 0.0f;
                std::int32_t act_sum = 0;
                if constexpr (Traits::is_asymmetric)
                {
                    const uint2 meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
                    act_scale = __builtin_bit_cast(float, meta.x);
                    act_sum = static_cast<std::int32_t>(meta.y);
                }
                else
                {
                    act_scale = q8_blk->scale;
                }
                const float contrib = decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
                    dlo, dhi, act_scale, prim, sec, 0u, act_sum, 0, 0, 0u, 0, 0, 0, 0);
                a_out = rocm_native_quantised_accumulate_rn(a_out, contrib);
            };
            fin_row(0u, dot_lo[0], dot_hi[0], acc[0]);
            if constexpr (MaxC > 1u)
            {
                if (has_r1)
                    fin_row(1u, dot_lo[1], dot_hi[1], acc[1]);
            }
        }
    }

    /**
     * @brief Continuous 2-in-flight `slc` L2-bypass exact multi-partition streamer.
     *
     * Keeps `b + 1` prefetched EVEN ACROSS partition boundaries `p -> p + 1` so HBM2
     * pipelines never drain between 2-block Down or 5-block Gate/Up partitions.
     * When `StoreToLds` is false, folds exact left-to-right `p = p_first..p_last-1` in registers;
     * when `StoreToLds` is true (`MaxC == 1`), writes each partition's exact `pacc` to
     * `part_lds[p * lds_stride + lds_col]` for 1-barrier exact ascending fold.
     */
    template<std::uint8_t CB, unsigned MaxC, bool TwoInFlight = true, bool MultiplyOne = false, bool StoreToLds = false>
    __device__ __forceinline__ void followerStreamPartitionsSlc(
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint8_t *payload,
        const std::uint16_t *scales,
        const std::uint16_t *mins,
        const std::uint32_t *emins,
        std::uint8_t metadata_layout,
        unsigned col,
        unsigned N,
        unsigned p_first,
        unsigned p_last,
        unsigned part_width,
        unsigned total_blocks,
        unsigned total_parts,
        LdsPtr<const FastQ8Block48> q8_lds,
        unsigned blocks_per_row,
        unsigned active_c,
        float (&acc)[MaxC],
        LdsPtr<float> part_lds = {},
        unsigned lds_stride = 0u,
        unsigned lds_col = 0u)
    {
        const unsigned b_start = p_first * part_width;
        const unsigned b_end = min(total_blocks, p_last * part_width);
        if (b_start >= b_end)
            return;

        float pacc[MaxC]{};
        unsigned cur_p = p_first;
        unsigned next_p_end = min(b_end, (cur_p + 1u) * part_width);

        auto flush_partition = [&]() {
            if constexpr (StoreToLds)
            {
                if constexpr (MaxC == 1u)
                {
                    const float v = MultiplyOne ? device_fp32_contract::multiply(pacc[0], 1.0f) : pacc[0];
                    part_lds[cur_p * lds_stride + lds_col] = v;
                    pacc[0] = 0.0f;
                }
                else
                {
                    const unsigned rel_p = cur_p - p_first;
                    const float v0 = MultiplyOne ? device_fp32_contract::multiply(pacc[0], 1.0f) : pacc[0];
                    part_lds[rel_p * lds_stride + lds_col] = v0;
                    pacc[0] = 0.0f;
                    if (active_c > 1u)
                    {
                        const float v1 = MultiplyOne ? device_fp32_contract::multiply(pacc[1], 1.0f) : pacc[1];
                        part_lds[(8u + rel_p) * lds_stride + lds_col] = v1;
                        pacc[1] = 0.0f;
                    }
                }
            }
            else
            {
                const float v0 = MultiplyOne ? device_fp32_contract::multiply(pacc[0], 1.0f) : pacc[0];
                acc[0] = (MultiplyOne && total_parts == 1u)
                    ? v0
                    : rocm_native_quantised_accumulate_rn(acc[0], v0);
                pacc[0] = 0.0f;
                if constexpr (MaxC > 1u)
                {
                    if (active_c > 1u)
                    {
                        const float v1 = MultiplyOne ? device_fp32_contract::multiply(pacc[1], 1.0f) : pacc[1];
                        acc[1] = (MultiplyOne && total_parts == 1u)
                            ? v1
                            : rocm_native_quantised_accumulate_rn(acc[1], v1);
                        pacc[1] = 0.0f;
                    }
                }
            }
            ++cur_p;
            next_p_end = min(b_end, (cur_p + 1u) * part_width);
        };

        if constexpr (!TwoInFlight)
        {
#pragma unroll 1
            for (unsigned b = b_start; b < b_end; ++b)
            {
                const auto cur = fastPreloadBlockPtr<CB, false, true>(
                    payload, scales, mins, emins, metadata_layout, b, col, N, 0u);
                followerConsumeBlockMultiRow<CB, MaxC>(decoder, cur, q8_lds, b, blocks_per_row, active_c, pacc);
                if (b + 1u == next_p_end)
                    flush_partition();
            }
            return;
        }
        auto cur = fastPreloadBlockPtr<CB, false, true>(
            payload, scales, mins, emins, metadata_layout, b_start, col, N, 0u);
        const unsigned b_last_inner = b_end - 1u;
#pragma unroll 1
        for (unsigned b = b_start; b < b_last_inner; ++b)
        {
            const auto nxt = fastPreloadBlockPtr<CB, false, true>(
                payload, scales, mins, emins, metadata_layout, b + 1u, col, N, 0u);
            followerConsumeBlockMultiRow<CB, MaxC>(decoder, cur, q8_lds, b, blocks_per_row, active_c, pacc);
            if (b + 1u == next_p_end)
                flush_partition();
            cur = nxt;
        }
        followerConsumeBlockMultiRow<CB, MaxC>(decoder, cur, q8_lds, b_last_inner, blocks_per_row, active_c, pacc);
        if (b_end == next_p_end)
            flush_partition();
    }

    /** @brief Runtime all-19-codebook `slc` multi-partition streamer for the explicit compat path. */
    template<unsigned MaxC, bool MultiplyOne = false, bool StoreToLds = false>
    __device__ __forceinline__ void followerStreamPartitionsDynamicSlc(
        std::uint8_t cb,
        rocm_q8_residual::NativeDecoder &decoder,
        const std::uint8_t *payload,
        const std::uint16_t *scales,
        const std::uint16_t *mins,
        const std::uint32_t *emins,
        std::uint8_t metadata_layout,
        unsigned col,
        unsigned N,
        unsigned p_first,
        unsigned p_last,
        unsigned part_width,
        unsigned total_blocks,
        unsigned total_parts,
        LdsPtr<const FastQ8Block48> q8_lds,
        unsigned blocks_per_row,
        unsigned active_c,
        float (&acc)[MaxC],
        LdsPtr<float> part_lds = {},
        unsigned lds_stride = 0u,
        unsigned lds_col = 0u)
    {
        switch (cb)
        {
        case 0u:  followerStreamPartitionsSlc<0u,  MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 4u:  followerStreamPartitionsSlc<4u,  MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 5u:  followerStreamPartitionsSlc<5u,  MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 6u:  followerStreamPartitionsSlc<6u,  MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 7u:  followerStreamPartitionsSlc<7u,  MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 8u:  followerStreamPartitionsSlc<8u,  MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 9u:  followerStreamPartitionsSlc<9u,  MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 10u: followerStreamPartitionsSlc<10u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 11u: followerStreamPartitionsSlc<11u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 12u: followerStreamPartitionsSlc<12u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 13u: followerStreamPartitionsSlc<13u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 14u: followerStreamPartitionsSlc<14u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 15u: followerStreamPartitionsSlc<15u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 16u: followerStreamPartitionsSlc<16u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 17u: followerStreamPartitionsSlc<17u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case 19u: followerStreamPartitionsSlc<19u, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case kNativeQuantisedIQ4XSSourceScaleCodebook:
            followerStreamPartitionsSlc<kNativeQuantisedIQ4XSSourceScaleCodebook, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case kNativeQuantisedMXFP4Codebook:
            followerStreamPartitionsSlc<kNativeQuantisedMXFP4Codebook, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        case kNativeQuantisedQ2_0Codebook:
            followerStreamPartitionsSlc<kNativeQuantisedQ2_0Codebook, MaxC, false, MultiplyOne, StoreToLds>(decoder, payload, scales, mins, emins, metadata_layout, col, N, p_first, p_last, part_width, total_blocks, total_parts, q8_lds, blocks_per_row, active_c, acc, part_lds, lds_stride, lds_col); break;
        default:
            __builtin_trap();
        }
    }


    /** @brief Compact static LDS held by each CTA during grouped follower execution. */
    struct alignas(16) MappedFollowerGroupedStaticLds
    {
        std::uint32_t live_rows;
        std::uint32_t live_entries;
        std::uint32_t local_live_count;
        std::uint32_t expert_count;
        std::uint32_t use_prefill_wire;
        std::uint32_t num_groups;
        std::uint32_t work_item;
        std::uint32_t pad0;
        const native_runtime_abi::DeviceMoEExpertDescriptorView *experts_table;
        const std::uint8_t *local_compute_mask;
        std::uint64_t *hist_sel;
        std::uint64_t *hist_loc;
        std::int32_t cur_entries[4];
        std::int32_t cur_rows[4];
        std::int32_t cur_slots[4];
        float cur_weights[4];
    };
    static_assert(sizeof(MappedFollowerGroupedStaticLds) <= 512u);

    /** @brief Transient Phase-0 LDS staging for multi-row PCIe descriptor + route metadata burst. */
    struct alignas(16) GroupedPhase0BurstLds
    {
        static constexpr unsigned kDescWords = sizeof(MoEOverlayActivationPayloadDescriptor) / sizeof(std::uint64_t);
        std::uint64_t desc_words[kDescWords];
        std::uint64_t dispatch_timeline;
        std::int32_t row_ids[kMaxMappedFollowerSmallGroupedRows];
        std::int32_t entry_offsets[kMaxMappedFollowerSmallGroupedRows + 1];
        std::int32_t expert_ids[kMaxMappedFollowerSmallGroupedEntries];
        float route_weights[kMaxMappedFollowerSmallGroupedEntries];
        std::int32_t original_slots[kMaxMappedFollowerSmallGroupedEntries];
        std::int32_t compact_slots[kMaxMappedFollowerSmallGroupedEntries];
        std::uint8_t is_local_flag[kMaxMappedFollowerSmallGroupedEntries];
        moe_activation_packet_device::Q8DispatchWireScratch q8_wire_scratch;
    };

    /** @brief Phase-local kernarg field loader for arg 0 (MappedFollowerMoEGroupedArgs). */
#define LLAMINAR_GFOLLOWER_FIELD(Field) \
    phaseKernargField<MappedFollowerMoEGroupedArgs, decltype(MappedFollowerMoEGroupedArgs::Field), \
        offsetof(MappedFollowerMoEGroupedArgs, Field)>()

    /** @brief Protocol-exact multi-row dispatch validation consuming the parallel LDS PCIe burst. */
    __device__ __forceinline__ void groupedFollowerValidateDispatchFromBurst(
        const MoEOverlayActivationDispatchConsumeLaunch &launch,
        LdsPtr<const GroupedPhase0BurstLds> burst,
        MappedFollowerGroupedHeader *global_hdr) noexcept
    {
        *launch.active_row_count_device = 0;
        auto *control = const_cast<MoEOverlayActivationEpochControl *>(launch.control);
        constexpr auto endpoint = MoEOverlayActivationEndpoint::Follower;
        constexpr auto operation = MoEOverlayActivationOperation::ConsumeDispatch;
        if (!followerGrantActive(control, launch.grant, launch.stage_ordinal, launch.physical_rows))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::InvalidControl,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::int32_t expected_previous =
            launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
        if (launch.grant->last_consumed_stage != expected_previous)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::OutOfOrder,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(launch.stage_ordinal));
        const std::uint32_t bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
        std::uint64_t dispatch_timeline = burst->dispatch_timeline;
        if (dispatch_timeline < timeline)
        {
            dispatch_timeline =
                moe_activation_packet_device::acquireGrantedDispatchPublication(control, bank, timeline);
        }
        if (dispatch_timeline == kMoEOverlayActivationAbortTimeline)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PeerAborted,
                launch.stage_ordinal, launch.model_layer_index, dispatch_timeline);
            return;
        }
        std::uint64_t desc_tmp[GroupedPhase0BurstLds::kDescWords];
#pragma unroll
        for (unsigned w = 0u; w < GroupedPhase0BurstLds::kDescWords; ++w)
            desc_tmp[w] = burst->desc_words[w];
        MoEOverlayActivationPayloadDescriptor descriptor{};
        __builtin_memcpy(&descriptor, desc_tmp, sizeof(descriptor));

        bool valid = dispatch_timeline == timeline &&
                     moe_activation_packet_device::validDescriptor(
                         descriptor, *launch.grant, launch.stage_ordinal, launch.model_layer_index, timeline) &&
                     descriptor.live_rows <= static_cast<std::uint64_t>(launch.physical_rows) &&
                     descriptor.live_rows <= launch.packet.row_capacity &&
                     descriptor.live_rows <= static_cast<std::uint64_t>(kMaxMappedFollowerSmallGroupedRows) &&
                     descriptor.live_entries <= launch.packet.entry_capacity &&
                     descriptor.live_entries <= static_cast<std::uint64_t>(kMaxMappedFollowerSmallGroupedEntries) &&
                     descriptor.live_entries <= descriptor.live_rows * static_cast<std::uint64_t>(launch.packet.top_k) &&
                     descriptor.payload_bytes == moeOverlayDispatchPayloadBytes(
                         descriptor.live_rows, descriptor.live_entries,
                         static_cast<std::uint32_t>(launch.packet.d_model));
        std::int32_t prior_row = -1;
        std::int32_t prior_offset = 0;
        if (valid && burst->entry_offsets[0] != 0)
            valid = false;
        if (valid)
        {
            asGlobal(global_hdr)->entry_offsets[0] = 0;
#pragma unroll 1
            for (std::uint64_t row = 0u; row < descriptor.live_rows; ++row)
            {
                const std::int32_t row_id = burst->row_ids[row];
                const std::int32_t begin = burst->entry_offsets[row];
                const std::int32_t end = burst->entry_offsets[row + 1u];
                if (row_id <= prior_row || row_id < 0 || row_id >= launch.physical_rows ||
                    begin != prior_offset || end <= begin || end - begin > launch.packet.top_k ||
                    end > static_cast<std::int32_t>(descriptor.live_entries))
                {
                    valid = false;
                    break;
                }
                asGlobal(global_hdr)->row_ids[row] = row_id;
                asGlobal(global_hdr)->entry_offsets[row + 1u] = end;
                std::int32_t prior_original_slot = row_id * launch.packet.top_k - 1;
#pragma unroll 1
                for (std::int32_t entry = begin; entry < end; ++entry)
                {
                    const std::int32_t original_slot = burst->original_slots[entry];
                    const std::int32_t compact_slot = burst->compact_slots[entry];
                    const std::int32_t expected_compact_slot =
                        static_cast<std::int32_t>(row) * launch.packet.top_k + (entry - begin);
                    const std::int32_t original_row = original_slot >= 0 ? original_slot / launch.packet.top_k : -1;
                    const std::int32_t original_route = original_slot >= 0 ? original_slot % launch.packet.top_k : -1;
                    if (burst->expert_ids[entry] < 0 ||
                        !isfinite(burst->route_weights[entry]) ||
                        original_row != row_id || original_route < 0 || original_route >= launch.packet.top_k ||
                        original_slot <= prior_original_slot || compact_slot != expected_compact_slot)
                    {
                        valid = false;
                        break;
                    }
                    asGlobal(global_hdr)->entry_row[entry] = static_cast<std::int32_t>(row);
                    prior_original_slot = original_slot;
                }
                if (!valid)
                    break;
                prior_row = row_id;
                prior_offset = end;
            }
        }
        if (valid && prior_offset != static_cast<std::int32_t>(descriptor.live_entries))
            valid = false;
        if (!valid)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                launch.stage_ordinal, launch.model_layer_index, dispatch_timeline);
            return;
        }
        *launch.active_row_count_device = static_cast<std::int32_t>(descriptor.live_rows);
        launch.grant->live_rows = static_cast<std::uint32_t>(descriptor.live_rows);
        launch.grant->live_entries = static_cast<std::uint32_t>(descriptor.live_entries);
        launch.grant->single_row_id = descriptor.live_rows == 1u ? burst->row_ids[0] : -1;
        if (descriptor.live_rows > 0u && descriptor.live_entries > 0u)
        {
            moe_activation_packet_device::publishSuccess(
                control, launch.grant, endpoint, operation, launch.stage_ordinal, launch.model_layer_index,
                timeline, /*consumed=*/true, /*published=*/false);
        }
        else
        {
            launch.grant->last_consumed_stage = static_cast<std::int32_t>(launch.stage_ordinal);
        }
    }

    /** @brief Protocol-exact multi-row return metadata pack supporting both FP32Canonical and FixedPoint32Adaptive16. */
    __device__ __forceinline__ void groupedFollowerPackReturnMetadataGranted(
        const MoEOverlayActivationReturnPackLaunch &launch) noexcept
    {
        auto *control = launch.control;
        constexpr auto endpoint = MoEOverlayActivationEndpoint::Follower;
        constexpr auto operation = MoEOverlayActivationOperation::PublishReturn;
        if (!followerGrantActive(control, launch.grant, launch.stage_ordinal, launch.physical_rows))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::InvalidControl,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::int32_t expected_previous =
            launch.stage_ordinal == 0u ? -1 : static_cast<std::int32_t>(launch.stage_ordinal - 1u);
        if (launch.grant->last_consumed_stage != static_cast<std::int32_t>(launch.stage_ordinal) ||
            launch.grant->last_published_stage != expected_previous)
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::OutOfOrder,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const std::uint64_t timeline = moeOverlayActivationLeasedTimelineValue(
            moeOverlayActivationBufferVisit(launch.stage_ordinal));
        const std::uint32_t bank = moeOverlayActivationBufferIndex(launch.stage_ordinal);
        if (timeline == 0u ||
            launch.grant->live_entries > launch.returned.route_slot_capacity ||
            launch.grant->live_entries > launch.grant->live_rows * static_cast<std::uint64_t>(launch.dispatch.top_k))
        {
            followerPublishFailureGranted(
                control, launch.grant, operation, MoEOverlayActivationStatusCode::PayloadMismatch,
                launch.stage_ordinal, launch.model_layer_index, 0u);
            return;
        }
        const bool fixed_point_wire = moe_activation_packet_device::usePrefillFixedPointWire(
            launch.prefill_wire_policy, launch.grant->graph_role);
        const MoEOverlayActivationPayloadDescriptor descriptor{
            .digest = launch.grant->digest,
            .timeline = timeline,
            .placement_epoch = launch.grant->placement_epoch,
            .live_rows = launch.grant->live_rows,
            .live_entries = launch.grant->live_entries,
            .payload_bytes = moeOverlayReturnPayloadBytesWithPolicy(
                launch.grant->live_rows,
                launch.grant->live_entries,
                static_cast<std::uint32_t>(launch.returned.d_model),
                fixed_point_wire),
            .stage_ordinal = launch.stage_ordinal,
            .model_layer_index = launch.model_layer_index,
        };
        control->buffers[bank].return_descriptor = descriptor;
        moe_activation_packet_device::publishSuccess(
            control, launch.grant, endpoint, operation, launch.stage_ordinal, launch.model_layer_index,
            timeline, /*consumed=*/true, /*published=*/true,
            descriptor.payload_bytes, descriptor.live_rows, descriptor.live_entries);
    }

    /** @brief Acquire validated complete-expert execution bank and histogram pointers for Block 0. */
    __device__ __forceinline__ void groupedFollowerAcquireBankMetadata(
        MappedFollowerGroupedStaticLds &scratch,
        MappedFollowerGroupedHeader *global_hdr,
        DeviceMoELayerRuntimeView *runtime,
        unsigned expected_experts)
    {
        if (__builtin_expect(!runtime, 0))
            __builtin_trap();
        const auto *rt = asGlobal(runtime);
        const std::uint32_t active_bank = rt->active_bank;
        const std::uint32_t active_epoch = rt->active_epoch;
        const std::uint32_t rt_experts = rt->expert_count;
        const std::uint32_t llep_transient = rt->current_batch_llep_transient_bank_active;
        const auto *ticket = rt->overlay_epoch_ticket;
        const auto *overlay_banks = rt->overlay_placement_banks;
        auto *hist_banks = rt->runtime_histogram_banks;
        const std::uint32_t *hist_active = rt->runtime_histogram_active_bank;

        if (__builtin_expect(active_epoch == 0u || rt_experts != expected_experts || llep_transient != 0u, 0))
            __builtin_trap();

        std::uint32_t bank_idx = active_bank;
        const DeviceMoEPlacementBankView *banks_ptr = overlay_banks ? overlay_banks : runtime->banks;
        std::uint64_t expected_bank_epoch = 0u;
        if (ticket)
        {
            const auto *gt = asGlobal(ticket);
            const std::uint64_t t_epoch = gt->epoch;
            const std::uint64_t t_selector = gt->selector;
            const std::uint32_t t_bank = static_cast<std::uint32_t>(t_selector & 1u);
            const std::uint64_t t_gen = t_selector >> 1u;
            if (__builtin_expect(t_epoch == 0u || t_gen == 0u || t_bank > 1u || !banks_ptr, 0))
                __builtin_trap();
            bank_idx = t_bank;
            expected_bank_epoch = t_epoch;
        }
        else if (__builtin_expect(bank_idx > 1u || !banks_ptr, 0))
        {
            __builtin_trap();
        }

        const auto *bank_g = asGlobal(banks_ptr + bank_idx);
        const std::uint32_t bank_epoch = bank_g->epoch;
        const std::uint32_t bank_experts = bank_g->expert_count;
        if (__builtin_expect(
                bank_experts != expected_experts ||
                    (expected_bank_epoch != 0u && std::uint64_t(bank_epoch) != expected_bank_epoch),
                0))
        {
            __builtin_trap();
        }

        std::uint64_t *h_sel = runtime->decode_histogram;
        std::uint64_t *h_loc = runtime->decode_local_histogram;
        if (hist_banks || hist_active)
        {
            if (__builtin_expect(!hist_banks || !hist_active, 0))
                __builtin_trap();
            const std::uint32_t state = *asGlobal(hist_active);
            if (__builtin_expect(!llaminar2::moe_runtime_abi::validHistogramWriterState(state), 0))
                __builtin_trap();
            if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u)
            {
                h_sel = nullptr;
                h_loc = nullptr;
            }
            else
            {
                auto &writer = asGlobal(hist_banks)[state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                h_sel = writer.selected[0];
                h_loc = writer.local[0];
            }
        }

        const auto *experts_table = bank_g->experts;
        const auto *local_mask = bank_g->local_compute_mask;
        auto *gh = asGlobal(global_hdr);
        gh->experts_table = experts_table;
        gh->local_compute_mask = local_mask;
        gh->expert_count = bank_experts;
        scratch.experts_table = experts_table;
        scratch.local_compute_mask = local_mask;
        scratch.expert_count = bank_experts;
        scratch.hist_sel = h_sel;
        scratch.hist_loc = h_loc;
    }

    /**
     * @brief One-kernel 256-thread (3 CTA/CU) resident ROCm mapped-overlay grouped follower body.
     *
     * Executes Block-0 acquire/validate/expert-group -> ALL-CTA parallel PCIe hidden read & Q8 ->
     * dynamic work-stealing expert-grouped (c <= 4) 32-col 2-in-flight `slc` Gate/Up + fused
     * register SwiGLU->FastQ8Block48 -> dynamic work-stealing expert-grouped (c <= 4) 64-col
     * 2-in-flight `slc` exact-partition Down (direct-to-mapped or adaptive fixed-point fold) ->
     * return metadata & timeline release -> dynamic service telemetry.
     */
    template<std::uint8_t GateCB, std::uint8_t DownCB, bool AllowExpanded = false, std::uint8_t UpCB = GateCB>
    __device__ __forceinline__ void fastMappedFollowerMoEGroupedBody(
        MappedFollowerMoEGroupedArgs &args,
        unsigned dynamic_bytes,
        NativeEmbeddingIQTables &iq_tables,
        MappedFollowerGroupedStaticLds &scratch,
        unsigned char *dynamic_storage)
    {
        {
            FastWeightedGridBarrier entry_grid{LLAMINAR_GFOLLOWER_FIELD(barrier_state)};
            entry_grid.validateEntry();
        }

        // =====================================================================
        // Phase 0a (Block 0, 256 thr): Acquire + Metadata PCIe Burst + Validate + Parallel Filter + Group
        // =====================================================================
        if (blockIdx.x == 0u)
        {
            const unsigned tid = threadIdx.x;
            const unsigned wave = waveUniform(tid >> 6);
            const unsigned lane = lane64();
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned blocks = H >> 5;
            const unsigned hidden_row_q8_bytes =
                ((blocks * static_cast<unsigned>(sizeof(FastQ8Block48))) + 63u) & ~63u;
            auto burst_lds = asLds<GroupedPhase0BurstLds>(dynamic_storage + hidden_row_q8_bytes);

            if (tid == 0u)
            {
                std::uint64_t observed = 0u;
                while (true)
                {
                    observed = __hip_atomic_load(
                        args.dispatch_acquire.signal,
                        __ATOMIC_RELAXED,
                        __HIP_MEMORY_SCOPE_SYSTEM);
                    if (observed >= args.dispatch_acquire.value)
                        break;
                    __builtin_amdgcn_s_sleep(1u);
                }
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
                burst_lds->dispatch_timeline = observed;
            }
            workgroupJoin<WorkgroupJoinMemory::GlobalAndLDS>();

            // Parallel PCIe metadata burst across all 4 waves (256 threads).
            {
                const auto &pkt = args.dispatch_packet.packet;
                const unsigned row_cap = waveUniform(min(static_cast<unsigned>(kMaxMappedFollowerSmallGroupedRows),
                                                         static_cast<unsigned>(pkt.row_capacity)));
                const unsigned entry_cap = waveUniform(min(static_cast<unsigned>(kMaxMappedFollowerSmallGroupedEntries),
                                                           static_cast<unsigned>(pkt.entry_capacity)));
                if (wave == 0u)
                {
                    if (lane < GroupedPhase0BurstLds::kDescWords)
                    {
                        const std::uint32_t bank = moeOverlayActivationBufferIndex(args.dispatch_packet.stage_ordinal);
                        const auto *desc_src = reinterpret_cast<const std::uint64_t *>(
                            &args.dispatch_packet.control->buffers[bank].dispatch_descriptor);
                        burst_lds->desc_words[lane] = moe_activation_packet_device::loadPeerPublished(desc_src + lane);
                    }
                    else if (lane >= 16u && lane < 16u + row_cap)
                    {
                        const unsigned r = lane - 16u;
                        burst_lds->row_ids[r] = moe_activation_packet_device::loadPeerPublished(pkt.row_ids + r);
                    }
                    else if (lane >= 32u && lane < 32u + row_cap + 1u)
                    {
                        const unsigned r = lane - 32u;
                        burst_lds->entry_offsets[r] = moe_activation_packet_device::loadPeerPublished(pkt.entry_offsets + r);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                constexpr unsigned kLiveRowsWord =
                    offsetof(MoEOverlayActivationPayloadDescriptor, live_rows) / sizeof(std::uint64_t);
                constexpr unsigned kLiveEntriesWord =
                    offsetof(MoEOverlayActivationPayloadDescriptor, live_entries) / sizeof(std::uint64_t);
                const std::uint64_t peek_live_rows = burst_lds->desc_words[kLiveRowsWord];
                const std::uint64_t peek_live_entries = burst_lds->desc_words[kLiveEntriesWord];
                if (waveUniform(peek_live_rows > 0u && peek_live_entries > 0u))
                {
                    const unsigned live_cap = waveUniform(min(entry_cap, static_cast<unsigned>(peek_live_entries)));
                    if (wave == 0u)
                    {
                        for (unsigned idx = lane; idx < live_cap; idx += 64u)
                            burst_lds->expert_ids[idx] = moe_activation_packet_device::loadPeerPublished(pkt.expert_ids + idx);
                    }
                    else if (wave == 1u)
                    {
                        for (unsigned idx = lane; idx < live_cap; idx += 64u)
                            burst_lds->route_weights[idx] = moe_activation_packet_device::loadPeerPublished(pkt.route_weights + idx);
                    }
                    else if (wave == 2u)
                    {
                        for (unsigned idx = lane; idx < live_cap; idx += 64u)
                            burst_lds->original_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.original_route_slots + idx);
                    }
                    else
                    {
                        for (unsigned idx = lane; idx < live_cap; idx += 64u)
                            burst_lds->compact_slots[idx] = moe_activation_packet_device::loadPeerPublished(pkt.compact_route_slots + idx);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }

            // Thread 0 validates dispatch protocol + acquires bank pointers.
            if (tid == 0u)
            {
                auto *gh = LLAMINAR_GFOLLOWER_FIELD(scratch_header);
                groupedFollowerValidateDispatchFromBurst(args.dispatch_packet, burst_lds, gh);
                const auto *grant = args.dispatch_packet.grant;
                const bool valid_active =
                    grant &&
                    grant->state == static_cast<std::uint32_t>(MoEOverlayActivationEndpointState::Active) &&
                    grant->code == static_cast<std::uint32_t>(MoEOverlayActivationStatusCode::Success) &&
                    grant->live_rows > 0u &&
                    grant->live_entries > 0u;
                if (!valid_active)
                {
                    groupedFollowerPackReturnMetadataGranted(args.return_packet);
                    __threadfence_system();
                    moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);
                    auto *sample = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_sample);
                    if (sample && sample->magic != kDeviceMoEOverlayServiceTelemetryMagic)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                    }
                    scratch.live_rows = 0u;
                    scratch.live_entries = 0u;
                    scratch.local_live_count = 0u;
                    scratch.num_groups = 0u;
                    scratch.use_prefill_wire = 0u;
                    asGlobal(gh)->live_rows = 0u;
                    asGlobal(gh)->live_entries = 0u;
                    asGlobal(gh)->local_live_count = 0u;
                    asGlobal(gh)->num_groups = 0u;
                    asGlobal(gh)->use_prefill_wire = 0u;
                }
                else
                {
                    auto *sample = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_sample);
                    if (sample)
                    {
                        sample->magic = kDeviceMoEOverlayServiceTelemetryMagic;
                        sample->version = kDeviceMoEOverlayServiceTelemetryVersion;
                        sample->begin_tick = static_cast<std::uint64_t>(wall_clock64());
                        sample->armed = 1u;
                    }
                    const unsigned lr = static_cast<unsigned>(grant->live_rows);
                    const unsigned le = static_cast<unsigned>(grant->live_entries);
                    const unsigned use_wire = moe_activation_packet_device::usePrefillFixedPointWire(
                        args.dispatch_packet.prefill_wire_policy, grant->graph_role) ? 1u : 0u;
                    scratch.live_rows = lr;
                    scratch.live_entries = le;
                    scratch.use_prefill_wire = use_wire;
                    asGlobal(gh)->live_rows = lr;
                    asGlobal(gh)->live_entries = le;
                    asGlobal(gh)->use_prefill_wire = use_wire;
                    groupedFollowerAcquireBankMetadata(
                        scratch,
                        gh,
                        reinterpret_cast<DeviceMoELayerRuntimeView *>(LLAMINAR_GFOLLOWER_FIELD(runtime)),
                        static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(experts)));
                }
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

            const unsigned le = waveUniform(scratch.live_entries);
            if (le > 0u)
            {
                auto *gh = asGlobal(waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header)));
                const unsigned bank_experts = waveUniform(scratch.expert_count);
                const std::uint8_t *local_mask = waveUniform(scratch.local_compute_mask);
                const bool obs_hist = waveUniform(LLAMINAR_GFOLLOWER_FIELD(observe_histogram) != 0u);
                std::uint64_t *h_sel = waveUniform(scratch.hist_sel);
                std::uint64_t *h_loc = waveUniform(scratch.hist_loc);

                // Parallel local-ownership filter + histogram update across all 256 threads!
                for (unsigned idx = tid; idx < le; idx += 256u)
                {
                    const int eid = burst_lds->expert_ids[idx];
                    const bool is_local = (eid >= 0 && static_cast<unsigned>(eid) < bank_experts &&
                                           globalWeight<std::uint8_t>(local_mask + eid) != 0u);
                    burst_lds->is_local_flag[idx] = is_local ? 1u : 0u;
                    gh->experts[idx] = is_local ? eid : -1;
                    gh->weights[idx] = burst_lds->route_weights[idx];
                    gh->original_slots[idx] = burst_lds->original_slots[idx];
                    if (is_local && obs_hist)
                    {
                        if (h_sel)
                            __hip_atomic_fetch_add(
                                asGlobal(reinterpret_cast<unsigned long long *>(h_sel + eid)),
                                1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        if (h_loc)
                            __hip_atomic_fetch_add(
                                asGlobal(reinterpret_cast<unsigned long long *>(h_loc + eid)),
                                1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                // Thread 0 packs local entries into same-expert groups of size <= max_group_c (<= 2),
                // emitting full c==2 pairs FIRST and c==1 singletons LAST to eliminate tail stragglers!
                if (tid == 0u)
                {
                    const unsigned max_c = max(1u, min(2u, static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(max_group_c))));
                    unsigned num_groups = 0u;
                    unsigned pos = 0u;
                    if (max_c == 2u)
                    {
#pragma unroll 1
                        for (unsigned i = 0u; i < le; ++i)
                        {
                            if (burst_lds->is_local_flag[i] == 0u)
                                continue;
                            const int eid = burst_lds->expert_ids[i];
                            unsigned partner = le;
#pragma unroll 1
                            for (unsigned j = i + 1u; j < le; ++j)
                            {
                                if (burst_lds->is_local_flag[j] != 0u && burst_lds->expert_ids[j] == eid)
                                {
                                    partner = j;
                                    break;
                                }
                            }
                            if (partner < le)
                            {
                                burst_lds->is_local_flag[i] = 0u;
                                burst_lds->is_local_flag[partner] = 0u;
                                gh->group_expert[num_groups] = eid;
                                gh->group_begin[num_groups] = static_cast<std::uint16_t>(pos);
                                gh->group_cnt[num_groups] = 2u;
                                gh->grouped_entry_idx[pos++] = static_cast<std::uint16_t>(i);
                                gh->grouped_entry_idx[pos++] = static_cast<std::uint16_t>(partner);
                                ++num_groups;
                            }
                        }
                    }
#pragma unroll 1
                    for (unsigned i = 0u; i < le; ++i)
                    {
                        if (burst_lds->is_local_flag[i] == 0u)
                            continue;
                        burst_lds->is_local_flag[i] = 0u;
                        gh->group_expert[num_groups] = burst_lds->expert_ids[i];
                        gh->group_begin[num_groups] = static_cast<std::uint16_t>(pos);
                        gh->group_cnt[num_groups] = 1u;
                        gh->grouped_entry_idx[pos++] = static_cast<std::uint16_t>(i);
                        ++num_groups;
                    }
                    gh->local_live_count = pos;
                    gh->num_groups = num_groups;
                    gh->next_gu_tile = 0u;
                    gh->next_dn_tile = 0u;
                }
            }
        }

        // Barrier 0: Block 0 published header + expert groups (or empty return!).
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<0>();

        // Broadcast compact header fields into every CTA's static LDS.
        {
            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            if (threadIdx.x == 0u)
            {
                scratch.live_rows = globalWeight<std::uint32_t>(&gh->live_rows);
                scratch.live_entries = globalWeight<std::uint32_t>(&gh->live_entries);
                scratch.local_live_count = globalWeight<std::uint32_t>(&gh->local_live_count);
                scratch.expert_count = globalWeight<std::uint32_t>(&gh->expert_count);
                scratch.use_prefill_wire = globalWeight<std::uint32_t>(&gh->use_prefill_wire);
                scratch.num_groups = globalWeight<std::uint32_t>(&gh->num_groups);
                scratch.experts_table = globalWeight<const DeviceMoEExpertDescriptorView *>(&gh->experts_table);
                scratch.local_compute_mask = globalWeight<const std::uint8_t *>(&gh->local_compute_mask);
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }

        if (waveUniform(scratch.live_entries) == 0u)
            return;

        // =====================================================================
        // Phase 0b (ALL CTAs in parallel): Parallel PCIe Hidden Read + Per-Row Q8 Quantize
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned blocks = H >> 5;
            const unsigned lr = waveUniform(scratch.live_rows);
            const unsigned use_wire = waveUniform(scratch.use_prefill_wire);
            const unsigned hidden_row_q8_bytes =
                ((blocks * static_cast<unsigned>(sizeof(FastQ8Block48))) + 63u) & ~63u;
            const unsigned q8_int4s = (blocks * static_cast<unsigned>(sizeof(FastQ8Block48))) >> 4;
            auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
            auto *q8_out_bytes = asGlobal(reinterpret_cast<std::uint8_t *>(
                waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8))));
            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            const bool shared_rows = waveUniform(
                args.dispatch_packet.hidden_payload_layout ==
                MoEOverlayActivationHiddenPayloadLayout::SharedPhysicalRows);
            const float *pkt_hidden = waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, float *,
                    offsetof(MappedFollowerMoEGroupedArgs, dispatch_packet) +
                    offsetof(MoEOverlayActivationDispatchConsumeLaunch, packet) +
                    offsetof(MoEOverlayMappedDispatchDeviceView, hidden_rows_fp32)>());
            float *local_hidden_base = waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, float *,
                    offsetof(MappedFollowerMoEGroupedArgs, dispatch_packet) +
                    offsetof(MoEOverlayActivationDispatchConsumeLaunch, hidden_rows_fp32)>());
            const unsigned quads = H >> 2;

            for (unsigned r = bid; r < lr; r += gdim)
            {
                const unsigned payload_row = shared_rows
                    ? waveUniform(static_cast<unsigned>(globalWeight<std::int32_t>(&gh->row_ids[r])))
                    : r;
                const float *src_row = pkt_hidden + std::size_t(payload_row) * H;
                float *local_row = local_hidden_base ? (local_hidden_base + std::size_t(r) * H) : nullptr;
                if (__builtin_expect(use_wire != 0u && local_row != nullptr &&
                        (((reinterpret_cast<std::uintptr_t>(src_row) |
                           reinterpret_cast<std::uintptr_t>(local_row)) & 15u) == 0u), 0))
                {
                    auto *wire_scratch = reinterpret_cast<moe_activation_packet_device::Q8DispatchWireScratch *>(
                        dynamic_storage + hidden_row_q8_bytes);
                    moe_activation_packet_device::unpackRowExactQ8WireToFP32(
                        src_row, local_row, H, *wire_scratch);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const auto *tmp4 = reinterpret_cast<const float4 *>(local_row);
                    for (unsigned quad = tid; quad < quads; quad += 256u)
                        fastQuantizeFourLds(globalWeight<float4>(tmp4 + quad), quad, q8_lds);
                }
                else
                {
                    const auto *row_hidden4 = reinterpret_cast<const float4 *>(src_row);
                    for (unsigned quad = tid; quad < quads; quad += 256u)
                    {
                        const float4 val = moe_activation_packet_device::loadPeerPublishedFloat4(row_hidden4 + quad);
                        fastQuantizeFourLds(val, quad, q8_lds);
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                auto *dst_q8 = reinterpret_cast<GlobalPtr<RawInt4>>(q8_out_bytes + std::size_t(r) * hidden_row_q8_bytes);
                auto src_q8 = asLds<const RawInt4>(q8_lds);
                for (unsigned i = tid; i < q8_int4s; i += 256u)
                    dst_q8[i] = src_q8[i];
                if (r + gdim < lr)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }

        // Barrier 1: All live_rows FastQ8Block48 hidden rows visible in L2.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<1>();

        // =====================================================================
        // Phase 1 (ALL CTAs, 256 thr = 4 waves, 3 CTAs/CU = 162 CTAs = 12 waves/CU):
        // Wave 0/1 = Gate lower/upper K-halves (64 consecutive cols!), Wave 2/3 = Up lower/upper K-halves!
        // ZERO intra-wave divergence (100% SIMD, wave-uniform SRD & K-range), 1 single s_barrier/tile, 0-ULP!
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned wave = waveUniform(tid >> 6); // 0=Gate_lo, 1=Gate_hi, 2=Up_lo, 3=Up_hi
            const unsigned role = waveUniform(wave >> 1u);
            const unsigned k_half = waveUniform(wave & 1u);
            const unsigned lane = lane64();
            const unsigned lane32 = lane & 31u;
            const unsigned sub_tile = lane >> 5u;
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(routed_columns)));
            const unsigned blocks = H >> 5;
            const unsigned f_blocks = F >> 5;
            const unsigned claims_per_group = waveUniform((f_blocks + 1u) >> 1u);
            const unsigned num_groups = waveUniform(scratch.num_groups);
            const unsigned max_c = waveUniform(max(1u, min(2u, static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(max_group_c)))));

            if (num_groups > 0u)
            {
                const unsigned hidden_q8_bytes = blocks * static_cast<unsigned>(sizeof(FastQ8Block48));
                const unsigned hidden_row_q8_bytes = (hidden_q8_bytes + 63u) & ~63u;
                const unsigned q8_row_int4s = hidden_q8_bytes >> 4;
                auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
                // LDS partition exchange (64 consecutive cols per claim):
                //   [0 .. 8*max_c*64): Gate upper half p=[mid..active) for r=0..max_c-1
                //   [8*max_c*64 .. 16*max_c*64): Up upper half p=[mid..active) for r=0..max_c-1
                //   [16*max_c*64 .. 17*max_c*64): Up lower-half left-to-right S0 for r=0..max_c-1
                auto part_base_lds = asLds<float>(dynamic_storage + max_c * hidden_q8_bytes);
                auto gate_upper_lds = part_base_lds;
                auto up_upper_lds = part_base_lds + (8u * max_c * 64u);
                auto up_s0_lds = part_base_lds + (16u * max_c * 64u);

                rocm_q8_residual::NativeDecoder decoder(iq_tables);
                const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
                const auto *q8_in_bytes = reinterpret_cast<const std::uint8_t *>(
                    waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_hidden_q8)));
                auto *act_q8_out = reinterpret_cast<FastQ8Block48 *>(
                    waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials)));
                auto *next_gu = &LLAMINAR_GFOLLOWER_FIELD(scratch_header)->next_gu_tile;
                const DeviceMoEExpertDescriptorView *experts_table = waveUniform(scratch.experts_table);
                const std::uint8_t *local_mask = waveUniform(scratch.local_compute_mask);
                const unsigned policy_parts = waveUniform(
                    phaseKernargField<MappedFollowerMoEGroupedArgs, unsigned,
                        offsetof(MappedFollowerMoEGroupedArgs, routed_gate_policy) +
                        offsetof(ResidentMoEPartitionPolicy, maximum)>());
                const std::uint32_t exec_mask = waveUniform(LLAMINAR_GFOLLOWER_FIELD(gate_execution_mask));

                // 64 cols (2 f_blocks) per claim -> 10 claims/group -> 130 on f7 (1 wave!), 200 on f15!
                const unsigned total_claims = num_groups * claims_per_group;
                constexpr bool kDynamicGate = (GateCB == kFastDynamicCodebook);
                constexpr bool kSplitGateUp = (UpCB != GateCB);
                constexpr bool kTwoFlight = !kDynamicGate && !AllowExpanded && !kSplitGateUp && (GateCB != 10u) && (UpCB != 10u);

                unsigned cached_g = ~0u;
                unsigned active_c = 0u;
                FastGateUpDescPair pair{};

#pragma unroll 1
                while (true)
                {
                    if (tid == 0u)
                        scratch.work_item = atomicAdd(next_gu, 1u);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const unsigned claim_id = waveUniform(scratch.work_item);
                    if (claim_id >= total_claims)
                        break;

                    const unsigned g = waveUniform(claim_id / claims_per_group);
                    const unsigned f_tile0 = waveUniform((claim_id - g * claims_per_group) * 2u);
                    if (g != cached_g)
                    {
                        const int expert = waveUniform(globalWeight<std::int32_t>(&gh->group_expert[g]));
                        const unsigned g_begin = waveUniform(static_cast<unsigned>(globalWeight<std::uint16_t>(&gh->group_begin[g])));
                        active_c = waveUniform(static_cast<unsigned>(globalWeight<std::uint8_t>(&gh->group_cnt[g])));
                        if (tid < active_c)
                        {
                            const unsigned e_idx = static_cast<unsigned>(globalWeight<std::uint16_t>(&gh->grouped_entry_idx[g_begin + tid]));
                            scratch.cur_entries[tid] = static_cast<std::int32_t>(e_idx);
                            scratch.cur_rows[tid] = globalWeight<std::int32_t>(&gh->entry_row[e_idx]);
                        }
                        pair = followerGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                            experts_table, local_mask, static_cast<unsigned>(expert), policy_parts, exec_mask, H);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        for (unsigned r = 0u; r < active_c; ++r)
                        {
                            const unsigned row_idx = waveUniform(static_cast<unsigned>(scratch.cur_rows[r]));
                            const auto *src_i4 = reinterpret_cast<const int4 *>(
                                q8_in_bytes + std::size_t(row_idx) * hidden_row_q8_bytes);
                            auto dst_i4 = asLds<RawInt4>(q8_lds + r * blocks);
                            for (unsigned i = tid; i < q8_row_int4s; i += 256u)
                                ldsStoreInt4(dst_i4, i, globalWeight<int4>(src_i4 + i));
                        }
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        cached_g = g;
                    }

                    const FastPhaseProjection &g_rec = pair.gate;
                    const FastPhaseProjection &u_rec = pair.up;
                    const bool g_ready = waveUniform(g_rec.ready);
                    const bool u_ready = waveUniform(u_rec.ready);
                    const unsigned g_parts = waveUniform(g_rec.parts);
                    const unsigned u_parts = waveUniform(u_rec.parts);
                    const unsigned g_width = waveUniform(g_rec.partition_blocks);
                    const unsigned u_width = waveUniform(u_rec.partition_blocks);
                    const std::uint8_t g_cb = waveUniform(g_rec.codebook);
                    const std::uint8_t u_cb = waveUniform(u_rec.codebook);
                    if constexpr (!AllowExpanded && !kDynamicGate)
                    {
                        if (__builtin_expect(!pair.local_native || !g_ready || !u_ready ||
                                             g_parts != u_parts || g_width != u_width ||
                                             (kSplitGateUp
                                                  ? !((g_cb == GateCB && u_cb == UpCB) || (g_cb == UpCB && u_cb == GateCB))
                                                  : (g_cb != GateCB || u_cb != GateCB)),
                                             0))
                            __builtin_trap();
                    }

                    const unsigned col = f_tile0 * 32u + lane;
                    const bool col_valid = col < F;
                    const FastPhaseProjection &rec = (role == 0u) ? g_rec : u_rec;
                    const bool r_ready = (role == 0u) ? g_ready : u_ready;
                    const unsigned r_parts = (role == 0u) ? g_parts : u_parts;
                    const unsigned r_width = (role == 0u) ? g_width : u_width;
                    const std::uint8_t r_cb = (role == 0u) ? g_cb : u_cb;
                    const unsigned active_parts = (r_width > 0u)
                        ? min(r_parts, (blocks + r_width - 1u) / r_width)
                        : 0u;
                    const unsigned mid_p = (active_parts + 1u) >> 1u;
                    auto role_upper_lds = (role == 0u) ? gate_upper_lds : up_upper_lds;

                    float acc[2]{0.0f, 0.0f};
                    if (pair.local_native && r_ready && active_parts > 0u && col_valid)
                    {
                        if (k_half == 0u)
                        {
                            if constexpr (kDynamicGate)
                            {
                                followerStreamPartitionsDynamicSlc<2u, false, false>(
                                    r_cb, decoder, rec.payload, rec.scales, rec.mins, rec.emins,
                                    rec.metadata_layout, col, F, 0u, mid_p, r_width, blocks, r_parts,
                                    q8_lds, blocks, active_c, acc);
                            }
                            else if (__builtin_expect(r_cb == GateCB, 1))
                            {
                                followerStreamPartitionsSlc<GateCB, 2u, kTwoFlight, false, false>(
                                    decoder, rec.payload, rec.scales, rec.mins, rec.emins,
                                    rec.metadata_layout, col, F, 0u, mid_p, r_width, blocks, r_parts,
                                    q8_lds, blocks, active_c, acc);
                            }
                            else if constexpr (kSplitGateUp)
                            {
                                if (__builtin_expect(r_cb == UpCB, 1))
                                    followerStreamPartitionsSlc<UpCB, 2u, kTwoFlight, false, false>(
                                        decoder, rec.payload, rec.scales, rec.mins, rec.emins,
                                        rec.metadata_layout, col, F, 0u, mid_p, r_width, blocks, r_parts,
                                        q8_lds, blocks, active_c, acc);
                                else
                                    __builtin_trap();
                            }
                            else
                            {
                                __builtin_trap();
                            }
                            if (role == 1u)
                            {
                                up_s0_lds[lane] = acc[0];
                                if (active_c > 1u)
                                    up_s0_lds[64u + lane] = acc[1];
                            }
                        }
                        else if (mid_p < active_parts)
                        {
                            if constexpr (kDynamicGate)
                            {
                                followerStreamPartitionsDynamicSlc<2u, false, true>(
                                    r_cb, decoder, rec.payload, rec.scales, rec.mins, rec.emins,
                                    rec.metadata_layout, col, F, mid_p, active_parts, r_width, blocks, r_parts,
                                    q8_lds, blocks, active_c, acc, role_upper_lds, 64u, lane);
                            }
                            else if (__builtin_expect(r_cb == GateCB, 1))
                            {
                                followerStreamPartitionsSlc<GateCB, 2u, kTwoFlight, false, true>(
                                    decoder, rec.payload, rec.scales, rec.mins, rec.emins,
                                    rec.metadata_layout, col, F, mid_p, active_parts, r_width, blocks, r_parts,
                                    q8_lds, blocks, active_c, acc, role_upper_lds, 64u, lane);
                            }
                            else if constexpr (kSplitGateUp)
                            {
                                if (__builtin_expect(r_cb == UpCB, 1))
                                    followerStreamPartitionsSlc<UpCB, 2u, kTwoFlight, false, true>(
                                        decoder, rec.payload, rec.scales, rec.mins, rec.emins,
                                        rec.metadata_layout, col, F, mid_p, active_parts, r_width, blocks, r_parts,
                                        q8_lds, blocks, active_c, acc, role_upper_lds, 64u, lane);
                                else
                                    __builtin_trap();
                            }
                            else
                            {
                                __builtin_trap();
                            }
                        }
                    }
                    else if (role == 1u && k_half == 0u)
                    {
                        up_s0_lds[lane] = 0.0f;
                        if (active_c > 1u)
                            up_s0_lds[64u + lane] = 0.0f;
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                    // 1 single s_barrier done -> Wave 0 folds 64 cols (2 f_blocks in parallel!) strictly left-to-right!
                    if (wave == 0u)
                    {
                        const unsigned f_tile_out = f_tile0 + sub_tile;
                        if (f_tile_out < f_blocks)
                        {
                            const unsigned g_act = (pair.local_native && g_ready && g_width > 0u)
                                ? min(g_parts, (blocks + g_width - 1u) / g_width) : 0u;
                            const unsigned g_mid = (g_act + 1u) >> 1u;
                            const unsigned g_hi_cnt = (g_act > g_mid) ? (g_act - g_mid) : 0u;
                            const unsigned u_act = (pair.local_native && u_ready && u_width > 0u)
                                ? min(u_parts, (blocks + u_width - 1u) / u_width) : 0u;
                            const unsigned u_mid = (u_act + 1u) >> 1u;
                            const unsigned u_hi_cnt = (u_act > u_mid) ? (u_act - u_mid) : 0u;

                            auto finish_row = [&](unsigned r_idx, float g_val) {
                                float u_val = up_s0_lds[r_idx * 64u + lane];
                                const unsigned row_base = r_idx * 8u;
#pragma unroll 1
                                for (unsigned k = 0u; k < g_hi_cnt; ++k)
                                    g_val = rocm_native_quantised_accumulate_rn(g_val, gate_upper_lds[(row_base + k) * 64u + lane]);
                                if (g_act < g_parts && pair.local_native && g_ready)
                                    g_val = rocm_native_quantised_accumulate_rn(g_val, 0.0f);
#pragma unroll 1
                                for (unsigned k = 0u; k < u_hi_cnt; ++k)
                                    u_val = rocm_native_quantised_accumulate_rn(u_val, up_upper_lds[(row_base + k) * 64u + lane]);
                                if (u_act < u_parts && pair.local_native && u_ready)
                                    u_val = rocm_native_quantised_accumulate_rn(u_val, 0.0f);
                                const float sw = decode_equivalent::swigluValue(g_val, u_val);
                                const unsigned e_idx = static_cast<unsigned>(scratch.cur_entries[r_idx]);
                                followerQuantize32WaveToGlobal(
                                    sw, lane32, act_q8_out + std::size_t(e_idx) * f_blocks + f_tile_out);
                            };
                            finish_row(0u, acc[0]);
                            if (active_c > 1u)
                                finish_row(1u, acc[1]);
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }

        // Barrier 2: All local_live_count * (F / 32) FastQ8Block48 activations visible in L2.
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<2>();

        // =====================================================================
        // Phase 2 (ALL CTAs, 256 thr = 4 waves, 3 CTAs/CU = 162 CTAs = 12 waves/CU):
        // 4 Independent 64-Col Waves (256 cols/claim, 10 claims/group, ZERO intra-tile barriers!)
        // =====================================================================
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned wave = waveUniform(tid >> 6);
            const unsigned lane = lane64();
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(routed_columns)));
            const unsigned le = waveUniform(scratch.live_entries);
            const unsigned local_cnt = waveUniform(scratch.local_live_count);
            const unsigned num_groups = waveUniform(scratch.num_groups);
            const unsigned use_wire_now = waveUniform(scratch.use_prefill_wire);
            const unsigned max_c = waveUniform(max(1u, min(2u, static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(max_group_c)))));
            const unsigned u_blocks = waveUniform(F >> 5);
            const unsigned num_h_tiles = waveUniform((H + 63u) >> 6u);

            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            auto *mapped_out = asGlobal(waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, float *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                    offsetof(MoEOverlayMappedReturnDeviceView, canonical_route_contributions_fp32)>()));
            auto *local_out = asGlobal(waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, float *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, local_canonical_route_contributions_fp32)>()));
            const unsigned slot_cap = waveUniform(static_cast<unsigned>(
                phaseKernargField<MappedFollowerMoEGroupedArgs, std::size_t,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                    offsetof(MoEOverlayMappedReturnDeviceView, route_slot_capacity)>()));
            float *dst_base = (use_wire_now != 0u) ? local_out : mapped_out;
            const bool dst_aligned =
                waveUniform((reinterpret_cast<std::uintptr_t>(dst_base) & 15u) == 0u);

            if (num_groups > 0u)
            {
                rocm_q8_residual::NativeDecoder decoder(iq_tables);
                const DeviceMoEExpertDescriptorView *experts_table = waveUniform(scratch.experts_table);
                const unsigned down_policy_parts = waveUniform(
                    phaseKernargField<MappedFollowerMoEGroupedArgs, unsigned,
                        offsetof(MappedFollowerMoEGroupedArgs, routed_down_policy) +
                        offsetof(ResidentMoEPartitionPolicy, maximum)>());
                const std::uint32_t down_exec_mask = waveUniform(LLAMINAR_GFOLLOWER_FIELD(down_execution_mask));
                const auto *act_q8_in = reinterpret_cast<const FastQ8Block48 *>(
                    waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_gate_partials)));
                auto *next_dn = &LLAMINAR_GFOLLOWER_FIELD(scratch_header)->next_dn_tile;

                const unsigned act_q8_row_bytes = ((u_blocks * static_cast<unsigned>(sizeof(FastQ8Block48))) + 15u) & ~15u;
                const unsigned act_q8_row_int4s = (u_blocks * static_cast<unsigned>(sizeof(FastQ8Block48))) >> 4;
                auto act_q8_lds = asLds<FastQ8Block48>(dynamic_storage);
                auto wave_stage = asLds<float>(dynamic_storage + max_c * act_q8_row_bytes) + wave * 64u;

                // 4 waves = 4 independent 64-col tiles (256 cols) per claim -> 10 claims/group!
                const unsigned claims_per_group = waveUniform((num_h_tiles + 3u) >> 2u);
                const unsigned total_claims = num_groups * claims_per_group;
                constexpr bool kDynamicDown = (DownCB == kFastDynamicCodebook);
                constexpr bool kTwoFlightDn = !kDynamicDown && !AllowExpanded && (DownCB != 10u);

                unsigned cached_g = ~0u;
                unsigned active_c = 0u;
                FastPhaseProjection rec{};
                bool valid_ready = false;

#pragma unroll 1
                while (true)
                {
                    if (tid == 0u)
                        scratch.work_item = atomicAdd(next_dn, 1u);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    const unsigned claim_id = waveUniform(scratch.work_item);
                    if (claim_id >= total_claims)
                        break;

                    const unsigned g = waveUniform(claim_id / claims_per_group);
                    const unsigned h_tile = (claim_id - g * claims_per_group) * 4u + wave;
                    if (g != cached_g)
                    {
                        const int expert = waveUniform(globalWeight<std::int32_t>(&gh->group_expert[g]));
                        const unsigned g_begin = waveUniform(static_cast<unsigned>(globalWeight<std::uint16_t>(&gh->group_begin[g])));
                        active_c = waveUniform(static_cast<unsigned>(globalWeight<std::uint8_t>(&gh->group_cnt[g])));
                        if (tid < active_c)
                        {
                            const unsigned e_idx = static_cast<unsigned>(globalWeight<std::uint16_t>(&gh->grouped_entry_idx[g_begin + tid]));
                            scratch.cur_entries[tid] = static_cast<std::int32_t>(e_idx);
                            scratch.cur_slots[tid] = globalWeight<std::int32_t>(&gh->original_slots[e_idx]);
                            scratch.cur_weights[tid] = globalWeight<float>(&gh->weights[e_idx]);
                        }
                        rec = makeFastProjectionDesc(
                            &experts_table[static_cast<unsigned>(expert)].down,
                            down_policy_parts, down_exec_mask, F);
                        valid_ready = waveUniform(rec.ready);
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

                        if (valid_ready)
                        {
                            for (unsigned r = 0u; r < active_c; ++r)
                            {
                                const unsigned e_idx = waveUniform(static_cast<unsigned>(scratch.cur_entries[r]));
                                const auto *src_i4 = reinterpret_cast<const int4 *>(
                                    act_q8_in + std::size_t(e_idx) * u_blocks);
                                auto dst_i4 = asLds<RawInt4>(act_q8_lds + r * u_blocks);
                                for (unsigned i = tid; i < act_q8_row_int4s; i += 256u)
                                    ldsStoreInt4(dst_i4, i, globalWeight<int4>(src_i4 + i));
                            }
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                        cached_g = g;
                    }

                    if (h_tile < num_h_tiles)
                    {
                        const std::uint8_t cb = waveUniform(rec.codebook);
                        const unsigned u_parts = waveUniform(rec.parts);
                        const unsigned u_width = waveUniform(rec.partition_blocks);
                        const std::uint8_t *pay = waveUniform(rec.payload);
                        const std::uint16_t *sc = waveUniform(rec.scales);
                        const std::uint16_t *mn = waveUniform(rec.mins);
                        const std::uint32_t *em = waveUniform(rec.emins);
                        const std::uint8_t lay = waveUniform(rec.metadata_layout);

                        const unsigned first = h_tile * 64u;
                        const unsigned count = waveUniform(min(64u, H - first));
                        const unsigned n = first + lane;
                        const bool use_vec4_store =
                            waveUniform(dst_aligned && count == 64u && ((first & 3u) == 0u) && ((H & 3u) == 0u));
                        const unsigned active_parts = (u_width > 0u)
                            ? min(u_parts, (u_blocks + u_width - 1u) / u_width)
                            : 0u;

                        float raw[2]{0.0f, 0.0f};
                        if (valid_ready && lane < count && active_parts > 0u)
                        {
                            if constexpr (kDynamicDown)
                            {
                                followerStreamPartitionsDynamicSlc<2u, true, false>(
                                    cb, decoder, pay, sc, mn, em, lay, n, H,
                                    0u, active_parts, u_width, u_blocks, u_parts,
                                    act_q8_lds, u_blocks, active_c, raw);
                            }
                            else if (__builtin_expect(cb == DownCB, 1))
                            {
                                followerStreamPartitionsSlc<DownCB, 2u, kTwoFlightDn, true, false>(
                                    decoder, pay, sc, mn, em, lay, n, H,
                                    0u, active_parts, u_width, u_blocks, u_parts,
                                    act_q8_lds, u_blocks, active_c, raw);
                            }
                            else
                            {
                                __builtin_trap();
                            }
                            if (active_parts < u_parts)
                            {
                                const float z = device_fp32_contract::multiply(0.0f, 1.0f);
                                raw[0] = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(raw[0], z);
                                if (active_c > 1u)
                                    raw[1] = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(raw[1], z);
                            }
                        }

                        // Wave-local staging & nontemporal vec4 PCIe store (compile-time unrolled r, ZERO s_barrier!)
                        auto store_row = [&](unsigned r_idx, float rv) {
                            const int orig_slot = waveUniform(scratch.cur_slots[r_idx]);
                            const std::size_t dst_slot_idx = (use_wire_now != 0u)
                                ? static_cast<std::size_t>(waveUniform(scratch.cur_entries[r_idx]))
                                : static_cast<std::size_t>(orig_slot);
                            const bool valid_slot = (use_wire_now != 0u) ||
                                waveUniform(orig_slot >= 0 && static_cast<unsigned>(orig_slot) < slot_cap);
                            if (valid_slot)
                            {
                                const float rw = waveUniform(scratch.cur_weights[r_idx]);
                                const float out_val = (valid_ready && lane < count)
                                    ? rocm_native_quantised_weight_route_rn(rw, rv)
                                    : 0.0f;
                                if (use_vec4_store)
                                {
                                    wave_stage[lane] = out_val;
                                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                    if (lane < 16u)
                                    {
                                        auto src4 = reinterpret_cast<LdsPtr<const RawInt4>>(wave_stage);
                                        auto *dst4 = reinterpret_cast<RawInt4 *>(
                                            dst_base + dst_slot_idx * H + first);
                                        if (use_wire_now != 0u)
                                            dst4[lane] = src4[lane];
                                        else
                                            __builtin_nontemporal_store(src4[lane], dst4 + lane);
                                    }
                                    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                }
                                else if (lane < count)
                                {
                                    if (use_wire_now != 0u)
                                        dst_base[dst_slot_idx * H + n] = out_val;
                                    else
                                        __builtin_nontemporal_store(out_val, dst_base + dst_slot_idx * H + n);
                                }
                            }
                        };
                        store_row(0u, raw[0]);
                        if (active_c > 1u)
                            store_row(1u, raw[1]);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }

            // Rare dynamic-RCU evicted non-local slots: zero canonical route slots cleanly.
            if (__builtin_expect(local_cnt < le, 0))
            {
                for (unsigned e = bid; e < le; e += gdim)
                {
                    if (globalWeight<std::int32_t>(&gh->experts[e]) < 0)
                    {
                        const int orig_slot = waveUniform(globalWeight<std::int32_t>(&gh->original_slots[e]));
                        const std::size_t dst_slot_idx = (use_wire_now != 0u)
                            ? static_cast<std::size_t>(e)
                            : static_cast<std::size_t>(orig_slot);
                        const bool valid_slot = (use_wire_now != 0u) ||
                            waveUniform(orig_slot >= 0 && static_cast<unsigned>(orig_slot) < slot_cap);
                        if (valid_slot)
                        {
                            float *dst = dst_base + dst_slot_idx * H;
                            for (unsigned c = tid; c < H; c += 256u)
                            {
                                if (use_wire_now != 0u)
                                    dst[c] = 0.0f;
                                else
                                    __builtin_nontemporal_store(0.0f, dst + c);
                            }
                        }
                    }
                }
            }
        }

        // Barrier 3: Drain all Down stores (direct mapped or local prefill staging).
        FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<3>();

        // =====================================================================
        // Phase 2b (Optional MainPrefill FixedPoint32Adaptive16 fold, skipped on MTP/FP32!)
        // =====================================================================
        if (__builtin_expect(waveUniform(scratch.use_prefill_wire) != 0u, 0))
        {
            const unsigned tid = threadIdx.x;
            const unsigned bid = blockIdx.x;
            const unsigned gdim = gridDim.x;
            const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_GFOLLOWER_FIELD(hidden_columns)));
            const unsigned lr = waveUniform(scratch.live_rows);
            const auto *gh = waveUniform(LLAMINAR_GFOLLOWER_FIELD(scratch_header));
            const auto *local_in = waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, const float *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, local_canonical_route_contributions_fp32)>());
            auto *mapped_out = asGlobal(waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, float *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                    offsetof(MoEOverlayMappedReturnDeviceView, canonical_route_contributions_fp32)>()));
            auto *wide_flags = asGlobal(waveUniform(
                phaseKernargField<MappedFollowerMoEGroupedArgs, std::int32_t *,
                    offsetof(MappedFollowerMoEGroupedArgs, return_packet) +
                    offsetof(MoEOverlayActivationReturnPackLaunch, returned) +
                    offsetof(MoEOverlayMappedReturnDeviceView, row_wide_flags)>()));
            const unsigned chunks = H >> 3;
            const unsigned f4_stride = H >> 2;
            const auto *src4 = reinterpret_cast<const float4 *>(local_in);
            const bool aligned_vec = ((H & 7u) == 0u) &&
                wide_flags != nullptr &&
                (((reinterpret_cast<std::uintptr_t>(local_in) |
                   reinterpret_cast<std::uintptr_t>(mapped_out)) & 15u) == 0u);
            const bool cache_in_lds = aligned_vec && (H * sizeof(std::int32_t) <= dynamic_bytes);
            auto lds_i32 = asLds<std::int32_t>(dynamic_storage);

#pragma unroll 1
            for (unsigned row = bid; row < lr; row += gdim)
            {
                const unsigned e_begin = waveUniform(static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row])));
                const unsigned e_end = waveUniform(static_cast<unsigned>(globalWeight<std::int32_t>(&gh->entry_offsets[row + 1u])));
                if (e_end > e_begin)
                {
                    const unsigned orig0 = waveUniform(static_cast<unsigned>(globalWeight<std::int32_t>(&gh->original_slots[e_begin])));
                    float *dst_slot = mapped_out + std::size_t(orig0) * H;
                    if (aligned_vec)
                    {
                        int local_wide = 0;
                        for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
                        {
                            std::int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
#pragma unroll 1
                            for (unsigned e = e_begin; e < e_end; ++e)
                            {
                                const std::size_t base4 = std::size_t(e) * f4_stride + std::size_t(c_idx) * 2u;
                                const float4 v0 = globalWeight<float4>(src4 + base4);
                                const float4 v1 = globalWeight<float4>(src4 + base4 + 1u);
                                a0 += moe_activation_packet_device::quantizePrefillFixed32(v0.x);
                                a1 += moe_activation_packet_device::quantizePrefillFixed32(v0.y);
                                a2 += moe_activation_packet_device::quantizePrefillFixed32(v0.z);
                                a3 += moe_activation_packet_device::quantizePrefillFixed32(v0.w);
                                a4 += moe_activation_packet_device::quantizePrefillFixed32(v1.x);
                                a5 += moe_activation_packet_device::quantizePrefillFixed32(v1.y);
                                a6 += moe_activation_packet_device::quantizePrefillFixed32(v1.z);
                                a7 += moe_activation_packet_device::quantizePrefillFixed32(v1.w);
                            }
                            if (a0 < -32768 || a0 > 32767 || a1 < -32768 || a1 > 32767 ||
                                a2 < -32768 || a2 > 32767 || a3 < -32768 || a3 > 32767 ||
                                a4 < -32768 || a4 > 32767 || a5 < -32768 || a5 > 32767 ||
                                a6 < -32768 || a6 > 32767 || a7 < -32768 || a7 > 32767)
                                local_wide = 1;
                            if (cache_in_lds)
                            {
                                const unsigned off = c_idx * 8u;
                                lds_i32[off + 0u] = a0; lds_i32[off + 1u] = a1;
                                lds_i32[off + 2u] = a2; lds_i32[off + 3u] = a3;
                                lds_i32[off + 4u] = a4; lds_i32[off + 5u] = a5;
                                lds_i32[off + 6u] = a6; lds_i32[off + 7u] = a7;
                            }
                        }
                        const int any_wide = __syncthreads_or(local_wide);
                        if (tid == 0u)
                            wide_flags[row] = any_wide ? 1 : 0;
                        for (unsigned c_idx = tid; c_idx < chunks; c_idx += 256u)
                        {
                            std::int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
                            if (cache_in_lds)
                            {
                                const unsigned off = c_idx * 8u;
                                a0 = lds_i32[off + 0u]; a1 = lds_i32[off + 1u];
                                a2 = lds_i32[off + 2u]; a3 = lds_i32[off + 3u];
                                a4 = lds_i32[off + 4u]; a5 = lds_i32[off + 5u];
                                a6 = lds_i32[off + 6u]; a7 = lds_i32[off + 7u];
                            }
                            else
                            {
#pragma unroll 1
                                for (unsigned e = e_begin; e < e_end; ++e)
                                {
                                    const std::size_t base4 = std::size_t(e) * f4_stride + std::size_t(c_idx) * 2u;
                                    const float4 v0 = globalWeight<float4>(src4 + base4);
                                    const float4 v1 = globalWeight<float4>(src4 + base4 + 1u);
                                    a0 += moe_activation_packet_device::quantizePrefillFixed32(v0.x);
                                    a1 += moe_activation_packet_device::quantizePrefillFixed32(v0.y);
                                    a2 += moe_activation_packet_device::quantizePrefillFixed32(v0.z);
                                    a3 += moe_activation_packet_device::quantizePrefillFixed32(v0.w);
                                    a4 += moe_activation_packet_device::quantizePrefillFixed32(v1.x);
                                    a5 += moe_activation_packet_device::quantizePrefillFixed32(v1.y);
                                    a6 += moe_activation_packet_device::quantizePrefillFixed32(v1.z);
                                    a7 += moe_activation_packet_device::quantizePrefillFixed32(v1.w);
                                }
                            }
                            if (!any_wide)
                            {
                                using ExtUint4 = std::uint32_t __attribute__((ext_vector_type(4)));
                                const std::uint32_t p0 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a0))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a1)) << 16u);
                                const std::uint32_t p1 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a2))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a3)) << 16u);
                                const std::uint32_t p2 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a4))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a5)) << 16u);
                                const std::uint32_t p3 = (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a6))) |
                                                         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(a7)) << 16u);
                                auto *dst_u4 = reinterpret_cast<ExtUint4 *>(dst_slot);
                                __builtin_nontemporal_store(ExtUint4{p0, p1, p2, p3}, dst_u4 + c_idx);
                            }
                            else
                            {
                                using ExtInt4 = std::int32_t __attribute__((ext_vector_type(4)));
                                auto *dst_i4 = reinterpret_cast<ExtInt4 *>(dst_slot);
                                __builtin_nontemporal_store(ExtInt4{a0, a1, a2, a3}, dst_i4 + c_idx * 2u);
                                __builtin_nontemporal_store(ExtInt4{a4, a5, a6, a7}, dst_i4 + c_idx * 2u + 1u);
                            }
                        }
                    }
                    else
                    {
                        if (tid == 0u && wide_flags)
                            wide_flags[row] = 1;
                        auto *dst_i32 = reinterpret_cast<std::int32_t *>(dst_slot);
                        for (unsigned col = tid; col < H; col += 256u)
                        {
                            std::int32_t sum = 0;
                            for (unsigned e = e_begin; e < e_end; ++e)
                                sum += moe_activation_packet_device::quantizePrefillFixed32(
                                    globalWeight<float>(local_in + std::size_t(e) * H + col));
                            __builtin_nontemporal_store(sum, dst_i32 + col);
                        }
                    }
                }
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
            FastWeightedGridBarrier{LLAMINAR_GFOLLOWER_FIELD(barrier_state)}.sync<4>();
        }

        // =====================================================================
        // Phase 3 (Block 0, Thread 0): Release Return Packet + Record Telemetry
        // =====================================================================
        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            groupedFollowerPackReturnMetadataGranted(args.return_packet);
            __threadfence_system();
            moe_activation_packet_device::storeSystemRelaxed64(args.return_publication);

            auto *layer_tel = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_layer);
            auto *sample = LLAMINAR_GFOLLOWER_FIELD(service_telemetry_sample);
            if (layer_tel && sample &&
                sample->magic == kDeviceMoEOverlayServiceTelemetryMagic &&
                sample->version == kDeviceMoEOverlayServiceTelemetryVersion &&
                sample->armed == 1u)
            {
                sample->armed = 0u;
                std::uint32_t phase = 0u;
                const auto *role_ptr = LLAMINAR_GFOLLOWER_FIELD(service_graph_role);
                if (role_ptr)
                {
                    const std::uint32_t hint = static_cast<std::uint32_t>(
                        moeOverlayServicePhaseHintForGraphRole(*role_ptr));
                    if (hint >= 1u && hint <= kDeviceMoEOverlayServicePhaseCount)
                        phase = hint - 1u;
                }
                const std::uint64_t activations = static_cast<std::uint64_t>(scratch.local_live_count);
                sample->previous_local_activations[phase] += activations;
                const std::uint64_t end_tick = static_cast<std::uint64_t>(wall_clock64());
                const std::uint64_t elapsed_ns = (end_tick > sample->begin_tick)
                    ? followerTicksToNs(end_tick - sample->begin_tick,
                                        LLAMINAR_GFOLLOWER_FIELD(wall_clock_ns_per_tick_q32))
                    : 0u;
                if (activations > 0u && elapsed_ns > 0u)
                {
                    auto &cell = layer_tel[phase];
                    const bool d_ok = followerSaturatingAtomicAdd(&cell.total_nanoseconds, elapsed_ns);
                    const bool a_ok = followerSaturatingAtomicAdd(&cell.activation_count, activations);
                    const bool s_ok = followerSaturatingAtomicAdd(&cell.sample_count, 1u);
                    if (!d_ok || !a_ok || !s_ok)
                        atomicExch(&cell.overflowed, 1u);
                }
                else
                {
                    atomicAdd(reinterpret_cast<unsigned long long *>(&layer_tel[phase].dropped_samples), 1ull);
                }
            }
        }
    }

    /** @brief Specialized 256-thread (4-wave, 3 CTAs/CU = 12 waves/CU on gfx906) resident ROCm grouped mapped-overlay follower megakernel. */
    template<std::uint8_t GateCB, std::uint8_t DownCB, bool AllowExpanded = false, std::uint8_t UpCB = GateCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(256, (AllowExpanded || GateCB != UpCB) ? 2 : 3)
#else
    __global__ __launch_bounds__(256, 2)
#endif
    void fastMappedFollowerMoEGroupedKernel(
        MappedFollowerMoEGroupedArgs args,
        unsigned dynamic_bytes,
        NativeEmbeddingIQTables iq_tables)
    {
        __shared__ MappedFollowerGroupedStaticLds scratch;
        extern __shared__ __align__(16) unsigned char dynamic_storage[];
        fastMappedFollowerMoEGroupedBody<GateCB, DownCB, AllowExpanded, UpCB>(
            args, dynamic_bytes, iq_tables, scratch, dynamic_storage);
    }

} // namespace llaminar2::rocm::mapped_follower_moe_grouped
