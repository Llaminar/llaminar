/**
 * @file ROCmFastDecodeCodebooks.hip.inc
 * @brief High-throughput ROCm codebook decoders, AS3 LDS IQ-grid staging, and
 *        2-in-flight pipelined partition helpers for CompactFastPath M1 decode.
 *
 * Included inside `namespace llaminar2::rocm::fast_full_hc_ffn` in
 * `ROCmFastFullNativeHCFFNBody.hip.inc` to keep each translation unit compact
 * (`<= 6,000` lines) while delivering specialized, 0-ULP bit-exact decode across
 * all 19 NativeQuantised codebooks:
 *   - 6-instruction `v_perm_b32` nibble-LUT unpack for IQ4_NL (4), IQ4_XS (24), MXFP4 (25)
 *   - 3-cycle `v_mul_u32_u24` + `v_perm_b32` + `v_xad_u32` sign negation for non-zero
 *     IQ grids (IQ3_XXS (12), IQ2_S (13))
 *   - Coalesced 1-pass AS3 LDS IQ-grid staging (1-16 KB) eliminating scattered global LUT reads
 *   - Representation-aware superblock-coded metadata decoding reusing in-register payload words
 *     (`superblockCodeInPayload` -> zero duplicate global payload loads for IQ3_XXS/IQ2_XS/IQ2_XXS/IQ1_S)
 *   - Software-pipelined 2-in-flight partition & specialized Phase-2 Shared Gate+Up helpers
 */
#pragma once

/** @brief 6-instruction native `v_perm_b32` unpack for IQ4_NL (4), IQ4_XS (24), and MXFP4 (25). */
template<std::uint8_t CB>
__device__ __forceinline__ void fastDecodeNibbleLutWord(
    std::uint32_t w, std::uint32_t& out_lo, std::uint32_t& out_hi) noexcept
{
    constexpr bool kIsMxfp4 = (CB == kNativeQuantisedMXFP4Codebook);
    constexpr std::uint32_t kLut0 = kIsMxfp4 ? 0x03020100u : 0xbfad9881u;
    constexpr std::uint32_t kLut1 = kIsMxfp4 ? 0x0c080604u : 0xf6eaddcfu;
    constexpr std::uint32_t kLut2 = kIsMxfp4 ? 0xfdfeff00u : 0x26190d01u;
    constexpr std::uint32_t kLut3 = kIsMxfp4 ? 0xf4f8fafcu : 0x71594535u;
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t lo_idx = w & 0x07070707u;
    const std::uint32_t lo_p0 = __builtin_amdgcn_perm(kLut1, kLut0, lo_idx);
    const std::uint32_t lo_p1 = __builtin_amdgcn_perm(kLut3, kLut2, lo_idx);
    const std::uint32_t lo_sel = 0x03020100u | ((w >> 1u) & 0x04040404u);
    out_lo = __builtin_amdgcn_perm(lo_p1, lo_p0, lo_sel);

    const std::uint32_t hi_idx = (w >> 4u) & 0x07070707u;
    const std::uint32_t hi_p0 = __builtin_amdgcn_perm(kLut1, kLut0, hi_idx);
    const std::uint32_t hi_p1 = __builtin_amdgcn_perm(kLut3, kLut2, hi_idx);
    const std::uint32_t hi_sel = 0x03020100u | ((w >> 5u) & 0x04040404u);
    out_hi = __builtin_amdgcn_perm(hi_p1, hi_p0, hi_sel);
#else
    (void)kLut0; (void)kLut1; (void)kLut2; (void)kLut3;
    out_lo = w; out_hi = w;
#endif
}

/**
 * @brief 3-cycle exact packed-byte sign negation for strictly non-zero IQ grid entries
 *        (IQ3_XXS bytes in [4..62], IQ2_S bytes in [8..43]: `(grid4 ^ mask) + bits` never carries).
 */
__device__ __forceinline__ std::uint32_t fastIQApplySigns4NonZero(
    std::uint32_t grid4, std::uint32_t sign_lo4) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    std::uint32_t spread;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(spread) : "s"(0x00204081u), "v"(sign_lo4));
    const std::uint32_t sign_bits = spread & 0x01010101u;
    std::uint32_t sign_mask, out;
    asm("v_perm_b32 %0, 0, %1, %2" : "=v"(sign_mask) : "s"(0x0000FF00u), "v"(sign_bits));
    asm("v_xad_u32 %0, %1, %2, %3" : "=v"(out) : "v"(grid4), "v"(sign_mask), "v"(sign_bits));
    return out;
#else
    const std::uint32_t sign_bits = ((sign_lo4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const std::uint32_t sign_mask = rocm_q8_residual::NativeDecoder::__vsub4(0u, sign_bits);
    return rocm_q8_residual::NativeDecoder::__vsub4(grid4 ^ sign_mask, sign_mask);
#endif
}

/** @brief Exact byte footprint of codebook CB's IQ lookup grid (0 for non-IQ-grid codebooks). */
template<std::uint8_t CB>
__device__ __host__ constexpr unsigned fastIQGridBytes() noexcept
{
    if constexpr (CB == 11u) return 512u * sizeof(std::uint32_t);   // 2048 B (IQ3_S)
    else if constexpr (CB == 12u) return 256u * sizeof(std::uint32_t); // 1024 B (IQ3_XXS)
    else if constexpr (CB == 13u) return 1024u * sizeof(std::uint64_t); // 8192 B (IQ2_S)
    else if constexpr (CB == 14u) return 512u * sizeof(std::uint64_t);  // 4096 B (IQ2_XS)
    else if constexpr (CB == 15u) return 256u * sizeof(std::uint64_t);  // 2048 B (IQ2_XXS)
    else if constexpr (CB == 16u || CB == 17u) return 2048u * sizeof(std::uint64_t); // 16384 B (IQ1_S/M)
    else return 0u;
}

/** @brief Coalesced 1024-thread preload of codebook CB's IQ lookup grid into AS3 LDS. */
template<std::uint8_t CB>
__device__ __forceinline__ void fastStageIQGridToLds(
    const rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<unsigned char> dst_lds,
    unsigned tid)
{
    if constexpr (CB == 11u) {
        if (tid < 512u)
            reinterpret_cast<LdsPtr<std::uint32_t>>(dst_lds)[tid] = globalWeight<std::uint32_t>(decoder.d_iq3s_grid + tid);
    } else if constexpr (CB == 12u) {
        if (tid < 256u)
            reinterpret_cast<LdsPtr<std::uint32_t>>(dst_lds)[tid] = globalWeight<std::uint32_t>(decoder.d_iq3xxs_grid + tid);
    } else if constexpr (CB == 13u) {
        reinterpret_cast<LdsPtr<std::uint64_t>>(dst_lds)[tid] = globalWeight<std::uint64_t>(decoder.d_iq2s_grid + tid);
    } else if constexpr (CB == 14u) {
        if (tid < 512u)
            reinterpret_cast<LdsPtr<std::uint64_t>>(dst_lds)[tid] = globalWeight<std::uint64_t>(decoder.d_iq2xs_grid + tid);
    } else if constexpr (CB == 15u) {
        if (tid < 256u)
            reinterpret_cast<LdsPtr<std::uint64_t>>(dst_lds)[tid] = globalWeight<std::uint64_t>(decoder.d_iq2xxs_grid + tid);
    } else if constexpr (CB == 16u || CB == 17u) {
        auto* dst64 = reinterpret_cast<LdsPtr<std::uint64_t>>(dst_lds);
        dst64[tid] = globalWeight<std::uint64_t>(decoder.d_iq1s_grid + tid);
        dst64[tid + 1024u] = globalWeight<std::uint64_t>(decoder.d_iq1s_grid + tid + 1024u);
    } else {
        (void)decoder; (void)dst_lds; (void)tid;
    }
}

/**
 * @brief Exact block contribution using AS3 LDS IQ-grid table (when non-null), 6-op v_perm_b32
 *        for IQ4_NL/IQ4_XS/MXFP4, 3-cycle sign apply for IQ3_XXS/IQ2_S, and 2x ds_read_b128.
 */
template<std::uint8_t CB, bool UseLdsIQGrid = false>
__device__ __forceinline__ float fastBlockContributionOptimized(
    rocm_q8_residual::NativeDecoder& decoder,
    const FastBlockOperand<CB>& op,
    LdsPtr<const FastQ8Block48> q8_blk,
    LdsPtr<const unsigned char> iq_grid_lds = nullptr)
{
    using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);

    std::int32_t dot_lo = 0;
    std::int32_t dot_hi = 0;
    std::int32_t sum_a_lo = 0, sum_a_hi = 0;
    std::uint32_t emin_bits = 0u;
    std::uint16_t iq1m_qh = 0u;
    std::int32_t sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;

    if constexpr (Traits::is_nibble_lut) {
        const int4 a0 = ldsLoadInt4(a128, 0u);
        const int4 a1 = ldsLoadInt4(a128, 1u);
        const std::int32_t a32[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
        for (unsigned g = 0u; g < 4u; ++g) {
            std::uint32_t lo = 0u, hi = 0u;
            fastDecodeNibbleLutWord<CB>(op.words[g], lo, hi);
            dot_lo = rocm_integer_contract::signedDot4(a32[g], static_cast<std::int32_t>(lo), dot_lo);
            dot_lo = rocm_integer_contract::signedDot4(a32[g + 4u], static_cast<std::int32_t>(hi), dot_lo);
        }
    } else if constexpr (Traits::is_iq3_grid) {
        const int4 a0 = ldsLoadInt4(a128, 0u);
        const int4 a1 = ldsLoadInt4(a128, 1u);
        const std::int32_t a32[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const std::uint32_t idx0 = op.words[0];
        const std::uint32_t idx1 = op.words[1];
        std::uint32_t signs32 = op.words[2];
        std::uint32_t qh_byte = 0u;
        if constexpr (CB == 11u) {
            qh_byte = op.words[2] & 0xFFu;
            signs32 = (op.words[2] >> 8) | (op.words[3] << 24);
        } else {
            signs32 = rocm_native_metadata::restoreSignParityWord<12u>(signs32);
        }
        auto lds_grid32 = reinterpret_cast<LdsPtr<const std::uint32_t>>(iq_grid_lds);
#pragma unroll
        for (unsigned g = 0u; g < 8u; ++g) {
            const std::uint32_t src_w = (g < 4u) ? idx0 : idx1;
            int idx = static_cast<int>((src_w >> ((g & 3u) * 8u)) & 0xFFu);
            if constexpr (CB == 11u) idx |= static_cast<int>((qh_byte >> g) & 1u) << 8;
            const std::uint32_t grid4 = UseLdsIQGrid
                ? lds_grid32[idx]
                : decoder.template iq3_grid_lookup<CB>(idx);
            const std::uint32_t nibble = (signs32 >> (g * 4u)) & 0x0Fu;
            const std::uint32_t signed4 = (CB == 12u)
                ? fastIQApplySigns4NonZero(grid4, nibble)
                : decoder.iq_apply_signs_4(grid4, static_cast<std::uint8_t>(nibble));
            dot_lo = rocm_integer_contract::signedDot4(a32[g], static_cast<std::int32_t>(signed4), dot_lo);
        }
    } else if constexpr (Traits::is_iq2_grid) {
        const int4 a0 = ldsLoadInt4(a128, 0u);
        const int4 a1 = ldsLoadInt4(a128, 1u);
        const std::int32_t a32[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        std::uint32_t qh_byte = 0u;
        std::uint32_t signs32 = op.words[1];
        if constexpr (CB != 15u) {
            qh_byte = op.words[1] & 0xFFu;
            signs32 = (op.words[1] >> 8) | (op.words[2] << 24);
        }
        signs32 = rocm_native_metadata::restoreSignParityWord<CB>(signs32);
        auto lds_grid64 = reinterpret_cast<LdsPtr<const std::uint64_t>>(iq_grid_lds);
#pragma unroll
        for (unsigned l = 0u; l < 4u; ++l) {
            int idx = static_cast<int>((op.words[0] >> (l * 8u)) & 0xFFu);
            if constexpr (CB == 13u) idx |= static_cast<int>((qh_byte >> (2u * l)) & 0x3u) << 8;
            else if constexpr (CB == 14u) idx |= static_cast<int>((qh_byte >> l) & 0x1u) << 8;
            const std::uint64_t grid8 = UseLdsIQGrid
                ? lds_grid64[idx]
                : decoder.template iq2_grid_lookup<CB>(idx);
            const std::uint32_t signs = (signs32 >> (l * 8u)) & 0xFFu;
            const std::int32_t w0 = static_cast<std::int32_t>(
                (CB == 13u)
                    ? fastIQApplySigns4NonZero(static_cast<std::uint32_t>(grid8), signs & 0x0Fu)
                    : decoder.iq_apply_signs_4(static_cast<std::uint32_t>(grid8), static_cast<std::uint8_t>(signs & 0x0Fu)));
            const std::int32_t w1 = static_cast<std::int32_t>(
                (CB == 13u)
                    ? fastIQApplySigns4NonZero(static_cast<std::uint32_t>(grid8 >> 32), signs >> 4)
                    : decoder.iq_apply_signs_4(static_cast<std::uint32_t>(grid8 >> 32), static_cast<std::uint8_t>(signs >> 4)));
            if constexpr (Traits::is_dual_scale) {
                if (l < 2u) {
                    dot_lo = rocm_integer_contract::signedDot4(a32[l * 2u], w0, dot_lo);
                    dot_lo = rocm_integer_contract::signedDot4(a32[l * 2u + 1u], w1, dot_lo);
                } else {
                    dot_hi = rocm_integer_contract::signedDot4(a32[l * 2u], w0, dot_hi);
                    dot_hi = rocm_integer_contract::signedDot4(a32[l * 2u + 1u], w1, dot_hi);
                }
            } else {
                dot_lo = rocm_integer_contract::signedDot4(a32[l * 2u], w0, dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a32[l * 2u + 1u], w1, dot_lo);
            }
        }
    } else if constexpr (Traits::is_iq1_grid && UseLdsIQGrid) {
        auto lds_grid64 = reinterpret_cast<LdsPtr<const std::uint64_t>>(iq_grid_lds);
        const std::uint32_t idx_w = op.words[0];
        const std::uint32_t qh_w = op.words[1] & 0xFFFFu;
        constexpr std::int32_t ones = 0x01010101;
        {
            const int4 a0 = ldsLoadInt4(a128, 0u);
            const std::int32_t a_lo[4]{a0.x, a0.y, a0.z, a0.w};
            const int i0 = static_cast<int>(idx_w & 0xFFu) | (static_cast<int>(qh_w & 7u) << 8);
            const int i1 = static_cast<int>((idx_w >> 8) & 0xFFu) |
                (static_cast<int>((CB == 16u ? ((qh_w >> 3) & 7u) : ((qh_w >> 4) & 7u))) << 8);
            const std::uint64_t g0 = lds_grid64[i0];
            const std::uint64_t g1 = lds_grid64[i1];
            dot_lo = rocm_integer_contract::signedDot4(a_lo[0], static_cast<std::int32_t>(g0), dot_lo);
            dot_lo = rocm_integer_contract::signedDot4(a_lo[1], static_cast<std::int32_t>(g0 >> 32), dot_lo);
            dot_lo = rocm_integer_contract::signedDot4(a_lo[2], static_cast<std::int32_t>(g1), dot_lo);
            dot_lo = rocm_integer_contract::signedDot4(a_lo[3], static_cast<std::int32_t>(g1 >> 32), dot_lo);
            if constexpr (Traits::is_iq1_m) {
                sg0 = rocm_integer_contract::signedDot4(a_lo[1], ones, rocm_integer_contract::signedDot4(a_lo[0], ones, 0));
                sg1 = rocm_integer_contract::signedDot4(a_lo[3], ones, rocm_integer_contract::signedDot4(a_lo[2], ones, 0));
            }
        }
        {
            const int4 a1 = ldsLoadInt4(a128, 1u);
            const std::int32_t a_hi[4]{a1.x, a1.y, a1.z, a1.w};
            const int i2 = static_cast<int>((idx_w >> 16) & 0xFFu) |
                (static_cast<int>((CB == 16u ? ((qh_w >> 6) & 7u) : ((qh_w >> 8) & 7u))) << 8);
            const int i3 = static_cast<int>((idx_w >> 24) & 0xFFu) |
                (static_cast<int>((CB == 16u ? ((qh_w >> 9) & 7u) : ((qh_w >> 12) & 7u))) << 8);
            const std::uint64_t g2 = lds_grid64[i2];
            const std::uint64_t g3 = lds_grid64[i3];
            if constexpr (Traits::is_dual_scale) {
                dot_hi = rocm_integer_contract::signedDot4(a_hi[0], static_cast<std::int32_t>(g2), dot_hi);
                dot_hi = rocm_integer_contract::signedDot4(a_hi[1], static_cast<std::int32_t>(g2 >> 32), dot_hi);
                dot_hi = rocm_integer_contract::signedDot4(a_hi[2], static_cast<std::int32_t>(g3), dot_hi);
                dot_hi = rocm_integer_contract::signedDot4(a_hi[3], static_cast<std::int32_t>(g3 >> 32), dot_hi);
            } else {
                dot_lo = rocm_integer_contract::signedDot4(a_hi[0], static_cast<std::int32_t>(g2), dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a_hi[1], static_cast<std::int32_t>(g2 >> 32), dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a_hi[2], static_cast<std::int32_t>(g3), dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a_hi[3], static_cast<std::int32_t>(g3 >> 32), dot_lo);
            }
            if constexpr (Traits::is_iq1_m) {
                iq1m_qh = static_cast<std::uint16_t>(qh_w);
                sg2 = rocm_integer_contract::signedDot4(a_hi[1], ones, rocm_integer_contract::signedDot4(a_hi[0], ones, 0));
                sg3 = rocm_integer_contract::signedDot4(a_hi[3], ones, rocm_integer_contract::signedDot4(a_hi[2], ones, 0));
            }
        }
    } else {
        (void)iq_grid_lds;
        return fastBlockContribution<CB>(decoder, op, q8_blk);
    }

    float act_scale = 0.0f;
    std::int32_t act_sum = 0;
    if constexpr (Traits::is_asymmetric) {
        const uint2 meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
        act_scale = __builtin_bit_cast(float, meta.x);
        act_sum = static_cast<std::int32_t>(meta.y);
    } else {
        act_scale = q8_blk->scale;
    }

    return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CB>(
        dot_lo, dot_hi, act_scale,
        op.primary(), op.secondary(),
        emin_bits, act_sum, sum_a_lo, sum_a_hi,
        iq1m_qh, sg0, sg1, sg2, sg3);
}

/**
 * @brief Software-pipelined 2-in-flight partition accumulator for any specialized codebook CB.
 *
 * Keeps two block operands in flight for payload sizes <= 24 B (every quantized codebook except
 * Q8_0, where 1-in-flight already saturates HBM2 at 2048 B/wave and preserves <= 60 VGPRs).
 */
template<std::uint8_t CB, bool UseLdsIQGrid = false>
__device__ __forceinline__ float fastCompactPartitionPipelined(
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned col,
    unsigned N,
    unsigned b_first,
    unsigned b_last,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<const unsigned char> iq_grid_lds = nullptr)
{
    if (b_first >= b_last) return 0.0f;
    float acc = 0.0f;
    if constexpr (CB == 19u || CB == 17u) {
#pragma unroll 1
        for (unsigned b = b_first; b < b_last; ++b) {
            const auto cur = fastPreloadBlockPtr<CB, false>(
                payload, scales, mins, emins, metadata_layout, b, col, N, 0u);
            acc = rocm_native_quantised_accumulate_rn(
                acc, fastBlockContributionOptimized<CB, UseLdsIQGrid>(decoder, cur, q8_lds + b, iq_grid_lds));
        }
    } else if constexpr (CB == 24u) {
        // Hoisted superblock + NT 16B payload + branch-free 2-in-flight ping-pong for IQ4_XS (vmcnt(2)).
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const auto pay_view = full_hc_native::makeSlcBufferView(payload);
            const auto sc_view = full_hc_native::makeSlcBufferView(scales);
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned bit_shift = waveUniform(nativeQuantisedLayoutCodeBitShift(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            const auto load_iq4xs = [&](unsigned bk, int4& w, std::uint16_t& c16) {
                const std::uint32_t lin = bk * N + col;
                w = full_hc_native::slcBufLoadInt4(pay_view, lin * 16u);
                const std::uint32_t bit = bit_shift + lin * 6u;
                c16 = full_hc_native::slcBufLoadU16(sc_view, bit >> 3);
            };
            const auto consume_iq4xs = [&](unsigned bk, int4 w, std::uint16_t c16) -> float {
                const std::size_t lin = std::size_t(bk) * N + col;
                const unsigned b_sh = static_cast<unsigned>((std::size_t(bit_shift) + lin * 6u) & 7u);
                const std::uint16_t code6 = static_cast<std::uint16_t>((c16 >> b_sh) & 0x3Fu);
                const std::uint16_t sb_d = (((bk + sb_phase) >> 3) == sb_idx0) ? sb_d0 : sb_d1;
                FastBlockOperand<24u> op{};
                op.words[0] = static_cast<std::uint32_t>(w.x);
                op.words[1] = static_cast<std::uint32_t>(w.y);
                op.words[2] = static_cast<std::uint32_t>(w.z);
                op.words[3] = static_cast<std::uint32_t>(w.w);
                op.scale_pair = std::uint32_t(sb_d) | (std::uint32_t(code6) << 16);
                return fastBlockContributionOptimized<24u, false>(decoder, op, q8_lds + bk, nullptr);
            };
            int4 w0{}, w1{};
            std::uint16_t c0 = 0u, c1 = 0u;
            load_iq4xs(b_first, w0, c0);
            unsigned b = b_first;
#pragma unroll 1
            for (; b + 2u < b_last; b += 2u) {
                load_iq4xs(b + 1u, w1, c1);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b, w0, c0));
                load_iq4xs(b + 2u, w0, c0);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b + 1u, w1, c1));
            }
            const bool has1 = (b + 1u < b_last);
            if (has1) load_iq4xs(b + 1u, w1, c1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b, w0, c0));
            if (has1) acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b + 1u, w1, c1));
        } else {
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const auto cur = fastPreloadBlockPtr<24u, false, true>(
                    payload, scales, mins, emins, metadata_layout, b, col, N, 0u);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<24u, false>(decoder, cur, q8_lds + b, nullptr));
            }
        }
    } else if constexpr (CB == 8u) {
        // Unified branch-free NT 2-in-flight Q6_K partition (handles both SuperblockCoded and PerBlock with zero loop branch).
        const bool is_coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                          NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const std::uint16_t* p_plane = waveUniform(is_coded ? mins : scales);
        const std::uint16_t* s_plane = waveUniform(is_coded ? scales : mins);
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        const unsigned p_shift = waveUniform(is_coded ? 3u : 0u);
        const unsigned p_phase = waveUniform(is_coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
        const auto load_q6k = [&](unsigned bk, int4& ql, std::uint64_t& qh64, std::uint16_t& pr, std::uint16_t& sc) {
            const std::uint32_t lin = bk * N + col;
            const std::uint32_t off = lin * 24u;
            ql = full_hc_native::slcBufLoadInt4(pay_view, off);
            qh64 = full_hc_native::slcBufLoadU64(pay_view, off + 16u);
            const std::size_t p_idx = std::size_t((bk + p_phase) >> p_shift) * N + col;
            pr = full_hc_native::ntWeightRead<std::uint16_t>(p_plane + p_idx);
            sc = full_hc_native::ntWeightRead<std::uint16_t>(s_plane + lin);
        };
        const auto consume_q6k = [&](unsigned bk, int4 ql, std::uint64_t qh64, std::uint16_t pr, std::uint16_t sc) -> float {
            FastBlockOperand<8u> op{};
            op.words[0] = static_cast<std::uint32_t>(ql.x);
            op.words[1] = static_cast<std::uint32_t>(ql.y);
            op.words[2] = static_cast<std::uint32_t>(ql.z);
            op.words[3] = static_cast<std::uint32_t>(ql.w);
            op.words[4] = static_cast<std::uint32_t>(qh64);
            op.words[5] = static_cast<std::uint32_t>(qh64 >> 32);
            op.scale_pair = std::uint32_t(pr) | (std::uint32_t(sc) << 16);
            return fastBlockContributionOptimized<8u, false>(decoder, op, q8_lds + bk, nullptr);
        };
        int4 ql0{}, ql1{};
        std::uint64_t qh0 = 0ull, qh1 = 0ull;
        std::uint16_t pr0 = 0u, sc0 = 0u, pr1 = 0u, sc1 = 0u;
        load_q6k(b_first, ql0, qh0, pr0, sc0);
        unsigned b = b_first;
#pragma unroll 1
        for (; b + 2u < b_last; b += 2u) {
            load_q6k(b + 1u, ql1, qh1, pr1, sc1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b, ql0, qh0, pr0, sc0));
            load_q6k(b + 2u, ql0, qh0, pr0, sc0);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b + 1u, ql1, qh1, pr1, sc1));
        }
        const bool has1 = (b + 1u < b_last);
        if (has1) load_q6k(b + 1u, ql1, qh1, pr1, sc1);
        acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b, ql0, qh0, pr0, sc0));
        if (has1) acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b + 1u, ql1, qh1, pr1, sc1));
    } else if constexpr (CB == 12u) {
        // Hoisted superblock + zero-code-plane + branch-free 2-in-flight ping-pong for IQ3_XXS (vmcnt(2)).
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const auto pay_view = full_hc_native::makeSlcBufferView(payload);
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            const auto load_iq3xxs = [&](unsigned bk, uint2& idx, std::uint32_t& sgn) {
                const uint3 raw = full_hc_native::slcBufLoadUint3(pay_view, (bk * N + col) * 12u);
                idx.x = raw.x;
                idx.y = raw.y;
                sgn = raw.z;
            };
            const auto consume_iq3xxs = [&](unsigned bk, uint2 idx, std::uint32_t sgn) -> float {
                const std::uint32_t code4 = ((sgn >> 7) & 1u) | (((sgn >> 15) & 1u) << 1) |
                                            (((sgn >> 23) & 1u) << 2) | (((sgn >> 31) & 1u) << 3);
                const std::uint16_t sb_d = (((bk + sb_phase) >> 3) == sb_idx0) ? sb_d0 : sb_d1;
                const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<12u>(code4, sb_d);
                FastBlockOperand<12u> op{};
                op.words[0] = idx.x;
                op.words[1] = idx.y;
                op.words[2] = sgn;
                op.scale_pair = std::uint32_t(meta.primary);
                return fastBlockContributionOptimized<12u, UseLdsIQGrid>(decoder, op, q8_lds + bk, iq_grid_lds);
            };
            uint2 idx0{}, idx1{};
            std::uint32_t sgn0 = 0u, sgn1 = 0u;
            load_iq3xxs(b_first, idx0, sgn0);
            unsigned b = b_first;
#pragma unroll 1
            for (; b + 2u < b_last; b += 2u) {
                load_iq3xxs(b + 1u, idx1, sgn1);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b, idx0, sgn0));
                load_iq3xxs(b + 2u, idx0, sgn0);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b + 1u, idx1, sgn1));
            }
            const bool has1 = (b + 1u < b_last);
            if (has1) load_iq3xxs(b + 1u, idx1, sgn1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b, idx0, sgn0));
            if (has1) acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b + 1u, idx1, sgn1));
        } else {
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const auto cur = fastPreloadBlockPtr<12u, false>(
                    payload, scales, mins, emins, metadata_layout, b, col, N, 0u);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<12u, UseLdsIQGrid>(decoder, cur, q8_lds + b, iq_grid_lds));
            }
        }
    } else {
        auto op_cur = fastPreloadBlockPtr<CB, false>(
            payload, scales, mins, emins, metadata_layout, b_first, col, N, 0u);
        unsigned b = b_first;
#pragma unroll 1
        for (; b + 1u < b_last; ++b) {
            const auto op_nxt = fastPreloadBlockPtr<CB, false>(
                payload, scales, mins, emins, metadata_layout, b + 1u, col, N, 0u);
            acc = rocm_native_quantised_accumulate_rn(
                acc, fastBlockContributionOptimized<CB, UseLdsIQGrid>(decoder, op_cur, q8_lds + b, iq_grid_lds));
            op_cur = op_nxt;
        }
        acc = rocm_native_quantised_accumulate_rn(
            acc, fastBlockContributionOptimized<CB, UseLdsIQGrid>(decoder, op_cur, q8_lds + b, iq_grid_lds));
    }
    return acc;
}

/**
 * @brief 1-barrier Wave16 exact ascending Down route + shared fold using 1-cycle GFX906 DPP row_shl:1.
 *
 * Replaces 11 serial ds_bpermute_b32 + lgkmcnt(0) stalls with interleaved 1-cycle DPP shifts
 * across the 16-lane DPP row (zero s_nop, zero ds_bpermute) and batches nb==4 / nb==5 LDS reads.
 */
__device__ __forceinline__ void fastDownFoldWave16(
    LdsPtr<const FastPhaseProjection> lds_descs,
    LdsPtr<const float> lds_terms,
    LdsPtr<const float> route_weights,
    float* combined_output,
    float shared_gate_val,
    unsigned owned_begin,
    unsigned count_all,
    unsigned routes,
    unsigned f_blocks,
    unsigned s_blocks,
    unsigned routed_items,
    unsigned tid)
{
    if (tid >= 16u * count_all) return;
    const unsigned col = tid >> 4;
    const unsigned r = tid & 15u;
    float out_v = 0.0f;
    if (r <= routes && lds_descs[r].ready) {
        const bool is_sh = (r == routes);
        const unsigned nb = is_sh ? s_blocks : f_blocks;
        const unsigned base_it = is_sh ? routed_items : (r * f_blocks);
        const unsigned r_parts = lds_descs[r].parts;
        const unsigned r_width = lds_descs[r].partition_blocks;
        float raw = 0.0f;
        if (r_parts == 4u && r_width == 1u && nb == 4u) {
            float f0 = lds_terms[(base_it + 0u) * count_all + col];
            float f1 = lds_terms[(base_it + 1u) * count_all + col];
            float f2 = lds_terms[(base_it + 2u) * count_all + col];
            float f3 = lds_terms[(base_it + 3u) * count_all + col];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f0, 1.0f));
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f1, 1.0f));
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f2, 1.0f));
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f3, 1.0f));
        } else if (r_parts == 5u && r_width == 1u && nb == 5u) {
            float f0 = lds_terms[(base_it + 0u) * count_all + col];
            float f1 = lds_terms[(base_it + 1u) * count_all + col];
            float f2 = lds_terms[(base_it + 2u) * count_all + col];
            float f3 = lds_terms[(base_it + 3u) * count_all + col];
            float f4 = lds_terms[(base_it + 4u) * count_all + col];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3), "+v"(f4));
#endif
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f0, 1.0f));
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f1, 1.0f));
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f2, 1.0f));
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f3, 1.0f));
            raw = rocm_native_quantised_accumulate_rn(raw, device_fp32_contract::multiply(f4, 1.0f));
        } else {
            unsigned b = 0u;
#pragma unroll 1
            for (unsigned p = 0u; p < r_parts; ++p) {
                float p_acc = 0.0f;
                const unsigned b_lim = (b < nb) ? min(nb, b + r_width) : b;
                for (; b < b_lim; ++b)
                    p_acc = rocm_native_quantised_accumulate_rn(p_acc, lds_terms[(base_it + b) * count_all + col]);
                const float pval = device_fp32_contract::multiply(p_acc, 1.0f);
                raw = (r_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
            }
        }
        if (is_sh) {
            const float sh_v = rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
            out_v = device_fp32_contract::multiply(shared_gate_val, sh_v);
        } else {
            out_v = rocm_native_quantised_weight_route_rn(route_weights[r], raw);
        }
    }
    float routed = 0.0f;
    float shared = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    const auto dpp_shl1 = [](float x) noexcept -> float {
        return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x101, 0xf, 0xf, true));
    };
    float cur = out_v;
    if (__builtin_expect(routes == 10u, 1)) {
        routed = rocm_native_quantised_accumulate_rn(routed, cur);
#pragma unroll
        for (unsigned ri = 1u; ri < 10u; ++ri) {
            cur = dpp_shl1(cur);
            routed = rocm_native_quantised_accumulate_rn(routed, cur);
        }
        shared = dpp_shl1(cur);
    } else {
        if (routes > 0u) {
            routed = rocm_native_quantised_accumulate_rn(routed, cur);
#pragma unroll 1
            for (unsigned ri = 1u; ri < routes; ++ri) {
                cur = dpp_shl1(cur);
                routed = rocm_native_quantised_accumulate_rn(routed, cur);
            }
            shared = dpp_shl1(cur);
        } else {
            shared = cur;
        }
    }
#else
    for (unsigned ri = 0u; ri < routes; ++ri)
        routed = rocm_native_quantised_accumulate_rn(routed, __shfl(out_v, static_cast<int>(ri), 16));
    shared = __shfl(out_v, static_cast<int>(routes), 16);
#endif
    if (r == 0u)
        asGlobal(combined_output)[owned_begin + col] = device_fp32_contract::add(routed, shared);
}

/** @brief 4-wide batched AS3 LDS partition fold for paired Gate (0..15) and Up (16..31) slots. */
__device__ __forceinline__ void fastFoldGateUpParts(
    LdsPtr<const float> s_parts,
    unsigned g_p,
    unsigned u_p,
    unsigned col_idx,
    float& gf,
    float& uf)
{
    gf = 0.0f;
    uf = 0.0f;
    if (__builtin_expect(g_p == u_p, 1)) {
        unsigned p = 0u;
        for (; p + 4u <= g_p; p += 4u) {
            float g0 = s_parts[(p + 0u) * 32u + col_idx], g1 = s_parts[(p + 1u) * 32u + col_idx];
            float g2 = s_parts[(p + 2u) * 32u + col_idx], g3 = s_parts[(p + 3u) * 32u + col_idx];
            float u0 = s_parts[(16u + p + 0u) * 32u + col_idx], u1 = s_parts[(16u + p + 1u) * 32u + col_idx];
            float u2 = s_parts[(16u + p + 2u) * 32u + col_idx], u3 = s_parts[(16u + p + 3u) * 32u + col_idx];
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(g0), "+v"(g1), "+v"(g2), "+v"(g3), "+v"(u0), "+v"(u1), "+v"(u2), "+v"(u3));
#endif
            gf = rocm_native_quantised_accumulate_rn(gf, g0);
            gf = rocm_native_quantised_accumulate_rn(gf, g1);
            gf = rocm_native_quantised_accumulate_rn(gf, g2);
            gf = rocm_native_quantised_accumulate_rn(gf, g3);
            uf = rocm_native_quantised_accumulate_rn(uf, u0);
            uf = rocm_native_quantised_accumulate_rn(uf, u1);
            uf = rocm_native_quantised_accumulate_rn(uf, u2);
            uf = rocm_native_quantised_accumulate_rn(uf, u3);
        }
        for (; p < g_p; ++p) {
            gf = rocm_native_quantised_accumulate_rn(gf, s_parts[p * 32u + col_idx]);
            uf = rocm_native_quantised_accumulate_rn(uf, s_parts[(16u + p) * 32u + col_idx]);
        }
    } else {
        for (unsigned p = 0u; p < g_p; ++p)
            gf = rocm_native_quantised_accumulate_rn(gf, s_parts[p * 32u + col_idx]);
        for (unsigned p = 0u; p < u_p; ++p)
            uf = rocm_native_quantised_accumulate_rn(uf, s_parts[(16u + p) * 32u + col_idx]);
    }
}

/**
 * @brief Expert-Per-Wave SGPR-Uniform 2-in-flight NT Down + 1-wave exact fold for all specialized
 *        (DownCB, SharedCB) codebook pairs on CompactFastPath.
 *
 * Waves 0..routes-1 each own ONE routed expert r across all owned columns (lane < count_all):
 *   - Wave-uniform SGPR pointers (pay/sc/mn/em/mlay loaded ONCE from lds_descs[wave]),
 *     eliminating VGPR lds_descs reads, div_col/div_fb arithmetic, and AS3 v_mad_u64_u32
 *     false-dependency vmcnt stalls.
 *   - Hoisted superblock `mn` load (1-2 loads per expert instead of f_blocks redundant loads)
 *     for SuperblockCoded Q4_K (5) and Q5_K (7).
 *   - Exact 0-ULP register-level partition fold + route-weight scaling, shrinking LDS traffic
 *     by 4x-5x ((routes + s_blocks)*count_all floats instead of (routes*f_blocks + s_blocks)*count_all).
 * Waves routes..15 concurrently execute Shared Down blocks (hidden behind routed waves).
 */
template<std::uint8_t DownCB, std::uint8_t SharedCB>
__device__ __forceinline__ void fastDownExpertPerWave(
    rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<const FastPhaseProjection> lds_descs,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<float> lds_route,
    LdsPtr<const float> route_weights,
    float* combined_output,
    float shared_gate_val,
    unsigned owned_begin,
    unsigned count_all,
    unsigned H,
    unsigned routes,
    unsigned f_blocks,
    unsigned s_blocks,
    unsigned routed_items,
    unsigned tid,
    unsigned wave,
    unsigned lane)
{
    const unsigned safe_col = owned_begin + ((lane < count_all) ? lane : (count_all - 1u));

    if (wave < routes) {
        const bool rdy = waveUniform(lds_descs[wave].ready);
        float out_v = 0.0f;
        if (rdy) {
            const std::uint8_t* pay = waveUniform(lds_descs[wave].payload);
            const std::uint16_t* sc = waveUniform(lds_descs[wave].scales);
            const std::uint16_t* mn = waveUniform(lds_descs[wave].mins);
            const std::uint32_t* em = waveUniform(lds_descs[wave].emins);
            const std::uint8_t mlay = waveUniform(lds_descs[wave].metadata_layout);
            const unsigned r_parts = waveUniform(lds_descs[wave].parts);
            const unsigned r_width = waveUniform(lds_descs[wave].partition_blocks);
            const float rw = waveUniform(route_weights[wave]);
            const unsigned base_q8 = wave * f_blocks;
            const bool unit_parts = waveUniform(r_width == 1u && r_parts == f_blocks);

            float raw = 0.0f;
            float p_acc = 0.0f;
            unsigned in_part = 0u;
            unsigned done_parts = 0u;
            const auto commit_blk = [&](unsigned b, float contrib) {
                if (unit_parts) {
                    const float pval = device_fp32_contract::multiply(contrib, 1.0f);
                    raw = (r_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
                } else if (done_parts < r_parts) {
                    p_acc = rocm_native_quantised_accumulate_rn(p_acc, contrib);
                    ++in_part;
                    if (in_part == r_width || b + 1u == f_blocks) {
                        const float pval = device_fp32_contract::multiply(p_acc, 1.0f);
                        raw = (r_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
                        p_acc = 0.0f;
                        in_part = 0u;
                        ++done_parts;
                    }
                }
            };

            if constexpr (DownCB == 5u || DownCB == 7u) {
                constexpr std::size_t kDownPayBytes = (DownCB == 7u) ? 20u : 16u;
                const bool is_coded = waveUniform(
                    nativeQuantisedLayoutRepresentation(mlay) ==
                    NativeQuantisedMetadataRepresentation::SuperblockCoded);
                if (__builtin_expect(is_coded && f_blocks <= 8u, 1)) {
                    const auto pay_view = full_hc_native::makeSlcBufferView(pay);
                    const auto sc_view = full_hc_native::makeSlcBufferView(sc);
                    const unsigned phase = waveUniform(nativeQuantisedLayoutPhase(mlay));
                    const unsigned cbs = waveUniform(nativeQuantisedLayoutCodeBitShift(mlay));
                    const unsigned sb0 = phase >> 3;
                    const unsigned sb1 = (f_blocks - 1u + phase) >> 3;
                    const std::uint32_t mn0 = full_hc_native::ntWeightRead<std::uint32_t>(
                        reinterpret_cast<const std::uint32_t*>(mn) + std::size_t(sb0) * H + safe_col);
                    const std::uint32_t mn1 = waveUniform(sb1 != sb0)
                        ? full_hc_native::ntWeightRead<std::uint32_t>(
                              reinterpret_cast<const std::uint32_t*>(mn) + std::size_t(sb1) * H + safe_col)
                        : mn0;

                    const auto load_coded_b = [&](unsigned b, int4& wv, std::uint32_t& qhv,
                                                  std::uint32_t& m_lo, std::uint8_t& m_sh) {
                        const std::uint32_t idx = b * H + safe_col;
                        const std::uint32_t off = idx * static_cast<std::uint32_t>(kDownPayBytes);
                        wv = full_hc_native::slcBufLoadInt4(pay_view, off);
                        if constexpr (DownCB == 7u)
                            qhv = full_hc_native::slcBufLoadU32(pay_view, off + 16u);
                        else
                            qhv = 0u;
                        const std::uint32_t bit = cbs + idx * 12u;
                        m_lo = full_hc_native::slcBufLoadU32(sc_view, bit >> 3);
                        m_sh = static_cast<std::uint8_t>(bit & 7u);
                    };
                    const auto cons_coded_b = [&](unsigned b, int4 w, std::uint32_t qh_bits,
                                                  std::uint32_t m_lo, std::uint8_t m_sh) -> float {
                        const auto* q8_blk = q8_lds + base_q8 + b;
                        const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                        const int4 a0 = ldsLoadInt4(a128, 0u);
                        const int4 a1 = ldsLoadInt4(a128, 1u);
                        const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
                        int d = 0;
                        if constexpr (DownCB == 5u) {
                            d = rocm_integer_contract::signedDot4(a0.x, int(static_cast<std::uint32_t>(w.x) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a0.y, int(static_cast<std::uint32_t>(w.y) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a0.z, int(static_cast<std::uint32_t>(w.z) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a0.w, int(static_cast<std::uint32_t>(w.w) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.x, int((static_cast<std::uint32_t>(w.x) >> 4) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.y, int((static_cast<std::uint32_t>(w.y) >> 4) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.z, int((static_cast<std::uint32_t>(w.z) >> 4) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.w, int((static_cast<std::uint32_t>(w.w) >> 4) & 0x0F0F0F0Fu), d);
                        } else {
                            const std::uint32_t rw4[4]{
                                static_cast<std::uint32_t>(w.x), static_cast<std::uint32_t>(w.y),
                                static_cast<std::uint32_t>(w.z), static_cast<std::uint32_t>(w.w)};
                            const std::int32_t aa[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                            for (unsigned g = 0u; g < 4u; ++g) {
                                const std::uint32_t hb_lo = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u)) & 0xFu);
                                const std::uint32_t hb_hi = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u + 16u)) & 0xFu);
                                d = rocm_integer_contract::signedDot4(aa[g], static_cast<std::int32_t>((rw4[g] & 0x0F0F0F0Fu) | hb_lo), d);
                                d = rocm_integer_contract::signedDot4(aa[g + 4u], static_cast<std::int32_t>(((rw4[g] >> 4) & 0x0F0F0F0Fu) | hb_hi), d);
                            }
                        }
                        const std::uint32_t m_hi = waveUniform(((b + phase) >> 3) == sb0) ? mn0 : mn1;
                        float sc_f, mn_f;
                        decodeCodedQ4K5KToFloat((m_lo >> m_sh) & 0xFFFu, m_hi, sc_f, mn_f);
                        return rocm_native_quantised_commit_corrected_single_scale_block(
                            0.0f, d, sc_f, static_cast<std::int32_t>(act_meta.y), mn_f, __builtin_bit_cast(float, act_meta.x));
                    };

                    int4 w0{}, w1{};
                    std::uint32_t qh0 = 0u, qh1 = 0u, s0 = 0u, s1 = 0u;
                    std::uint8_t sh0 = 0u, sh1 = 0u;
                    load_coded_b(0u, w0, qh0, s0, sh0);
                    unsigned b = 0u;
#pragma unroll 1
                    for (; b + 2u < f_blocks; b += 2u) {
                        load_coded_b(b + 1u, w1, qh1, s1, sh1);
                        commit_blk(b, cons_coded_b(b, w0, qh0, s0, sh0));
                        load_coded_b(b + 2u, w0, qh0, s0, sh0);
                        commit_blk(b + 1u, cons_coded_b(b + 1u, w1, qh1, s1, sh1));
                    }
                    const bool has1 = (b + 1u < f_blocks);
                    if (has1) load_coded_b(b + 1u, w1, qh1, s1, sh1);
                    commit_blk(b, cons_coded_b(b, w0, qh0, s0, sh0));
                    if (has1) commit_blk(b + 1u, cons_coded_b(b + 1u, w1, qh1, s1, sh1));
                } else if (__builtin_expect(!is_coded && f_blocks > 0u, 1)) {
                    // Direct per-block FP16 scale/min (Q4_1 / Q5_1 — 43/48 layers of UD-Q4_K_XL!):
                    // 2-in-flight slc-only (L1-cached, L2-bypass) ping-pong with zero superblock unpack.
                    const auto pay_view = full_hc_native::makeSlcBufferView(pay);
                    const auto sc_view = full_hc_native::makeSlcBufferView(sc);
                    const auto mn_view = full_hc_native::makeSlcBufferView(mn);
                    const auto load_direct_b = [&](unsigned b, int4& wv, std::uint32_t& qhv,
                                                   std::uint16_t& sv, std::uint16_t& mv) {
                        const std::uint32_t idx = b * H + safe_col;
                        const std::uint32_t off = idx * static_cast<std::uint32_t>(kDownPayBytes);
                        wv = full_hc_native::slcBufLoadInt4(pay_view, off);
                        if constexpr (DownCB == 7u)
                            qhv = full_hc_native::slcBufLoadU32(pay_view, off + 16u);
                        else
                            qhv = 0u;
                        sv = full_hc_native::slcBufLoadU16(sc_view, idx << 1);
                        mv = full_hc_native::slcBufLoadU16(mn_view, idx << 1);
                    };
                    const auto cons_direct_b = [&](unsigned b, int4 w, std::uint32_t qh_bits,
                                                   std::uint16_t sv, std::uint16_t mv) -> float {
                        const auto* q8_blk = q8_lds + base_q8 + b;
                        const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                        const int4 a0 = ldsLoadInt4(a128, 0u);
                        const int4 a1 = ldsLoadInt4(a128, 1u);
                        const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
                        int d = 0;
                        if constexpr (DownCB == 5u) {
                            d = rocm_integer_contract::signedDot4(a0.x, int(static_cast<std::uint32_t>(w.x) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a0.y, int(static_cast<std::uint32_t>(w.y) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a0.z, int(static_cast<std::uint32_t>(w.z) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a0.w, int(static_cast<std::uint32_t>(w.w) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.x, int((static_cast<std::uint32_t>(w.x) >> 4) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.y, int((static_cast<std::uint32_t>(w.y) >> 4) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.z, int((static_cast<std::uint32_t>(w.z) >> 4) & 0x0F0F0F0Fu), d);
                            d = rocm_integer_contract::signedDot4(a1.w, int((static_cast<std::uint32_t>(w.w) >> 4) & 0x0F0F0F0Fu), d);
                        } else {
                            const std::uint32_t rw4[4]{
                                static_cast<std::uint32_t>(w.x), static_cast<std::uint32_t>(w.y),
                                static_cast<std::uint32_t>(w.z), static_cast<std::uint32_t>(w.w)};
                            const std::int32_t aa[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                            for (unsigned g = 0u; g < 4u; ++g) {
                                const std::uint32_t hb_lo = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u)) & 0xFu);
                                const std::uint32_t hb_hi = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u + 16u)) & 0xFu);
                                d = rocm_integer_contract::signedDot4(aa[g], static_cast<std::int32_t>((rw4[g] & 0x0F0F0F0Fu) | hb_lo), d);
                                d = rocm_integer_contract::signedDot4(aa[g + 4u], static_cast<std::int32_t>(((rw4[g] >> 4) & 0x0F0F0F0Fu) | hb_hi), d);
                            }
                        }
                        unsigned sv_u = sv, mv_u = mv;
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(sv_u), "+v"(mv_u));
#endif
                        const float sc_f = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sv_u)));
                        const float mn_f = __half2float(__ushort_as_half(static_cast<std::uint16_t>(mv_u)));
                        return rocm_native_quantised_commit_corrected_single_scale_block(
                            0.0f, d, sc_f, static_cast<std::int32_t>(act_meta.y), mn_f, __builtin_bit_cast(float, act_meta.x));
                    };

                    int4 w0{}, w1{};
                    std::uint32_t qh0 = 0u, qh1 = 0u;
                    std::uint16_t s0 = 0u, s1 = 0u, m0 = 0u, m1 = 0u;
                    load_direct_b(0u, w0, qh0, s0, m0);
                    unsigned b = 0u;
#pragma unroll 1
                    for (; b + 2u < f_blocks; b += 2u) {
                        load_direct_b(b + 1u, w1, qh1, s1, m1);
                        commit_blk(b, cons_direct_b(b, w0, qh0, s0, m0));
                        load_direct_b(b + 2u, w0, qh0, s0, m0);
                        commit_blk(b + 1u, cons_direct_b(b + 1u, w1, qh1, s1, m1));
                    }
                    const bool has1 = (b + 1u < f_blocks);
                    if (has1) load_direct_b(b + 1u, w1, qh1, s1, m1);
                    commit_blk(b, cons_direct_b(b, w0, qh0, s0, m0));
                    if (has1) commit_blk(b + 1u, cons_direct_b(b + 1u, w1, qh1, s1, m1));
                } else {
#pragma unroll 1
                    for (unsigned b = 0u; b < f_blocks; ++b) {
                        const auto op = fastPreloadBlockPtr<DownCB, false, true>(
                            pay, sc, mn, em, mlay, b, safe_col, H, 0u);
                        commit_blk(b, fastBlockContributionOptimized<DownCB, false>(decoder, op, q8_lds + base_q8 + b, nullptr));
                    }
                }
            } else if constexpr (DownCB == 19u) {
                // Q8_0: 1-in-flight slc-only 2x dwordx4 + slc scale (2048 B/wave, <= 52 VGPRs, 0 spills).
                const auto pay_view = full_hc_native::makeSlcBufferView(pay);
                const auto sc_view = full_hc_native::makeSlcBufferView(sc);
#pragma unroll 1
                for (unsigned b = 0u; b < f_blocks; ++b) {
                    const std::uint32_t idx = b * H + safe_col;
                    const int4 wl = full_hc_native::slcBufLoadInt4(pay_view, idx * 32u);
                    const int4 wh = full_hc_native::slcBufLoadInt4(pay_view, idx * 32u + 16u);
                    const std::uint16_t sv = full_hc_native::slcBufLoadU16(sc_view, idx << 1);
                    const auto* q8_blk = q8_lds + base_q8 + b;
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    const int4 a0 = ldsLoadInt4(a128, 0u);
                    const int4 a1 = ldsLoadInt4(a128, 1u);
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(a0.x, wl.x, d);
                    d = rocm_integer_contract::signedDot4(a0.y, wl.y, d);
                    d = rocm_integer_contract::signedDot4(a0.z, wl.z, d);
                    d = rocm_integer_contract::signedDot4(a0.w, wl.w, d);
                    d = rocm_integer_contract::signedDot4(a1.x, wh.x, d);
                    d = rocm_integer_contract::signedDot4(a1.y, wh.y, d);
                    d = rocm_integer_contract::signedDot4(a1.z, wh.z, d);
                    d = rocm_integer_contract::signedDot4(a1.w, wh.w, d);
                    const float c = decoder.template native_quantised_block_contribution_from_reduced_terms_rn<19u>(
                        d, 0, q8_blk->scale, sv, 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
                    commit_blk(b, c);
                }
            } else if constexpr (DownCB == 4u || DownCB == 6u || DownCB == 12u || DownCB == 24u || DownCB == 25u ||
                                 DownCB == kNativeQuantisedQ2_0Codebook) {
                // 2-in-flight NT ping-pong for compact <= 20B codebooks (IQ4_NL, Q5_0, IQ3_XXS, IQ4_XS, MXFP4, Q2_0).
                auto op0 = fastPreloadBlockPtr<DownCB, false, true>(
                    pay, sc, mn, em, mlay, 0u, safe_col, H, 0u);
                FastBlockOperand<DownCB> op1{};
                unsigned b = 0u;
#pragma unroll 1
                for (; b + 2u < f_blocks; b += 2u) {
                    op1 = fastPreloadBlockPtr<DownCB, false, true>(
                        pay, sc, mn, em, mlay, b + 1u, safe_col, H, 0u);
                    commit_blk(b, fastBlockContributionOptimized<DownCB, false>(decoder, op0, q8_lds + base_q8 + b, nullptr));
                    op0 = fastPreloadBlockPtr<DownCB, false, true>(
                        pay, sc, mn, em, mlay, b + 2u, safe_col, H, 0u);
                    commit_blk(b + 1u, fastBlockContributionOptimized<DownCB, false>(decoder, op1, q8_lds + base_q8 + b + 1u, nullptr));
                }
                const bool has1 = (b + 1u < f_blocks);
                if (has1) {
                    op1 = fastPreloadBlockPtr<DownCB, false, true>(
                        pay, sc, mn, em, mlay, b + 1u, safe_col, H, 0u);
                }
                commit_blk(b, fastBlockContributionOptimized<DownCB, false>(decoder, op0, q8_lds + base_q8 + b, nullptr));
                if (has1) {
                    commit_blk(b + 1u, fastBlockContributionOptimized<DownCB, false>(decoder, op1, q8_lds + base_q8 + b + 1u, nullptr));
                }
            } else {
                // 1-in-flight NT for larger-operand codebooks (Q6_K, Q2_0, Q3_K, IQ1/IQ2) to guarantee 0 spills.
#pragma unroll 1
                for (unsigned b = 0u; b < f_blocks; ++b) {
                    const auto op = fastPreloadBlockPtr<DownCB, false, true>(
                        pay, sc, mn, em, mlay, b, safe_col, H, 0u);
                    commit_blk(b, fastBlockContributionOptimized<DownCB, false>(decoder, op, q8_lds + base_q8 + b, nullptr));
                }
            }

            if (!unit_parts) {
                for (unsigned p = done_parts; p < r_parts; ++p) {
                    const float pval = device_fp32_contract::multiply(0.0f, 1.0f);
                    raw = (r_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
                }
            }
            out_v = rocm_native_quantised_weight_route_rn(rw, raw);
        }
        if (lane < count_all) lds_route[wave * count_all + lane] = out_v;
    } else {
        const unsigned sh_w = wave - routes;
        const unsigned sh_waves = 16u - routes;
        const bool sh_rdy = waveUniform(lds_descs[routes].ready);
        const std::uint8_t* sh_pay = waveUniform(lds_descs[routes].payload);
        const std::uint16_t* sh_sc = waveUniform(lds_descs[routes].scales);
        if constexpr (SharedCB == 19u) {
            const auto sh_pay_view = full_hc_native::makeSlcBufferView(sh_pay);
            const auto sh_sc_view = full_hc_native::makeSlcBufferView(sh_sc);
#pragma unroll 1
            for (unsigned sb = sh_w; sb < s_blocks; sb += sh_waves) {
                float contrib = 0.0f;
                if (sh_rdy) {
                    const std::uint32_t idx = sb * H + safe_col;
                    const int4 wl = full_hc_native::slcBufLoadInt4(sh_pay_view, idx * 32u);
                    const int4 wh = full_hc_native::slcBufLoadInt4(sh_pay_view, idx * 32u + 16u);
                    const std::uint16_t sv = full_hc_native::slcBufLoadU16(sh_sc_view, idx << 1);
                    const auto* q8_blk = q8_lds + routed_items + sb;
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    const int4 a0 = ldsLoadInt4(a128, 0u);
                    const int4 a1 = ldsLoadInt4(a128, 1u);
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(a0.x, wl.x, d);
                    d = rocm_integer_contract::signedDot4(a0.y, wl.y, d);
                    d = rocm_integer_contract::signedDot4(a0.z, wl.z, d);
                    d = rocm_integer_contract::signedDot4(a0.w, wl.w, d);
                    d = rocm_integer_contract::signedDot4(a1.x, wh.x, d);
                    d = rocm_integer_contract::signedDot4(a1.y, wh.y, d);
                    d = rocm_integer_contract::signedDot4(a1.z, wh.z, d);
                    d = rocm_integer_contract::signedDot4(a1.w, wh.w, d);
                    contrib = decoder.template native_quantised_block_contribution_from_reduced_terms_rn<19u>(
                        d, 0, q8_blk->scale, sv, 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
                }
                if (lane < count_all) lds_route[(routes + sb) * count_all + lane] = contrib;
            }
        } else {
            const std::uint16_t* sh_mn = waveUniform(lds_descs[routes].mins);
            const std::uint32_t* sh_em = waveUniform(lds_descs[routes].emins);
            const std::uint8_t sh_lay = waveUniform(lds_descs[routes].metadata_layout);
#pragma unroll 1
            for (unsigned sb = sh_w; sb < s_blocks; sb += sh_waves) {
                float contrib = 0.0f;
                if (sh_rdy) {
                    const auto sop = fastPreloadBlockPtr<SharedCB, false, true>(
                        sh_pay, sh_sc, sh_mn, sh_em, sh_lay, sb, safe_col, H, 0u);
                    contrib = fastBlockContributionOptimized<SharedCB, false>(
                        decoder, sop, q8_lds + routed_items + sb, nullptr);
                }
                if (lane < count_all) lds_route[(routes + sb) * count_all + lane] = contrib;
            }
        }
    }

    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

    // Single-wave exact ascending route + shared fold (tid < count_all <= 64).
    if (wave == 0u) {
        const bool sh_rdy = waveUniform(lds_descs[routes].ready);
        const unsigned sh_parts = waveUniform(lds_descs[routes].parts);
        const unsigned sh_width = waveUniform(lds_descs[routes].partition_blocks);
        if (lane < count_all) {
            float routed = 0.0f;
            if (__builtin_expect(routes == 10u, 1)) {
                float r0 = lds_route[0u * count_all + lane];
                float r1 = lds_route[1u * count_all + lane];
                float r2 = lds_route[2u * count_all + lane];
                float r3 = lds_route[3u * count_all + lane];
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3));
#endif
                routed = rocm_native_quantised_accumulate_rn(routed, r0);
                routed = rocm_native_quantised_accumulate_rn(routed, r1);
                routed = rocm_native_quantised_accumulate_rn(routed, r2);
                routed = rocm_native_quantised_accumulate_rn(routed, r3);
                float r4 = lds_route[4u * count_all + lane];
                float r5 = lds_route[5u * count_all + lane];
                float r6 = lds_route[6u * count_all + lane];
                float r7 = lds_route[7u * count_all + lane];
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(r4), "+v"(r5), "+v"(r6), "+v"(r7));
#endif
                routed = rocm_native_quantised_accumulate_rn(routed, r4);
                routed = rocm_native_quantised_accumulate_rn(routed, r5);
                routed = rocm_native_quantised_accumulate_rn(routed, r6);
                routed = rocm_native_quantised_accumulate_rn(routed, r7);
                float r8 = lds_route[8u * count_all + lane];
                float r9 = lds_route[9u * count_all + lane];
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(r8), "+v"(r9));
#endif
                routed = rocm_native_quantised_accumulate_rn(routed, r8);
                routed = rocm_native_quantised_accumulate_rn(routed, r9);
            } else {
#pragma unroll 1
                for (unsigned r = 0u; r < routes; ++r)
                    routed = rocm_native_quantised_accumulate_rn(routed, lds_route[r * count_all + lane]);
            }

            float shared = 0.0f;
            if (sh_rdy) {
                float sh_raw = 0.0f;
                if (sh_parts == 5u && sh_width == 1u && s_blocks == 5u) {
                    float f0 = lds_route[(routes + 0u) * count_all + lane];
                    float f1 = lds_route[(routes + 1u) * count_all + lane];
                    float f2 = lds_route[(routes + 2u) * count_all + lane];
                    float f3 = lds_route[(routes + 3u) * count_all + lane];
                    float f4 = lds_route[(routes + 4u) * count_all + lane];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3), "+v"(f4));
#endif
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f0, 1.0f));
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f1, 1.0f));
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f2, 1.0f));
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f3, 1.0f));
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f4, 1.0f));
                } else if (sh_parts == 4u && sh_width == 1u && s_blocks == 4u) {
                    float f0 = lds_route[(routes + 0u) * count_all + lane];
                    float f1 = lds_route[(routes + 1u) * count_all + lane];
                    float f2 = lds_route[(routes + 2u) * count_all + lane];
                    float f3 = lds_route[(routes + 3u) * count_all + lane];
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3));
#endif
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f0, 1.0f));
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f1, 1.0f));
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f2, 1.0f));
                    sh_raw = rocm_native_quantised_accumulate_rn(sh_raw, device_fp32_contract::multiply(f3, 1.0f));
                } else {
                    unsigned b = 0u;
#pragma unroll 1
                    for (unsigned p = 0u; p < sh_parts; ++p) {
                        float p_acc = 0.0f;
                        const unsigned b_lim = (b < s_blocks) ? min(s_blocks, b + sh_width) : b;
                        for (; b < b_lim; ++b)
                            p_acc = rocm_native_quantised_accumulate_rn(p_acc, lds_route[(routes + b) * count_all + lane]);
                        const float pval = device_fp32_contract::multiply(p_acc, 1.0f);
                        sh_raw = (sh_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(sh_raw, pval);
                    }
                }
                const float sh_v = rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, sh_raw));
                shared = device_fp32_contract::multiply(shared_gate_val, sh_v);
            }
            asGlobal(combined_output)[owned_begin + lane] = device_fp32_contract::add(routed, shared);
        }
    }
}

