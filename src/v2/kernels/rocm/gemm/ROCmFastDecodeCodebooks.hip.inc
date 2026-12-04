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
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned bit_shift = waveUniform(nativeQuantisedLayoutCodeBitShift(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = globalWeight<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = globalWeight<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col);
            const auto* sc_u8 = reinterpret_cast<const std::uint8_t*>(scales);
            const auto load_iq4xs = [&](unsigned bk, int4& w, std::uint16_t& c16) {
                const std::size_t lin = std::size_t(bk) * N + col;
                w = full_hc_native::ntWeightRead<int4>(payload + lin * 16u);
                const std::size_t bit = std::size_t(bit_shift) + lin * 6u;
                c16 = globalWeight<std::uint16_t>(sc_u8 + (bit >> 3));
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
                const auto cur = fastPreloadBlockPtr<24u, false>(
                    payload, scales, mins, emins, metadata_layout, b, col, N, 0u);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<24u, false>(decoder, cur, q8_lds + b, nullptr));
            }
        }
    } else if constexpr (CB == 12u) {
        // Hoisted superblock + zero-code-plane + branch-free 2-in-flight ping-pong for IQ3_XXS (vmcnt(2)).
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = globalWeight<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = globalWeight<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col);
            const auto load_iq3xxs = [&](unsigned bk, uint2& idx, std::uint32_t& sgn) {
                const std::uint8_t* src = payload + (std::size_t(bk) * N + col) * 12u;
                idx = globalWeight<uint2>(src);
                sgn = globalWeight<std::uint32_t>(src + 8u);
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
