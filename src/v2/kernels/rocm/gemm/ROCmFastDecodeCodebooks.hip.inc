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
            int4 w0{}, w1{}, w2{};
            std::uint16_t c0 = 0u, c1 = 0u, c2 = 0u;
            if (__builtin_expect((b_last - b_first) == 5u, 1)) {
                // Unrolled 3-in-flight 5-block pipeline (vmcnt(4), zero loop/epilogue vmcnt(0) stalls!).
                load_iq4xs(b_first + 0u, w0, c0);
                load_iq4xs(b_first + 1u, w1, c1);
                load_iq4xs(b_first + 2u, w2, c2);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 0u, w0, c0));
                load_iq4xs(b_first + 3u, w0, c0);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 1u, w1, c1));
                load_iq4xs(b_first + 4u, w1, c1);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 2u, w2, c2));
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 3u, w0, c0));
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 4u, w1, c1));
            } else {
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
            }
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
        const unsigned p_shift = waveUniform(is_coded ? 3u : 0u);
        const unsigned p_phase = waveUniform(is_coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
        const auto load_q6k = [&](unsigned bk, int4& ql, std::uint64_t& qh64, std::uint32_t& sp) {
            const std::size_t lin = std::size_t(bk) * N + col;
            const std::uint8_t* src = payload + lin * 24u;
            ql = full_hc_native::ntWeightRead<int4>(src);
            qh64 = full_hc_native::ntWeightRead<std::uint64_t>(src + 16u);
            const std::size_t p_idx = std::size_t((bk + p_phase) >> p_shift) * N + col;
            const std::uint32_t pr = globalWeight<std::uint16_t>(p_plane + p_idx);
            const std::uint32_t sc = globalWeight<std::uint16_t>(s_plane + lin);
            sp = pr | (sc << 16);
        };
        const auto consume_q6k = [&](unsigned bk, int4 ql, std::uint64_t qh64, std::uint32_t sp) -> float {
            FastBlockOperand<8u> op{};
            op.words[0] = static_cast<std::uint32_t>(ql.x);
            op.words[1] = static_cast<std::uint32_t>(ql.y);
            op.words[2] = static_cast<std::uint32_t>(ql.z);
            op.words[3] = static_cast<std::uint32_t>(ql.w);
            op.words[4] = static_cast<std::uint32_t>(qh64);
            op.words[5] = static_cast<std::uint32_t>(qh64 >> 32);
            op.scale_pair = sp;
            return fastBlockContributionOptimized<8u, false>(decoder, op, q8_lds + bk, nullptr);
        };
        int4 ql0{}, ql1{};
        std::uint64_t qh0 = 0ull, qh1 = 0ull;
        std::uint32_t sp0 = 0u, sp1 = 0u;
        load_q6k(b_first, ql0, qh0, sp0);
        unsigned b = b_first;
#pragma unroll 1
        for (; b + 2u < b_last; b += 2u) {
            load_q6k(b + 1u, ql1, qh1, sp1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b, ql0, qh0, sp0));
            load_q6k(b + 2u, ql0, qh0, sp0);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b + 1u, ql1, qh1, sp1));
        }
        const bool has1 = (b + 1u < b_last);
        if (has1) load_q6k(b + 1u, ql1, qh1, sp1);
        acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b, ql0, qh0, sp0));
        if (has1) acc = rocm_native_quantised_accumulate_rn(acc, consume_q6k(b + 1u, ql1, qh1, sp1));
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
 * @brief Branch-free 2-pass peeled NT Q4_K/Q5_K Down with overlapped Pass 2 (waves 0..1) and
 *        paired Q8_0 Shared Down (waves 2..8).
 *
 * Eliminates all per-iteration `rdy` and `SuperblockCoded` CFG diamonds so `SIInsertWaitcnts`
 * maintains true `vmcnt(4)` steady-state pipelining across all 2048 Pass 0+1 tasks.
 */
template<std::uint8_t DownCB>
__device__ __forceinline__ bool fastDownPeeledCodedQ4K5K(
    rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<const FastPhaseProjection> lds_descs,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<float> lds_terms,
    const FastDiv32& div_col,
    const FastDiv32& div_fb,
    unsigned owned_begin,
    unsigned count_all,
    unsigned H,
    unsigned routed_items,
    unsigned routed_tasks,
    unsigned shared_tasks,
    bool sh_rdy,
    const std::uint8_t* sh_pay,
    const std::uint16_t* sh_sc,
    unsigned tid,
    unsigned wave)
{
    constexpr std::size_t kDownPayBytes = (DownCB == 7u) ? 20u : 16u;
    const unsigned q_step = 1024u / count_all;
    const unsigned r_step = 1024u - q_step * count_all;
    const auto step_il = [&](unsigned ib, unsigned lb, unsigned& io, unsigned& lo) {
        io = ib + q_step; lo = lb + r_step;
        if (lo >= count_all) { lo -= count_all; ++io; }
    };
    const auto load_coded = [&](unsigned item, unsigned lc, int4& wv, std::uint32_t& qhv,
                                std::uint32_t& m_lo, std::uint32_t& m_hi, std::uint8_t& m_sh) {
        unsigned r = 0u, b = 0u;
        div_fb.divmod(item, r, b);
        const std::uint8_t* pay = lds_descs[r].payload;
        const std::uint16_t* sc = lds_descs[r].scales;
        const std::uint16_t* mn = lds_descs[r].mins;
        const std::uint8_t mlay = lds_descs[r].metadata_layout;
        const unsigned col = owned_begin + lc;
        const std::size_t idx = std::size_t(b) * H + col;
        wv = full_hc_native::ntWeightRead<int4>(pay + idx * kDownPayBytes);
        if constexpr (DownCB == 7u)
            qhv = full_hc_native::ntWeightRead<std::uint32_t>(pay + idx * kDownPayBytes + 16u);
        else
            qhv = 0u;
        const std::size_t sb = std::size_t((b + nativeQuantisedLayoutPhase(mlay)) >> 3) * H + col;
        m_hi = globalWeight<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(mn) + sb);
        const std::size_t bit = std::size_t(nativeQuantisedLayoutCodeBitShift(mlay)) + idx * 12u;
        m_lo = globalWeightUnalignedU32(reinterpret_cast<const std::uint8_t*>(sc) + (bit >> 3));
        m_sh = static_cast<std::uint8_t>(bit & 7u);
    };
    const auto consume_coded = [&](unsigned t, unsigned item, int4 w, std::uint32_t qh_bits,
                                   std::uint32_t m_lo, std::uint32_t m_hi, std::uint8_t m_sh) {
        const auto* q8_blk = q8_lds + item;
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
            const std::uint32_t rw[4]{
                static_cast<std::uint32_t>(w.x), static_cast<std::uint32_t>(w.y),
                static_cast<std::uint32_t>(w.z), static_cast<std::uint32_t>(w.w)};
            const std::int32_t aa[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
                const std::uint32_t hb_lo = native_quantised::q5HighBitsToPackedBytes((qh_bits >> (g * 4u)) & 0xFu);
                const std::uint32_t hb_hi = native_quantised::q5HighBitsToPackedBytes((qh_bits >> (g * 4u + 16u)) & 0xFu);
                d = rocm_integer_contract::signedDot4(aa[g], static_cast<std::int32_t>((rw[g] & 0x0F0F0F0Fu) | hb_lo), d);
                d = rocm_integer_contract::signedDot4(aa[g + 4u], static_cast<std::int32_t>(((rw[g] >> 4) & 0x0F0F0F0Fu) | hb_hi), d);
            }
        }
        float sc_f, mn_f;
        decodeCodedQ4K5KToFloat((m_lo >> m_sh) & 0xFFFu, m_hi, sc_f, mn_f);
        lds_terms[t] = rocm_native_quantised_commit_corrected_single_scale_block(
            0.0f, d, sc_f, static_cast<std::int32_t>(act_meta.y), mn_f, __builtin_bit_cast(float, act_meta.x));
    };

    unsigned it0 = 0u, lc0 = 0u, it1 = 0u, lc1 = 0u, it2 = 0u, lc2 = 0u;
    div_col.divmod(tid, it0, lc0);
    step_il(it0, lc0, it1, lc1);
    int4 w0{}, w1{};
    std::uint32_t qh0 = 0u, qh1 = 0u, s0 = 0u, m0 = 0u, s1 = 0u, m1 = 0u;
    std::uint8_t sh0 = 0u, sh1 = 0u;
    load_coded(it0, lc0, w0, qh0, s0, m0, sh0);
    load_coded(it1, lc1, w1, qh1, s1, m1, sh1);
    consume_coded(tid, it0, w0, qh0, s0, m0, sh0);

    const unsigned sh_tid = (tid + 896u) & 1023u;
    const unsigned sh_pair = sh_tid >> 1;
    const unsigned sh_hp = sh_tid & 1u;
    const bool sh_overlapped = waveUniform(sh_rdy && shared_tasks <= 448u && routed_tasks <= 2176u);
    const bool wave_has2 = waveUniform((wave << 6) + 2048u < routed_tasks);
    const bool wave_has_sh = waveUniform(sh_overlapped && (wave >= 2u) && (((wave - 2u) << 5) < shared_tasks));
    const bool has2 = wave_has2 && (tid + 2048u < routed_tasks);
    const bool has_sh = wave_has_sh && (sh_pair < shared_tasks);
    unsigned sh_sb = 0u, sh_lc = 0u;
    if (wave_has2) {
        if (has2) {
            step_il(it1, lc1, it2, lc2);
            load_coded(it2, lc2, w0, qh0, s0, m0, sh0);
        }
    } else if (wave_has_sh) {
        if (has_sh) {
            div_col.divmod(sh_pair, sh_sb, sh_lc);
            const std::size_t sidx = std::size_t(sh_sb) * H + (owned_begin + sh_lc);
            w0 = full_hc_native::ntWeightRead<int4>(sh_pay + sidx * 32u + sh_hp * 16u);
            s0 = (sh_hp == 0u) ? globalWeight<std::uint16_t>(sh_sc + sidx) : 0u;
        }
    }
    consume_coded(tid + 1024u, it1, w1, qh1, s1, m1, sh1);
    if (wave_has2) {
        if (has2) consume_coded(tid + 2048u, it2, w0, qh0, s0, m0, sh0);
    } else if (wave_has_sh) {
        if (has_sh) {
            const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>((q8_lds + routed_items + sh_sb)->codes);
            const int4 av = ldsLoadInt4(a128, sh_hp);
            int d = 0;
            d = rocm_integer_contract::signedDot4(av.x, w0.x, d);
            d = rocm_integer_contract::signedDot4(av.y, w0.y, d);
            d = rocm_integer_contract::signedDot4(av.z, w0.z, d);
            d = rocm_integer_contract::signedDot4(av.w, w0.w, d);
            const int full_d = full_hc_native::prefixPairSumXor1(d);
            if (sh_hp == 0u) {
                lds_terms[routed_tasks + sh_pair] =
                    decoder.template native_quantised_block_contribution_from_reduced_terms_rn<19u>(
                        full_d, 0, (q8_lds + routed_items + sh_sb)->scale,
                        static_cast<std::uint16_t>(s0), 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
            }
        }
    }
    return sh_overlapped;
}

/**
 * @brief Branch-free 2-pass peeled NT Down for all other specialized codebooks
 *        (Q5_0, IQ4_NL, Q2_0, Q6_K, IQ4_XS, etc.) with overlapped Pass 2 / Q8_0 Shared Down.
 */
template<std::uint8_t DownCB, std::uint8_t SharedCB>
__device__ __forceinline__ bool fastDownPeeledGeneric(
    rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<const FastPhaseProjection> lds_descs,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<float> lds_terms,
    const FastDiv32& div_col,
    const FastDiv32& div_fb,
    unsigned owned_begin,
    unsigned count_all,
    unsigned H,
    unsigned routed_items,
    unsigned routed_tasks,
    unsigned shared_tasks,
    bool sh_rdy,
    const std::uint8_t* sh_pay,
    const std::uint16_t* sh_sc,
    unsigned tid,
    unsigned wave)
{
    const unsigned q_step = 1024u / count_all;
    const unsigned r_step = 1024u - q_step * count_all;
    const auto step_il = [&](unsigned ib, unsigned lb, unsigned& io, unsigned& lo) {
        io = ib + q_step; lo = lb + r_step;
        if (lo >= count_all) { lo -= count_all; ++io; }
    };
    const auto load_fast_op = [&](unsigned item, unsigned lc, FastBlockOperand<DownCB>& op) {
        unsigned r = 0u, b = 0u;
        div_fb.divmod(item, r, b);
        op = fastPreloadBlockPtr<DownCB, false, true>(
            lds_descs[r].payload, lds_descs[r].scales,
            lds_descs[r].mins, lds_descs[r].emins,
            lds_descs[r].metadata_layout,
            b, owned_begin + lc, H, 0u);
    };
    const auto consume_fast_op = [&](unsigned t, unsigned item, const FastBlockOperand<DownCB>& op) {
        lds_terms[t] = fastBlockContributionOptimized<DownCB, false>(decoder, op, q8_lds + item, nullptr);
    };
    unsigned it0 = 0u, lc0 = 0u, it1 = 0u, lc1 = 0u, it2 = 0u, lc2 = 0u;
    div_col.divmod(tid, it0, lc0);
    step_il(it0, lc0, it1, lc1);
    FastBlockOperand<DownCB> op0{}, op1{};
    load_fast_op(it0, lc0, op0);
    load_fast_op(it1, lc1, op1);
    consume_fast_op(tid, it0, op0);

    const bool wave_has2 = waveUniform((wave << 6) + 2048u < routed_tasks);
    const bool has2 = wave_has2 && (tid + 2048u < routed_tasks);
    if constexpr (SharedCB == 19u) {
        const unsigned sh_tid_ov = (tid + 896u) & 1023u;
        const unsigned sh_pair_ov = sh_tid_ov >> 1;
        const unsigned sh_hp_ov = sh_tid_ov & 1u;
        const bool sh_overlapped = waveUniform(sh_rdy && shared_tasks <= 448u && routed_tasks <= 2176u);
        const bool wave_has_sh = waveUniform(sh_overlapped && (wave >= 2u) && (((wave - 2u) << 5) < shared_tasks));
        const bool has_sh = wave_has_sh && (sh_pair_ov < shared_tasks);
        unsigned sh_sb = 0u, sh_lc = 0u;
        int4 sh_w{};
        std::uint16_t sh_sv = 0u;
        if (wave_has2) {
            if (has2) {
                step_il(it1, lc1, it2, lc2);
                load_fast_op(it2, lc2, op0);
            }
        } else if (wave_has_sh) {
            if (has_sh) {
                div_col.divmod(sh_pair_ov, sh_sb, sh_lc);
                const std::size_t sidx = std::size_t(sh_sb) * H + (owned_begin + sh_lc);
                sh_w = full_hc_native::ntWeightRead<int4>(sh_pay + sidx * 32u + sh_hp_ov * 16u);
                sh_sv = (sh_hp_ov == 0u) ? globalWeight<std::uint16_t>(sh_sc + sidx) : 0u;
            }
        }
        consume_fast_op(tid + 1024u, it1, op1);
        if (wave_has2) {
            if (has2) consume_fast_op(tid + 2048u, it2, op0);
        } else if (wave_has_sh) {
            if (has_sh) {
                const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>((q8_lds + routed_items + sh_sb)->codes);
                const int4 av = ldsLoadInt4(a128, sh_hp_ov);
                int d = 0;
                d = rocm_integer_contract::signedDot4(av.x, sh_w.x, d);
                d = rocm_integer_contract::signedDot4(av.y, sh_w.y, d);
                d = rocm_integer_contract::signedDot4(av.z, sh_w.z, d);
                d = rocm_integer_contract::signedDot4(av.w, sh_w.w, d);
                const int full_d = full_hc_native::prefixPairSumXor1(d);
                if (sh_hp_ov == 0u) {
                    lds_terms[routed_tasks + sh_pair_ov] =
                        decoder.template native_quantised_block_contribution_from_reduced_terms_rn<19u>(
                            full_d, 0, (q8_lds + routed_items + sh_sb)->scale, sh_sv, 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
                }
            }
        }
        return sh_overlapped;
    } else {
        if (wave_has2 && has2) {
            step_il(it1, lc1, it2, lc2);
            load_fast_op(it2, lc2, op0);
        }
        consume_fast_op(tid + 1024u, it1, op1);
        if (wave_has2 && has2) consume_fast_op(tid + 2048u, it2, op0);
        return false;
    }
}
