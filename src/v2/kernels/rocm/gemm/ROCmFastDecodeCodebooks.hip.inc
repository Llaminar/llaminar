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


/** @brief 1-byte L1-cached L2-bypass raw buffer load on GFX9; AS1 memcpy elsewhere. */
__device__ __forceinline__ std::uint8_t fastSlcBufLoadU8(
    full_hc_native::SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    return __builtin_amdgcn_raw_buffer_load_b8(
        v.rsrc, static_cast<std::int32_t>(voff), static_cast<std::int32_t>(soff), 2);
#else
    return full_hc_native::weightRead<std::uint8_t>(v.base + std::size_t(voff) + std::size_t(soff));
#endif
}

/** @brief Alignment-1 safe 8-byte L1-cached L2-bypass load (for 9B IQ2_XS / IQ2_S payloads). */
__device__ __forceinline__ std::uint64_t fastSlcBufLoadU64Unaligned(
    full_hc_native::SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    return full_hc_native::slcBufLoadU64(v, voff, soff);
#else
    return full_hc_native::weightRead<std::uint64_t>(v.base + std::size_t(voff) + std::size_t(soff));
#endif
}

/** @brief Alignment-1 safe 12-byte L1-cached L2-bypass load (for 13B IQ3_S payloads). */
__device__ __forceinline__ uint3 fastSlcBufLoadUint3Unaligned(
    full_hc_native::SlcBufferView v, std::uint32_t voff, std::uint32_t soff = 0u) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    return full_hc_native::slcBufLoadUint3(v, voff, soff);
#else
    const std::uint8_t* p = v.base + std::size_t(voff) + std::size_t(soff);
    return make_uint3(full_hc_native::weightRead<std::uint32_t>(p),
                      full_hc_native::weightRead<std::uint32_t>(p + 4u),
                      full_hc_native::weightRead<std::uint32_t>(p + 8u));
#endif
}

/**
 * @brief 3-instruction extraction of 4 packed scale-code bits from sign byte bit-7 lanes
 *        (IQ3_XXS/IQ2_XS/IQ2_XXS): `b0 | (b1<<1) | (b2<<2) | (b3<<3)` via native dot4.
 */
__device__ __forceinline__ std::uint32_t fastCode4FromSigns(std::uint32_t sgn) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    const std::int32_t hi = static_cast<std::int32_t>((sgn >> 7u) & 0x01010101u);
    return static_cast<std::uint32_t>(rocm_integer_contract::signedDot4(hi, 0x08040201, 0));
#else
    return ((sgn >> 7) & 1u) | (((sgn >> 15) & 1u) << 1) |
           (((sgn >> 23) & 1u) << 2) | (((sgn >> 31) & 1u) << 3);
#endif
}

/**
 * @brief 2-instruction canonical preparedHalfBits for inputs proved non-NaN by caller
 *        (`(sb_d & 0x7FFFu) <= 0x7C00u` checked once per wave outside the hot loop).
 */
__device__ __forceinline__ std::uint16_t fastPreparedHalfBitsNonNaN(float value) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint16_t bits = __half_as_ushort(__float2half_rn(value));
    return (bits == 0x8000u) ? std::uint16_t{0} : bits;
#else
    return ::llaminar2::native_quantised_superblock::preparedHalfBits(value);
#endif
}

/**
 * @brief 19-instruction 4-byte-parallel v_perm_b32 unpack for 16 Q2_0 weights (4 bytes -> 4 int8x4 words).
 *
 * Maps each 2-bit code {0,1,2,3} -> {-1,0,1,2} ({0xFF,0x00,0x01,0x02}) and performs a 4x4 byte transpose,
 * bit-identical to the scalar per-byte shift/mask/add/xor sequence for all 2^32 inputs.
 */
__device__ __forceinline__ void fastDecodeQ2_0Word(
    std::uint32_t w,
    std::int32_t& q0, std::int32_t& q1, std::int32_t& q2, std::int32_t& q3) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr std::uint32_t kMap = 0x020100FFu;
    const std::uint32_t p0 = __builtin_amdgcn_perm(0u, kMap, w & 0x03030303u);
    const std::uint32_t p1 = __builtin_amdgcn_perm(0u, kMap, (w >> 2u) & 0x03030303u);
    const std::uint32_t p2 = __builtin_amdgcn_perm(0u, kMap, (w >> 4u) & 0x03030303u);
    const std::uint32_t p3 = __builtin_amdgcn_perm(0u, kMap, (w >> 6u) & 0x03030303u);
    const std::uint32_t t01_lo = __builtin_amdgcn_perm(p1, p0, 0x05010400u);
    const std::uint32_t t01_hi = __builtin_amdgcn_perm(p1, p0, 0x07030602u);
    const std::uint32_t t23_lo = __builtin_amdgcn_perm(p3, p2, 0x05010400u);
    const std::uint32_t t23_hi = __builtin_amdgcn_perm(p3, p2, 0x07030602u);
    q0 = static_cast<std::int32_t>(__builtin_amdgcn_perm(t23_lo, t01_lo, 0x05040100u));
    q1 = static_cast<std::int32_t>(__builtin_amdgcn_perm(t23_lo, t01_lo, 0x07060302u));
    q2 = static_cast<std::int32_t>(__builtin_amdgcn_perm(t23_hi, t01_hi, 0x05040100u));
    q3 = static_cast<std::int32_t>(__builtin_amdgcn_perm(t23_hi, t01_hi, 0x07060302u));
#else
    auto dec = [&](unsigned g) -> std::int32_t {
        const std::uint32_t bv = (w >> (g * 8u)) & 0xFFu;
        const std::uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6) | ((bv & 0x30u) << 12) | ((bv & 0xC0u) << 18);
        return static_cast<std::int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
    };
    q0 = dec(0u); q1 = dec(1u); q2 = dec(2u); q3 = dec(3u);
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


/** @brief 512-thread split global-load / LDS-store packet to overlap IQ-grid staging inside TopK512. */
template<std::uint8_t CB>
struct FastIQGridPreload512 {
    int4 v0{}, v1{};
    std::uint64_t u64 = 0ull;
    std::uint32_t u32 = 0u;

    __device__ __forceinline__ void issue(const rocm_q8_residual::NativeDecoder& decoder, unsigned t512) {
        if constexpr (CB == 11u) {
            u32 = globalWeight<std::uint32_t>(decoder.d_iq3s_grid + t512);
        } else if constexpr (CB == 12u) {
            if (t512 < 256u) u32 = globalWeight<std::uint32_t>(decoder.d_iq3xxs_grid + t512);
        } else if constexpr (CB == 13u) {
            v0 = globalWeight<int4>(reinterpret_cast<const int4*>(decoder.d_iq2s_grid) + t512);
        } else if constexpr (CB == 14u) {
            u64 = globalWeight<std::uint64_t>(decoder.d_iq2xs_grid + t512);
        } else if constexpr (CB == 15u) {
            if (t512 < 256u) u64 = globalWeight<std::uint64_t>(decoder.d_iq2xxs_grid + t512);
        } else if constexpr (CB == 16u || CB == 17u) {
            const auto* src4 = reinterpret_cast<const int4*>(decoder.d_iq1s_grid);
            v0 = globalWeight<int4>(src4 + t512);
            v1 = globalWeight<int4>(src4 + t512 + 512u);
        } else {
            (void)decoder; (void)t512;
        }
    }

    __device__ __forceinline__ void store(LdsPtr<unsigned char> dst_lds, unsigned t512) const {
        if constexpr (CB == 11u) {
            reinterpret_cast<LdsPtr<std::uint32_t>>(dst_lds)[t512] = u32;
        } else if constexpr (CB == 12u) {
            if (t512 < 256u) reinterpret_cast<LdsPtr<std::uint32_t>>(dst_lds)[t512] = u32;
        } else if constexpr (CB == 13u) {
            auto* dst4 = reinterpret_cast<LdsPtr<RawInt4>>(dst_lds);
            RawInt4 r; r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
            dst4[t512] = r;
        } else if constexpr (CB == 14u) {
            reinterpret_cast<LdsPtr<std::uint64_t>>(dst_lds)[t512] = u64;
        } else if constexpr (CB == 15u) {
            if (t512 < 256u) reinterpret_cast<LdsPtr<std::uint64_t>>(dst_lds)[t512] = u64;
        } else if constexpr (CB == 16u || CB == 17u) {
            auto* dst4 = reinterpret_cast<LdsPtr<RawInt4>>(dst_lds);
            RawInt4 r0; r0[0] = v0.x; r0[1] = v0.y; r0[2] = v0.z; r0[3] = v0.w;
            RawInt4 r1; r1[0] = v1.x; r1[1] = v1.y; r1[2] = v1.z; r1[3] = v1.w;
            dst4[t512] = r0;
            dst4[t512 + 512u] = r1;
        } else {
            (void)dst_lds; (void)t512;
        }
    }
};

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
            const std::uint32_t signed4 = (CB == 12u || CB == 11u)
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
                (CB == 13u || CB == 14u || CB == 15u)
                    ? fastIQApplySigns4NonZero(static_cast<std::uint32_t>(grid8), signs & 0x0Fu)
                    : decoder.iq_apply_signs_4(static_cast<std::uint32_t>(grid8), static_cast<std::uint8_t>(signs & 0x0Fu)));
            const std::int32_t w1 = static_cast<std::int32_t>(
                (CB == 13u || CB == 14u || CB == 15u)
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

/** @brief Compact single-copy cold fallback loop when dynamic LDS IQ-grid staging does not fit. */
template<std::uint8_t CB>
__device__ __forceinline__ float fastCompactPartitionColdGlobalGrid(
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
    LdsPtr<const FastQ8Block48> q8_lds)
{
    float acc = 0.0f;
    const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                   NativeQuantisedMetadataRepresentation::SuperblockCoded);
    const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
    const unsigned bit_shift = waveUniform(coded ? nativeQuantisedLayoutCodeBitShift(metadata_layout) : 0u);
    const auto pay_v = full_hc_native::makeSlcBufferView(payload);
    const auto sc_v = full_hc_native::makeSlcBufferView(scales);
    const auto mn_v = full_hc_native::makeSlcBufferView(mins);
#pragma unroll 1
    for (unsigned b = b_first; b < b_last; ++b) {
        if constexpr (CB == 13u) {
            const std::uint32_t lin = b * N + col;
            const std::uint64_t r64 = fastSlcBufLoadU64Unaligned(pay_v, lin * 9u);
            const std::uint8_t b8 = fastSlcBufLoadU8(pay_v, lin * 9u + 8u);
            const std::uint16_t p = coded
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t((b + sb_phase) >> 3) * N + col)
                : full_hc_native::slcBufLoadU16(sc_v, lin << 1);
            const std::uint16_t s = coded
                ? (bit_shift == 0u
                    ? static_cast<std::uint16_t>(fastSlcBufLoadU8(sc_v, lin))
                    : static_cast<std::uint16_t>((full_hc_native::slcBufLoadU16(sc_v, lin) >> bit_shift) & 0xFFu))
                : full_hc_native::slcBufLoadU16(mn_v, lin << 1);
            FastBlockOperand<13u> op{};
            op.words[0] = static_cast<std::uint32_t>(r64);
            op.words[1] = static_cast<std::uint32_t>(r64 >> 32);
            op.words[2] = static_cast<std::uint32_t>(b8);
            op.scale_pair = std::uint32_t(p) | (std::uint32_t(s) << 16);
            acc = rocm_native_quantised_accumulate_rn(acc, fastBlockContributionOptimized<13u, false>(decoder, op, q8_lds + b, nullptr));
        } else if constexpr (CB == 15u) {
            const std::uint32_t lin = b * N + col;
            const std::uint64_t r64 = full_hc_native::slcBufLoadU64(pay_v, lin * 8u);
            const std::uint32_t sgn = static_cast<std::uint32_t>(r64 >> 32);
            const std::uint16_t p = coded
                ? ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<15u>(
                      fastCode4FromSigns(sgn),
                      full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t((b + sb_phase) >> 3) * N + col)).primary
                : full_hc_native::slcBufLoadU16(sc_v, lin << 1);
            FastBlockOperand<15u> op{};
            op.words[0] = static_cast<std::uint32_t>(r64);
            op.words[1] = sgn;
            op.scale_pair = std::uint32_t(p);
            acc = rocm_native_quantised_accumulate_rn(acc, fastBlockContributionOptimized<15u, false>(decoder, op, q8_lds + b, nullptr));
        } else {
            (void)coded; (void)sb_phase; (void)bit_shift; (void)pay_v; (void)sc_v; (void)mn_v;
            const auto cur = fastPreloadBlockPtr<CB, false>(
                payload, scales, mins, emins, metadata_layout, b, col, N, 0u);
            acc = rocm_native_quantised_accumulate_rn(
                acc, fastBlockContributionOptimized<CB, false>(decoder, cur, q8_lds + b, nullptr));
        }
    }
    return acc;
}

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
        if (__builtin_expect(coded && waveUniform((b_last - b_first) == 5u), 1)) {
            const auto pay_view = full_hc_native::makeSlcBufferView(payload);
            const auto sc_view = full_hc_native::makeSlcBufferView(scales);
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned bit_shift = waveUniform(nativeQuantisedLayoutCodeBitShift(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_first + 4u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            const std::uint32_t sb_d01 = std::uint32_t(sb_d0) | (std::uint32_t(sb_d1) << 16);
            const auto load_iq4xs = [&](unsigned bk, int4& w, std::uint16_t& c16) {
                const std::uint32_t lin = bk * N + col;
                w = full_hc_native::slcBufLoadInt4(pay_view, lin * 16u);
                const std::uint32_t bit = bit_shift + lin * 6u;
                c16 = full_hc_native::slcBufLoadU16(sc_view, bit >> 3);
            };
            const auto consume_iq4xs = [&](unsigned bk, int4 w, std::uint16_t c16) -> float {
                const std::uint32_t lin = bk * N + col;
                const unsigned b_sh = (bit_shift + lin * 6u) & 7u;
                const std::uint32_t code6 = (std::uint32_t(c16) >> b_sh) & 0x3Fu;
                const std::uint32_t sb_d = ((((bk + sb_phase) >> 3) == sb_idx0) ? sb_d01 : (sb_d01 >> 16)) & 0xFFFFu;
                FastBlockOperand<24u> op{};
                op.words[0] = static_cast<std::uint32_t>(w.x);
                op.words[1] = static_cast<std::uint32_t>(w.y);
                op.words[2] = static_cast<std::uint32_t>(w.z);
                op.words[3] = static_cast<std::uint32_t>(w.w);
                op.scale_pair = sb_d | (code6 << 16);
                return fastBlockContributionOptimized<24u, false>(decoder, op, q8_lds + bk, nullptr);
            };
            int4 w0{}, w1{};
            std::uint16_t c0 = 0u, c1 = 0u;
            load_iq4xs(b_first + 0u, w0, c0);
            load_iq4xs(b_first + 1u, w1, c1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 0u, w0, c0));
            load_iq4xs(b_first + 2u, w0, c0);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 1u, w1, c1));
            load_iq4xs(b_first + 3u, w1, c1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 2u, w0, c0));
            load_iq4xs(b_first + 4u, w0, c0);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 3u, w1, c1));
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4xs(b_first + 4u, w0, c0));
        } else {
            const auto pay_view = full_hc_native::makeSlcBufferView(payload);
            const auto sc_view = full_hc_native::makeSlcBufferView(scales);
            const auto mn_view = full_hc_native::makeSlcBufferView(mins);
            const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
            const unsigned bit_shift = waveUniform(coded ? nativeQuantisedLayoutCodeBitShift(metadata_layout) : 0u);
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const std::uint32_t lin = b * N + col;
                const int4 w = full_hc_native::slcBufLoadInt4(pay_view, lin * 16u);
                std::uint16_t p = 0u, s = 0u;
                if (coded) {
                    p = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t((b + sb_phase) >> 3) * N + col);
                    const std::uint32_t bit = bit_shift + lin * 6u;
                    s = static_cast<std::uint16_t>((full_hc_native::slcBufLoadU16(sc_view, bit >> 3) >> (bit & 7u)) & 0x3Fu);
                } else {
                    p = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
                    s = full_hc_native::slcBufLoadU16(mn_view, lin << 1);
                }
                FastBlockOperand<24u> op{};
                op.words[0] = static_cast<std::uint32_t>(w.x);
                op.words[1] = static_cast<std::uint32_t>(w.y);
                op.words[2] = static_cast<std::uint32_t>(w.z);
                op.words[3] = static_cast<std::uint32_t>(w.w);
                op.scale_pair = std::uint32_t(p) | (std::uint32_t(s) << 16);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<24u, false>(decoder, op, q8_lds + b, nullptr));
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
        // IQ3_XXS (12 B/blk, code4 in sign parity bits): hoisted superblock d + wave-uniform no_nan
        // check OUTSIDE the hot loop + 3-insn dot4 code4 + branch-free 2-in-flight slcBufLoad.
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        bool done_fast = false;
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            uint3 r0 = full_hc_native::slcBufLoadUint3(pay_view, (b_first * N + col) * 12u);
            const bool no_nan = waveUniform(
                __ballot(((sb_d0 & 0x7FFFu) > 0x7C00u) || ((sb_d1 & 0x7FFFu) > 0x7C00u)) == 0ull);
            if (__builtin_expect(no_nan, 1)) {
                const float d0_f = ::llaminar2::native_quantised_superblock::halfBitsToFloat(sb_d0);
                const float d1_f = ::llaminar2::native_quantised_superblock::halfBitsToFloat(sb_d1);
                const auto consume_iq3xxs = [&](unsigned bk, uint3 raw) -> float {
                    const std::uint32_t code4 = fastCode4FromSigns(raw.z);
                    const float d_f = (((bk + sb_phase) >> 3) == sb_idx0) ? d0_f : d1_f;
                    const std::uint16_t pri = fastPreparedHalfBitsNonNaN((d_f * (0.5f + static_cast<float>(code4))) * 0.5f);
                    FastBlockOperand<12u> op{};
                    op.words[0] = raw.x; op.words[1] = raw.y; op.words[2] = raw.z;
                    op.scale_pair = std::uint32_t(pri);
                    return fastBlockContributionOptimized<12u, UseLdsIQGrid>(decoder, op, q8_lds + bk, iq_grid_lds);
                };
                if (__builtin_expect(waveUniform((b_last - b_first) == 5u), 1)) {
                    const std::uint32_t st = N * 12u;
                    const std::uint32_t o0 = (b_first * N + col) * 12u;
                    const uint3 r1 = full_hc_native::slcBufLoadUint3(pay_view, o0 + st);
                    const uint3 r2 = full_hc_native::slcBufLoadUint3(pay_view, o0 + 2u * st);
                    const uint3 r3 = full_hc_native::slcBufLoadUint3(pay_view, o0 + 3u * st);
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b_first + 0u, r0));
                    r0 = full_hc_native::slcBufLoadUint3(pay_view, o0 + 4u * st);
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b_first + 1u, r1));
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b_first + 2u, r2));
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b_first + 3u, r3));
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3xxs(b_first + 4u, r0));
                    done_fast = true;
                }
            }
        }
        if (__builtin_expect(!done_fast, 0)) {
            const auto sc_view = full_hc_native::makeSlcBufferView(scales);
            const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const std::uint32_t lin = b * N + col;
                const uint3 raw = full_hc_native::slcBufLoadUint3(pay_view, lin * 12u);
                std::uint16_t pri = 0u;
                if (coded) {
                    const unsigned sb_idx = (b + sb_phase) >> 3;
                    const std::uint16_t sb_d = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx) * N + col);
                    pri = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<12u>(fastCode4FromSigns(raw.z), sb_d).primary;
                } else {
                    pri = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
                }
                FastBlockOperand<12u> op{};
                op.words[0] = raw.x; op.words[1] = raw.y; op.words[2] = raw.z;
                op.scale_pair = std::uint32_t(pri);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<12u, UseLdsIQGrid>(decoder, op, q8_lds + b, iq_grid_lds));
            }
        }
    } else if constexpr (CB == 15u) {
        // IQ2_XXS (8 B/blk, code4 in sign parity bits): hoisted superblock d + wave-uniform no_nan
        // outside loop + 3-insn dot4 code4 + all-5-in-flight batch preload for len==5 (1 HBM2 RTT!).
        // Compact: len != 5 shares the single general fallback loop (saves ~2.5 KB .text for L1I!).
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        bool done_fast = false;
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            if (__builtin_expect(waveUniform((b_last - b_first) == 5u), 1)) {
                const std::uint32_t st = N * 8u;
                const std::uint32_t o0 = (b_first * N + col) * 8u;
                const std::uint64_t r0 = full_hc_native::slcBufLoadU64(pay_view, o0);
                const std::uint64_t r1 = full_hc_native::slcBufLoadU64(pay_view, o0 + st);
                const std::uint64_t r2 = full_hc_native::slcBufLoadU64(pay_view, o0 + 2u * st);
                const std::uint64_t r3 = full_hc_native::slcBufLoadU64(pay_view, o0 + 3u * st);
                const std::uint64_t r4 = full_hc_native::slcBufLoadU64(pay_view, o0 + 4u * st);
                const bool no_nan = waveUniform(
                    __ballot(((sb_d0 & 0x7FFFu) > 0x7C00u) || ((sb_d1 & 0x7FFFu) > 0x7C00u)) == 0ull);
                if (__builtin_expect(no_nan, 1)) {
                    const float d0_f = ::llaminar2::native_quantised_superblock::halfBitsToFloat(sb_d0);
                    const float d1_f = ::llaminar2::native_quantised_superblock::halfBitsToFloat(sb_d1);
                    const auto cons = [&](unsigned bk, std::uint64_t raw) -> float {
                        const std::uint32_t w0 = static_cast<std::uint32_t>(raw);
                        const std::uint32_t sgn = static_cast<std::uint32_t>(raw >> 32);
                        const std::uint32_t code4 = fastCode4FromSigns(sgn);
                        const float d_f = (((bk + sb_phase) >> 3) == sb_idx0) ? d0_f : d1_f;
                        const std::uint16_t pri = fastPreparedHalfBitsNonNaN((d_f * (0.5f + static_cast<float>(code4))) * 0.25f);
                        FastBlockOperand<15u> op{};
                        op.words[0] = w0; op.words[1] = sgn;
                        op.scale_pair = std::uint32_t(pri);
                        return fastBlockContributionOptimized<15u, UseLdsIQGrid>(decoder, op, q8_lds + bk, iq_grid_lds);
                    };
                    acc = rocm_native_quantised_accumulate_rn(acc, cons(b_first + 0u, r0));
                    acc = rocm_native_quantised_accumulate_rn(acc, cons(b_first + 1u, r1));
                    acc = rocm_native_quantised_accumulate_rn(acc, cons(b_first + 2u, r2));
                    acc = rocm_native_quantised_accumulate_rn(acc, cons(b_first + 3u, r3));
                    acc = rocm_native_quantised_accumulate_rn(acc, cons(b_first + 4u, r4));
                    done_fast = true;
                }
            }
        }
        if (__builtin_expect(!done_fast, 0)) {
            const auto sc_view = full_hc_native::makeSlcBufferView(scales);
            const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const std::uint32_t lin = b * N + col;
                const std::uint64_t raw = full_hc_native::slcBufLoadU64(pay_view, lin * 8u);
                const std::uint32_t w0 = static_cast<std::uint32_t>(raw);
                const std::uint32_t sgn = static_cast<std::uint32_t>(raw >> 32);
                std::uint16_t pri = 0u;
                if (coded) {
                    const unsigned sb_idx = (b + sb_phase) >> 3;
                    const std::uint16_t sb_d = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx) * N + col);
                    pri = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<15u>(fastCode4FromSigns(sgn), sb_d).primary;
                } else {
                    pri = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
                }
                FastBlockOperand<15u> op{};
                op.words[0] = w0; op.words[1] = sgn;
                op.scale_pair = std::uint32_t(pri);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<15u, UseLdsIQGrid>(decoder, op, q8_lds + b, iq_grid_lds));
            }
        }
    } else if constexpr (CB == 14u) {
        // IQ2_XS (9 B/blk, code8 in parity bits + byte[4] upper nibble): hoisted d + wave-uniform no_nan
        // outside loop + 3-insn dot4 code4 + 3-in-flight slcBufLoad for len>=3 (1-RTT tail!).
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        bool done_fast = false;
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            const auto load_iq2xs = [&](unsigned bk, std::uint64_t& r64, std::uint8_t& b8) {
                const std::uint32_t off = (bk * N + col) * 9u;
                r64 = fastSlcBufLoadU64Unaligned(pay_view, off);
                b8 = fastSlcBufLoadU8(pay_view, off + 8u);
            };
            std::uint64_t r0 = 0ull, r1 = 0ull, r2 = 0ull;
            std::uint8_t t0 = 0u, t1 = 0u, t2 = 0u;
            load_iq2xs(b_first, r0, t0);
            const bool no_nan = waveUniform(
                __ballot(((sb_d0 & 0x7FFFu) > 0x7C00u) || ((sb_d1 & 0x7FFFu) > 0x7C00u)) == 0ull);
            if (__builtin_expect(no_nan, 1)) {
                const float d0_f = ::llaminar2::native_quantised_superblock::halfBitsToFloat(sb_d0);
                const float d1_f = ::llaminar2::native_quantised_superblock::halfBitsToFloat(sb_d1);
                const auto consume_iq2xs = [&](unsigned bk, std::uint64_t r64, std::uint8_t b8) -> float {
                    const std::uint32_t w0 = static_cast<std::uint32_t>(r64);
                    const std::uint32_t w1 = static_cast<std::uint32_t>(r64 >> 32);
                    const std::uint32_t w2 = static_cast<std::uint32_t>(b8);
                    const std::uint32_t sgn = (w1 >> 8) | (w2 << 24);
                    const std::uint32_t c_lo = fastCode4FromSigns(sgn);
                    const std::uint32_t c_hi = (w1 >> 4) & 0xFu;
                    const float d_f = (((bk + sb_phase) >> 3) == sb_idx0) ? d0_f : d1_f;
                    const std::uint16_t pri = fastPreparedHalfBitsNonNaN((d_f * (0.5f + static_cast<float>(c_lo))) * 0.25f);
                    const std::uint16_t sec = fastPreparedHalfBitsNonNaN((d_f * (0.5f + static_cast<float>(c_hi))) * 0.25f);
                    FastBlockOperand<14u> op{};
                    op.words[0] = w0; op.words[1] = w1; op.words[2] = w2;
                    op.scale_pair = std::uint32_t(pri) | (std::uint32_t(sec) << 16);
                    return fastBlockContributionOptimized<14u, UseLdsIQGrid>(decoder, op, q8_lds + bk, iq_grid_lds);
                };
                if (__builtin_expect(waveUniform((b_last - b_first) == 5u), 1)) {
                    std::uint64_t r3 = 0ull, r4 = 0ull;
                    std::uint8_t t3 = 0u, t4 = 0u;
                    load_iq2xs(b_first + 1u, r1, t1);
                    load_iq2xs(b_first + 2u, r2, t2);
                    load_iq2xs(b_first + 3u, r3, t3);
                    load_iq2xs(b_first + 4u, r4, t4);
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2xs(b_first + 0u, r0, t0));
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2xs(b_first + 1u, r1, t1));
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2xs(b_first + 2u, r2, t2));
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2xs(b_first + 3u, r3, t3));
                    acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2xs(b_first + 4u, r4, t4));
                    done_fast = true;
                }
            }
        }
        if (__builtin_expect(!done_fast, 0)) {
            const auto sc_view = full_hc_native::makeSlcBufferView(scales);
            const auto mn_view = full_hc_native::makeSlcBufferView(mins);
            const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const std::uint32_t lin = b * N + col;
                const std::uint32_t off = lin * 9u;
                const std::uint64_t r64 = fastSlcBufLoadU64Unaligned(pay_view, off);
                const std::uint8_t b8 = fastSlcBufLoadU8(pay_view, off + 8u);
                const std::uint32_t w0 = static_cast<std::uint32_t>(r64);
                const std::uint32_t w1 = static_cast<std::uint32_t>(r64 >> 32);
                const std::uint32_t w2 = static_cast<std::uint32_t>(b8);
                std::uint32_t sp = 0u;
                if (coded) {
                    const unsigned sb_idx = (b + sb_phase) >> 3;
                    const std::uint16_t sb_d = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx) * N + col);
                    const std::uint32_t sgn = (w1 >> 8) | (w2 << 24);
                    const std::uint32_t code8 = fastCode4FromSigns(sgn) | (w1 & 0xF0u);
                    const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<14u>(code8, sb_d);
                    sp = std::uint32_t(meta.primary) | (std::uint32_t(meta.secondary) << 16);
                } else {
                    const std::uint16_t p = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
                    const std::uint16_t s = full_hc_native::slcBufLoadU16(mn_view, lin << 1);
                    sp = std::uint32_t(p) | (std::uint32_t(s) << 16);
                }
                FastBlockOperand<14u> op{};
                op.words[0] = w0; op.words[1] = w1; op.words[2] = w2;
                op.scale_pair = sp;
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<14u, UseLdsIQGrid>(decoder, op, q8_lds + b, iq_grid_lds));
            }
        }
    } else if constexpr (CB == 13u) {
        // IQ2_S (9 B/blk + 8-bit source-scale code plane): hoisted superblock d + 3-in-flight slcBufLoad,
        // byte load when bit_shift==0 (eliminates cross-line U16 touch at lane 31), ZERO flat_load.
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        const auto sc_view = full_hc_native::makeSlcBufferView(scales);
        if (__builtin_expect(coded && waveUniform((b_last - b_first) == 5u) &&
                             waveUniform(nativeQuantisedLayoutCodeBitShift(metadata_layout) == 0u), 1)) {
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            const auto load_iq2s = [&](unsigned bk, std::uint64_t& r64, std::uint8_t& b8, std::uint8_t& c8) {
                const std::uint32_t lin = bk * N + col;
                const std::uint32_t off = lin * 9u;
                r64 = fastSlcBufLoadU64Unaligned(pay_view, off);
                b8 = fastSlcBufLoadU8(pay_view, off + 8u);
                c8 = fastSlcBufLoadU8(sc_view, lin);
            };
            const auto consume_iq2s = [&](unsigned bk, std::uint64_t r64, std::uint8_t b8, std::uint8_t c8) -> float {
                const std::uint16_t sb_d = (((bk + sb_phase) >> 3) == sb_idx0) ? sb_d0 : sb_d1;
                FastBlockOperand<13u> op{};
                op.words[0] = static_cast<std::uint32_t>(r64);
                op.words[1] = static_cast<std::uint32_t>(r64 >> 32);
                op.words[2] = static_cast<std::uint32_t>(b8);
                op.scale_pair = std::uint32_t(sb_d) | (std::uint32_t(c8) << 16);
                return fastBlockContributionOptimized<13u, UseLdsIQGrid>(decoder, op, q8_lds + bk, iq_grid_lds);
            };
            std::uint64_t r0 = 0ull, r1 = 0ull;
            std::uint8_t t0 = 0u, t1 = 0u, c0 = 0u, c1 = 0u;
            load_iq2s(b_first + 0u, r0, t0, c0);
            load_iq2s(b_first + 1u, r1, t1, c1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2s(b_first + 0u, r0, t0, c0));
            load_iq2s(b_first + 2u, r0, t0, c0);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2s(b_first + 1u, r1, t1, c1));
            load_iq2s(b_first + 3u, r1, t1, c1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2s(b_first + 2u, r0, t0, c0));
            load_iq2s(b_first + 4u, r0, t0, c0);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2s(b_first + 3u, r1, t1, c1));
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq2s(b_first + 4u, r0, t0, c0));
        } else {
            const auto mn_view = full_hc_native::makeSlcBufferView(mins);
            const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
            const unsigned bit_shift = waveUniform(coded ? nativeQuantisedLayoutCodeBitShift(metadata_layout) : 0u);
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const std::uint32_t lin = b * N + col;
                const std::uint32_t off = lin * 9u;
                const std::uint64_t r64 = fastSlcBufLoadU64Unaligned(pay_view, off);
                const std::uint8_t b8 = fastSlcBufLoadU8(pay_view, off + 8u);
                std::uint16_t p = 0u, s = 0u;
                if (coded) {
                    const unsigned sb_idx = (b + sb_phase) >> 3;
                    p = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx) * N + col);
                    s = (bit_shift == 0u ? static_cast<std::uint16_t>(fastSlcBufLoadU8(sc_view, lin)) : static_cast<std::uint16_t>((full_hc_native::slcBufLoadU16(sc_view, lin) >> bit_shift) & 0xFFu));
                } else {
                    p = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
                    s = full_hc_native::slcBufLoadU16(mn_view, lin << 1);
                }
                FastBlockOperand<13u> op{};
                op.words[0] = static_cast<std::uint32_t>(r64);
                op.words[1] = static_cast<std::uint32_t>(r64 >> 32);
                op.words[2] = static_cast<std::uint32_t>(b8);
                op.scale_pair = std::uint32_t(p) | (std::uint32_t(s) << 16);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<13u, UseLdsIQGrid>(decoder, op, q8_lds + b, iq_grid_lds));
            }
        }
    } else if constexpr (CB == 11u) {
        // IQ3_S (13 B/blk + 4-bit source-scale code plane): hoisted superblock d + slcBufLoad b+=2, ZERO flat_load.
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        const auto sc_view = full_hc_native::makeSlcBufferView(scales);
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned bit_shift = waveUniform(nativeQuantisedLayoutCodeBitShift(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const std::uint16_t sb_d0 = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx0) * N + col);
            const std::uint16_t sb_d1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx_end) * N + col)
                : sb_d0;
            const auto load_iq3s = [&](unsigned bk, uint3& r3, std::uint8_t& b12, std::uint16_t& c16) {
                const std::uint32_t lin = bk * N + col;
                const std::uint32_t off = lin * 13u;
                r3 = fastSlcBufLoadUint3Unaligned(pay_view, off);
                b12 = fastSlcBufLoadU8(pay_view, off + 12u);
                c16 = full_hc_native::slcBufLoadU16(sc_view, (bit_shift + lin * 4u) >> 3);
            };
            const auto consume_iq3s = [&](unsigned bk, uint3 r3, std::uint8_t b12, std::uint16_t c16) -> float {
                const std::uint32_t lin = bk * N + col;
                const unsigned b_sh = (bit_shift + lin * 4u) & 7u;
                const std::uint32_t code4 = (static_cast<std::uint32_t>(c16) >> b_sh) & 0xFu;
                const std::uint16_t sb_d = (((bk + sb_phase) >> 3) == sb_idx0) ? sb_d0 : sb_d1;
                FastBlockOperand<11u> op{};
                op.words[0] = r3.x; op.words[1] = r3.y; op.words[2] = r3.z; op.words[3] = static_cast<std::uint32_t>(b12);
                op.scale_pair = std::uint32_t(sb_d) | (code4 << 16);
                return fastBlockContributionOptimized<11u, UseLdsIQGrid>(decoder, op, q8_lds + bk, iq_grid_lds);
            };
            uint3 r0{}, r1{};
            std::uint8_t t0 = 0u, t1 = 0u;
            std::uint16_t c0 = 0u, c1 = 0u;
            load_iq3s(b_first, r0, t0, c0);
            unsigned b = b_first;
#pragma unroll 1
            for (; b + 2u < b_last; b += 2u) {
                load_iq3s(b + 1u, r1, t1, c1);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3s(b, r0, t0, c0));
                load_iq3s(b + 2u, r0, t0, c0);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3s(b + 1u, r1, t1, c1));
            }
            const bool has1 = (b + 1u < b_last);
            if (has1) load_iq3s(b + 1u, r1, t1, c1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3s(b, r0, t0, c0));
            if (has1) acc = rocm_native_quantised_accumulate_rn(acc, consume_iq3s(b + 1u, r1, t1, c1));
        } else {
            const auto mn_view = full_hc_native::makeSlcBufferView(mins);
            const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
            const unsigned bit_shift = waveUniform(coded ? nativeQuantisedLayoutCodeBitShift(metadata_layout) : 0u);
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const std::uint32_t lin = b * N + col;
                const std::uint32_t off = lin * 13u;
                const uint3 r3 = fastSlcBufLoadUint3Unaligned(pay_view, off);
                const std::uint8_t b12 = fastSlcBufLoadU8(pay_view, off + 12u);
                std::uint16_t p = 0u, s = 0u;
                if (coded) {
                    const unsigned sb_idx = (b + sb_phase) >> 3;
                    const std::uint32_t bit = bit_shift + lin * 4u;
                    p = full_hc_native::ntWeightRead<std::uint16_t>(mins + std::size_t(sb_idx) * N + col);
                    s = static_cast<std::uint16_t>((full_hc_native::slcBufLoadU16(sc_view, bit >> 3) >> (bit & 7u)) & 0xFu);
                } else {
                    p = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
                    s = full_hc_native::slcBufLoadU16(mn_view, lin << 1);
                }
                FastBlockOperand<11u> op{};
                op.words[0] = r3.x; op.words[1] = r3.y; op.words[2] = r3.z; op.words[3] = static_cast<std::uint32_t>(b12);
                op.scale_pair = std::uint32_t(p) | (std::uint32_t(s) << 16);
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<11u, UseLdsIQGrid>(decoder, op, q8_lds + b, iq_grid_lds));
            }
        }
    } else if constexpr (CB == 4u || CB == kNativeQuantisedMXFP4Codebook) {
        // Direct per-block IQ4_NL (16B + FP16) / MXFP4 (16B + E8M0): compact 2-in-flight slcBufLoad
        // (avoids L1I bloat vs peeled/b+=2 unrolling while keeping L1-cached L2-bypass loads).
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        const auto sc_view = full_hc_native::makeSlcBufferView(scales);
        using ScT = std::conditional_t<CB == kNativeQuantisedMXFP4Codebook, std::uint8_t, std::uint16_t>;
        const auto load_iq4 = [&](unsigned bk, int4& w, ScT& s) {
            const std::uint32_t lin = bk * N + col;
            w = full_hc_native::slcBufLoadInt4(pay_view, lin * 16u);
            if constexpr (CB == kNativeQuantisedMXFP4Codebook)
                s = fastSlcBufLoadU8(sc_view, lin);
            else
                s = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
        };
        const auto consume_iq4 = [&](unsigned bk, int4 w, ScT s) -> float {
            FastBlockOperand<CB> op{};
            op.words[0] = static_cast<std::uint32_t>(w.x);
            op.words[1] = static_cast<std::uint32_t>(w.y);
            op.words[2] = static_cast<std::uint32_t>(w.z);
            op.words[3] = static_cast<std::uint32_t>(w.w);
            if constexpr (CB == kNativeQuantisedMXFP4Codebook) {
                op.scale_pair = std::uint32_t(::llaminar2::mxfp4::powerOfTwoBF16Word(s));
            } else {
                unsigned su = s;
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(su));
#endif
                op.scale_pair = su;
            }
            return fastBlockContributionOptimized<CB, false>(decoder, op, q8_lds + bk, nullptr);
        };
        int4 w_cur{}, w_nxt{};
        ScT s_cur = 0u, s_nxt = 0u;
        load_iq4(b_first, w_cur, s_cur);
        unsigned b = b_first;
#pragma unroll 1
        for (; b + 1u < b_last; ++b) {
            load_iq4(b + 1u, w_nxt, s_nxt);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4(b, w_cur, s_cur));
            w_cur = w_nxt;
            s_cur = s_nxt;
        }
        acc = rocm_native_quantised_accumulate_rn(acc, consume_iq4(b, w_cur, s_cur));
    } else if constexpr (CB == kNativeQuantisedQ2_0Codebook) {
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        const auto sc_view = full_hc_native::makeSlcBufferView(scales);
        const auto load_q2 = [&](unsigned bk, std::uint64_t& r64, std::uint16_t& s16) {
            const std::uint32_t lin = bk * N + col;
            r64 = full_hc_native::slcBufLoadU64(pay_view, lin * 8u);
            s16 = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
        };
        const auto consume_q2 = [&](unsigned bk, std::uint64_t r64, std::uint16_t s16) -> float {
            const auto* q8_blk = q8_lds + bk;
            const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
            const int4 a0 = ldsLoadInt4(a128, 0u);
            const int4 a1 = ldsLoadInt4(a128, 1u);
            std::int32_t q0, q1, q2, q3, q4, q5, q6, q7;
            fastDecodeQ2_0Word(static_cast<std::uint32_t>(r64), q0, q1, q2, q3);
            int d = 0;
            d = rocm_integer_contract::signedDot4(a0.x, q0, d);
            d = rocm_integer_contract::signedDot4(a0.y, q1, d);
            d = rocm_integer_contract::signedDot4(a0.z, q2, d);
            d = rocm_integer_contract::signedDot4(a0.w, q3, d);
            fastDecodeQ2_0Word(static_cast<std::uint32_t>(r64 >> 32), q4, q5, q6, q7);
            d = rocm_integer_contract::signedDot4(a1.x, q4, d);
            d = rocm_integer_contract::signedDot4(a1.y, q5, d);
            d = rocm_integer_contract::signedDot4(a1.z, q6, d);
            d = rocm_integer_contract::signedDot4(a1.w, q7, d);
            unsigned su = s16;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(su));
#endif
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<kNativeQuantisedQ2_0Codebook>(
                d, 0, q8_blk->scale, static_cast<std::uint16_t>(su), 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
        };
        std::uint64_t r0 = 0ull, r1 = 0ull;
        std::uint16_t s0 = 0u, s1 = 0u;
        load_q2(b_first, r0, s0);
        unsigned b = b_first;
#pragma unroll 1
        for (; b + 2u < b_last; b += 2u) {
            load_q2(b + 1u, r1, s1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_q2(b, r0, s0));
            load_q2(b + 2u, r0, s0);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_q2(b + 1u, r1, s1));
        }
        const bool has1 = (b + 1u < b_last);
        if (has1) load_q2(b + 1u, r1, s1);
        acc = rocm_native_quantised_accumulate_rn(acc, consume_q2(b, r0, s0));
        if (has1) acc = rocm_native_quantised_accumulate_rn(acc, consume_q2(b + 1u, r1, s1));
    } else if constexpr (CB == 7u) {
        // Q5_K / Q5_1 (20B): hoisted superblock d|dmin + slcBufLoad b+=2 ping-pong, ZERO flat_load.
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(metadata_layout) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        const auto sc_view = full_hc_native::makeSlcBufferView(scales);
        if (__builtin_expect(coded && (b_last - b_first) <= 8u, 1)) {
            const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(metadata_layout));
            const unsigned bit_shift = waveUniform(nativeQuantisedLayoutCodeBitShift(metadata_layout));
            const unsigned sb_idx0 = (b_first + sb_phase) >> 3;
            const unsigned sb_idx_end = (b_last - 1u + sb_phase) >> 3;
            const auto* mn32 = reinterpret_cast<const std::uint32_t*>(mins);
            const std::uint32_t sb_w0 = full_hc_native::ntWeightRead<std::uint32_t>(mn32 + std::size_t(sb_idx0) * N + col);
            const std::uint32_t sb_w1 = (sb_idx_end != sb_idx0)
                ? full_hc_native::ntWeightRead<std::uint32_t>(mn32 + std::size_t(sb_idx_end) * N + col)
                : sb_w0;
            const auto load_q5k = [&](unsigned bk, int4& w, std::uint32_t& qh, std::uint32_t& c32) {
                const std::uint32_t lin = bk * N + col;
                w = full_hc_native::slcBufLoadInt4(pay_view, lin * 20u);
                qh = full_hc_native::slcBufLoadU32(pay_view, lin * 20u + 16u);
                c32 = full_hc_native::slcBufLoadU32(sc_view, (bit_shift + lin * 12u) >> 3);
            };
            const auto consume_q5k = [&](unsigned bk, int4 w, std::uint32_t qh, std::uint32_t c32) -> float {
                const std::uint32_t lin = bk * N + col;
                const unsigned m_sh = (bit_shift + lin * 12u) & 7u;
                const std::uint32_t sb_w = (((bk + sb_phase) >> 3) == sb_idx0) ? sb_w0 : sb_w1;
                const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<7u>((c32 >> m_sh) & 0xFFFu, sb_w);
                FastBlockOperand<7u> op{};
                op.words[0] = static_cast<std::uint32_t>(w.x);
                op.words[1] = static_cast<std::uint32_t>(w.y);
                op.words[2] = static_cast<std::uint32_t>(w.z);
                op.words[3] = static_cast<std::uint32_t>(w.w);
                op.words[4] = qh;
                op.scale_pair = std::uint32_t(meta.primary) | (std::uint32_t(meta.secondary) << 16);
                return fastBlockContributionOptimized<7u, false>(decoder, op, q8_lds + bk, nullptr);
            };
            int4 w0{}, w1{};
            std::uint32_t q0 = 0u, q1 = 0u, c0 = 0u, c1 = 0u;
            load_q5k(b_first, w0, q0, c0);
            unsigned b = b_first;
#pragma unroll 1
            for (; b + 2u < b_last; b += 2u) {
                load_q5k(b + 1u, w1, q1, c1);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_q5k(b, w0, q0, c0));
                load_q5k(b + 2u, w0, q0, c0);
                acc = rocm_native_quantised_accumulate_rn(acc, consume_q5k(b + 1u, w1, q1, c1));
            }
            const bool has1 = (b + 1u < b_last);
            if (has1) load_q5k(b + 1u, w1, q1, c1);
            acc = rocm_native_quantised_accumulate_rn(acc, consume_q5k(b, w0, q0, c0));
            if (has1) acc = rocm_native_quantised_accumulate_rn(acc, consume_q5k(b + 1u, w1, q1, c1));
        } else {
            const auto mn_view = full_hc_native::makeSlcBufferView(mins);
            const unsigned sb_phase = waveUniform(coded ? nativeQuantisedLayoutPhase(metadata_layout) : 0u);
            const unsigned bit_shift = waveUniform(coded ? nativeQuantisedLayoutCodeBitShift(metadata_layout) : 0u);
#pragma unroll 1
            for (unsigned b = b_first; b < b_last; ++b) {
                const std::uint32_t lin = b * N + col;
                const int4 w = full_hc_native::slcBufLoadInt4(pay_view, lin * 20u);
                const std::uint32_t qh = full_hc_native::slcBufLoadU32(pay_view, lin * 20u + 16u);
                std::uint32_t sp = 0u;
                if (coded) {
                    const unsigned sb_idx = (b + sb_phase) >> 3;
                    const std::uint32_t sb_w = full_hc_native::ntWeightRead<std::uint32_t>(
                        reinterpret_cast<const std::uint32_t*>(mins) + std::size_t(sb_idx) * N + col);
                    const std::uint32_t bit = bit_shift + lin * 12u;
                    const std::uint32_t c32 = full_hc_native::slcBufLoadU32(sc_view, bit >> 3);
                    const auto meta = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<7u>((c32 >> (bit & 7u)) & 0xFFFu, sb_w);
                    sp = std::uint32_t(meta.primary) | (std::uint32_t(meta.secondary) << 16);
                } else {
                    const std::uint16_t p = full_hc_native::slcBufLoadU16(sc_view, lin << 1);
                    const std::uint16_t s = full_hc_native::slcBufLoadU16(mn_view, lin << 1);
                    sp = std::uint32_t(p) | (std::uint32_t(s) << 16);
                }
                FastBlockOperand<7u> op{};
                op.words[0] = static_cast<std::uint32_t>(w.x);
                op.words[1] = static_cast<std::uint32_t>(w.y);
                op.words[2] = static_cast<std::uint32_t>(w.z);
                op.words[3] = static_cast<std::uint32_t>(w.w);
                op.words[4] = qh;
                op.scale_pair = sp;
                acc = rocm_native_quantised_accumulate_rn(
                    acc, fastBlockContributionOptimized<7u, false>(decoder, op, q8_lds + b, nullptr));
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

