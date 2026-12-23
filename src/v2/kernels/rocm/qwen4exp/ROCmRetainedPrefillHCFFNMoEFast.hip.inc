// Fast compile-time-specialized (3 CTAs/CU, 0B spills) routed MoE GateUp & Down phases.
// Included ONLY by fast shards (never by ShardGen.hip -> zero universal rebuilds!).
    template <int CB>
    inline constexpr bool kFastIsAsym = (CB == 5 || CB == 7 || CB == 16);

    template <int CB>
    inline constexpr bool kFastIsDualSym = (CB == 8 || CB == 9 || CB == 13 || CB == 14);

    template <int CB>
    inline constexpr bool kFastIsSBCodedCapable =
        (CB == 5 || CB == 7 || CB == 8 || CB == 9 || CB == 11 || CB == 12 ||
         CB == 13 || CB == 14 || CB == 15 || CB == 16 || CB == 24);

    template <int CB>
    inline constexpr bool kFastSBHasDmin = (CB == 5 || CB == 7);

    template <int CB>
    struct FastWeightBlock
    {
        uint4 p0{};
        uint4 p1{};
        uint32_t qh = 0u;
        uint32_t sc_mn = 0u;  ///< Per-block: primary scale u16 (unpacked -> zero fetch vmcnt stall!); SuperblockCoded: raw code word.
        uint32_t mn_raw = 0u; ///< Per-block: secondary min/code u16 kept separate from sc_mn so LLVM overlaps prefetch with v_dot4!
    };

    /**
     * @brief Branchless GFX9 FP16 scale canonicalization matching preparedHalfBits on all non-NaN inputs.
     * Eliminates LLVM's 14-instruction s_andn2_saveexec_b64 NaN-payload branch per block while
     * canonicalizing -0.0h -> +0.0h via IEEE-754 RNE `v_pk_add_f16 dst, dst, 0` (same as Q4_K/Q5_K).
     */
    __device__ __forceinline__ float fastPreparedHalfF32(float v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        std::uint32_t pk = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(v)));
        __asm__("v_pk_add_f16 %0, %0, 0" : "+v"(pk));
        return __half2float(__ushort_as_half(static_cast<std::uint16_t>(pk)));
#else
        return __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(v)));
#endif
    }

    __device__ __forceinline__ void fastPreparedHalfPairF32(float lo, float hi, float &out_lo, float &out_hi) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        std::uint32_t pk = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(lo))) |
                           (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16u);
        __asm__("v_pk_add_f16 %0, %0, 0" : "+v"(pk));
        const float2 f2 = __half22float2(__builtin_bit_cast(__half2, pk));
        out_lo = f2.x;
        out_hi = f2.y;
#else
        out_lo = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(lo)));
        out_hi = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(hi)));
#endif
    }

    __device__ __forceinline__ std::uint32_t fastBytePerm(
        std::uint32_t a, std::uint32_t b, std::uint32_t s) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const std::uint32_t select =
            (s & 7u) | ((s & 0x70u) << 4u) | ((s & 0x700u) << 8u) | ((s & 0x7000u) << 12u);
        return __builtin_amdgcn_perm(b, a, select);
#else
        const std::uint8_t bytes[8] = {
            static_cast<std::uint8_t>(a), static_cast<std::uint8_t>(a >> 8),
            static_cast<std::uint8_t>(a >> 16), static_cast<std::uint8_t>(a >> 24),
            static_cast<std::uint8_t>(b), static_cast<std::uint8_t>(b >> 8),
            static_cast<std::uint8_t>(b >> 16), static_cast<std::uint8_t>(b >> 24)};
        return static_cast<std::uint32_t>(bytes[s & 7u]) |
               (static_cast<std::uint32_t>(bytes[(s >> 4) & 7u]) << 8u) |
               (static_cast<std::uint32_t>(bytes[(s >> 8) & 7u]) << 16u) |
               (static_cast<std::uint32_t>(bytes[(s >> 12) & 7u]) << 24u);
#endif
    }

    /** @brief Pure-register v_perm_b32 IQ4_NL / IQ4_XS nibble LUT expand (zero memory LUT loads, 0-ULP exact). */
    __device__ __forceinline__ void fastIQ4NLDecodeWord(
        std::uint32_t w, std::uint32_t &out_lo, std::uint32_t &out_hi) noexcept
    {
        constexpr std::uint32_t kLut0 = 0xbfad9881u; // vals[0..3]
        constexpr std::uint32_t kLut1 = 0xf6eaddcfu; // vals[4..7]
        constexpr std::uint32_t kLut2 = 0x26190d01u; // vals[8..11]
        constexpr std::uint32_t kLut3 = 0x71594535u; // vals[12..15]
#if defined(__HIP_DEVICE_COMPILE__)
        // Direct byte-aligned v_perm_b32: lo nibbles already sit at bytes 0..3 -> 6 v_perm_b32 total (5.4x fewer VALU!).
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
        const std::uint32_t halves = 0x32103210u | ((w >> 1u) & 0x44444444u);
        const std::uint32_t first = fastBytePerm(
            fastBytePerm(kLut0, kLut1, w),
            fastBytePerm(kLut2, kLut3, w), halves);
        const std::uint32_t last = fastBytePerm(
            fastBytePerm(kLut0, kLut1, w >> 16u),
            fastBytePerm(kLut2, kLut3, w >> 16u), halves >> 16u);
        out_lo = fastBytePerm(first, last, 0x6420u);
        out_hi = fastBytePerm(first, last, 0x7531u);
#endif
    }

    /** @brief Pure-register v_perm_b32 MXFP4 (doubled E2M1) nibble LUT expand (zero memory LUT loads, 0-ULP exact). */
    __device__ __forceinline__ void fastMXFP4DecodeWord(
        std::uint32_t w, std::uint32_t &out_lo, std::uint32_t &out_hi) noexcept
    {
        constexpr std::uint32_t kLut0 = 0x03020100u; // {0, 1, 2, 3}
        constexpr std::uint32_t kLut1 = 0x0c080604u; // {4, 6, 8, 12}
        constexpr std::uint32_t kLut2 = 0xfdfeff00u; // {0, -1, -2, -3}
        constexpr std::uint32_t kLut3 = 0xf4f8fafcu; // {-4, -6, -8, -12}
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
        const std::uint32_t halves = 0x32103210u | ((w >> 1u) & 0x44444444u);
        const std::uint32_t first = fastBytePerm(
            fastBytePerm(kLut0, kLut1, w),
            fastBytePerm(kLut2, kLut3, w), halves);
        const std::uint32_t last = fastBytePerm(
            fastBytePerm(kLut0, kLut1, w >> 16u),
            fastBytePerm(kLut2, kLut3, w >> 16u), halves >> 16u);
        out_lo = fastBytePerm(first, last, 0x6420u);
        out_hi = fastBytePerm(first, last, 0x7531u);
#endif
    }

    /** @brief Pure-register Q6_K word decode (used when LDS sQhLut is not staged, e.g. Routed Down). */
    __device__ __forceinline__ std::int32_t fastDecodeQ6Word(
        std::uint32_t raw_unmasked, std::uint32_t qh_byte) noexcept
    {
#if defined(__GFX9__)
        const std::uint32_t lo4 = qh_byte & 0xFu;
        const std::uint32_t hi4 = (qh_byte >> 4u) & 0xFu;
        std::uint32_t m_lo, sel, hi_bits;
        __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_lo) : "s"(0x00000041u), "v"(lo4));
        __asm__("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(sel) : "s"(0x00410000u), "v"(hi4), "v"(m_lo));
        sel &= 0x03030303u;
        __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(hi_bits) : "s"(0x1000F0E0u), "v"(sel));
        return static_cast<std::int32_t>((raw_unmasked & 0x0F0F0F0Fu) | hi_bits);
#else
        const std::uint32_t qh4 =
            ((qh_byte & 0x03u) << 4u) |
            ((qh_byte & 0x0Cu) << 10u) |
            ((qh_byte & 0x30u) << 16u) |
            ((qh_byte & 0xC0u) << 22u);
        const std::uint32_t u = (raw_unmasked & 0x0F0F0F0Fu) | qh4;
        return static_cast<std::int32_t>((u + 0x60606060u) ^ 0x80808080u);
#endif
    }

    __device__ __forceinline__ uint4 loadSAddrU4Align4(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4_a4 = std::uint32_t __attribute__((ext_vector_type(4), aligned(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4_a4 v = *reinterpret_cast<const u32x4_a4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        uint4 v{};
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    /**
     * @brief Exact packed-byte sign application for strictly positive non-zero IQ grids
     *        (iq3xxs_grid [4..62], iq3s_grid [1..15], iq2s/iq2xs/iq2xxs_grid [8..43] -> zero carry).
     */
    template <bool UsePerm = true>
    __device__ __forceinline__ std::uint32_t fastIQApplySigns4(
        std::uint32_t grid4, std::uint32_t sign_lo4) noexcept
    {
#if defined(__GFX9__)
        std::uint32_t spread;
        __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(spread) : "s"(0x00204081u), "v"(sign_lo4));
        const std::uint32_t sign_bits = spread & 0x01010101u;
        if constexpr (UsePerm)
        {
            // 3-cycle exact packed-byte negation via v_perm_b32(0, 0x0000FF00, sign_bits) + v_xad_u32!
            std::uint32_t sign_mask, out;
            __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(sign_mask) : "s"(0x0000FF00u), "v"(sign_bits));
            __asm__("v_xad_u32 %0, %1, %2, %3" : "=v"(out) : "v"(grid4), "v"(sign_mask), "v"(sign_bits));
            return out;
        }
        else
        {
            std::uint32_t shl8, sign_mask, out;
            __asm__("v_lshlrev_b32 %0, 8, %1" : "=v"(shl8) : "v"(sign_bits));
            __asm__("v_sub_u32 %0, %1, %2" : "=v"(sign_mask) : "v"(shl8), "v"(sign_bits));
            __asm__("v_xad_u32 %0, %1, %2, %3" : "=v"(out) : "v"(grid4), "v"(sign_mask), "v"(sign_bits));
            return out;
        }
#else
        const std::uint32_t sign_bits = ((sign_lo4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
        const std::uint32_t sign_mask = (sign_bits << 8u) - sign_bits;
        return (grid4 ^ sign_mask) + sign_bits;
#endif
    }

    /** @brief Load one codebook-typed superblock metadata word (4B for Q4_K/Q5_K, 2B for all other coded formats). */
    template <int CB, bool NT = false>
    __device__ __forceinline__ std::uint32_t loadFastSuperblockWord(
        const void *mins, std::uint32_t sb_idx, std::uint32_t m_delta = 0u) noexcept
    {
        if constexpr (kFastSBHasDmin<CB>)
            return NT ? loadSAddrU32NT(mins, m_delta + sb_idx * 4u) : loadSAddrU32(mins, m_delta + sb_idx * 4u);
        else if constexpr (kFastIsSBCodedCapable<CB>)
            return static_cast<std::uint32_t>(NT ? loadSAddrU16NT(mins, m_delta + sb_idx * 2u) : loadSAddrU16(mins, m_delta + sb_idx * 2u));
        else
        {
            (void)mins; (void)sb_idx; (void)m_delta;
            return 0u;
        }
    }

    template <int CB, bool CachedSB, bool PreconvertedSB>
    __device__ __forceinline__ float resolveFastSuperblockD(
        const uint16_t *mins,
        std::uint8_t layout,
        std::uint32_t lin,
        std::uint32_t blk,
        std::uint32_t uN,
        bool has_cached_sb,
        std::uint32_t cached_sb_word,
        float pre_d) noexcept
    {
        if constexpr (PreconvertedSB)
        {
            (void)mins; (void)layout; (void)lin; (void)blk; (void)uN; (void)has_cached_sb; (void)cached_sb_word;
            return pre_d;
        }
        std::uint32_t sb_word = cached_sb_word;
        if constexpr (!CachedSB)
        {
            if (!has_cached_sb)
            {
                const std::uint32_t ublk = __builtin_amdgcn_readfirstlane(blk);
                const std::uint32_t sb_blk = (ublk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3;
                const std::uint32_t sb = (sb_blk - ublk) * uN + lin;
                sb_word = loadFastSuperblockWord<CB, false>(mins, sb);
            }
        }
        else
        {
            (void)mins; (void)layout; (void)lin; (void)blk; (void)uN; (void)has_cached_sb;
        }
        return __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
    }

    __device__ __forceinline__ uint4 loadGlobalU4(const void *p)
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const uint4 *>(p);
#endif
    }

    __device__ __forceinline__ uint32_t loadGlobalU32(const void *p)
    {
#ifdef __HIP_DEVICE_COMPILE__
        return *reinterpret_cast<const uint32_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(p));
#else
        return *reinterpret_cast<const uint32_t *>(p);
#endif
    }

    __device__ __forceinline__ uint32_t loadGlobalU32Unaligned(const void *p)
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32_u = std::uint32_t __attribute__((aligned(1)));
        return *reinterpret_cast<const u32_u __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(p));
#else
        std::uint32_t v = 0u;
        std::memcpy(&v, p, sizeof(v));
        return v;
#endif
    }

    __device__ __forceinline__ uint16_t loadGlobalU16(const void *p)
    {
#ifdef __HIP_DEVICE_COMPILE__
        return *reinterpret_cast<const uint16_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(p));
#else
        return *reinterpret_cast<const uint16_t *>(p);
#endif
    }

    __device__ __forceinline__ uint4 loadGlobalU4NT(const void *p)
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const u32x4 v = __builtin_nontemporal_load(
            reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(p)));
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const uint4 *>(p);
#endif
    }

    __device__ __forceinline__ uint32_t loadGlobalU32NT(const void *p)
    {
#ifdef __HIP_DEVICE_COMPILE__
        return __builtin_nontemporal_load(
            reinterpret_cast<const uint32_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(p)));
#else
        return *reinterpret_cast<const uint32_t *>(p);
#endif
    }

    __device__ __forceinline__ uint16_t loadGlobalU16NT(const void *p)
    {
#ifdef __HIP_DEVICE_COMPILE__
        return __builtin_nontemporal_load(
            reinterpret_cast<const uint16_t __attribute__((address_space(1))) *>(
                reinterpret_cast<std::uintptr_t>(p)));
#else
        return *reinterpret_cast<const uint16_t *>(p);
#endif
    }

    template <int CB>
    __device__ __forceinline__ void fetchFastWeightBlock(
        const DeviceNativeQuantisedMatrixDesc &desc,
        std::uint32_t blk,
        std::uint32_t col,
        std::uint32_t n,
        FastWeightBlock<CB> &raw)
    {
        const std::size_t lin = static_cast<std::size_t>(blk) * static_cast<std::size_t>(n) + col;
        // Explicit addrspace(1) emits global_load_* instead of flat_load_* on gfx906:
        // flat_load increments lgkmcnt, which would serialize HBM weight prefetch against ds_read!
        if constexpr (CB == 5 || CB == 7)
        {
            if constexpr (CB == 5)
            {
                raw.p0 = loadGlobalU4(desc.payload + lin * 16u);
            }
            else
            {
                const uint8_t *p = desc.payload + lin * 20u;
                raw.p0 = loadGlobalU4(p);
                raw.qh = loadGlobalU32(p + 16u);
            }
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(desc.metadata_layout)) +
                    lin * 12u;
                raw.sc_mn = loadGlobalU32Unaligned(static_cast<const std::uint8_t *>(desc.scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 19)
        {
            const uint8_t *p = desc.payload + lin * 32u;
            raw.p0 = loadGlobalU4(p);
            raw.p1 = loadGlobalU4(p + 16u);
            raw.sc_mn = static_cast<std::uint32_t>(
                loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin));
        }
        else if constexpr (CB == 6)
        {
            const uint8_t *p = desc.payload + lin * 20u;
            raw.p0 = loadGlobalU4(p);
            raw.qh = loadGlobalU32(p + 16u);
            raw.sc_mn = static_cast<std::uint32_t>(
                loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin));
        }
        else if constexpr (CB == 0 || CB == 4)
        {
            raw.p0 = loadGlobalU4(desc.payload + lin * 16u);
            raw.sc_mn = static_cast<std::uint32_t>(
                loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin));
        }
        else if constexpr (CB == 25)
        {
            raw.p0 = loadGlobalU4(desc.payload + lin * 16u);
            raw.sc_mn = static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(desc.scales)[lin]);
        }
        else if constexpr (CB == 8)
        {
            const uint8_t *p = desc.payload + lin * 24u;
            raw.p0 = loadSAddrU4Align4(p, 0u);
            const uint2 qh2 = loadSAddrU2(p, 16u);
            raw.p1 = make_uint4(qh2.x, qh2.y, 0u, 0u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(desc.metadata_layout)) +
                    lin * 16u;
                raw.sc_mn = loadGlobalU32Unaligned(static_cast<const std::uint8_t *>(desc.scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 9)
        {
            const uint8_t *p = desc.payload + lin * 12u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), loadGlobalU32(p + 8u), 0u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(desc.metadata_layout)) +
                    lin * 12u;
                raw.sc_mn = loadGlobalU32Unaligned(static_cast<const std::uint8_t *>(desc.scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 11)
        {
            const uint8_t *p = desc.payload + lin * 13u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                loadGlobalU32Unaligned(p + 4u),
                static_cast<std::uint32_t>(p[8]),
                loadGlobalU32Unaligned(p + 9u));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(desc.metadata_layout)) +
                    lin * 4u;
                raw.sc_mn = loadGlobalU32Unaligned(static_cast<const std::uint8_t *>(desc.scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 12)
        {
            const uint8_t *p = desc.payload + lin * 12u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), loadGlobalU32(p + 8u), 0u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(
                    loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin));
            }
        }
        else if constexpr (CB == 13)
        {
            const uint8_t *p = desc.payload + lin * 9u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                loadGlobalU32Unaligned(p + 4u),
                static_cast<std::uint32_t>(p[8]), 0u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(static_cast<const std::uint8_t *>(desc.scales)[lin]);
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 14)
        {
            const uint8_t *p = desc.payload + lin * 9u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                loadGlobalU32Unaligned(p + 4u),
                static_cast<std::uint32_t>(p[8]), 0u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 15)
        {
            const uint8_t *p = desc.payload + lin * 8u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), 0u, 0u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(
                    loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin));
            }
        }
        else if constexpr (CB == 16)
        {
            const uint8_t *p = desc.payload + lin * 6u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                static_cast<std::uint32_t>(loadGlobalU16(p + 4u)), 0u, 0u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 26)
        {
            const uint8_t *p = desc.payload + lin * 8u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), 0u, 0u);
            raw.sc_mn = static_cast<std::uint32_t>(
                loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin));
        }
        else if constexpr (CB == 24)
        {
            raw.p0 = loadGlobalU4(desc.payload + lin * 16u);
            if (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(desc.metadata_layout)) +
                    lin * 6u;
                raw.sc_mn = loadGlobalU32Unaligned(static_cast<const std::uint8_t *>(desc.scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(static_cast<const uint16_t *>(desc.scales) + lin);
                const std::uint16_t mn = loadGlobalU16(static_cast<const uint16_t *>(desc.mins) + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
    }

    template <int CB, bool UniformLayout = true, bool CachedSB = false, bool Iq3GridInLDS = false, bool SplitMeta = false,
              bool Iq2sGridInLDS = false, bool PreconvertedSB = false>
    __device__ __forceinline__ void unpackFastWeightBlock(
        const FastWeightBlock<CB> &raw,
        int32_t w[8],
        float &wf_sc,
        float &wf_mn,
        const uint16_t *mins,
        std::uint8_t metadata_layout,
        std::uint32_t lin,
        std::uint32_t blk,
        std::uint32_t uN,
        bool has_cached_sb = false,
        std::uint32_t cached_sb_word = 0u,
        const std::uint32_t *iq3xxs_grid = nullptr,
        const std::uint64_t *iq2s_grid = nullptr,
        const uint2 *iq2s_lds_grid = nullptr,
        float pre_d = 0.0f,
        float pre_dmin = 0.0f)
    {
        (void)iq2s_lds_grid; (void)pre_d; (void)pre_dmin;
        if constexpr (CB == 5 || CB == 7)
        {
            (void)iq3xxs_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                // Superblock word (d | dmin<<16) is hoisted once per 8-block b0 tile (or 5-block Down)
                // across all phases 0..7; raw.sc_mn holds the prefetched 2-byte L1-cached 12-bit code word.
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t shift = (__builtin_constant_p(bshift) && bshift == 0u)
                    ? ((lin & 1u) << 2u)
                    : ((bshift + ((lin & 1u) << 2u)) & 7u);
                const std::uint32_t code = (raw.sc_mn >> shift) & 0xFFFu;
                float d = 0.0f, dmin = 0.0f;
                if constexpr (PreconvertedSB)
                {
                    (void)mins; (void)blk; (void)uN; (void)has_cached_sb; (void)cached_sb_word;
                    d = pre_d;
                    dmin = pre_dmin;
                }
                else
                {
                    std::uint32_t sb_word = cached_sb_word;
                    if constexpr (!CachedSB)
                    {
                        if (!has_cached_sb)
                        {
                            const std::uint32_t ublk = __builtin_amdgcn_readfirstlane(blk);
                            const std::uint32_t sb_blk = (ublk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3;
                            const std::uint32_t sb = (sb_blk - ublk) * uN + lin;
                            sb_word = loadSAddrU32(mins, sb * 4u);
                        }
                    }
                    else
                    {
                        (void)mins; (void)blk; (void)uN; (void)has_cached_sb;
                    }
                    d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                    dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
                }
                const float raw_sc = d * static_cast<float>(code & 63u);
                const float raw_mn = (-dmin) * static_cast<float>((code >> 6u) & 63u);
                wf_sc = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
                wf_mn = __fadd_rn(__half2float(__float2half_rn(raw_mn)), 0.0f);
            }
            else
            {
                wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                wf_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(
                    SplitMeta ? (raw.mn_raw & 0xFFFFu) : (raw.sc_mn >> 16u))));
            }
        }
        else if constexpr (CB == 8)
        {
            (void)iq2s_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            float d = 0.0f;
            std::uint16_t coeff_word = 0u;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t shift = (__builtin_constant_p(bshift) && bshift == 0u) ? 0u : (bshift & 7u);
                coeff_word = static_cast<std::uint16_t>((raw.sc_mn >> shift) & 0xFFFFu);
                d = resolveFastSuperblockD<8, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
            }
            else
            {
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                coeff_word = static_cast<std::uint16_t>(
                    SplitMeta ? (raw.mn_raw & 0xFFFFu) : (raw.sc_mn >> 16u));
            }
            wf_sc = device_fp32_contract::multiply(d, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(coeff_word)));
            wf_mn = device_fp32_contract::multiply(d, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(coeff_word)));
        }
        else if constexpr (CB == 9)
        {
            (void)iq3xxs_grid; (void)iq2s_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t shift = (__builtin_constant_p(bshift) && bshift == 0u)
                    ? ((lin & 1u) << 2u)
                    : ((bshift + ((lin & 1u) << 2u)) & 7u);
                const std::uint32_t code = (raw.sc_mn >> shift) & 0xFFFu;
                const float d = resolveFastSuperblockD<9, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
                const float raw_lo = d * static_cast<float>(static_cast<int>(code & 63u) - 32);
                const float raw_hi = d * static_cast<float>(static_cast<int>((code >> 6u) & 63u) - 32);
                wf_sc = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(raw_lo)));
                wf_mn = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(raw_hi)));
            }
            else
            {
                wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                wf_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(
                    SplitMeta ? (raw.mn_raw & 0xFFFFu) : (raw.sc_mn >> 16u))));
            }
        }
        else if constexpr (CB == 11)
        {
            (void)iq2s_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            float d = 0.0f;
            std::uint16_t nibble = 0u;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t shift = (bshift + ((lin & 1u) << 2u)) & 7u;
                nibble = static_cast<std::uint16_t>((raw.sc_mn >> shift) & 15u);
                d = resolveFastSuperblockD<11, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
            }
            else
            {
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                nibble = static_cast<std::uint16_t>((SplitMeta ? raw.mn_raw : (raw.sc_mn >> 16u)) & 15u);
            }
            wf_sc = device_fp32_contract::multiply(d, static_cast<float>(::llaminar2::native_quantised_iq3s_scale::coefficient(nibble)));
            wf_mn = 0.0f;
        }
        else if constexpr (CB == 12)
        {
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t raw_signs = raw.p0.z;
                const std::uint32_t code =
                    ((raw_signs >> 7u) & 1u) | ((raw_signs >> 14u) & 2u) |
                    ((raw_signs >> 21u) & 4u) | ((raw_signs >> 28u) & 8u);
                float d = 0.0f;
                if constexpr (PreconvertedSB)
                {
                    (void)mins; (void)blk; (void)uN; (void)has_cached_sb; (void)cached_sb_word;
                    d = pre_d;
                }
                else
                {
                    std::uint32_t sb_word = cached_sb_word;
                    if constexpr (!CachedSB)
                    {
                        if (!has_cached_sb)
                        {
                            const std::uint32_t ublk = __builtin_amdgcn_readfirstlane(blk);
                            const std::uint32_t sb_blk = (ublk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3;
                            const std::uint32_t sb = (sb_blk - ublk) * uN + lin;
                            sb_word = static_cast<std::uint32_t>(loadSAddrU16(mins, sb * 2u));
                        }
                    }
                    else
                    {
                        (void)mins; (void)blk; (void)uN; (void)has_cached_sb;
                    }
                    d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                }
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code)), 0.5f);
                wf_sc = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
            }
            else
            {
                wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
            }
            wf_mn = 0.0f;
        }
        else if constexpr (CB == 13)
        {
            (void)iq3xxs_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            float d = 0.0f;
            std::uint32_t code = 0u;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                code = raw.sc_mn & 0xFFu;
                if constexpr (PreconvertedSB)
                {
                    (void)mins; (void)blk; (void)uN; (void)has_cached_sb; (void)cached_sb_word;
                    d = pre_d;
                }
                else
                {
                    std::uint32_t sb_word = cached_sb_word;
                    if constexpr (!CachedSB)
                    {
                        if (!has_cached_sb)
                        {
                            const std::uint32_t ublk = __builtin_amdgcn_readfirstlane(blk);
                            const std::uint32_t sb_blk = (ublk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3;
                            const std::uint32_t sb = (sb_blk - ublk) * uN + lin;
                            sb_word = static_cast<std::uint32_t>(loadSAddrU16(mins, sb * 2u));
                        }
                    }
                    else
                    {
                        (void)mins; (void)blk; (void)uN; (void)has_cached_sb;
                    }
                    d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                }
            }
            else
            {
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                code = (raw.sc_mn >> 16u) & 0xFFu;
            }
            // Exact 0-ULP IQ2_S dual-scale source formula (wf_sc = s_lo, wf_mn = s_hi)
            wf_sc = device_fp32_contract::multiply(
                device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code & 15u)), 0.25f);
            wf_mn = device_fp32_contract::multiply(
                device_fp32_contract::multiply(d, 0.5f + static_cast<float>((code >> 4u) & 15u)), 0.25f);
        }
        else if constexpr (CB == 14)
        {
            (void)iq3xxs_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t qh_s012 = raw.p0.y;
                const std::uint32_t code_lo =
                    ((qh_s012 >> 15u) & 1u) | ((qh_s012 >> 22u) & 2u) |
                    ((qh_s012 >> 29u) & 4u) | ((raw.p0.z >> 4u) & 8u);
                const std::uint32_t code_hi = (qh_s012 >> 4u) & 15u;
                const float d = resolveFastSuperblockD<14, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
                const float raw_lo = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code_lo)), 0.25f);
                const float raw_hi = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code_hi)), 0.25f);
                fastPreparedHalfPairF32(raw_lo, raw_hi, wf_sc, wf_mn);
            }
            else
            {
                wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                wf_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(
                    SplitMeta ? (raw.mn_raw & 0xFFFFu) : (raw.sc_mn >> 16u))));
            }
        }
        else if constexpr (CB == 15)
        {
            (void)iq3xxs_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t raw_signs = raw.p0.y;
                const std::uint32_t code =
                    ((raw_signs >> 7u) & 1u) | ((raw_signs >> 14u) & 2u) |
                    ((raw_signs >> 21u) & 4u) | ((raw_signs >> 28u) & 8u);
                const float d = resolveFastSuperblockD<15, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code)), 0.25f);
                wf_sc = fastPreparedHalfF32(raw_sc);
            }
            else
            {
                wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
            }
            wf_mn = 0.0f;
        }
        else if constexpr (CB == 16)
        {
            (void)iq3xxs_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t code = (raw.p0.y >> 12u) & 15u;
                const float d = resolveFastSuperblockD<16, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
                const float dl = device_fp32_contract::multiply(d, static_cast<float>(2u * (code & 7u) + 1u));
                const float delta = (code & 8u) ? -0.125f : 0.125f;
                wf_sc = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(dl)));
                wf_mn = __half2float(__ushort_as_half(::llaminar2::native_quantised_superblock::preparedHalfBits(
                    device_fp32_contract::multiply(dl, delta))));
            }
            else
            {
                wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                wf_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(
                    SplitMeta ? (raw.mn_raw & 0xFFFFu) : (raw.sc_mn >> 16u))));
            }
        }
        else if constexpr (CB == 25)
        {
            (void)mins; (void)metadata_layout; (void)lin; (void)blk; (void)uN;
            (void)has_cached_sb; (void)cached_sb_word; (void)iq3xxs_grid; (void)iq2s_grid;
            wf_sc = ::llaminar2::native_quantised_scale::e8m0Scale(static_cast<std::uint8_t>(raw.sc_mn & 0xFFu));
            wf_mn = 0.0f;
        }
        else if constexpr (CB == 24)
        {
            (void)iq3xxs_grid; (void)iq2s_grid;
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t shift = (__builtin_constant_p(bshift) && bshift == 0u)
                    ? ((((lin << 1u) + lin) & 3u) << 1u)
                    : ((bshift + ((lin << 2u) + (lin << 1u))) & 7u);
                const std::uint32_t ls = (raw.sc_mn >> shift) & 63u;
                float d = 0.0f;
                if constexpr (PreconvertedSB)
                {
                    (void)mins; (void)blk; (void)uN; (void)has_cached_sb; (void)cached_sb_word;
                    d = pre_d;
                }
                else
                {
                    std::uint32_t sb_word = cached_sb_word;
                    if constexpr (!CachedSB)
                    {
                        if (!has_cached_sb)
                        {
                            const std::uint32_t ublk = __builtin_amdgcn_readfirstlane(blk);
                            const std::uint32_t sb_blk = (ublk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3;
                            const std::uint32_t sb = (sb_blk - ublk) * uN + lin;
                            sb_word = static_cast<std::uint32_t>(loadSAddrU16(mins, sb * 2u));
                        }
                    }
                    else
                    {
                        (void)mins; (void)blk; (void)uN; (void)has_cached_sb;
                    }
                    d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                }
                wf_sc = device_fp32_contract::multiply(d, static_cast<float>(static_cast<int>(ls) - 32));
            }
            else
            {
                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                const std::uint32_t ls = (SplitMeta ? raw.mn_raw : (raw.sc_mn >> 16u)) & 63u;
                wf_sc = device_fp32_contract::multiply(d, static_cast<float>(static_cast<int>(ls) - 32));
            }
            wf_mn = 0.0f;
        }
        else
        {
            (void)mins; (void)metadata_layout; (void)lin; (void)blk; (void)uN;
            (void)has_cached_sb; (void)cached_sb_word; (void)iq3xxs_grid;
            wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
            wf_mn = 0.0f;
        }
        if constexpr (CB == 0)
        {
            const std::uint32_t r[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t lo = r[g] & 0x0F0F0F0Fu;
                const std::uint32_t hi = (r[g] >> 4u) & 0x0F0F0F0Fu;
                w[g] = static_cast<int32_t>((lo + 0x78787878u) ^ 0x80808080u);
                w[g + 4] = static_cast<int32_t>((hi + 0x78787878u) ^ 0x80808080u);
            }
        }
        else if constexpr (CB == 5)
        {
            w[0] = static_cast<int32_t>(raw.p0.x & 0x0F0F0F0Fu);
            w[1] = static_cast<int32_t>(raw.p0.y & 0x0F0F0F0Fu);
            w[2] = static_cast<int32_t>(raw.p0.z & 0x0F0F0F0Fu);
            w[3] = static_cast<int32_t>(raw.p0.w & 0x0F0F0F0Fu);
            w[4] = static_cast<int32_t>((raw.p0.x >> 4) & 0x0F0F0F0Fu);
            w[5] = static_cast<int32_t>((raw.p0.y >> 4) & 0x0F0F0F0Fu);
            w[6] = static_cast<int32_t>((raw.p0.z >> 4) & 0x0F0F0F0Fu);
            w[7] = static_cast<int32_t>((raw.p0.w >> 4) & 0x0F0F0F0Fu);
        }
        else if constexpr (CB == 6 || CB == 7)
        {
            const uint32_t qh = raw.qh;
            const uint32_t r[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const uint32_t lo = r[g] & 0x0F0F0F0Fu;
                const uint32_t hi = (r[g] >> 4) & 0x0F0F0F0Fu;
                const uint32_t h_lo = (qh >> (g * 4)) & 0xFu;
                const uint32_t h_hi = (qh >> (g * 4 + 16)) & 0xFu;
#if defined(__GFX9__)
                // Single-insn GFX9 24-bit multiply lets LLVM interleave g=0..3 freely (no InstCombine fold to 4-cycle mul_lo!)
                uint32_t m_lo, m_hi;
                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_lo) : "s"(0x00204081u), "v"(h_lo));
                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_hi) : "s"(0x00204081u), "v"(h_hi));
                if constexpr (CB == 6)
                {
                    // Q5_0 signed [-16..+15]: bit4==0 -> lo|0xF0, bit4==1 -> lo|0x00 via 1-cycle v_perm_b32 + v_and_or_b32!
                    // Saves 24 VALU ops per Q5_0 block (no <<4, no +0x70707070, no ^0x80808080)!
                    uint32_t hi_mask_lo, hi_mask_hi;
                    __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(hi_mask_lo) : "s"(0x000000F0u), "v"(m_lo & 0x01010101u));
                    __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(hi_mask_hi) : "s"(0x000000F0u), "v"(m_hi & 0x01010101u));
                    w[g] = static_cast<int32_t>(lo | hi_mask_lo);
                    w[g + 4] = static_cast<int32_t>(hi | hi_mask_hi);
                    continue;
                }
                uint32_t u_lo = lo | ((m_lo & 0x01010101u) << 4);
                uint32_t u_hi = hi | ((m_hi & 0x01010101u) << 4);
#else
                uint32_t u_lo = lo | ((h_lo * 0x02040810u) & 0x10101010u);
                uint32_t u_hi = hi | ((h_hi * 0x02040810u) & 0x10101010u);
                if constexpr (CB == 6)
                {
                    u_lo = (u_lo + 0x70707070u) ^ 0x80808080u;
                    u_hi = (u_hi + 0x70707070u) ^ 0x80808080u;
                }
#endif
                w[g] = static_cast<int32_t>(u_lo);
                w[g + 4] = static_cast<int32_t>(u_hi);
            }
        }
        else if constexpr (CB == 4 || CB == 24)
        {
            const std::uint32_t r[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                std::uint32_t lo = 0u, hi = 0u;
                fastIQ4NLDecodeWord(r[g], lo, hi);
                w[g] = static_cast<int32_t>(lo);
                w[g + 4] = static_cast<int32_t>(hi);
            }
        }
        else if constexpr (CB == 25)
        {
            const std::uint32_t r[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                std::uint32_t lo = 0u, hi = 0u;
                fastMXFP4DecodeWord(r[g], lo, hi);
                w[g] = static_cast<int32_t>(lo);
                w[g + 4] = static_cast<int32_t>(hi);
            }
        }
        else if constexpr (CB == 8)
        {
            const std::uint32_t r[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            const std::uint32_t qhl = raw.p1.x;
            const std::uint32_t qhh = raw.p1.y;
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                if constexpr (Iq3GridInLDS)
                {
                    w[g] = static_cast<int32_t>((r[g] & 0x0F0F0F0Fu) | iq3xxs_grid[(qhl >> (g * 8)) & 0xFFu]);
                    w[g + 4] = static_cast<int32_t>(((r[g] >> 4u) & 0x0F0F0F0Fu) | iq3xxs_grid[(qhh >> (g * 8)) & 0xFFu]);
                }
                else
                {
                    w[g] = fastDecodeQ6Word(r[g], (qhl >> (g * 8)) & 0xFFu);
                    w[g + 4] = fastDecodeQ6Word(r[g] >> 4u, (qhh >> (g * 8)) & 0xFFu);
                }
            }
        }
        else if constexpr (CB == 9)
        {
            const std::uint32_t r2[2] = {raw.p0.x, raw.p0.y};
            const std::uint32_t hbits = raw.p0.z;
            #pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                const std::uint32_t rv = r2[half];
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    const std::uint32_t hb4 = (hbits >> ((half * 4 + g) * 4)) & 0xFu;
#if defined(__GFX9__)
                    std::uint32_t spread;
                    __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(spread) : "s"(0x00204081u), "v"(hb4));
                    const std::uint32_t hb_packed = (spread & 0x01010101u) << 2u;
#else
                    const std::uint32_t hb_packed = ((hb4 & 1u) << 2u) | ((hb4 & 2u) << 9u) |
                                                    ((hb4 & 4u) << 16u) | ((hb4 & 8u) << 23u);
#endif
                    const std::uint32_t packed = ((rv >> (g * 2)) & 0x03030303u) | hb_packed;
                    w[half * 4 + g] = static_cast<int32_t>((packed + 0x7C7C7C7Cu) ^ 0x80808080u);
                }
            }
        }
        else if constexpr (CB == 11)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t idx_hi = raw.p0.y;
            const std::uint32_t qh_byte = raw.p0.z;
            const std::uint32_t signs32 = raw.p0.w;
            std::uint32_t g0[4], g1[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t idx = ((idx_lo >> (g * 8)) & 0xFFu) | (((qh_byte >> g) & 1u) << 8u);
                g0[g] = Iq3GridInLDS ? iq3xxs_grid[idx] : loadSAddrU32(iq3xxs_grid, idx * 4u);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t idx = ((idx_hi >> (g * 8)) & 0xFFu) | (((qh_byte >> (g + 4)) & 1u) << 8u);
                g1[g] = Iq3GridInLDS ? iq3xxs_grid[idx] : loadSAddrU32(iq3xxs_grid, idx * 4u);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                w[g] = static_cast<int32_t>(fastIQApplySigns4(g0[g], (signs32 >> (g * 4)) & 0xFu));
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                w[g + 4] = static_cast<int32_t>(fastIQApplySigns4(g1[g], (signs32 >> ((g + 4) * 4)) & 0xFu));
        }
        else if constexpr (CB == 12)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t idx_hi = raw.p0.y;
            // Issue first 4 LDS/L1 gathers up front so odd-parity sign prep hides their latency!
            std::uint32_t g0[4], g1[4];
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t idx = (idx_lo >> (g * 8)) & 0xFFu;
                g0[g] = Iq3GridInLDS ? iq3xxs_grid[idx] : loadSAddrU32(iq3xxs_grid, idx * 4u);
            }
            const std::uint32_t low = raw.p0.z & 0x7F7F7F7Fu;
            std::uint32_t parity = low ^ (low >> 4u);
            parity ^= parity >> 2u;
            parity ^= parity >> 1u;
            const std::uint32_t signs32 = low | ((parity & 0x01010101u) << 7u);
            // Issue next 4 gathers BEFORE applying signs to g0[0..3] so 16 VALU cycles hide g1[0..3] LDS latency!
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t idx = (idx_hi >> (g * 8)) & 0xFFu;
                g1[g] = Iq3GridInLDS ? iq3xxs_grid[idx] : loadSAddrU32(iq3xxs_grid, idx * 4u);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                w[g] = static_cast<int32_t>(fastIQApplySigns4(g0[g], (signs32 >> (g * 4)) & 0xFu));
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                w[g + 4] = static_cast<int32_t>(fastIQApplySigns4(g1[g], (signs32 >> ((g + 4) * 4)) & 0xFu));
        }
        else if constexpr (CB == 13)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t qh_s012 = raw.p0.y;
            const std::uint32_t qh_byte = qh_s012 & 0xFFu;
            const std::uint32_t s3 = raw.p0.z & 0xFFu;
            // Batch all 4 native-LDS (ds_read_b64) or L1-TEX gathers up front + 1-cycle v_perm_b32 sign negation!
            uint2 grid8[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t idx =
                    ((idx_lo >> (l * 8)) & 0xFFu) | (((qh_byte >> (2 * l)) & 3u) << 8u);
                if constexpr (Iq2sGridInLDS)
                    grid8[l] = iq2s_lds_grid[idx];
                else
                    grid8[l] = loadSAddrU2(iq2s_grid, idx * 8u);
            }
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t signs = (l < 3) ? ((qh_s012 >> ((l + 1) * 8)) & 0xFFu) : s3;
                w[l * 2] = static_cast<int32_t>(fastIQApplySigns4<true>(grid8[l].x, signs & 0xFu));
                w[l * 2 + 1] = static_cast<int32_t>(fastIQApplySigns4<true>(grid8[l].y, signs >> 4u));
            }
        }
        else if constexpr (CB == 14)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t qh_s012 = raw.p0.y;
            const std::uint32_t qh_byte = qh_s012 & 0xFFu;
            // Issue all 4 LDS/L1 gathers BEFORE odd-parity sign calculation to hide ds_read_b64 latency.
            uint2 grid8[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t idx = ((idx_lo >> (l * 8)) & 0xFFu) | (((qh_byte >> l) & 1u) << 8u);
                if constexpr (Iq2sGridInLDS)
                    grid8[l] = iq2s_lds_grid[idx];
                else
                    grid8[l] = loadSAddrU2(iq2s_grid, idx * 8u);
            }
            const std::uint32_t raw_signs32 = ((qh_s012 >> 8u) & 0x00FFFFFFu) | ((raw.p0.z & 0xFFu) << 24u);
            const std::uint32_t low = raw_signs32 & 0x7F7F7F7Fu;
            std::uint32_t parity = low ^ (low >> 4u);
            parity ^= parity >> 2u;
            parity ^= parity >> 1u;
            const std::uint32_t signs32 = low | ((parity & 0x01010101u) << 7u);
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t signs = (signs32 >> (l * 8)) & 0xFFu;
                w[l * 2] = static_cast<int32_t>(fastIQApplySigns4<true>(grid8[l].x, signs & 0xFu));
                w[l * 2 + 1] = static_cast<int32_t>(fastIQApplySigns4<true>(grid8[l].y, signs >> 4u));
            }
        }
        else if constexpr (CB == 15)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            // Issue all 4 LDS/L1 gathers BEFORE odd-parity sign calculation to hide ds_read_b64 latency.
            uint2 grid8[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t idx = (idx_lo >> (l * 8)) & 0xFFu;
                if constexpr (Iq2sGridInLDS)
                    grid8[l] = iq2s_lds_grid[idx];
                else
                    grid8[l] = loadSAddrU2(iq2s_grid, idx * 8u);
            }
            const std::uint32_t low = raw.p0.y & 0x7F7F7F7Fu;
            std::uint32_t parity = low ^ (low >> 4u);
            parity ^= parity >> 2u;
            parity ^= parity >> 1u;
            const std::uint32_t signs32 = low | ((parity & 0x01010101u) << 7u);
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t signs = (signs32 >> (l * 8)) & 0xFFu;
                w[l * 2] = static_cast<int32_t>(fastIQApplySigns4<true>(grid8[l].x, signs & 0xFu));
                w[l * 2 + 1] = static_cast<int32_t>(fastIQApplySigns4<true>(grid8[l].y, signs >> 4u));
            }
        }
        else if constexpr (CB == 16)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t qh_word = raw.p0.y;
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t idx = ((idx_lo >> (l * 8)) & 0xFFu) | (((qh_word >> (3 * l)) & 0x7u) << 8u);
                const uint2 g8 = loadSAddrU2(iq2s_grid, idx * 8u);
                w[l * 2] = static_cast<int32_t>(g8.x);
                w[l * 2 + 1] = static_cast<int32_t>(g8.y);
            }
        }
        else if constexpr (CB == 26)
        {
            const std::uint32_t words[2] = {raw.p0.x, raw.p0.y};
            if constexpr (Iq3GridInLDS)
            {
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi)
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                        w[wi * 4 + b] = static_cast<int32_t>(iq3xxs_grid[(words[wi] >> (b * 8)) & 0xFFu]);
            }
            else
            {
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi)
                {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    // 38 VALU ops / 32 weights (down from 80): extract 4 transposed 2-bit planes,
                    // map {0,1,2,3} -> {-1,0,1,2} via 1-cycle v_perm_b32, then 4x4 byte transpose!
                    const std::uint32_t wd = words[wi];
                    constexpr std::uint32_t kQ2Signed = 0x020100FFu;
                    const std::uint32_t s0 = __builtin_amdgcn_perm(0u, kQ2Signed, wd & 0x03030303u);
                    const std::uint32_t s1 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 2u) & 0x03030303u);
                    const std::uint32_t s2 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 4u) & 0x03030303u);
                    const std::uint32_t s3 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 6u) & 0x03030303u);
                    const std::uint32_t t01 = __builtin_amdgcn_perm(s1, s0, 0x05010400u);
                    const std::uint32_t t23 = __builtin_amdgcn_perm(s3, s2, 0x05010400u);
                    w[wi * 4 + 0] = static_cast<int32_t>(__builtin_amdgcn_perm(t23, t01, 0x05040100u));
                    w[wi * 4 + 1] = static_cast<int32_t>(__builtin_amdgcn_perm(t23, t01, 0x07060302u));
                    const std::uint32_t u01 = __builtin_amdgcn_perm(s1, s0, 0x07030602u);
                    const std::uint32_t u23 = __builtin_amdgcn_perm(s3, s2, 0x07030602u);
                    w[wi * 4 + 2] = static_cast<int32_t>(__builtin_amdgcn_perm(u23, u01, 0x05040100u));
                    w[wi * 4 + 3] = static_cast<int32_t>(__builtin_amdgcn_perm(u23, u01, 0x07060302u));
#else
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        const std::uint32_t bv = (words[wi] >> (b * 8)) & 0xFFu;
                        const std::uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6u) | ((bv & 0x30u) << 12u) | ((bv & 0xC0u) << 18u);
                        w[wi * 4 + b] = static_cast<int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
                    }
#endif
                }
            }
        }
        else if constexpr (CB == 19)
        {
            w[0] = static_cast<int32_t>(raw.p0.x); w[1] = static_cast<int32_t>(raw.p0.y);
            w[2] = static_cast<int32_t>(raw.p0.z); w[3] = static_cast<int32_t>(raw.p0.w);
            w[4] = static_cast<int32_t>(raw.p1.x); w[5] = static_cast<int32_t>(raw.p1.y);
            w[6] = static_cast<int32_t>(raw.p1.z); w[7] = static_cast<int32_t>(raw.p1.w);
            wf_mn = 0.0f;
        }
    }

    /**
     * @brief Unpack one 16-element half (Half==0 -> lo w[0..3], Half==1 -> hi w[4..7]) of an IQ2_S block.
     *
     * Enables Joint Gate+Up 2-row interleaved accumulation in DualGU with ONLY 8 live weight VGPRs
     * (4 Gate + 4 Up) and HALF the LDS activation reads (32 vs 64 ds_read_b128/K-block), while
     * executing the exact same two FP32 fmaf operations in the exact same order (0-ULP bit-identical!).
     */
    template <int Half, bool PreconvertedSB>
    __device__ __forceinline__ void unpackFastIQ2SHalf(
        const FastWeightBlock<13> &raw,
        int32_t w4[4],
        float &wf,
        std::uint8_t metadata_layout,
        std::uint32_t cached_sb_word,
        const uint2 *iq2s_lds_grid,
        float pre_d) noexcept
    {
        static_assert(Half == 0 || Half == 1);
        // Issue both ds_read_b64 LDS gathers BEFORE FP32 scale arithmetic to hide LDS latency!
        const std::uint32_t idx_lo = raw.p0.x;
        const std::uint32_t qh_s012 = raw.p0.y;
        const std::uint32_t qh_byte = qh_s012 & 0xFFu;
        uint2 ga, gb;
        if constexpr (Half == 0)
        {
            ga = iq2s_lds_grid[(idx_lo & 0xFFu) | ((qh_byte & 3u) << 8u)];
            gb = iq2s_lds_grid[((idx_lo >> 8u) & 0xFFu) | (((qh_byte >> 2u) & 3u) << 8u)];
        }
        else
        {
            ga = iq2s_lds_grid[((idx_lo >> 16u) & 0xFFu) | (((qh_byte >> 4u) & 3u) << 8u)];
            gb = iq2s_lds_grid[((idx_lo >> 24u) & 0xFFu) | (((qh_byte >> 6u) & 3u) << 8u)];
        }
        const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
        float d = 0.0f;
        std::uint32_t code = 0u;
        if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
            ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
        {
            code = raw.sc_mn & 0xFFu;
            if constexpr (PreconvertedSB)
                d = pre_d;
            else
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(cached_sb_word & 0xFFFFu)));
        }
        else
        {
            d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
            code = (raw.sc_mn >> 16u) & 0xFFu;
        }
        const std::uint32_t sc_q = (Half == 0) ? (code & 15u) : ((code >> 4u) & 15u);
        wf = device_fp32_contract::multiply(
            device_fp32_contract::multiply(d, 0.5f + static_cast<float>(sc_q)), 0.25f);
        if constexpr (Half == 0)
        {
            const std::uint32_t s0 = (qh_s012 >> 8u) & 0xFFu;
            const std::uint32_t s1 = (qh_s012 >> 16u) & 0xFFu;
            w4[0] = static_cast<int32_t>(fastIQApplySigns4<true>(ga.x, s0 & 0xFu));
            w4[1] = static_cast<int32_t>(fastIQApplySigns4<true>(ga.y, s0 >> 4u));
            w4[2] = static_cast<int32_t>(fastIQApplySigns4<true>(gb.x, s1 & 0xFu));
            w4[3] = static_cast<int32_t>(fastIQApplySigns4<true>(gb.y, s1 >> 4u));
        }
        else
        {
            const std::uint32_t s2 = (qh_s012 >> 24u) & 0xFFu;
            const std::uint32_t s3 = raw.p0.z & 0xFFu;
            w4[0] = static_cast<int32_t>(fastIQApplySigns4<true>(ga.x, s2 & 0xFu));
            w4[1] = static_cast<int32_t>(fastIQApplySigns4<true>(ga.y, s2 >> 4u));
            w4[2] = static_cast<int32_t>(fastIQApplySigns4<true>(gb.x, s3 & 0xFu));
            w4[3] = static_cast<int32_t>(fastIQApplySigns4<true>(gb.y, s3 >> 4u));
        }
    }

    /**
     * @brief Unpack one 16-element half (Half==0 -> lo w[0..3], Half==1 -> hi w[4..7]) of an IQ2_XS block.
     * Issues both ds_read_b64 LDS gathers before odd-parity sign extraction to hide LDS latency, and
     * mirrors unpackFastIQ2SHalf for Joint Gate+Up 2-row DualGU with 8 live weight VGPRs (0-ULP exact!).
     */
    template <int Half, bool PreconvertedSB>
    __device__ __forceinline__ void unpackFastIQ2XSHalf(
        const FastWeightBlock<14> &raw,
        int32_t w4[4],
        float &wf,
        std::uint8_t metadata_layout,
        std::uint32_t cached_sb_word,
        const uint2 *iq2xs_lds_grid,
        float pre_d) noexcept
    {
        static_assert(Half == 0 || Half == 1);
        const std::uint32_t idx_lo = raw.p0.x;
        const std::uint32_t qh_s012 = raw.p0.y;
        const std::uint32_t qh_byte = qh_s012 & 0xFFu;
        uint2 ga, gb;
        if constexpr (Half == 0)
        {
            ga = iq2xs_lds_grid[(idx_lo & 0xFFu) | ((qh_byte & 1u) << 8u)];
            gb = iq2xs_lds_grid[((idx_lo >> 8u) & 0xFFu) | (((qh_byte >> 1u) & 1u) << 8u)];
        }
        else
        {
            ga = iq2xs_lds_grid[((idx_lo >> 16u) & 0xFFu) | (((qh_byte >> 2u) & 1u) << 8u)];
            gb = iq2xs_lds_grid[((idx_lo >> 24u) & 0xFFu) | (((qh_byte >> 3u) & 1u) << 8u)];
        }
        const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
        if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
            ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
        {
            const std::uint32_t code = (Half == 0)
                ? (((qh_s012 >> 15u) & 1u) | ((qh_s012 >> 22u) & 2u) |
                   ((qh_s012 >> 29u) & 4u) | ((raw.p0.z >> 4u) & 8u))
                : ((qh_s012 >> 4u) & 15u);
            const float d = PreconvertedSB
                ? pre_d
                : __half2float(__ushort_as_half(static_cast<std::uint16_t>(cached_sb_word & 0xFFFFu)));
            const float raw_sc = device_fp32_contract::multiply(
                device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code)), 0.25f);
            wf = fastPreparedHalfF32(raw_sc);
        }
        else
        {
            wf = __half2float(__ushort_as_half(static_cast<std::uint16_t>(
                (Half == 0) ? (raw.sc_mn & 0xFFFFu) : (raw.sc_mn >> 16u))));
        }
        const std::uint32_t raw_s = (Half == 0)
            ? ((qh_s012 >> 8u) & 0x7F7Fu)
            : (((qh_s012 >> 24u) & 0x7Fu) | ((raw.p0.z & 0x7Fu) << 8u));
        std::uint32_t parity = raw_s ^ (raw_s >> 4u);
        parity ^= parity >> 2u;
        parity ^= parity >> 1u;
        const std::uint32_t s2 = raw_s | ((parity & 0x0101u) << 7u);
        w4[0] = static_cast<int32_t>(fastIQApplySigns4<true>(ga.x, s2 & 0xFu));
        w4[1] = static_cast<int32_t>(fastIQApplySigns4<true>(ga.y, (s2 >> 4u) & 0xFu));
        w4[2] = static_cast<int32_t>(fastIQApplySigns4<true>(gb.x, (s2 >> 8u) & 0xFu));
        w4[3] = static_cast<int32_t>(fastIQApplySigns4<true>(gb.y, (s2 >> 12u) & 0xFu));
    }

    __device__ __forceinline__ uint2 loadSAddrU2Align4(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32x2_a4 = std::uint32_t __attribute__((ext_vector_type(2), aligned(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x2_a4 v = *reinterpret_cast<const u32x2_a4 __attribute__((address_space(1))) *>(p + off);
        return make_uint2(v[0], v[1]);
#else
        uint2 v{};
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    /**
     * @brief Wave-uniform GFX9 raw buffer descriptor for `aux=2` (L1-cached, L2-bypassed) streaming reads.
     *
     * Straddling streaming-once expert payloads (20B Q5_K/Q5_0, 24B Q6_K, 12B IQ3_XXS/Q3_K, 32B Q8_0)
     * coalesce across 64B L1 cache lines while bypassing L2 so activation tiles stay L2-resident.
     * Only pass wave-uniform pointers (`readfirstlanePtr`) with byte offsets < 2 GiB (`0x7FFFFFFFu`).
     */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    struct MoESlcBufferView { __amdgpu_buffer_rsrc_t rsrc; };
    using MoESlcRawU4 = std::uint32_t __attribute__((ext_vector_type(4)));
    using MoESlcRawU3 = std::uint32_t __attribute__((ext_vector_type(3)));
    using MoESlcRawU2 = std::uint32_t __attribute__((ext_vector_type(2)));
    __device__ __forceinline__ MoESlcBufferView makeMoESlcBufferView(const void *base) noexcept
    {
        const auto bits = reinterpret_cast<std::uintptr_t>(base);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
        void *uniform_base = reinterpret_cast<void *>((static_cast<std::uintptr_t>(hi) << 32) | static_cast<std::uintptr_t>(lo));
        return {__builtin_amdgcn_make_buffer_rsrc(uniform_base, 0, 0x7FFFFFFFu, 0x00020000u)};
    }
    __device__ __forceinline__ uint4 slcBufLoadU4(MoESlcBufferView v, std::uint32_t voff) noexcept
    {
        const MoESlcRawU4 r = __builtin_amdgcn_raw_buffer_load_b128(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
        return make_uint4(r[0], r[1], r[2], r[3]);
    }
    __device__ __forceinline__ uint3 slcBufLoadU3(MoESlcBufferView v, std::uint32_t voff) noexcept
    {
        const MoESlcRawU3 r = __builtin_amdgcn_raw_buffer_load_b96(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
        return make_uint3(r[0], r[1], r[2]);
    }
    __device__ __forceinline__ uint2 slcBufLoadU2(MoESlcBufferView v, std::uint32_t voff) noexcept
    {
        const MoESlcRawU2 r = __builtin_amdgcn_raw_buffer_load_b64(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
        return make_uint2(r[0], r[1]);
    }
    __device__ __forceinline__ std::uint32_t slcBufLoadU32(MoESlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b32(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
    }
    __device__ __forceinline__ std::uint16_t slcBufLoadU16(MoESlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b16(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
    }
    __device__ __forceinline__ std::uint8_t slcBufLoadU8(MoESlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b8(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
    }
#endif

    template <int CB, bool NT = false, bool UniformLayout = true, bool MetaNT = false, bool SlcPayload = false>
    __device__ __forceinline__ void fetchFastWeightBlockPtrsU32(
        const uint8_t *payload,
        const uint16_t *scales,
        const uint16_t *mins,
        std::uint8_t metadata_layout,
        std::uint32_t lin,
        std::uint32_t blk,
        std::uint32_t uN,
        FastWeightBlock<CB> &raw,
        std::uint32_t p_delta = 0u,
        std::uint32_t s_delta = 0u,
        std::uint32_t m_delta = 0u)
    {
        (void)p_delta; (void)s_delta; (void)m_delta;
        if constexpr (CB == 5 || CB == 7)
        {
            if constexpr (CB == 5)
            {
                const std::uint32_t off_p = p_delta + lin * 16u;
                raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
            }
            else
            {
                // Q5_K / Q5_1 (20B/block stride): GFX9 aux=2 (L1-cached, L2-bypassed) coalesces
                // straddling 16B+4B cache lines in L1 without thrashing the 4 MB L2 with streaming weights.
                const std::uint32_t off_p = p_delta + (lin << 4u) + (lin << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (SlcPayload)
                {
                    const auto pv = makeMoESlcBufferView(payload);
                    raw.p0 = slcBufLoadU4(pv, off_p);
                    raw.qh = slcBufLoadU32(pv, off_p + 16u);
                }
                else
#endif
                {
                    raw.p0 = loadSAddrU4(payload, off_p);
                    raw.qh = loadSAddrU32(payload, off_p + 16u);
                }
            }
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                (void)mins; (void)blk; (void)uN;
                // Algebraic identity: (3*lin + b) >> 1 == lin + ((lin + b) >> 1) for b in {0,1} (3x 1-cycle VALU, no v_mad_u64_u32!).
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t byte_off = s_delta + ((__builtin_constant_p(bshift) && bshift == 0u)
                    ? (lin + (lin >> 1u))
                    : (lin + ((lin + (bshift >> 2u)) >> 1u)));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (MetaNT && SlcPayload)
                {
                    // Straddling 1.5B scale words share 2 cache lines across 64 lanes: aux=2 keeps L1 enabled & bypasses L2!
                    raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makeMoESlcBufferView(scales), byte_off));
                }
                else
#endif
                {
                    raw.sc_mn = MetaNT
                        ? static_cast<std::uint32_t>(loadSAddrU16UnalignedNT(scales, byte_off))
                        : static_cast<std::uint32_t>(loadSAddrU16Unaligned(scales, byte_off));
                }
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
                if constexpr (MetaNT)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16NT(scales, s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(loadSAddrU16NT(mins, m_delta + off_s));
                }
                else
                {
                    const std::uint16_t sc = loadSAddrU16(scales, s_delta + off_s);
                    const std::uint16_t mn = loadSAddrU16(mins, m_delta + off_s);
                    raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
                }
            }
        }
        else if constexpr (CB == 19)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + lin * 32u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makeMoESlcBufferView(payload);
                raw.p0 = slcBufLoadU4(pv, off_p);
                raw.p1 = slcBufLoadU4(pv, off_p + 16u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? slcBufLoadU16(makeMoESlcBufferView(scales), s_delta + lin * 2u)
                           : loadSAddrU16(scales, s_delta + lin * 2u));
            }
            else
#endif
            {
                raw.p0 = loadSAddrU4(payload, off_p);
                raw.p1 = loadSAddrU4(payload, off_p + 16u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
            }
        }
        else if constexpr (CB == 6)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            // Q5_0 (20B/block stride): GFX9 aux=2 (L1-cached, L2-bypassed) coalesces straddling 64B lines without L2 pollution!
            const std::uint32_t off_p = p_delta + (lin << 4u) + (lin << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makeMoESlcBufferView(payload);
                raw.p0 = slcBufLoadU4(pv, off_p);
                raw.qh = slcBufLoadU32(pv, off_p + 16u);
            }
            else
#endif
            {
                raw.p0 = loadSAddrU4(payload, off_p);
                raw.qh = loadSAddrU32(payload, off_p + 16u);
            }
            raw.sc_mn = static_cast<std::uint32_t>(
                MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
        }
        else if constexpr (CB == 0 || CB == 4)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + lin * 16u;
            raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
            raw.sc_mn = static_cast<std::uint32_t>(
                MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
        }
        else if constexpr (CB == 25)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + lin * 16u;
            raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
            raw.sc_mn = static_cast<std::uint32_t>(
                MetaNT ? loadSAddrU8NT(scales, s_delta + lin) : loadSAddrU8(scales, s_delta + lin));
        }
        else if constexpr (CB == 8)
        {
            (void)blk; (void)uN;
            // Q6_K (24B/block stride, 8B-aligned): GFX9 aux=2 L1-cached/L2-bypassed!
            const std::uint32_t off_p = p_delta + (lin << 4u) + (lin << 3u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makeMoESlcBufferView(payload);
                raw.p0 = slcBufLoadU4(pv, off_p);
                const uint2 qh2 = slcBufLoadU2(pv, off_p + 16u);
                raw.p1 = make_uint4(qh2.x, qh2.y, 0u, 0u);
            }
            else
#endif
            {
                raw.p0 = loadSAddrU4Align4(payload, off_p);
                const uint2 qh2 = loadSAddrU2(payload, off_p + 16u);
                raw.p1 = make_uint4(qh2.x, qh2.y, 0u, 0u);
            }
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                if (__builtin_constant_p(bshift) && bshift == 0u)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(
                        MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
                }
                else
                {
                    const std::uint32_t byte_off = s_delta + ((bshift + (lin << 4u)) >> 3u);
                    raw.sc_mn = loadSAddrU32Unaligned(scales, byte_off);
                }
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
                if constexpr (MetaNT)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16NT(scales, s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(loadSAddrU16NT(mins, m_delta + off_s));
                }
                else
                {
                    const std::uint16_t sc = loadSAddrU16(scales, s_delta + off_s);
                    const std::uint16_t mn = loadSAddrU16(mins, m_delta + off_s);
                    raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
                }
            }
        }
        else if constexpr (CB == 9)
        {
            (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + (lin << 3u) + (lin << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const uint3 p3 = slcBufLoadU3(makeMoESlcBufferView(payload), off_p);
                raw.p0 = make_uint4(p3.x, p3.y, p3.z, 0u);
            }
            else
#endif
            {
                const uint2 p01 = loadSAddrU2Align4(payload, off_p);
                raw.p0 = make_uint4(p01.x, p01.y, loadSAddrU32(payload, off_p + 8u), 0u);
            }
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t byte_off = s_delta + ((__builtin_constant_p(bshift) && bshift == 0u)
                    ? (lin + (lin >> 1u))
                    : ((((lin << 1u) + lin) + (bshift >> 2u)) >> 1u));
                raw.sc_mn = MetaNT
                    ? static_cast<std::uint32_t>(loadSAddrU16UnalignedNT(scales, byte_off))
                    : static_cast<std::uint32_t>(loadSAddrU16Unaligned(scales, byte_off));
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
                if constexpr (MetaNT)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16NT(scales, s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(loadSAddrU16NT(mins, m_delta + off_s));
                }
                else
                {
                    const std::uint16_t sc = loadSAddrU16(scales, s_delta + off_s);
                    const std::uint16_t mn = loadSAddrU16(mins, m_delta + off_s);
                    raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
                }
            }
        }
        else if constexpr (CB == 11)
        {
            (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + (lin << 3u) + (lin << 2u) + lin;
            raw.p0 = make_uint4(
                loadSAddrU32Unaligned(payload, off_p),
                loadSAddrU32Unaligned(payload, off_p + 4u),
                static_cast<std::uint32_t>(loadSAddrU8(payload, off_p + 8u)),
                loadSAddrU32Unaligned(payload, off_p + 9u));
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t byte_off = s_delta + ((bshift + (lin << 2u)) >> 3u);
                raw.sc_mn = MetaNT
                    ? static_cast<std::uint32_t>(loadSAddrU16UnalignedNT(scales, byte_off))
                    : static_cast<std::uint32_t>(loadSAddrU16Unaligned(scales, byte_off));
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
                if constexpr (MetaNT)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16NT(scales, s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(loadSAddrU16NT(mins, m_delta + off_s));
                }
                else
                {
                    const std::uint16_t sc = loadSAddrU16(scales, s_delta + off_s);
                    const std::uint16_t mn = loadSAddrU16(mins, m_delta + off_s);
                    raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
                }
            }
        }
        else if constexpr (CB == 12)
        {
            (void)mins; (void)blk; (void)uN;
            // IQ3_XXS (12B/block stride): GFX9 single raw_buffer_load_b96 (aux=2, L1-cached/L2-bypassed, 1 VMEM load instead of 2!);
            // SuperblockCoded carries its 4-bit code inside payload bit 7 -> ZERO scales plane load!
            const std::uint32_t off_p = p_delta + (lin << 3u) + (lin << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const uint3 p3 = slcBufLoadU3(makeMoESlcBufferView(payload), off_p);
                raw.p0 = make_uint4(p3.x, p3.y, p3.z, 0u);
            }
            else
#endif
            {
                const uint2 p01 = loadSAddrU2Align4(payload, off_p);
                raw.p0 = make_uint4(p01.x, p01.y, loadSAddrU32(payload, off_p + 8u), 0u);
            }
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
            }
        }
        else if constexpr (CB == 13)
        {
            (void)blk; (void)uN;
            // IQ2_S (9B/block stride): GFX9 aux=2 SLC b64+b8 (2 loads vs 3!) keeps 64B lines in L1 & bypasses L2!
            const std::uint32_t off_p = p_delta + (lin << 3u) + lin;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makeMoESlcBufferView(payload);
                const uint2 p01 = slcBufLoadU2(pv, off_p);
                raw.p0 = make_uint4(p01.x, p01.y, static_cast<std::uint32_t>(slcBufLoadU8(pv, off_p + 8u)), 0u);
            }
            else
#endif
            {
                raw.p0 = make_uint4(
                    loadSAddrU32Unaligned(payload, off_p),
                    loadSAddrU32Unaligned(payload, off_p + 4u),
                    static_cast<std::uint32_t>(loadSAddrU8(payload, off_p + 8u)), 0u);
            }
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (SlcPayload)
                    raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU8(makeMoESlcBufferView(scales), s_delta + lin));
                else
#endif
                    raw.sc_mn = static_cast<std::uint32_t>(
                        MetaNT ? loadSAddrU8NT(scales, s_delta + lin) : loadSAddrU8(scales, s_delta + lin));
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
                const std::uint16_t sc = MetaNT ? loadSAddrU16NT(scales, s_delta + off_s) : loadSAddrU16(scales, s_delta + off_s);
                const std::uint16_t mn = MetaNT ? loadSAddrU16NT(mins, m_delta + off_s) : loadSAddrU16(mins, m_delta + off_s);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 14)
        {
            (void)blk; (void)uN;
            // IQ2_XS (9B/block stride): GFX9 aux=2 SLC b64+b8 (2 loads vs 3!) keeps 64B lines in L1 & bypasses L2!
            const std::uint32_t off_p = p_delta + (lin << 3u) + lin;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makeMoESlcBufferView(payload);
                const uint2 p01 = slcBufLoadU2(pv, off_p);
                raw.p0 = make_uint4(p01.x, p01.y, static_cast<std::uint32_t>(slcBufLoadU8(pv, off_p + 8u)), 0u);
            }
            else
#endif
            {
                raw.p0 = make_uint4(
                    loadSAddrU32Unaligned(payload, off_p),
                    loadSAddrU32Unaligned(payload, off_p + 4u),
                    static_cast<std::uint32_t>(loadSAddrU8(payload, off_p + 8u)), 0u);
            }
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t off_s = lin * 2u;
                if constexpr (MetaNT)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16NT(scales, s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(loadSAddrU16NT(mins, m_delta + off_s));
                }
                else
                {
                    const std::uint16_t sc = loadSAddrU16(scales, s_delta + off_s);
                    const std::uint16_t mn = loadSAddrU16(mins, m_delta + off_s);
                    raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
                }
            }
        }
        else if constexpr (CB == 15)
        {
            (void)mins; (void)blk; (void)uN;
            // IQ2_XXS (8B/block stride): GFX9 aux=2 SLC keeps 64B line coalesced in L1 without L2 thrash!
            const std::uint32_t off_p = p_delta + lin * 8u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const uint2 v = SlcPayload ? slcBufLoadU2(makeMoESlcBufferView(payload), off_p)
                                       : loadSAddrU2(payload, off_p);
#else
            const uint2 v = loadSAddrU2(payload, off_p);
#endif
            raw.p0 = make_uint4(v.x, v.y, 0u, 0u);
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
            }
        }
        else if constexpr (CB == 16)
        {
            (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + (lin << 2u) + (lin << 1u);
            raw.p0 = make_uint4(
                loadSAddrU32Unaligned(payload, off_p),
                static_cast<std::uint32_t>(loadSAddrU16(payload, off_p + 4u)), 0u, 0u);
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t off_s = lin * 2u;
                if constexpr (MetaNT)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16NT(scales, s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(loadSAddrU16NT(mins, m_delta + off_s));
                }
                else
                {
                    const std::uint16_t sc = loadSAddrU16(scales, s_delta + off_s);
                    const std::uint16_t mn = loadSAddrU16(mins, m_delta + off_s);
                    raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
                }
            }
        }
        else if constexpr (CB == 26)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            // Q2_0 (8B/block stride): GFX9 aux=2 SLC coalesces 8 lanes/64B line in L1 without polluting L2!
            const std::uint32_t off_p = p_delta + lin * 8u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const uint2 v = slcBufLoadU2(makeMoESlcBufferView(payload), off_p);
                raw.p0 = make_uint4(v.x, v.y, 0u, 0u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? slcBufLoadU16(makeMoESlcBufferView(scales), s_delta + lin * 2u)
                           : loadSAddrU16(scales, s_delta + lin * 2u));
            }
            else
#endif
            {
                const uint2 v = loadSAddrU2(payload, off_p);
                raw.p0 = make_uint4(v.x, v.y, 0u, 0u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
            }
        }
        else if constexpr (CB == 24)
        {
            (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + lin * 16u;
            raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t byte_off = s_delta + ((__builtin_constant_p(bshift) && bshift == 0u)
                    ? (((lin << 1u) + lin) >> 2u)
                    : ((bshift + ((lin << 2u) + (lin << 1u))) >> 3u));
                raw.sc_mn = MetaNT
                    ? static_cast<std::uint32_t>(loadSAddrU16UnalignedNT(scales, byte_off))
                    : static_cast<std::uint32_t>(loadSAddrU16Unaligned(scales, byte_off));
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
                if constexpr (MetaNT)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16NT(scales, s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(loadSAddrU16NT(mins, m_delta + off_s));
                }
                else
                {
                    const std::uint16_t sc = loadSAddrU16(scales, s_delta + off_s);
                    const std::uint16_t mn = loadSAddrU16(mins, m_delta + off_s);
                    raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
                }
            }
        }
    }

    template <int CB, bool NT = false>
    __device__ __forceinline__ void fetchFastWeightBlockPtrs(
        const uint8_t *payload,
        const uint16_t *scales,
        const uint16_t *mins,
        std::uint8_t metadata_layout,
        std::size_t lin,
        std::uint32_t blk,
        std::uint32_t col,
        std::uint32_t uN,
        FastWeightBlock<CB> &raw)
    {
        if constexpr (CB == 5 || CB == 7)
        {
            if constexpr (CB == 5)
            {
                raw.p0 = NT ? loadGlobalU4NT(payload + lin * 16u) : loadGlobalU4(payload + lin * 16u);
            }
            else
            {
                const uint8_t *p = payload + lin * 20u;
                raw.p0 = loadGlobalU4(p);
                raw.qh = loadGlobalU32(p + 16u);
            }
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                (void)mins; (void)blk; (void)col; (void)uN;
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(layout)) +
                    lin * 12u;
                raw.sc_mn = loadGlobalU32Unaligned(reinterpret_cast<const std::uint8_t *>(scales) + (bit >> 3));
            }
            else if constexpr (CB == 5)
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
            else
            {
                const std::uint16_t sc = NT ? loadGlobalU16NT(scales + lin) : loadGlobalU16(scales + lin);
                const std::uint16_t mn = NT ? loadGlobalU16NT(mins + lin) : loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 19)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)col; (void)uN;
            // Keep p0 (bytes 0..15) and p1 (bytes 16..31) L1-cached so p1 hits L1 from p0's 64B cache line.
            const uint8_t *p = payload + lin * 32u;
            raw.p0 = loadGlobalU4(p);
            raw.p1 = loadGlobalU4(p + 16u);
            raw.sc_mn = static_cast<std::uint32_t>(
                NT ? loadGlobalU16NT(scales + lin) : loadGlobalU16(scales + lin));
        }
        else if constexpr (CB == 6)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 20u;
            raw.p0 = loadGlobalU4(p);
            raw.qh = loadGlobalU32(p + 16u);
            raw.sc_mn = static_cast<std::uint32_t>(loadGlobalU16(scales + lin));
        }
        else if constexpr (CB == 0 || CB == 4)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)col; (void)uN;
            raw.p0 = NT ? loadGlobalU4NT(payload + lin * 16u) : loadGlobalU4(payload + lin * 16u);
            raw.sc_mn = static_cast<std::uint32_t>(loadGlobalU16(scales + lin));
        }
        else if constexpr (CB == 25)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)col; (void)uN;
            raw.p0 = NT ? loadGlobalU4NT(payload + lin * 16u) : loadGlobalU4(payload + lin * 16u);
            raw.sc_mn = static_cast<std::uint32_t>(reinterpret_cast<const std::uint8_t *>(scales)[lin]);
        }
        else if constexpr (CB == 8)
        {
            (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 24u;
            raw.p0 = loadSAddrU4Align4(p, 0u);
            const uint2 qh2 = loadSAddrU2(p, 16u);
            raw.p1 = make_uint4(qh2.x, qh2.y, 0u, 0u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(layout)) +
                    lin * 16u;
                raw.sc_mn = loadGlobalU32Unaligned(reinterpret_cast<const std::uint8_t *>(scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 9)
        {
            (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 12u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), loadGlobalU32(p + 8u), 0u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(layout)) +
                    lin * 12u;
                raw.sc_mn = loadGlobalU32Unaligned(reinterpret_cast<const std::uint8_t *>(scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 11)
        {
            (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 13u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                loadGlobalU32Unaligned(p + 4u),
                static_cast<std::uint32_t>(p[8]),
                loadGlobalU32Unaligned(p + 9u));
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(layout)) +
                    lin * 4u;
                raw.sc_mn = loadGlobalU32Unaligned(reinterpret_cast<const std::uint8_t *>(scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 12)
        {
            (void)mins; (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 12u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), loadGlobalU32(p + 8u), 0u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(loadGlobalU16(scales + lin));
            }
        }
        else if constexpr (CB == 13)
        {
            (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 9u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                loadGlobalU32Unaligned(p + 4u),
                static_cast<std::uint32_t>(p[8]), 0u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(reinterpret_cast<const std::uint8_t *>(scales)[lin]);
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 14)
        {
            (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 9u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                loadGlobalU32Unaligned(p + 4u),
                static_cast<std::uint32_t>(p[8]), 0u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 15)
        {
            (void)mins; (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 8u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), 0u, 0u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                raw.sc_mn = static_cast<std::uint32_t>(loadGlobalU16(scales + lin));
            }
        }
        else if constexpr (CB == 16)
        {
            (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 6u;
            raw.p0 = make_uint4(
                loadGlobalU32Unaligned(p),
                static_cast<std::uint32_t>(loadGlobalU16(p + 4u)), 0u, 0u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) !=
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 26)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)col; (void)uN;
            const uint8_t *p = payload + lin * 8u;
            raw.p0 = make_uint4(loadGlobalU32(p), loadGlobalU32(p + 4u), 0u, 0u);
            raw.sc_mn = static_cast<std::uint32_t>(loadGlobalU16(scales + lin));
        }
        else if constexpr (CB == 24)
        {
            (void)blk; (void)col; (void)uN;
            raw.p0 = NT ? loadGlobalU4NT(payload + lin * 16u) : loadGlobalU4(payload + lin * 16u);
            const std::uint8_t layout = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout));
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(layout)) +
                    lin * 6u;
                raw.sc_mn = loadGlobalU32Unaligned(reinterpret_cast<const std::uint8_t *>(scales) + (bit >> 3));
            }
            else
            {
                const std::uint16_t sc = loadGlobalU16(scales + lin);
                const std::uint16_t mn = loadGlobalU16(mins + lin);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
    }

    // =========================================================================
    // Phase 6b: Persistent Wave-Contiguous TM=16 KB=8/4 LDS Routed Gate+Up
    //   - On GFX9 fast path: Half-Wave Fused Gate(0..31) + Up(32..63) + inline
    //     SwiGLU + Q8_0 + A_sum (deletes 13.1MB/layer HBM traffic + Phase 7a + 1 barrier!)
    //   - Burst sA staging (1 vmcnt instead of 3) + 2-row interleaved v_dot4!
    // =========================================================================
    template <bool ShortChunk, int GateUpCB, int DownCB = 0>
    __device__ __forceinline__ bool phase6bRoutedGateUpFast(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles)
    {
#if defined(__GFX9__)
        constexpr bool kFusedHalfWave = true;
        // Two-loop DualGU+HalfWave tail wins on large prefill chunks (ShortChunk == false, ~600 tiles, avg 10 rows/tile).
        // On ShortChunk (row_capacity <= 128), skewed real-LLM routing has many hot experts with rows = 5..16, so
        // keeping ShortChunk on 2-deep 2-row HalfWave gives optimal work-stealing with zero hot-expert regressions.
        constexpr bool kUseTwoLoopDualGU = (!ShortChunk && (GateUpCB == 4 || GateUpCB == 5 || GateUpCB == 7 || GateUpCB == 8 || GateUpCB == 12 || GateUpCB == 13 || GateUpCB == 14 || GateUpCB == 15 || GateUpCB == 19 || GateUpCB == 24));
        constexpr bool kUseIq2sLDS = (GateUpCB == 13 || GateUpCB == 14);
        constexpr int kGfx9KB = kUseIq2sLDS ? 4 : 8;
#else
        constexpr bool kFusedHalfWave = false;
        constexpr bool kUseTwoLoopDualGU = false;
        constexpr bool kUseIq2sLDS = false;
        constexpr int kGfx9KB = 8;
#endif
        constexpr bool kIq3OrQ6InLDS = (GateUpCB == 8 || GateUpCB == 11 || GateUpCB == 12);
        constexpr bool kIq2InLDS = kUseIq2sLDS || (GateUpCB == 15);
        if (num_tiles <= 0) return kFusedHalfWave;
        bank_experts = readfirstlanePtr(bank_experts);
        const std::uint32_t *iq3_grid =
            (GateUpCB == 12) ? readfirstlanePtr(inv.iq_tables.iq3xxs)
            : (GateUpCB == 11) ? readfirstlanePtr(inv.iq_tables.iq3s)
            : nullptr;
        const std::uint64_t *iq2s_grid =
            (GateUpCB == 13) ? readfirstlanePtr(inv.iq_tables.iq2s)
            : (GateUpCB == 14) ? readfirstlanePtr(inv.iq_tables.iq2xs)
            : (GateUpCB == 15) ? readfirstlanePtr(inv.iq_tables.iq2xxs)
            : (GateUpCB == 16) ? readfirstlanePtr(inv.iq_tables.iq1s)
            : nullptr;
        if constexpr (GateUpCB == 12)
        {
            // Stage 1,024 B iq3xxs_grid ONCE cooperatively into LDS (overlays unused second half of sMeta):
            // eliminates 16 L1-TEX random gather loads per K-block and completely decouples LUT reads from vmcnt!
            const int gt = freshTid();
            smem.moe.sym.sIq3Grid[gt] = loadSAddrU32(iq3_grid, static_cast<std::uint32_t>(gt) * 4u);
            __syncthreads();
        }
        else if constexpr (GateUpCB == 11)
        {
            // Stage full 2,048 B iq3s_grid ONCE cooperatively into LDS (exact 2,048 B tail of smem.moe.sym, KB=8!).
            const int gt = freshTid();
            smem.moe.sym.sIq3sGrid[gt] = loadSAddrU32(iq3_grid, static_cast<std::uint32_t>(gt) * 4u);
            smem.moe.sym.sIq3sGrid[gt + 256] = loadSAddrU32(iq3_grid, static_cast<std::uint32_t>(gt + 256) * 4u);
            __syncthreads();
        }
        else if constexpr (GateUpCB == 8)
        {
            // Pure-ALU 1,024 B Q6_K high-bit LUT (0 HBM loads): maps qh_byte -> 4x signed high-nibble {0xE0,0xF0,0x00,0x10}.
            const std::uint32_t gt = static_cast<std::uint32_t>(freshTid());
            constexpr std::uint32_t kMap[4] = {0xE0u, 0xF0u, 0x00u, 0x10u};
            smem.moe.sym.sIq3Grid[gt] =
                kMap[gt & 3u] | (kMap[(gt >> 2u) & 3u] << 8u) |
                (kMap[(gt >> 4u) & 3u] << 16u) | (kMap[(gt >> 6u) & 3u] << 24u);
            __syncthreads();
        }
        else if constexpr (GateUpCB == 15)
        {
            // Stage full 2,048 B iq2xxs_grid ONCE cooperatively into LDS (exact 2,048 B tail of smem.moe.sym, full KB=8!).
            const int gt = freshTid();
            smem.moe.sym.sIq2xxsGrid[gt] = loadSAddrU2(iq2s_grid, static_cast<std::uint32_t>(gt) * 8u);
            __syncthreads();
        }
#if defined(__GFX9__)
        if constexpr (kUseIq2sLDS)
        {
            // Stage full iq2s_grid (8,192 B @ sGrid+0) or iq2xs_grid (4,096 B @ sGrid+512, disjoint from moe32!)
            // ONCE cooperatively into LDS to emit native 1-cycle ds_read_b64!
            const int gt = freshTid();
            constexpr int kGridChunks = (GateUpCB == 14) ? 2 : 4;
            constexpr int kGridBase = (GateUpCB == 14) ? 512 : 0;
            #pragma unroll
            for (int i = 0; i < kGridChunks; ++i)
                smem.moe_iq2s.sGrid[kGridBase + i * 256 + gt] = loadSAddrU2(iq2s_grid, static_cast<std::uint32_t>(i * 256 + gt) * 8u);
            __syncthreads();
        }
#endif
        const std::uint32_t *iq3_lds_ptr =
            (GateUpCB == 11) ? smem.moe.sym.sIq3sGrid
            : (GateUpCB == 8 || GateUpCB == 12) ? smem.moe.sym.sIq3Grid
            : iq3_grid;
#if defined(__GFX9__)
        const uint2 *iq2_lds_ptr =
            (GateUpCB == 15) ? smem.moe.sym.sIq2xxsGrid
            : (GateUpCB == 14) ? (smem.moe_iq2s.sGrid + 512)
            : (GateUpCB == 13) ? smem.moe_iq2s.sGrid
            : nullptr;
#else
        const uint2 *iq2_lds_ptr = (GateUpCB == 15) ? smem.moe.sym.sIq2xxsGrid : nullptr;
#endif
        const int N = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int K = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const auto *sb_const = static_cast<const std::uint8_t *>(inv.scratch);

#if defined(__GFX9__)
        auto sIdxRef = [&](int wave, int r) __attribute__((always_inline)) -> int & {
            if constexpr (kUseIq2sLDS) return smem.moe_iq2s.sIdx[wave][r];
            else return smem.moe.sIdx[wave][r];
        };
        auto stageSABlock = [&](int wave, int rows, int b0, int kb_len) __attribute__((always_inline)) {
            const int slane = freshTid() & 63;
            const auto *mq8 = reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]);
            const auto *msc = reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]);
            const auto *msm = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[3]);
            const int total_m = rows * kb_len;
            int4 p0_0{}, p1_0{}, p0_1{}, p1_1{};
            float sc0 = 0.0f, sc1 = 0.0f;
            std::int32_t sm0 = 0, sm1 = 0;
            const bool v0 = (slane < total_m);
            const bool v1 = (!kUseIq2sLDS) && (slane + 64 < total_m);
            if (v0)
            {
                const int kb0 = kUseIq2sLDS
                    ? ((kb_len == 4) ? (slane & 3) : (slane % kb_len))
                    : ((kb_len == 8) ? (slane & 7) : (slane % kb_len));
                const int r0i = kUseIq2sLDS
                    ? ((kb_len == 4) ? (slane >> 2) : (slane / kb_len))
                    : ((kb_len == 8) ? (slane >> 3) : (slane / kb_len));
                const std::uint32_t alin = static_cast<std::uint32_t>(sIdxRef(wave, r0i)) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb0);
                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                p0_0 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_0 = make_int4(u1.x, u1.y, u1.z, u1.w);
                sc0 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                if constexpr (kFastIsAsym<GateUpCB>)
                    sm0 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
            }
            if (v1)
            {
                const int i1 = slane + 64;
                const int kb1 = (kb_len == 8) ? (i1 & 7) : (i1 % kb_len);
                const int r1i = (kb_len == 8) ? (i1 >> 3) : (i1 / kb_len);
                const std::uint32_t alin = static_cast<std::uint32_t>(sIdxRef(wave, r1i)) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb1);
                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                p0_1 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                sc1 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                if constexpr (kFastIsAsym<GateUpCB>)
                    sm1 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
            }
            if (v0)
            {
                const int kb0 = kUseIq2sLDS
                    ? ((kb_len == 4) ? (slane & 3) : (slane % kb_len))
                    : ((kb_len == 8) ? (slane & 7) : (slane % kb_len));
                const int r0i = kUseIq2sLDS
                    ? ((kb_len == 4) ? (slane >> 2) : (slane / kb_len))
                    : ((kb_len == 8) ? (slane >> 3) : (slane / kb_len));
                if constexpr (kUseIq2sLDS)
                {
                    smem.moe_iq2s.sA[wave][kb0].a[r0i][0] = p0_0;
                    smem.moe_iq2s.sA[wave][kb0].a[r0i][1] = p1_0;
                    smem.moe_iq2s.sScale[wave][kb0][r0i] = sc0;
                }
                else
                {
                    smem.moe.sA[wave][kb0].a[r0i][0] = p0_0;
                    smem.moe.sA[wave][kb0].a[r0i][1] = p1_0;
                    if constexpr (!kFastIsAsym<GateUpCB>)
                        smem.moe.sym.sScale[wave][kb0][r0i] = sc0;
                    else
                        smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                }
            }
            if (v1)
            {
                const int i1 = slane + 64;
                const int kb1 = (kb_len == 8) ? (i1 & 7) : (i1 % kb_len);
                const int r1i = (kb_len == 8) ? (i1 >> 3) : (i1 / kb_len);
                smem.moe.sA[wave][kb1].a[r1i][0] = p0_1;
                smem.moe.sA[wave][kb1].a[r1i][1] = p1_1;
                if constexpr (!kFastIsAsym<GateUpCB>)
                    smem.moe.sym.sScale[wave][kb1][r1i] = sc1;
                else
                    smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
            }
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        };
#endif

        if constexpr (kUseTwoLoopDualGU)
        {
#if defined(__GFX9__)
            // Unified single-queue zero-spill Hybrid DualGU + HalfWave tail, preceded by
            // CTA-cooperative Hot32 (TM=32) for cnt > 16 hot experts on Q4_K / Q5_K / IQ4_XS:
            //   - Halves HBM2 weight reads on all hot-expert dual columns (ch0..n_dual-1)
            //   - Cuts mixed_q8 staging reads 4x (all 4 CTA waves share 1 LDS sA[8][32] copy!)
            //   - Zero cross-loop SGPR hoisting into DualGU (keeps 0B spills on gfx906 & gfx1100!)
            const int n_dual = __builtin_amdgcn_readfirstlane(N >> 6);
            const int has_tail = __builtin_amdgcn_readfirstlane(((N & 63) != 0) ? 1 : 0);
            const int n_chunks = __builtin_amdgcn_readfirstlane(n_dual + has_tail);

            constexpr bool kEnableHot32 = !ShortChunk &&
                (GateUpCB == 8 || GateUpCB == 13 || GateUpCB == 14 || GateUpCB == 19 || GateUpCB == 24);
            constexpr int kHot32MinTiles = (GateUpCB == 13) ? 16 : 1;
            if constexpr (kEnableHot32)
            {
                constexpr bool kHot32Iq2s = (GateUpCB == 13);
                auto hot32Wi = [&]() __attribute__((always_inline)) -> int & {
                    if constexpr (kHot32Iq2s) return smem.moe32_iq2s.wi;
                    else return smem.moe32.wi;
                };
                auto hot32Idx = [&](int r) __attribute__((always_inline)) -> int & {
                    if constexpr (kHot32Iq2s) return smem.moe32_iq2s.sIdx[r];
                    else return smem.moe32.sIdx[r];
                };
                auto hot32SA = [&](int kb_i, int r_i, int h_i) __attribute__((always_inline)) -> int4 & {
                    if constexpr (kHot32Iq2s) return smem.moe32_iq2s.comp.sA[kb_i].a[r_i][h_i];
                    else return smem.moe32.comp.sA[kb_i].a[r_i][h_i];
                };
                auto hot32ScalePtr = [&](int kb_i, int r_i) __attribute__((always_inline)) -> float * {
                    if constexpr (kHot32Iq2s) return &smem.moe32_iq2s.comp.sScale[kb_i][r_i];
                    else return &smem.moe32.comp.sScale[kb_i][r_i];
                };
                const int num_tiles_32 = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[0])[5]);
                if ((n_dual >= 2) && ((n_dual & 1) == 0) && (num_tiles_32 >= kHot32MinTiles))
                {
                    const int n_pairs = __builtin_amdgcn_readfirstlane(n_dual >> 1);
                    const int hot32_work = __builtin_amdgcn_readfirstlane(num_tiles_32 * n_pairs);
                    #pragma unroll 1
                    while (true)
                    {
                        const int tid = freshTid();
                        if (tid == 0)
                        {
                            auto *nt32 = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]) + 7;
                            hot32Wi() = atomicAdd(nt32, 1);
                        }
                        __syncthreads();
                        const int wi32 = __builtin_amdgcn_readfirstlane(hot32Wi());
                        if (wi32 >= hot32_work) break;

                        int ti32 = wi32;
                        int pair_ch = 0;
                        if (n_pairs > 1)
                        {
                            ti32 = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi32) / static_cast<std::uint32_t>(n_pairs)));
                            pair_ch = __builtin_amdgcn_readfirstlane(wi32 - ti32 * n_pairs);
                        }
                        const auto *ct32 = reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16]) + num_tiles;
                        const std::uint32_t pt = __builtin_amdgcn_readfirstlane(ct32[ti32]);
                        const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
                        const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
                        const int cnt = __builtin_amdgcn_readfirstlane(
                            reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
                        const int off = __builtin_amdgcn_readfirstlane(
                            reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
                        const int rows = __builtin_amdgcn_readfirstlane(min(32, cnt - frow));
                        if (tid < rows)
                        {
                            const std::uint32_t orig_slot = static_cast<std::uint32_t>(
                                reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + tid]);
                            std::uint32_t tk = static_cast<std::uint32_t>(top_k);
                            if (__builtin_expect(tk == 10u, 1))
                                hot32Idx(tid) = static_cast<int>(orig_slot / 10u);
                            else
                            {
#if defined(__HIP_DEVICE_COMPILE__)
                                __asm__("" : "+s"(tk));
#endif
                                hot32Idx(tid) = static_cast<int>(orig_slot / tk);
                            }
                        }
                        __syncthreads();

                        const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                        const int lane = tid & 63;
                        const int ch = __builtin_amdgcn_readfirstlane(pair_ch * 2 + (wave >> 1));
                        const bool is_up = ((wave & 1) != 0);
                        const int col = ch * 64 + lane;
                        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

                        const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
                        const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];
                        if (gdesc.codebook_id != GateUpCB || udesc.codebook_id != GateUpCB) __builtin_trap();
                        const std::uint8_t wg_lay_c = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gdesc.metadata_layout));
                        const std::uint8_t wu_lay_c = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(udesc.metadata_layout));
                        const bool all_coded_zero = (wg_lay_c == 0x80u && wu_lay_c == 0x80u);

                        const DeviceNativeQuantisedMatrixDesc &wdesc = is_up ? udesc : gdesc;
                        const uint8_t *wp = readfirstlanePtr(wdesc.payload);
                        const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.scales));
                        const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(wdesc.mins));
                        const std::uint8_t w_lay = is_up ? wu_lay_c : wg_lay_c;

                        float acc[32];
                        staticFor<32>([&](auto R) { acc[R.value] = 0.0f; });

                        auto runHot32 = [&]<bool CodedZeroPhase>() __attribute__((always_inline)) {
                            FastWeightBlock<GateUpCB> wcur{};
                            std::uint32_t lin = static_cast<std::uint32_t>(col);
                            const std::uint8_t eff_lay = CodedZeroPhase ? static_cast<std::uint8_t>(0x80u) : w_lay;
                            const bool w_coded = CodedZeroPhase ||
                                (::llaminar2::nativeQuantisedLayoutRepresentation(w_lay) ==
                                 ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
                            const std::uint32_t w_phase = CodedZeroPhase ? 0u : ::llaminar2::nativeQuantisedLayoutPhase(w_lay);
                            if (bpr > 0)
                                fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wp, ws, wm, eff_lay, lin, 0u, uN, wcur);

                            float wd = 0.0f, wdmin = 0.0f;
                            #pragma unroll 1
                            for (int b0 = 0; b0 < bpr; b0 += 8)
                            {
                                const int kb_len = __builtin_amdgcn_readfirstlane(min(8, bpr - b0));
                                const std::uint32_t w_sb0 = CodedZeroPhase
                                    ? (static_cast<std::uint32_t>(b0) >> 3)
                                    : ((static_cast<std::uint32_t>(b0) + w_phase) >> 3);
                                std::uint32_t sb_word = 0u;
                                if (CodedZeroPhase || w_coded)
                                {
                                    const std::uint32_t col_u = static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63));
                                    sb_word = loadFastSuperblockWord<GateUpCB, false>(wm, w_sb0 * uN + col_u);
                                }
                                // All 256 threads cooperatively load 32 rows x 8 K-blocks (1 block/thread, 4x less L2 traffic!)
                                {
                                    const int stid = freshTid();
                                    const int kb_s = stid & 7;
                                    const int r_s = stid >> 3;
                                    if (r_s < rows && b0 + kb_s < bpr)
                                    {
                                        const auto *mq8_p = readfirstlanePtr(reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]));
                                        const auto *msc_p = readfirstlanePtr(reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]));
                                        const std::uint32_t alin = static_cast<std::uint32_t>(hot32Idx(r_s)) *
                                            static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb_s);
                                        const uint4 u0 = loadSAddrU4(mq8_p, alin * 32u);
                                        const uint4 u1 = loadSAddrU4(mq8_p, alin * 32u + 16u);
                                        const float sc0 = __uint_as_float(loadSAddrU32(msc_p, alin * 4u));
                                        hot32SA(kb_s, r_s, 0) = make_int4(u0.x, u0.y, u0.z, u0.w);
                                        hot32SA(kb_s, r_s, 1) = make_int4(u1.x, u1.y, u1.z, u1.w);
                                        if constexpr (kFastIsAsym<GateUpCB>)
                                        {
                                            const auto *msm_p = readfirstlanePtr(reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[3]));
                                            const std::int32_t sm0 = static_cast<std::int32_t>(loadSAddrU32(msm_p, alin * 4u));
                                            smem.moe32.comp.sMeta[kb_s][r_s] = make_float2(sc0, static_cast<float>(sm0));
                                        }
                                        else
                                        {
                                            *hot32ScalePtr(kb_s, r_s) = sc0;
                                        }
                                    }
                                }
                                __syncthreads();
                                if constexpr (CodedZeroPhase)
                                {
                                    wd = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
                                    if constexpr (GateUpCB == 5 || GateUpCB == 7)
                                        wdmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16u)));
                                }

                                #pragma unroll 1
                                for (int kb = 0; kb < kb_len; ++kb)
                                {
                                    const int b = b0 + kb;
                                    const bool has_next_b = (b + 1 < bpr);
                                    const std::uint32_t cur_lin = lin;
                                    lin += has_next_b ? uN : 0u;
                                    const std::uint32_t next_b = static_cast<std::uint32_t>(has_next_b ? (b + 1) : b);

                                    int32_t w[8];
                                    float wf_sc = 0.0f, wf_mn = 0.0f;
                                    unpackFastWeightBlock<GateUpCB, true, CodedZeroPhase, kIq3OrQ6InLDS, false, kIq2InLDS, CodedZeroPhase>(
                                        wcur, w, wf_sc, wf_mn, wm, eff_lay, cur_lin, static_cast<std::uint32_t>(b), uN,
                                        w_coded, sb_word, iq3_lds_ptr, iq2s_grid, iq2_lds_ptr, wd, wdmin);
#if defined(__HIP_DEVICE_COMPILE__)
                                    if constexpr (kFastIsAsym<GateUpCB> || kFastIsDualSym<GateUpCB>)
                                        __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                              "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                              "+v"(wf_sc), "+v"(wf_mn));
                                    else
                                        __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                              "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                              "+v"(wf_sc));
#endif
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(
                                        wp, ws, wm, eff_lay, lin, next_b, uN, wcur);
                                    if constexpr (!CodedZeroPhase)
                                    {
                                        if (w_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + w_phase) & 7u) == 0u))
                                            sb_word = loadFastSuperblockWord<GateUpCB, false>(
                                                wm, (w_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                    }

                                    int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                    __asm__("" : "+s"(r_lim));
#endif
                                    // For high-register codebooks (IQ4_NL/Q4_K/Q5_K), single-row LDS staging in Hot32 frees
                                    // 4 VGPRs while keeping full 1-K-block-ahead HBM2 weight prefetch overlap (0B spills!).
                                    if constexpr (GateUpCB == 4 || GateUpCB == 5 || GateUpCB == 7)
                                    {
                                        staticFor<32>([&](auto R) {
                                            constexpr int r = R.value;
                                            if (r_lim > r)
                                            {
                                                const int4 a0 = hot32SA(kb, r, 0);
                                                int32_t d0 = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                                                d0 = rocm_integer_contract::signedDot4(a0.y, w[1], d0);
                                                d0 = rocm_integer_contract::signedDot4(a0.z, w[2], d0);
                                                d0 = rocm_integer_contract::signedDot4(a0.w, w[3], d0);
                                                const int4 a1 = hot32SA(kb, r, 1);
                                                d0 = rocm_integer_contract::signedDot4(a1.x, w[4], d0);
                                                d0 = rocm_integer_contract::signedDot4(a1.y, w[5], d0);
                                                d0 = rocm_integer_contract::signedDot4(a1.z, w[6], d0);
                                                d0 = rocm_integer_contract::signedDot4(a1.w, w[7], d0);
                                                if constexpr (kFastIsAsym<GateUpCB>)
                                                {
                                                    const float2 mt = smem.moe32.comp.sMeta[kb][r];
                                                    acc[r] = fmaf(mt.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * mt.y), acc[r]);
                                                }
                                                else
                                                {
                                                    const float ms = *hot32ScalePtr(kb, r);
                                                    acc[r] = fmaf(ms * wf_sc, static_cast<float>(d0), acc[r]);
                                                }
                                            }
                                        });
                                    }
                                    else
                                    staticFor<16>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 a00 = hot32SA(kb, r0, 0);
                                            const int4 a10 = hot32SA(kb, r0 + 1, 0);
                                            int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                            int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                            d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                            d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                            d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                            d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                            d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                            d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                            const int4 a01 = hot32SA(kb, r0, 1);
                                            const int4 a11 = hot32SA(kb, r0 + 1, 1);
                                            if constexpr (kFastIsDualSym<GateUpCB>)
                                            {
                                                int32_t h0 = rocm_integer_contract::signedDot4(a01.x, w[4], 0);
                                                int32_t h1 = rocm_integer_contract::signedDot4(a11.x, w[4], 0);
                                                h0 = rocm_integer_contract::signedDot4(a01.y, w[5], h0);
                                                h1 = rocm_integer_contract::signedDot4(a11.y, w[5], h1);
                                                h0 = rocm_integer_contract::signedDot4(a01.z, w[6], h0);
                                                h1 = rocm_integer_contract::signedDot4(a11.z, w[6], h1);
                                                h0 = rocm_integer_contract::signedDot4(a01.w, w[7], h0);
                                                h1 = rocm_integer_contract::signedDot4(a11.w, w[7], h1);
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(hot32ScalePtr(kb, r0));
                                                acc[r0]     = fmaf(ms01.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                                acc[r0 + 1] = fmaf(ms01.y * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                                acc[r0]     = fmaf(ms01.x * wf_mn, static_cast<float>(h0), acc[r0]);
                                                acc[r0 + 1] = fmaf(ms01.y * wf_mn, static_cast<float>(h1), acc[r0 + 1]);
                                            }
                                            else
                                            {
                                                d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                                d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                                d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                                d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                                d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                                d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                                d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                                d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                                if constexpr (kFastIsAsym<GateUpCB>)
                                                {
                                                    const float4 mt01 = *reinterpret_cast<const float4 *>(&smem.moe32.comp.sMeta[kb][r0]);
                                                    acc[r0]     = fmaf(mt01.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * mt01.y), acc[r0]);
                                                    acc[r0 + 1] = fmaf(mt01.z, fmaf(wf_sc, static_cast<float>(d1), wf_mn * mt01.w), acc[r0 + 1]);
                                                }
                                                else
                                                {
                                                    const float2 ms01 = *reinterpret_cast<const float2 *>(hot32ScalePtr(kb, r0));
                                                    acc[r0]     = fmaf(ms01.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                                    acc[r0 + 1] = fmaf(ms01.y * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                                }
                                            }
                                        }
                                    });
                                }
                                __syncthreads();
                            }
                        };

                        if constexpr (kFastIsSBCodedCapable<GateUpCB>)
                        {
                            if (__builtin_expect(all_coded_zero, 1))
                                runHot32.template operator()<true>();
                            else
                                runHot32.template operator()<false>();
                        }
                        else
                        {
                            runHot32.template operator()<false>();
                        }

                        // Cooperative Gate/Up LDS swap + exact decode-equivalent SwiGLU + Q8 epilogue
                        // (4x8 rows for IQ2_S to stay disjoint from sGrid @ 13,312 B; 2x16 rows for all others!)
                        const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
                        std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                        auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                        __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
                        const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                        const std::size_t q8_bytes = align64(max_slots * N);
                        const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                        auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                        auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                        auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                        const int el = freshTid() & 63;
                        const int half = el >> 5;
                        const int l32 = el & 31;
                        const int nc = ch * 2 + half;
                        const int ecol = nc * 32 + l32;
                        const int pair_base = wave & ~1;
                        constexpr int kGrpRows = kHot32Iq2s ? 8 : 16;
                        constexpr int kNumGrps = kHot32Iq2s ? 4 : 2;
                        const int r_lo = (wave & 1) ? (kGrpRows / 2) : 0;
                        auto exchRef = [&](int wv, int r, int c) __attribute__((always_inline)) -> float & {
                            if constexpr (kHot32Iq2s) return smem.moe32_iq2s.sExch[wv][r][c];
                            else return smem.moe32.sExch[wv][r][c];
                        };
                        #pragma unroll 1
                        for (int grp = 0; grp < kNumGrps; ++grp)
                        {
                            const int rbase = grp * kGrpRows;
                            if (rbase >= rows) break;
                            if constexpr (kHot32Iq2s)
                            {
                                if (grp == 0)
                                    staticFor<8>([&](auto R) { if (R.value < rows) exchRef(wave, R.value, el) = acc[R.value]; });
                                else if (grp == 1)
                                    staticFor<8>([&](auto R) { if (8 + R.value < rows) exchRef(wave, R.value, el) = acc[8 + R.value]; });
                                else if (grp == 2)
                                    staticFor<8>([&](auto R) { if (16 + R.value < rows) exchRef(wave, R.value, el) = acc[16 + R.value]; });
                                else
                                    staticFor<8>([&](auto R) { if (24 + R.value < rows) exchRef(wave, R.value, el) = acc[24 + R.value]; });
                            }
                            else
                            {
                                if (grp == 0)
                                {
                                    staticFor<16>([&](auto R) {
                                        if (R.value < rows) exchRef(wave, R.value, el) = acc[R.value];
                                    });
                                }
                                else
                                {
                                    staticFor<16>([&](auto R) {
                                        if (16 + R.value < rows) exchRef(wave, R.value, el) = acc[16 + R.value];
                                    });
                                }
                            }
                            __syncthreads();
                            const int glim = min(kGrpRows, rows - rbase);
                            const int r_hi = min(glim, r_lo + (kGrpRows / 2));
                            #pragma unroll 1
                            for (int r = r_lo; r < r_hi; ++r)
                            {
                                const float g = exchRef(pair_base, r, el);
                                const float u = exchRef(pair_base + 1, r, el);
                                const float val = (g / (1.0f + __expf(-g))) * u;
                                float amax = fabsf(val);
                                amax = fmaxf(amax, fastXorF32<16>(amax));
                                amax = fmaxf(amax, fastXorF32<8>(amax));
                                amax = fmaxf(amax, fastXorF32<4>(amax));
                                amax = fmaxf(amax, fastXorF32<2>(amax));
                                amax = fmaxf(amax, fastXorF32<1>(amax));
                                const float sc = fastCanonicalQ8Scale(amax);
                                const float inv_s = exactNormalRcp(sc);
                                const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                                std::int32_t s = static_cast<std::int32_t>(q);
                                s += fastXorI32<16>(s);
                                s += fastXorI32<8>(s);
                                s += fastXorI32<4>(s);
                                s += fastXorI32<2>(s);
                                s += fastXorI32<1>(s);
                                const std::size_t slot = static_cast<std::size_t>(off + frow + rbase + r);
                                const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                                const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                                const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                                const std::uint32_t b2b = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                                const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                                if ((l32 & 3) == 0)
                                    *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = b0 | (b1 << 8) | (b2b << 16) | (b3 << 24);
                                if (l32 == 0)
                                {
                                    const std::size_t blk = slot * bpr_n + nc;
                                    act_sc[blk] = sc;
                                    act_sm[blk] = s;
                                }
                            }
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                }
            }

            // Re-read Hot32 counts from L1-cached ctrl inside header (ZERO extra live SGPRs across DualGU!).
            const int num_tiles_s = __builtin_amdgcn_readfirstlane(num_tiles);
            const int base_total_work = kEnableHot32 ? 0 : __builtin_amdgcn_readfirstlane(num_tiles_s * n_chunks);
            #pragma unroll 1
            while (true)
            {
                const int tid = freshTid();
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int lane = tid & 63;
                int n32_c = 0, dual_work = 0, total_work = base_total_work;
                bool use_hot32_c = false;
                if constexpr (kEnableHot32)
                {
                    const auto *ctrl_p = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[0]);
                    n32_c = __builtin_amdgcn_readfirstlane(ctrl_p[5]);
                    use_hot32_c = (n_dual >= 2) && ((n_dual & 1) == 0) && (n32_c >= kHot32MinTiles);
                    const int nrem_c = use_hot32_c ? __builtin_amdgcn_readfirstlane(ctrl_p[6]) : 0;
                    dual_work = use_hot32_c ? __builtin_amdgcn_readfirstlane(nrem_c * n_dual) : 0;
                    total_work = use_hot32_c
                        ? __builtin_amdgcn_readfirstlane(dual_work + (has_tail ? num_tiles_s : 0))
                        : __builtin_amdgcn_readfirstlane(num_tiles_s * n_chunks);
                }
                int wi = 0;
                if (lane == 0)
                {
                    auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                    wi = atomicAdd(nt, 1);
                }
                wi = __builtin_amdgcn_readfirstlane(wi);
                if (wi >= total_work) break;

                int ch = 0, ti = 0;
                std::uint32_t pt = 0u;
                if (use_hot32_c)
                {
                    if (wi < dual_work)
                    {
                        if (__builtin_expect(n_dual == 2, 1))
                        {
                            ti = __builtin_amdgcn_readfirstlane(wi >> 1);
                            ch = __builtin_amdgcn_readfirstlane(wi & 1);
                        }
                        else
                        {
                            ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_dual)));
                            ch = __builtin_amdgcn_readfirstlane(wi - ti * n_dual);
                        }
                        pt = __builtin_amdgcn_readfirstlane(
                            (reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16]) + num_tiles + n32_c)[ti]);
                    }
                    else
                    {
                        ti = __builtin_amdgcn_readfirstlane(wi - dual_work);
                        ch = n_dual;
                        pt = __builtin_amdgcn_readfirstlane(
                            reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
                    }
                }
                else
                {
                    if (__builtin_expect(n_chunks == 3, 1))
                    {
                        ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / 3u));
                        ch = __builtin_amdgcn_readfirstlane(wi - ti * 3);
                    }
                    else
                    {
                        ch = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) % static_cast<std::uint32_t>(n_chunks)));
                        ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_chunks)));
                    }
                    pt = __builtin_amdgcn_readfirstlane(
                        reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
                }
                const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
                const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
                const int cnt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
                const int off = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
                const int rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
                if (lane < rows)
                {
                    const std::uint32_t orig_slot = static_cast<std::uint32_t>(
                        reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane]);
                    std::uint32_t tk = static_cast<std::uint32_t>(top_k);
                    if (__builtin_expect(tk == 10u, 1))
                        sIdxRef(wave, lane) = static_cast<int>(orig_slot / 10u);
                    else
                    {
#if defined(__HIP_DEVICE_COMPILE__)
                        __asm__("" : "+s"(tk));
#endif
                        sIdxRef(wave, lane) = static_cast<int>(orig_slot / tk);
                    }
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
                const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];

                if (ch < n_dual)
                {
                    if (gdesc.codebook_id != GateUpCB || udesc.codebook_id != GateUpCB) __builtin_trap();

                    const int col = ch * 64 + lane;
                    const uint8_t *wgp = readfirstlanePtr(gdesc.payload);
                    const uint16_t *wgs = readfirstlanePtr(static_cast<const uint16_t *>(gdesc.scales));
                    const uint16_t *wgm = readfirstlanePtr(static_cast<const uint16_t *>(gdesc.mins));
                    const std::uint8_t wg_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gdesc.metadata_layout));
                    const uint8_t *wup = readfirstlanePtr(udesc.payload);
                    const uint16_t *wus = readfirstlanePtr(static_cast<const uint16_t *>(udesc.scales));
                    const uint16_t *wum = readfirstlanePtr(static_cast<const uint16_t *>(udesc.mins));
                    const std::uint8_t wu_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(udesc.metadata_layout));

                    float accG[kMoETM], accU[kMoETM];
                    staticFor<kMoETM>([&](auto R) { accG[R.value] = 0.0f; accU[R.value] = 0.0f; });

                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    auto runDualGU = [&]<bool CodedZeroPhase>() __attribute__((always_inline)) {
                        FastWeightBlock<GateUpCB> gcur{}, ucur{};
                        std::uint32_t lin = static_cast<std::uint32_t>(col);
                        const std::uint8_t eff_g_lay = CodedZeroPhase ? static_cast<std::uint8_t>(0x80u) : wg_lay;
                        const std::uint8_t eff_u_lay = CodedZeroPhase ? static_cast<std::uint8_t>(0x80u) : wu_lay;
                        const bool g_coded = CodedZeroPhase ||
                            (::llaminar2::nativeQuantisedLayoutRepresentation(wg_lay) ==
                             ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
                        const bool u_coded = CodedZeroPhase ||
                            (::llaminar2::nativeQuantisedLayoutRepresentation(wu_lay) ==
                             ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
                        const std::uint32_t g_phase = CodedZeroPhase ? 0u : ::llaminar2::nativeQuantisedLayoutPhase(wg_lay);
                        const std::uint32_t u_phase = CodedZeroPhase ? 0u : ::llaminar2::nativeQuantisedLayoutPhase(wu_lay);
                        if (bpr > 0)
                        {
                            fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wgp, wgs, wgm, eff_g_lay, lin, 0u, uN, gcur);
                            fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wup, wus, wum, eff_u_lay, lin, 0u, uN, ucur);
                        }
                        float gd = 0.0f, gdmin = 0.0f, ud = 0.0f, udmin = 0.0f;

                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kGfx9KB)
                        {
                            const int kb_len = __builtin_amdgcn_readfirstlane(min(kGfx9KB, bpr - b0));
                            // Hoist 8-block superblock (d, dmin) words overlapped with sA staging!
                            const std::uint32_t g_sb0 = CodedZeroPhase
                                ? (static_cast<std::uint32_t>(b0) >> 3)
                                : ((static_cast<std::uint32_t>(b0) + g_phase) >> 3);
                            const std::uint32_t u_sb0 = CodedZeroPhase
                                ? (static_cast<std::uint32_t>(b0) >> 3)
                                : ((static_cast<std::uint32_t>(b0) + u_phase) >> 3);
                            std::uint32_t g_sb_word = 0u, u_sb_word = 0u;
                            const bool reload_sb = (!kUseIq2sLDS) || (!CodedZeroPhase) || ((b0 & 4) == 0);
                            if constexpr (CodedZeroPhase)
                            {
                                if (reload_sb)
                                {
                                    const std::uint32_t col_u = static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63));
                                    const std::uint32_t sb_idx = g_sb0 * uN + col_u;
                                    g_sb_word = loadFastSuperblockWord<GateUpCB, false>(wgm, sb_idx);
                                    u_sb_word = loadFastSuperblockWord<GateUpCB, false>(wum, sb_idx);
                                }
                            }
                            else if (g_coded || u_coded)
                            {
                                const std::uint32_t col_u = static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63));
                                if (g_coded) g_sb_word = loadFastSuperblockWord<GateUpCB, false>(wgm, g_sb0 * uN + col_u);
                                if (u_coded) u_sb_word = loadFastSuperblockWord<GateUpCB, false>(wum, u_sb0 * uN + col_u);
                            }
                            stageSABlock(wave, rows, b0, kb_len);
                            if constexpr (CodedZeroPhase)
                            {
                                if (reload_sb)
                                {
                                    gd = __half2float(__ushort_as_half(static_cast<std::uint16_t>(g_sb_word & 0xFFFFu)));
                                    ud = __half2float(__ushort_as_half(static_cast<std::uint16_t>(u_sb_word & 0xFFFFu)));
                                    if constexpr (GateUpCB == 5 || GateUpCB == 7)
                                    {
                                        gdmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(g_sb_word >> 16u)));
                                        udmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(u_sb_word >> 16u)));
                                    }
                                }
                            }

                            #pragma unroll 1
                            for (int kb = 0; kb < kb_len; ++kb)
                            {
                                const int b = b0 + kb;
                                const bool has_next_b = (b + 1 < bpr);
                                const std::uint32_t cur_lin = lin;
                                lin += has_next_b ? uN : 0u;
                                const std::uint32_t next_b = static_cast<std::uint32_t>(has_next_b ? (b + 1) : b);
                                if constexpr (GateUpCB == 13 || GateUpCB == 14)
                                {
                                    // IQ2_S / IQ2_XS Joint-lo then Joint-hi 2-row pair interleaved:
                                    //   - Only 8 live weight VGPRs (wg4[4] + wu4[4]) -> 0B spills!
                                    //   - HALVES LDS reads (32 vs 64 ds_read_b128/K-block)!
                                    //   - Native 1-cycle ds_read_b64 from smem.moe_iq2s.sGrid (+512 for IQ2_XS) + v_perm_b32 signs!
                                    //   - 0-ULP bit-identical: exact same 2 fmaf ops per row in exact same order!
                                    {
                                        int32_t wg4[4], wu4[4];
                                        float g_sc = 0.0f, u_sc = 0.0f;
                                        if constexpr (GateUpCB == 13)
                                        {
                                            unpackFastIQ2SHalf<0, CodedZeroPhase>(gcur, wg4, g_sc, eff_g_lay, g_sb_word, smem.moe_iq2s.sGrid, gd);
                                            unpackFastIQ2SHalf<0, CodedZeroPhase>(ucur, wu4, u_sc, eff_u_lay, u_sb_word, smem.moe_iq2s.sGrid, ud);
                                        }
                                        else
                                        {
                                            unpackFastIQ2XSHalf<0, CodedZeroPhase>(gcur, wg4, g_sc, eff_g_lay, g_sb_word, smem.moe_iq2s.sGrid + 512, gd);
                                            unpackFastIQ2XSHalf<0, CodedZeroPhase>(ucur, wu4, u_sc, eff_u_lay, u_sb_word, smem.moe_iq2s.sGrid + 512, ud);
                                        }
                                        int r_lim_lo = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__("" : "+s"(r_lim_lo));
#endif
                                        staticFor<kMoETM / 2>([&](auto P) {
                                            constexpr int r0 = P.value * 2;
                                            if (r_lim_lo > r0)
                                            {
                                                const int4 a00 = smem.moe_iq2s.sA[wave][kb].a[r0][0];
                                                const int4 a10 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][0];
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                                int32_t dg0 = rocm_integer_contract::signedDot4(a00.x, wg4[0], 0);
                                                int32_t du0 = rocm_integer_contract::signedDot4(a00.x, wu4[0], 0);
                                                int32_t dg1 = rocm_integer_contract::signedDot4(a10.x, wg4[0], 0);
                                                int32_t du1 = rocm_integer_contract::signedDot4(a10.x, wu4[0], 0);
                                                dg0 = rocm_integer_contract::signedDot4(a00.y, wg4[1], dg0); du0 = rocm_integer_contract::signedDot4(a00.y, wu4[1], du0);
                                                dg1 = rocm_integer_contract::signedDot4(a10.y, wg4[1], dg1); du1 = rocm_integer_contract::signedDot4(a10.y, wu4[1], du1);
                                                dg0 = rocm_integer_contract::signedDot4(a00.z, wg4[2], dg0); du0 = rocm_integer_contract::signedDot4(a00.z, wu4[2], du0);
                                                dg1 = rocm_integer_contract::signedDot4(a10.z, wg4[2], dg1); du1 = rocm_integer_contract::signedDot4(a10.z, wu4[2], du1);
                                                dg0 = rocm_integer_contract::signedDot4(a00.w, wg4[3], dg0); du0 = rocm_integer_contract::signedDot4(a00.w, wu4[3], du0);
                                                dg1 = rocm_integer_contract::signedDot4(a10.w, wg4[3], dg1); du1 = rocm_integer_contract::signedDot4(a10.w, wu4[3], du1);
                                                accG[r0]     = fmaf(ms01.x * g_sc, static_cast<float>(dg0), accG[r0]);
                                                accU[r0]     = fmaf(ms01.x * u_sc, static_cast<float>(du0), accU[r0]);
                                                accG[r0 + 1] = fmaf(ms01.y * g_sc, static_cast<float>(dg1), accG[r0 + 1]);
                                                accU[r0 + 1] = fmaf(ms01.y * u_sc, static_cast<float>(du1), accU[r0 + 1]);
                                            }
                                        });
                                    }
                                    {
                                        int32_t wg4[4], wu4[4];
                                        float g_mn = 0.0f, u_mn = 0.0f;
                                        if constexpr (GateUpCB == 13)
                                            unpackFastIQ2SHalf<1, CodedZeroPhase>(gcur, wg4, g_mn, eff_g_lay, g_sb_word, smem.moe_iq2s.sGrid, gd);
                                        else
                                            unpackFastIQ2XSHalf<1, CodedZeroPhase>(gcur, wg4, g_mn, eff_g_lay, g_sb_word, smem.moe_iq2s.sGrid + 512, gd);
                                        __asm__ volatile("" : "+v"(wg4[0]), "+v"(wg4[1]), "+v"(wg4[2]), "+v"(wg4[3]), "+v"(g_mn));
                                        fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wgp, wgs, wgm, eff_g_lay, lin, next_b, uN, gcur);
                                        if constexpr (GateUpCB == 13)
                                            unpackFastIQ2SHalf<1, CodedZeroPhase>(ucur, wu4, u_mn, eff_u_lay, u_sb_word, smem.moe_iq2s.sGrid, ud);
                                        else
                                            unpackFastIQ2XSHalf<1, CodedZeroPhase>(ucur, wu4, u_mn, eff_u_lay, u_sb_word, smem.moe_iq2s.sGrid + 512, ud);
                                        __asm__ volatile("" : "+v"(wu4[0]), "+v"(wu4[1]), "+v"(wu4[2]), "+v"(wu4[3]), "+v"(u_mn));
                                        fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wup, wus, wum, eff_u_lay, lin, next_b, uN, ucur);
                                        if constexpr (!CodedZeroPhase)
                                        {
                                            if (g_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + g_phase) & 7u) == 0u))
                                                g_sb_word = loadFastSuperblockWord<GateUpCB, false>(wgm, (g_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                            if (u_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + u_phase) & 7u) == 0u))
                                                u_sb_word = loadFastSuperblockWord<GateUpCB, false>(wum, (u_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                        }
                                        int r_lim_hi = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__("" : "+s"(r_lim_hi));
#endif
                                        staticFor<kMoETM / 2>([&](auto P) {
                                            constexpr int r0 = P.value * 2;
                                            if (r_lim_hi > r0)
                                            {
                                                const int4 a01 = smem.moe_iq2s.sA[wave][kb].a[r0][1];
                                                const int4 a11 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][1];
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                                int32_t hg0 = rocm_integer_contract::signedDot4(a01.x, wg4[0], 0);
                                                int32_t hu0 = rocm_integer_contract::signedDot4(a01.x, wu4[0], 0);
                                                int32_t hg1 = rocm_integer_contract::signedDot4(a11.x, wg4[0], 0);
                                                int32_t hu1 = rocm_integer_contract::signedDot4(a11.x, wu4[0], 0);
                                                hg0 = rocm_integer_contract::signedDot4(a01.y, wg4[1], hg0); hu0 = rocm_integer_contract::signedDot4(a01.y, wu4[1], hu0);
                                                hg1 = rocm_integer_contract::signedDot4(a11.y, wg4[1], hg1); hu1 = rocm_integer_contract::signedDot4(a11.y, wu4[1], hu1);
                                                hg0 = rocm_integer_contract::signedDot4(a01.z, wg4[2], hg0); hu0 = rocm_integer_contract::signedDot4(a01.z, wu4[2], hu0);
                                                hg1 = rocm_integer_contract::signedDot4(a11.z, wg4[2], hg1); hu1 = rocm_integer_contract::signedDot4(a11.z, wu4[2], hu1);
                                                hg0 = rocm_integer_contract::signedDot4(a01.w, wg4[3], hg0); hu0 = rocm_integer_contract::signedDot4(a01.w, wu4[3], hu0);
                                                hg1 = rocm_integer_contract::signedDot4(a11.w, wg4[3], hg1); hu1 = rocm_integer_contract::signedDot4(a11.w, wu4[3], hu1);
                                                accG[r0]     = fmaf(ms01.x * g_mn, static_cast<float>(hg0), accG[r0]);
                                                accU[r0]     = fmaf(ms01.x * u_mn, static_cast<float>(hu0), accU[r0]);
                                                accG[r0 + 1] = fmaf(ms01.y * g_mn, static_cast<float>(hg1), accG[r0 + 1]);
                                                accU[r0 + 1] = fmaf(ms01.y * u_mn, static_cast<float>(hu1), accU[r0 + 1]);
                                            }
                                        });
                                    }
                                }
                                else if constexpr (GateUpCB == 8)
                                {
                                    // Q6_K Joint-lo then Joint-hi 2-row pair interleaved (0B spills, 0-ULP exact!):
                                    //   - Only 8 live weight VGPRs (wg4[4] + wu4[4]) + 1-cycle LDS sIq3Grid qh LUT!
                                    //   - Overlaps next-k slc weight fetch behind Half-1 16-row v_dot4!
                                    auto resolveQ6HalfScale = [&]<bool Hi>(
                                        const FastWeightBlock<8> &raw, const uint16_t *wm_p, std::uint8_t lay,
                                        bool is_coded, std::uint32_t sb_w, float pre_d) __attribute__((always_inline)) -> float {
                                        float d = pre_d;
                                        std::uint16_t cw = 0u;
                                        if constexpr (CodedZeroPhase)
                                        {
                                            cw = static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu);
                                        }
                                        else if (is_coded)
                                        {
                                            const std::uint32_t shift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(lay) & 7u;
                                            cw = static_cast<std::uint16_t>((raw.sc_mn >> shift) & 0xFFFFu);
                                            d = resolveFastSuperblockD<8, true, false>(
                                                wm_p, lay, cur_lin, static_cast<std::uint32_t>(b), uN, true, sb_w, 0.0f);
                                        }
                                        else
                                        {
                                            d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                                            cw = static_cast<std::uint16_t>(raw.sc_mn >> 16u);
                                        }
                                        const int coeff = Hi
                                            ? static_cast<int>(::llaminar2::native_quantised_q6_scale::high(cw))
                                            : static_cast<int>(::llaminar2::native_quantised_q6_scale::low(cw));
                                        return device_fp32_contract::multiply(d, static_cast<float>(coeff));
                                    };
                                    {
                                        int32_t wg4[4], wu4[4];
                                        const std::uint32_t gr[4] = {gcur.p0.x, gcur.p0.y, gcur.p0.z, gcur.p0.w};
                                        const std::uint32_t ur[4] = {ucur.p0.x, ucur.p0.y, ucur.p0.z, ucur.p0.w};
                                        #pragma unroll
                                        for (int g = 0; g < 4; ++g)
                                        {
                                            wg4[g] = static_cast<int32_t>((gr[g] & 0x0F0F0F0Fu) | smem.moe.sym.sIq3Grid[(gcur.p1.x >> (g * 8)) & 0xFFu]);
                                            wu4[g] = static_cast<int32_t>((ur[g] & 0x0F0F0F0Fu) | smem.moe.sym.sIq3Grid[(ucur.p1.x >> (g * 8)) & 0xFFu]);
                                        }
                                        const float g_sc = resolveQ6HalfScale.template operator()<false>(gcur, wgm, eff_g_lay, g_coded, g_sb_word, gd);
                                        const float u_sc = resolveQ6HalfScale.template operator()<false>(ucur, wum, eff_u_lay, u_coded, u_sb_word, ud);
                                        int r_lim_lo = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__("" : "+s"(r_lim_lo));
#endif
                                        staticFor<kMoETM / 2>([&](auto P) {
                                            constexpr int r0 = P.value * 2;
                                            if (r_lim_lo > r0)
                                            {
                                                const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                                const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                                int32_t dg0 = rocm_integer_contract::signedDot4(a00.x, wg4[0], 0);
                                                int32_t du0 = rocm_integer_contract::signedDot4(a00.x, wu4[0], 0);
                                                int32_t dg1 = rocm_integer_contract::signedDot4(a10.x, wg4[0], 0);
                                                int32_t du1 = rocm_integer_contract::signedDot4(a10.x, wu4[0], 0);
                                                dg0 = rocm_integer_contract::signedDot4(a00.y, wg4[1], dg0); du0 = rocm_integer_contract::signedDot4(a00.y, wu4[1], du0);
                                                dg1 = rocm_integer_contract::signedDot4(a10.y, wg4[1], dg1); du1 = rocm_integer_contract::signedDot4(a10.y, wu4[1], du1);
                                                dg0 = rocm_integer_contract::signedDot4(a00.z, wg4[2], dg0); du0 = rocm_integer_contract::signedDot4(a00.z, wu4[2], du0);
                                                dg1 = rocm_integer_contract::signedDot4(a10.z, wg4[2], dg1); du1 = rocm_integer_contract::signedDot4(a10.z, wu4[2], du1);
                                                dg0 = rocm_integer_contract::signedDot4(a00.w, wg4[3], dg0); du0 = rocm_integer_contract::signedDot4(a00.w, wu4[3], du0);
                                                dg1 = rocm_integer_contract::signedDot4(a10.w, wg4[3], dg1); du1 = rocm_integer_contract::signedDot4(a10.w, wu4[3], du1);
                                                accG[r0]     = fmaf(ms01.x * g_sc, static_cast<float>(dg0), accG[r0]);
                                                accU[r0]     = fmaf(ms01.x * u_sc, static_cast<float>(du0), accU[r0]);
                                                accG[r0 + 1] = fmaf(ms01.y * g_sc, static_cast<float>(dg1), accG[r0 + 1]);
                                                accU[r0 + 1] = fmaf(ms01.y * u_sc, static_cast<float>(du1), accU[r0 + 1]);
                                            }
                                        });
                                    }
                                    {
                                        int32_t wg4[4], wu4[4];
                                        const std::uint32_t gr[4] = {gcur.p0.x, gcur.p0.y, gcur.p0.z, gcur.p0.w};
                                        #pragma unroll
                                        for (int g = 0; g < 4; ++g)
                                            wg4[g] = static_cast<int32_t>(((gr[g] >> 4u) & 0x0F0F0F0Fu) | smem.moe.sym.sIq3Grid[(gcur.p1.y >> (g * 8)) & 0xFFu]);
                                        float g_mn = resolveQ6HalfScale.template operator()<true>(gcur, wgm, eff_g_lay, g_coded, g_sb_word, gd);
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__ volatile("" : "+v"(wg4[0]), "+v"(wg4[1]), "+v"(wg4[2]), "+v"(wg4[3]), "+v"(g_mn));
#endif
                                        fetchFastWeightBlockPtrsU32<8, true, true, false, true>(wgp, wgs, wgm, eff_g_lay, lin, next_b, uN, gcur);
                                        const std::uint32_t ur[4] = {ucur.p0.x, ucur.p0.y, ucur.p0.z, ucur.p0.w};
                                        #pragma unroll
                                        for (int g = 0; g < 4; ++g)
                                            wu4[g] = static_cast<int32_t>(((ur[g] >> 4u) & 0x0F0F0F0Fu) | smem.moe.sym.sIq3Grid[(ucur.p1.y >> (g * 8)) & 0xFFu]);
                                        float u_mn = resolveQ6HalfScale.template operator()<true>(ucur, wum, eff_u_lay, u_coded, u_sb_word, ud);
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__ volatile("" : "+v"(wu4[0]), "+v"(wu4[1]), "+v"(wu4[2]), "+v"(wu4[3]), "+v"(u_mn));
#endif
                                        fetchFastWeightBlockPtrsU32<8, true, true, false, true>(wup, wus, wum, eff_u_lay, lin, next_b, uN, ucur);
                                        if constexpr (!CodedZeroPhase)
                                        {
                                            if (g_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + g_phase) & 7u) == 0u))
                                                g_sb_word = loadFastSuperblockWord<8, false>(wgm, (g_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                            if (u_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + u_phase) & 7u) == 0u))
                                                u_sb_word = loadFastSuperblockWord<8, false>(wum, (u_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                        }
                                        int r_lim_hi = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__("" : "+s"(r_lim_hi));
#endif
                                        staticFor<kMoETM / 2>([&](auto P) {
                                            constexpr int r0 = P.value * 2;
                                            if (r_lim_hi > r0)
                                            {
                                                const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                                const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                                int32_t hg0 = rocm_integer_contract::signedDot4(a01.x, wg4[0], 0);
                                                int32_t hu0 = rocm_integer_contract::signedDot4(a01.x, wu4[0], 0);
                                                int32_t hg1 = rocm_integer_contract::signedDot4(a11.x, wg4[0], 0);
                                                int32_t hu1 = rocm_integer_contract::signedDot4(a11.x, wu4[0], 0);
                                                hg0 = rocm_integer_contract::signedDot4(a01.y, wg4[1], hg0); hu0 = rocm_integer_contract::signedDot4(a01.y, wu4[1], hu0);
                                                hg1 = rocm_integer_contract::signedDot4(a11.y, wg4[1], hg1); hu1 = rocm_integer_contract::signedDot4(a11.y, wu4[1], hu1);
                                                hg0 = rocm_integer_contract::signedDot4(a01.z, wg4[2], hg0); hu0 = rocm_integer_contract::signedDot4(a01.z, wu4[2], hu0);
                                                hg1 = rocm_integer_contract::signedDot4(a11.z, wg4[2], hg1); hu1 = rocm_integer_contract::signedDot4(a11.z, wu4[2], hu1);
                                                hg0 = rocm_integer_contract::signedDot4(a01.w, wg4[3], hg0); hu0 = rocm_integer_contract::signedDot4(a01.w, wu4[3], hu0);
                                                hg1 = rocm_integer_contract::signedDot4(a11.w, wg4[3], hg1); hu1 = rocm_integer_contract::signedDot4(a11.w, wu4[3], hu1);
                                                accG[r0]     = fmaf(ms01.x * g_mn, static_cast<float>(hg0), accG[r0]);
                                                accU[r0]     = fmaf(ms01.x * u_mn, static_cast<float>(hu0), accU[r0]);
                                                accG[r0 + 1] = fmaf(ms01.y * g_mn, static_cast<float>(hg1), accG[r0 + 1]);
                                                accU[r0 + 1] = fmaf(ms01.y * u_mn, static_cast<float>(hu1), accU[r0 + 1]);
                                            }
                                        });
                                    }
                                }
                                else if constexpr (GateUpCB == 19)
                                {
                                    // Q8_0 0-spill half-overlapped 2-row pair interleaved Joint Gate+Up:
                                    // Pins wg0..7+g_sc (9 VGPRs) and issues next-k Gate slc fetch BEFORE the 16-row
                                    // Joint v_dot4 loop (hiding Gate HBM2 latency behind 256 v_dot4s!), then fetches Up!
                                    float g_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(gcur.sc_mn & 0xFFFFu)));
                                    std::int32_t wg0 = static_cast<std::int32_t>(gcur.p0.x);
                                    std::int32_t wg1 = static_cast<std::int32_t>(gcur.p0.y);
                                    std::int32_t wg2 = static_cast<std::int32_t>(gcur.p0.z);
                                    std::int32_t wg3 = static_cast<std::int32_t>(gcur.p0.w);
                                    std::int32_t wg4 = static_cast<std::int32_t>(gcur.p1.x);
                                    std::int32_t wg5 = static_cast<std::int32_t>(gcur.p1.y);
                                    std::int32_t wg6 = static_cast<std::int32_t>(gcur.p1.z);
                                    std::int32_t wg7 = static_cast<std::int32_t>(gcur.p1.w);
#if defined(__HIP_DEVICE_COMPILE__)
                                    __asm__ volatile("" : "+v"(wg0), "+v"(wg1), "+v"(wg2), "+v"(wg3),
                                                          "+v"(wg4), "+v"(wg5), "+v"(wg6), "+v"(wg7), "+v"(g_sc));
#endif
                                    fetchFastWeightBlockPtrsU32<19, true, true, false, true>(wgp, wgs, nullptr, 0u, lin, next_b, uN, gcur);
                                    const float u_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(ucur.sc_mn & 0xFFFFu)));
                                    const std::int32_t wu0 = static_cast<std::int32_t>(ucur.p0.x);
                                    const std::int32_t wu1 = static_cast<std::int32_t>(ucur.p0.y);
                                    const std::int32_t wu2 = static_cast<std::int32_t>(ucur.p0.z);
                                    const std::int32_t wu3 = static_cast<std::int32_t>(ucur.p0.w);
                                    const std::int32_t wu4 = static_cast<std::int32_t>(ucur.p1.x);
                                    const std::int32_t wu5 = static_cast<std::int32_t>(ucur.p1.y);
                                    const std::int32_t wu6 = static_cast<std::int32_t>(ucur.p1.z);
                                    const std::int32_t wu7 = static_cast<std::int32_t>(ucur.p1.w);
                                    int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                    __asm__("" : "+s"(r_lim));
#endif
                                    staticFor<kMoETM / 2>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                            const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                            int32_t dg0 = rocm_integer_contract::signedDot4(a00.x, wg0, 0);
                                            int32_t du0 = rocm_integer_contract::signedDot4(a00.x, wu0, 0);
                                            int32_t dg1 = rocm_integer_contract::signedDot4(a10.x, wg0, 0);
                                            int32_t du1 = rocm_integer_contract::signedDot4(a10.x, wu0, 0);
                                            dg0 = rocm_integer_contract::signedDot4(a00.y, wg1, dg0); du0 = rocm_integer_contract::signedDot4(a00.y, wu1, du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.y, wg1, dg1); du1 = rocm_integer_contract::signedDot4(a10.y, wu1, du1);
                                            dg0 = rocm_integer_contract::signedDot4(a00.z, wg2, dg0); du0 = rocm_integer_contract::signedDot4(a00.z, wu2, du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.z, wg2, dg1); du1 = rocm_integer_contract::signedDot4(a10.z, wu2, du1);
                                            dg0 = rocm_integer_contract::signedDot4(a00.w, wg3, dg0); du0 = rocm_integer_contract::signedDot4(a00.w, wu3, du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.w, wg3, dg1); du1 = rocm_integer_contract::signedDot4(a10.w, wu3, du1);
                                            const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                            const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                            dg0 = rocm_integer_contract::signedDot4(a01.x, wg4, dg0); du0 = rocm_integer_contract::signedDot4(a01.x, wu4, du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.x, wg4, dg1); du1 = rocm_integer_contract::signedDot4(a11.x, wu4, du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.y, wg5, dg0); du0 = rocm_integer_contract::signedDot4(a01.y, wu5, du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.y, wg5, dg1); du1 = rocm_integer_contract::signedDot4(a11.y, wu5, du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.z, wg6, dg0); du0 = rocm_integer_contract::signedDot4(a01.z, wu6, du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.z, wg6, dg1); du1 = rocm_integer_contract::signedDot4(a11.z, wu6, du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.w, wg7, dg0); du0 = rocm_integer_contract::signedDot4(a01.w, wu7, du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.w, wg7, dg1); du1 = rocm_integer_contract::signedDot4(a11.w, wu7, du1);
                                            const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                            accG[r0]     = fmaf(ms01.x * g_sc, static_cast<float>(dg0), accG[r0]);
                                            accU[r0]     = fmaf(ms01.x * u_sc, static_cast<float>(du0), accU[r0]);
                                            accG[r0 + 1] = fmaf(ms01.y * g_sc, static_cast<float>(dg1), accG[r0 + 1]);
                                            accU[r0 + 1] = fmaf(ms01.y * u_sc, static_cast<float>(du1), accU[r0 + 1]);
                                        }
                                    });
#if defined(__HIP_DEVICE_COMPILE__)
                                    __builtin_amdgcn_sched_barrier(0);
#endif
                                    fetchFastWeightBlockPtrsU32<19, true, true, false, true>(wup, wus, nullptr, 0u, lin, next_b, uN, ucur);
                                }
                                else if constexpr (((GateUpCB == 12 || GateUpCB == 15) && CodedZeroPhase) || GateUpCB == 4)
                                {
                                    // IQ3_XXS / IQ2_XXS / IQ4_NL hot C1 path: 2-row pair interleaved Joint Gate+Up + immediate pre-dot fetch!
                                    int32_t wg[8], wu[8];
                                    float g_sc = 0.0f, g_mn = 0.0f, u_sc = 0.0f, u_mn = 0.0f;
                                    unpackFastWeightBlock<GateUpCB, true, CodedZeroPhase, (GateUpCB == 12), false, (GateUpCB == 15), CodedZeroPhase>(
                                        gcur, wg, g_sc, g_mn, wgm, eff_g_lay, cur_lin, static_cast<std::uint32_t>(b), uN, CodedZeroPhase, g_sb_word,
                                        (GateUpCB == 12) ? smem.moe.sym.sIq3Grid : nullptr, nullptr, (GateUpCB == 15) ? smem.moe.sym.sIq2xxsGrid : nullptr, gd, gdmin);
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wgp, wgs, wgm, eff_g_lay, lin, next_b, uN, gcur);
                                    unpackFastWeightBlock<GateUpCB, true, CodedZeroPhase, (GateUpCB == 12), false, (GateUpCB == 15), CodedZeroPhase>(
                                        ucur, wu, u_sc, u_mn, wum, eff_u_lay, cur_lin, static_cast<std::uint32_t>(b), uN, CodedZeroPhase, u_sb_word,
                                        (GateUpCB == 12) ? smem.moe.sym.sIq3Grid : nullptr, nullptr, (GateUpCB == 15) ? smem.moe.sym.sIq2xxsGrid : nullptr, ud, udmin);
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wup, wus, wum, eff_u_lay, lin, next_b, uN, ucur);
                                    int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                    __asm__("" : "+s"(r_lim));
#endif
                                    staticFor<kMoETM / 2>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                            const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                            int32_t dg0 = rocm_integer_contract::signedDot4(a00.x, wg[0], 0);
                                            int32_t du0 = rocm_integer_contract::signedDot4(a00.x, wu[0], 0);
                                            int32_t dg1 = rocm_integer_contract::signedDot4(a10.x, wg[0], 0);
                                            int32_t du1 = rocm_integer_contract::signedDot4(a10.x, wu[0], 0);
                                            dg0 = rocm_integer_contract::signedDot4(a00.y, wg[1], dg0); du0 = rocm_integer_contract::signedDot4(a00.y, wu[1], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.y, wg[1], dg1); du1 = rocm_integer_contract::signedDot4(a10.y, wu[1], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a00.z, wg[2], dg0); du0 = rocm_integer_contract::signedDot4(a00.z, wu[2], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.z, wg[2], dg1); du1 = rocm_integer_contract::signedDot4(a10.z, wu[2], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a00.w, wg[3], dg0); du0 = rocm_integer_contract::signedDot4(a00.w, wu[3], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.w, wg[3], dg1); du1 = rocm_integer_contract::signedDot4(a10.w, wu[3], du1);
                                            const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                            const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                            dg0 = rocm_integer_contract::signedDot4(a01.x, wg[4], dg0); du0 = rocm_integer_contract::signedDot4(a01.x, wu[4], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.x, wg[4], dg1); du1 = rocm_integer_contract::signedDot4(a11.x, wu[4], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.y, wg[5], dg0); du0 = rocm_integer_contract::signedDot4(a01.y, wu[5], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.y, wg[5], dg1); du1 = rocm_integer_contract::signedDot4(a11.y, wu[5], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.z, wg[6], dg0); du0 = rocm_integer_contract::signedDot4(a01.z, wu[6], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.z, wg[6], dg1); du1 = rocm_integer_contract::signedDot4(a11.z, wu[6], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.w, wg[7], dg0); du0 = rocm_integer_contract::signedDot4(a01.w, wu[7], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.w, wg[7], dg1); du1 = rocm_integer_contract::signedDot4(a11.w, wu[7], du1);
                                            const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                            accG[r0]     = fmaf(ms01.x * g_sc, static_cast<float>(dg0), accG[r0]);
                                            accU[r0]     = fmaf(ms01.x * u_sc, static_cast<float>(du0), accU[r0]);
                                            accG[r0 + 1] = fmaf(ms01.y * g_sc, static_cast<float>(dg1), accG[r0 + 1]);
                                            accU[r0 + 1] = fmaf(ms01.y * u_sc, static_cast<float>(du1), accU[r0 + 1]);
                                        }
                                    });
                                }
                                else if constexpr (GateUpCB == 12)
                                {
                                    // Cold non-0x80 IQ3_XXS layout: low-VGPR Split Gate-then-Up guarantees 0B spills in ShardIQa!
                                    {
                                        int32_t w[8];
                                        float wf_sc = 0.0f, wf_mn = 0.0f;
                                        unpackFastWeightBlock<GateUpCB, true, true, true, false, false, false>(
                                            gcur, w, wf_sc, wf_mn, wgm, eff_g_lay, cur_lin, static_cast<std::uint32_t>(b), uN, true, g_sb_word,
                                            smem.moe.sym.sIq3Grid);
                                        if (g_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + g_phase) & 7u) == 0u))
                                            g_sb_word = loadFastSuperblockWord<GateUpCB, false>(wgm, (g_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                        staticFor<kMoETM>([&](auto R) {
                                            constexpr int r = R.value;
                                            if (r < rows)
                                            {
                                                const int4 a0 = smem.moe.sA[wave][kb].a[r][0];
                                                int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                                                d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
                                                d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
                                                d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
                                                const int4 a1 = smem.moe.sA[wave][kb].a[r][1];
                                                d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
                                                d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
                                                d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
                                                d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
                                                accG[r] = fmaf(smem.moe.sym.sScale[wave][kb][r] * wf_sc, static_cast<float>(d), accG[r]);
                                            }
                                        });
                                        fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wgp, wgs, wgm, eff_g_lay, lin, next_b, uN, gcur);
                                    }
                                    {
                                        int32_t w[8];
                                        float wf_sc = 0.0f, wf_mn = 0.0f;
                                        unpackFastWeightBlock<GateUpCB, true, true, true, false, false, false>(
                                            ucur, w, wf_sc, wf_mn, wum, eff_u_lay, cur_lin, static_cast<std::uint32_t>(b), uN, true, u_sb_word,
                                            smem.moe.sym.sIq3Grid);
                                        if (u_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + u_phase) & 7u) == 0u))
                                            u_sb_word = loadFastSuperblockWord<GateUpCB, false>(wum, (u_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                        staticFor<kMoETM>([&](auto R) {
                                            constexpr int r = R.value;
                                            if (r < rows)
                                            {
                                                const int4 a0 = smem.moe.sA[wave][kb].a[r][0];
                                                int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                                                d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
                                                d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
                                                d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
                                                const int4 a1 = smem.moe.sA[wave][kb].a[r][1];
                                                d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
                                                d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
                                                d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
                                                d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
                                                accU[r] = fmaf(smem.moe.sym.sScale[wave][kb][r] * wf_sc, static_cast<float>(d), accU[r]);
                                            }
                                        });
                                        fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wup, wus, wum, eff_u_lay, lin, next_b, uN, ucur);
                                    }
                                }
                                else if constexpr ((GateUpCB == 5 || GateUpCB == 7 || GateUpCB == 24) && CodedZeroPhase)
                                {
                                    // Q4_K / Q5_K / IQ4_XS hot C1 path (0x80):
                                    //   - 1-K-block-ahead prefetch of BOTH payload (p0[, qh]) AND scale codes (sc_mn)!
                                    //   - On GFX9 Q4_K / Q5_K, pack FP16-quantized (g_sc, g_mn) and (u_sc, u_mn) into two
                                    //     32-bit half2 VGPRs (v_fma_mix_f32), freeing 2 VGPRs so next-kb sc_mn
                                    //     prefetches fit in <=84 VGPRs (0B spills) with ZERO VMEM waits in r0=0..14!
                                    //   - 2-row pair interleaved Joint Gate+Up via 128-bit ds_read_b128 (int4, 2x fewer LDS ops!).
                                    int32_t wg[8], wu[8];
                                    float g_sc = 0.0f, g_mn = 0.0f, u_sc = 0.0f, u_mn = 0.0f;
                                    std::uint32_t g_sm_pk = 0u, u_sm_pk = 0u;
                                    if constexpr (GateUpCB == 5 || GateUpCB == 7)
                                    {
                                        const std::uint32_t sh = (cur_lin & 1u) << 2u;
                                        const std::uint32_t gc = (gcur.sc_mn >> sh) & 0xFFFu;
                                        const std::uint32_t uc = (ucur.sc_mn >> sh) & 0xFFFu;
                                        const std::uint32_t next_soff = lin + (lin >> 1u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                        g_sm_pk = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(gd * static_cast<float>(gc & 63u))))
                                                | (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn((-gdmin) * static_cast<float>((gc >> 6u) & 63u)))) << 16u);
                                        u_sm_pk = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(ud * static_cast<float>(uc & 63u))))
                                                | (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn((-udmin) * static_cast<float>((uc >> 6u) & 63u)))) << 16u);
                                        // 1-op GFX9 canonicalization: maps (-0.0h, -0.0h) -> (+0.0h, +0.0h), bit-exact to __fadd_rn(..., 0.0f)!
                                        __asm__("v_pk_add_f16 %0, %0, 0\n\t"
                                                "v_pk_add_f16 %1, %1, 0"
                                                : "+v"(g_sm_pk), "+v"(u_sm_pk));
#else
                                        g_sc = __fadd_rn(__half2float(__float2half_rn(gd * static_cast<float>(gc & 63u))), 0.0f);
                                        g_mn = __fadd_rn(__half2float(__float2half_rn((-gdmin) * static_cast<float>((gc >> 6u) & 63u))), 0.0f);
                                        u_sc = __fadd_rn(__half2float(__float2half_rn(ud * static_cast<float>(uc & 63u))), 0.0f);
                                        u_mn = __fadd_rn(__half2float(__float2half_rn((-udmin) * static_cast<float>((uc >> 6u) & 63u))), 0.0f);
#endif
                                        if constexpr (GateUpCB == 7)
                                        {
                                            auto unpackQ5DU = [](const uint4 &p0, std::uint32_t qh, int32_t w[8]) __attribute__((always_inline)) {
                                                const std::uint32_t r[4] = {p0.x, p0.y, p0.z, p0.w};
                                                #pragma unroll
                                                for (int g = 0; g < 4; ++g)
                                                {
                                                    const std::uint32_t lo = r[g] & 0x0F0F0F0Fu;
                                                    const std::uint32_t hi = (r[g] >> 4u) & 0x0F0F0F0Fu;
                                                    const std::uint32_t h_lo = (qh >> (g * 4)) & 0xFu;
                                                    const std::uint32_t h_hi = (qh >> (g * 4 + 16)) & 0xFu;
#if defined(__GFX9__)
                                                    std::uint32_t m_lo, m_hi;
                                                    __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_lo) : "s"(0x00204081u), "v"(h_lo));
                                                    __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_hi) : "s"(0x00204081u), "v"(h_hi));
                                                    w[g]     = static_cast<int32_t>(lo | ((m_lo & 0x01010101u) << 4u));
                                                    w[g + 4] = static_cast<int32_t>(hi | ((m_hi & 0x01010101u) << 4u));
#else
                                                    w[g]     = static_cast<int32_t>(lo | ((h_lo * 0x02040810u) & 0x10101010u));
                                                    w[g + 4] = static_cast<int32_t>(hi | ((h_hi * 0x02040810u) & 0x10101010u));
#endif
                                                }
                                            };
                                            unpackQ5DU(gcur.p0, gcur.qh, wg);
                                            unpackQ5DU(ucur.p0, ucur.qh, wu);
                                            const std::uint32_t next_off = (lin << 4u) + (lin << 2u);
                                            const auto gpv = makeMoESlcBufferView(wgp);
                                            const auto upv = makeMoESlcBufferView(wup);
                                            gcur.p0 = slcBufLoadU4(gpv, next_off);
                                            ucur.p0 = slcBufLoadU4(upv, next_off);
                                        }
                                        else
                                        {
                                            wg[0] = static_cast<int32_t>(gcur.p0.x & 0x0F0F0F0Fu);
                                            wg[1] = static_cast<int32_t>(gcur.p0.y & 0x0F0F0F0Fu);
                                            wg[2] = static_cast<int32_t>(gcur.p0.z & 0x0F0F0F0Fu);
                                            wg[3] = static_cast<int32_t>(gcur.p0.w & 0x0F0F0F0Fu);
                                            wg[4] = static_cast<int32_t>((gcur.p0.x >> 4) & 0x0F0F0F0Fu);
                                            wg[5] = static_cast<int32_t>((gcur.p0.y >> 4) & 0x0F0F0F0Fu);
                                            wg[6] = static_cast<int32_t>((gcur.p0.z >> 4) & 0x0F0F0F0Fu);
                                            wg[7] = static_cast<int32_t>((gcur.p0.w >> 4) & 0x0F0F0F0Fu);
                                            wu[0] = static_cast<int32_t>(ucur.p0.x & 0x0F0F0F0Fu);
                                            wu[1] = static_cast<int32_t>(ucur.p0.y & 0x0F0F0F0Fu);
                                            wu[2] = static_cast<int32_t>(ucur.p0.z & 0x0F0F0F0Fu);
                                            wu[3] = static_cast<int32_t>(ucur.p0.w & 0x0F0F0F0Fu);
                                            wu[4] = static_cast<int32_t>((ucur.p0.x >> 4) & 0x0F0F0F0Fu);
                                            wu[5] = static_cast<int32_t>((ucur.p0.y >> 4) & 0x0F0F0F0Fu);
                                            wu[6] = static_cast<int32_t>((ucur.p0.z >> 4) & 0x0F0F0F0Fu);
                                            wu[7] = static_cast<int32_t>((ucur.p0.w >> 4) & 0x0F0F0F0Fu);
                                            gcur.p0 = loadSAddrU4NT(wgp, lin * 16u);
                                            ucur.p0 = loadSAddrU4NT(wup, lin * 16u);
                                            gcur.sc_mn = static_cast<std::uint32_t>(loadSAddrU16Unaligned(wgs, next_soff));
                                            ucur.sc_mn = static_cast<std::uint32_t>(loadSAddrU16Unaligned(wus, next_soff));
                                        }
                                    }
                                    else
                                    {
                                        const std::uint32_t soff = ((cur_lin << 1u) + cur_lin) >> 2u;
                                        gcur.sc_mn = static_cast<std::uint32_t>(loadSAddrU16Unaligned(wgs, soff));
                                        ucur.sc_mn = static_cast<std::uint32_t>(loadSAddrU16Unaligned(wus, soff));
                                        unpackFastWeightBlock<GateUpCB, true, true, false, false, false, true>(
                                            gcur, wg, g_sc, g_mn, wgm, static_cast<std::uint8_t>(0x80u), cur_lin, static_cast<std::uint32_t>(b), uN, true, g_sb_word,
                                            nullptr, nullptr, nullptr, gd, gdmin);
                                        gcur.p0 = loadSAddrU4NT(wgp, lin * 16u);
                                        unpackFastWeightBlock<GateUpCB, true, true, false, false, false, true>(
                                            ucur, wu, u_sc, u_mn, wum, static_cast<std::uint8_t>(0x80u), cur_lin, static_cast<std::uint32_t>(b), uN, true, u_sb_word,
                                            nullptr, nullptr, nullptr, ud, udmin);
                                        ucur.p0 = loadSAddrU4NT(wup, lin * 16u);
                                    }
                                    int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                    __asm__("" : "+s"(r_lim));
#endif
                                    staticFor<kMoETM / 2>([&](auto P) {
                                        constexpr int r0 = P.value * 2;
                                        if (r_lim > r0)
                                        {
                                            const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                            const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                            int32_t dg0 = rocm_integer_contract::signedDot4(a00.x, wg[0], 0);
                                            int32_t du0 = rocm_integer_contract::signedDot4(a00.x, wu[0], 0);
                                            int32_t dg1 = rocm_integer_contract::signedDot4(a10.x, wg[0], 0);
                                            int32_t du1 = rocm_integer_contract::signedDot4(a10.x, wu[0], 0);
                                            dg0 = rocm_integer_contract::signedDot4(a00.y, wg[1], dg0); du0 = rocm_integer_contract::signedDot4(a00.y, wu[1], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.y, wg[1], dg1); du1 = rocm_integer_contract::signedDot4(a10.y, wu[1], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a00.z, wg[2], dg0); du0 = rocm_integer_contract::signedDot4(a00.z, wu[2], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.z, wg[2], dg1); du1 = rocm_integer_contract::signedDot4(a10.z, wu[2], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a00.w, wg[3], dg0); du0 = rocm_integer_contract::signedDot4(a00.w, wu[3], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a10.w, wg[3], dg1); du1 = rocm_integer_contract::signedDot4(a10.w, wu[3], du1);
                                            const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                            const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                            dg0 = rocm_integer_contract::signedDot4(a01.x, wg[4], dg0); du0 = rocm_integer_contract::signedDot4(a01.x, wu[4], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.x, wg[4], dg1); du1 = rocm_integer_contract::signedDot4(a11.x, wu[4], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.y, wg[5], dg0); du0 = rocm_integer_contract::signedDot4(a01.y, wu[5], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.y, wg[5], dg1); du1 = rocm_integer_contract::signedDot4(a11.y, wu[5], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.z, wg[6], dg0); du0 = rocm_integer_contract::signedDot4(a01.z, wu[6], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.z, wg[6], dg1); du1 = rocm_integer_contract::signedDot4(a11.z, wu[6], du1);
                                            dg0 = rocm_integer_contract::signedDot4(a01.w, wg[7], dg0); du0 = rocm_integer_contract::signedDot4(a01.w, wu[7], du0);
                                            dg1 = rocm_integer_contract::signedDot4(a11.w, wg[7], dg1); du1 = rocm_integer_contract::signedDot4(a11.w, wu[7], du1);
                                            if constexpr (kFastIsAsym<GateUpCB>)
                                            {
                                                const float4 mt01 = *reinterpret_cast<const float4 *>(&smem.moe.sMeta[wave][kb][r0]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                                if constexpr (GateUpCB == 5 || GateUpCB == 7)
                                                {
                                                    // Exact bit-identical GFX9 v_fma_mix_f32 directly on packed half2 (g_sm_pk/u_sm_pk):
                                                    // hi16*mt_y = fma(hi16, mt_y, -0.0f), then fma(lo16, float(d), hi16*mt_y).
                                                    auto mixScaleMin = [](std::uint32_t pk, float d_f, float mt_y) __attribute__((always_inline)) -> float {
                                                        float t;
                                                        __asm__("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t"
                                                                "v_fma_mix_f32 %0, %1, %3, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]"
                                                                : "=&v"(t)
                                                                : "v"(pk), "v"(mt_y), "v"(d_f));
                                                        return t;
                                                    };
                                                    accG[r0]     = fmaf(mt01.x, mixScaleMin(g_sm_pk, static_cast<float>(dg0), mt01.y), accG[r0]);
                                                    accU[r0]     = fmaf(mt01.x, mixScaleMin(u_sm_pk, static_cast<float>(du0), mt01.y), accU[r0]);
                                                    accG[r0 + 1] = fmaf(mt01.z, mixScaleMin(g_sm_pk, static_cast<float>(dg1), mt01.w), accG[r0 + 1]);
                                                    accU[r0 + 1] = fmaf(mt01.z, mixScaleMin(u_sm_pk, static_cast<float>(du1), mt01.w), accU[r0 + 1]);
                                                }
                                                else
#endif
                                                {
                                                    accG[r0]     = fmaf(mt01.x, fmaf(g_sc, static_cast<float>(dg0), g_mn * mt01.y), accG[r0]);
                                                    accU[r0]     = fmaf(mt01.x, fmaf(u_sc, static_cast<float>(du0), u_mn * mt01.y), accU[r0]);
                                                    accG[r0 + 1] = fmaf(mt01.z, fmaf(g_sc, static_cast<float>(dg1), g_mn * mt01.w), accG[r0 + 1]);
                                                    accU[r0 + 1] = fmaf(mt01.z, fmaf(u_sc, static_cast<float>(du1), u_mn * mt01.w), accU[r0 + 1]);
                                                }
                                            }
                                            else
                                            {
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                                accG[r0]     = fmaf(ms01.x * g_sc, static_cast<float>(dg0), accG[r0]);
                                                accU[r0]     = fmaf(ms01.x * u_sc, static_cast<float>(du0), accU[r0]);
                                                accG[r0 + 1] = fmaf(ms01.y * g_sc, static_cast<float>(dg1), accG[r0 + 1]);
                                                accU[r0 + 1] = fmaf(ms01.y * u_sc, static_cast<float>(du1), accU[r0 + 1]);
                                            }
                                        }
                                    });
                                    if constexpr (GateUpCB == 7)
                                    {
                                        // Load next-kb Q5_K qh (same L1D line as prefetched p0) & sc_mn after wg/wu die (-4 VGPRs -> 0B spills!).
                                        const std::uint32_t next_off = (lin << 4u) + (lin << 2u);
                                        const std::uint32_t next_soff = lin + (lin >> 1u);
                                        gcur.qh = slcBufLoadU32(makeMoESlcBufferView(wgp), next_off + 16u);
                                        ucur.qh = slcBufLoadU32(makeMoESlcBufferView(wup), next_off + 16u);
                                        gcur.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makeMoESlcBufferView(wgs), next_soff));
                                        ucur.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makeMoESlcBufferView(wus), next_soff));
                                    }
                                }
                                else
                                {
                                    // Cold non-0x80 Q4_K / IQ4_XS / IQ2_XXS DualGU codebooks: 1-row Joint Gate+Up (0B spills!).
                                    int32_t wg[8], wu[8];
                                    float g_sc = 0.0f, g_mn = 0.0f, u_sc = 0.0f, u_mn = 0.0f;
                                    unpackFastWeightBlock<GateUpCB, true, true, false, false, (GateUpCB == 15), CodedZeroPhase>(
                                        gcur, wg, g_sc, g_mn, wgm, eff_g_lay, cur_lin, static_cast<std::uint32_t>(b), uN, true, g_sb_word,
                                        nullptr, iq2s_grid, iq2_lds_ptr, gd, gdmin);
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wgp, wgs, wgm, eff_g_lay, lin, next_b, uN, gcur);
                                    unpackFastWeightBlock<GateUpCB, true, true, false, false, (GateUpCB == 15), CodedZeroPhase>(
                                        ucur, wu, u_sc, u_mn, wum, eff_u_lay, cur_lin, static_cast<std::uint32_t>(b), uN, true, u_sb_word,
                                        nullptr, iq2s_grid, iq2_lds_ptr, ud, udmin);
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, true, false, true>(wup, wus, wum, eff_u_lay, lin, next_b, uN, ucur);
                                    if constexpr (!CodedZeroPhase)
                                    {
                                        if (g_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + g_phase) & 7u) == 0u))
                                            g_sb_word = loadFastSuperblockWord<GateUpCB, false>(wgm, (g_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                        if (u_coded && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + u_phase) & 7u) == 0u))
                                            u_sb_word = loadFastSuperblockWord<GateUpCB, false>(wum, (u_sb0 + 1u) * uN + static_cast<std::uint32_t>(ch * 64 + (freshTid() & 63)));
                                    }
                                    staticFor<kMoETM>([&](auto R) {
                                        if (rows > R.value)
                                        {
                                            const int4 a0 = smem.moe.sA[wave][kb].a[R.value][0];
                                            int32_t dg = rocm_integer_contract::signedDot4(a0.x, wg[0], 0);
                                            int32_t du = rocm_integer_contract::signedDot4(a0.x, wu[0], 0);
                                            dg = rocm_integer_contract::signedDot4(a0.y, wg[1], dg);
                                            du = rocm_integer_contract::signedDot4(a0.y, wu[1], du);
                                            dg = rocm_integer_contract::signedDot4(a0.z, wg[2], dg);
                                            du = rocm_integer_contract::signedDot4(a0.z, wu[2], du);
                                            dg = rocm_integer_contract::signedDot4(a0.w, wg[3], dg);
                                            du = rocm_integer_contract::signedDot4(a0.w, wu[3], du);
                                            const int4 a1 = smem.moe.sA[wave][kb].a[R.value][1];
                                            dg = rocm_integer_contract::signedDot4(a1.x, wg[4], dg);
                                            du = rocm_integer_contract::signedDot4(a1.x, wu[4], du);
                                            dg = rocm_integer_contract::signedDot4(a1.y, wg[5], dg);
                                            du = rocm_integer_contract::signedDot4(a1.y, wu[5], du);
                                            dg = rocm_integer_contract::signedDot4(a1.z, wg[6], dg);
                                            du = rocm_integer_contract::signedDot4(a1.z, wu[6], du);
                                            dg = rocm_integer_contract::signedDot4(a1.w, wg[7], dg);
                                            du = rocm_integer_contract::signedDot4(a1.w, wu[7], du);
                                            if constexpr (kFastIsAsym<GateUpCB>)
                                            {
                                                const float2 mt = smem.moe.sMeta[wave][kb][R.value];
                                                accG[R.value] = fmaf(mt.x, fmaf(g_sc, static_cast<float>(dg), g_mn * mt.y), accG[R.value]);
                                                accU[R.value] = fmaf(mt.x, fmaf(u_sc, static_cast<float>(du), u_mn * mt.y), accU[R.value]);
                                            }
                                            else
                                            {
                                                const float ms = smem.moe.sym.sScale[wave][kb][R.value];
                                                accG[R.value] = fmaf(ms * g_sc, static_cast<float>(dg), accG[R.value]);
                                                accU[R.value] = fmaf(ms * u_sc, static_cast<float>(du), accU[R.value]);
                                            }
                                        }
                                    });
                                }
                            }
                        }
                    };
                    if constexpr (kFastIsSBCodedCapable<GateUpCB>)
                    {
                        if (__builtin_expect(wg_lay == 0x80u && wu_lay == 0x80u, 1))
                            runDualGU.template operator()<true>();
                        else
                            runDualGU.template operator()<false>();
                    }
                    else
                    {
                        runDualGU.template operator()<false>();
                    }

                    // Rolled SwiGLU + Q8_0 + A_sum epilogue via wave sA with 1-cycle ds_swizzle pack.
                    // Anchor max_slots & b2 so LLVM LICM cannot hoist act_q8/sc/sm out of the while-loop (+6 free SGPRs!).
                    const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
                    std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                    auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                    __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
                    const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                    const std::size_t q8_bytes = align64(max_slots * N);
                    const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                    auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                    auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                    auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                    constexpr int kEpiGrpRows = kUseIq2sLDS ? 4 : 8;
                    constexpr int kEpiGroups = kMoETM / kEpiGrpRows;
                    auto *sGU = reinterpret_cast<float (*)[kEpiGrpRows][64]>(
                        kUseIq2sLDS ? static_cast<void *>(smem.moe_iq2s.sA[wave]) : static_cast<void *>(smem.moe.sA[wave]));
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int nc = ch * 2 + half;
                    const int ecol = nc * 32 + l32;
                    #pragma unroll 1
                    for (int grp = 0; grp < kEpiGroups; ++grp)
                    {
                        const int rbase = grp * kEpiGrpRows;
                        if (rbase >= rows) break;
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        if constexpr (kEpiGrpRows == 8)
                        {
                            if (grp == 0)
                            {
                                staticFor<8>([&](auto R) {
                                    if (R.value < rows)
                                    {
                                        sGU[0][R.value][el] = accG[R.value];
                                        sGU[1][R.value][el] = accU[R.value];
                                    }
                                });
                            }
                            else
                            {
                                staticFor<8>([&](auto R) {
                                    if (8 + R.value < rows)
                                    {
                                        sGU[0][R.value][el] = accG[8 + R.value];
                                        sGU[1][R.value][el] = accU[8 + R.value];
                                    }
                                });
                            }
                        }
                        else
                        {
                            staticFor<4>([&](auto G) {
                                if (grp == G.value)
                                {
                                    staticFor<4>([&](auto R) {
                                        constexpr int ri = G.value * 4 + R.value;
                                        if (ri < rows)
                                        {
                                            sGU[0][R.value][el] = accG[ri];
                                            sGU[1][R.value][el] = accU[ri];
                                        }
                                    });
                                }
                            });
                        }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const int glim = min(kEpiGrpRows, rows - rbase);
                        #pragma unroll 1
                        for (int r = 0; r < glim; ++r)
                        {
                            const float g = sGU[0][r][el];
                            const float u = sGU[1][r][el];
                            const float val = (g / (1.0f + __expf(-g))) * u;
                            float amax = fabsf(val);
                            amax = fmaxf(amax, fastXorF32<16>(amax));
                            amax = fmaxf(amax, fastXorF32<8>(amax));
                            amax = fmaxf(amax, fastXorF32<4>(amax));
                            amax = fmaxf(amax, fastXorF32<2>(amax));
                            amax = fmaxf(amax, fastXorF32<1>(amax));
                            const float sc = fastCanonicalQ8Scale(amax);
                            const float inv_s = exactNormalRcp(sc);
                            const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                            std::int32_t s = static_cast<std::int32_t>(q);
                            s += fastXorI32<16>(s);
                            s += fastXorI32<8>(s);
                            s += fastXorI32<4>(s);
                            s += fastXorI32<2>(s);
                            s += fastXorI32<1>(s);
                            const std::size_t slot = static_cast<std::size_t>(off + frow + rbase + r);
                            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                            const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                            const std::uint32_t b2b = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                            const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                            if ((l32 & 3) == 0)
                                *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = b0 | (b1 << 8) | (b2b << 16) | (b3 << 24);
                            if (l32 == 0)
                            {
                                const std::size_t blk = slot * bpr_n + nc;
                                act_sc[blk] = sc;
                                act_sm[blk] = s;
                            }
                        }
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
                else
                {
                    const int tail_nc = __builtin_amdgcn_readfirstlane(n_dual * 2);
                    const bool is_up = (lane >= 32);
                    const int col = n_dual * 64 + (lane & 31);
                    if (gdesc.codebook_id != GateUpCB || udesc.codebook_id != GateUpCB) __builtin_trap();
                    const uint8_t *g_wp = readfirstlanePtr(gdesc.payload);
                    const uint16_t *g_ws = readfirstlanePtr(static_cast<const uint16_t *>(gdesc.scales));
                    const uint16_t *g_wm = readfirstlanePtr(static_cast<const uint16_t *>(gdesc.mins));
                    const std::uint8_t g_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gdesc.metadata_layout));
                    const uint8_t *u_wp = readfirstlanePtr(udesc.payload);
                    const uint16_t *u_ws = readfirstlanePtr(static_cast<const uint16_t *>(udesc.scales));
                    const uint16_t *u_wm = readfirstlanePtr(static_cast<const uint16_t *>(udesc.mins));
                    const std::uint8_t u_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(udesc.metadata_layout));

                    float acc[kMoETM];
                    staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    // Wave-uniform saddr base + uint32 delta when Gate and Up live within 1.75 GB (eliminates 64-bit vaddr on ch=2 tail!).
                    const auto g_wp_u = reinterpret_cast<std::uintptr_t>(g_wp);
                    const auto u_wp_u = reinterpret_cast<std::uintptr_t>(u_wp);
                    const auto g_ws_u = reinterpret_cast<std::uintptr_t>(g_ws);
                    const auto u_ws_u = reinterpret_cast<std::uintptr_t>(u_ws);
                    const auto g_wm_u = reinterpret_cast<std::uintptr_t>(g_wm);
                    const auto u_wm_u = reinterpret_cast<std::uintptr_t>(u_wm);
                    const std::uintptr_t p_lo = (g_wp_u <= u_wp_u) ? g_wp_u : u_wp_u;
                    const std::uintptr_t p_hi = (g_wp_u <= u_wp_u) ? u_wp_u : g_wp_u;
                    const std::uintptr_t s_lo = (g_ws_u <= u_ws_u) ? g_ws_u : u_ws_u;
                    const std::uintptr_t s_hi = (g_ws_u <= u_ws_u) ? u_ws_u : g_ws_u;
                    const std::uintptr_t m_lo = (g_wm_u <= u_wm_u) ? g_wm_u : u_wm_u;
                    const std::uintptr_t m_hi = (g_wm_u <= u_wm_u) ? u_wm_u : g_wm_u;
                    const bool tail_use_saddr =
                        ((p_hi - p_lo) <= 0x70000000ULL) &&
                        ((s_hi - s_lo) <= 0x70000000ULL) &&
                        ((m_hi - m_lo) <= 0x70000000ULL);
                    const uint8_t *base_wp = readfirstlanePtr(reinterpret_cast<const uint8_t *>(p_lo));
                    const uint16_t *base_ws = readfirstlanePtr(reinterpret_cast<const uint16_t *>(s_lo));
                    const uint16_t *base_wm = readfirstlanePtr(reinterpret_cast<const uint16_t *>(m_lo));
                    const std::uint32_t p_delta_g = tail_use_saddr ? static_cast<std::uint32_t>(g_wp_u - p_lo) : 0u;
                    const std::uint32_t p_delta_u = tail_use_saddr ? static_cast<std::uint32_t>(u_wp_u - p_lo) : 0u;
                    const std::uint32_t s_delta_g = tail_use_saddr ? static_cast<std::uint32_t>(g_ws_u - s_lo) : 0u;
                    const std::uint32_t s_delta_u = tail_use_saddr ? static_cast<std::uint32_t>(u_ws_u - s_lo) : 0u;
                    const std::uint32_t m_delta_g = tail_use_saddr ? static_cast<std::uint32_t>(g_wm_u - m_lo) : 0u;
                    const std::uint32_t m_delta_u = tail_use_saddr ? static_cast<std::uint32_t>(u_wm_u - m_lo) : 0u;

                    auto runTail = [&]<bool CodedZeroPhase>() __attribute__((always_inline)) {
                        FastWeightBlock<GateUpCB> wcur{};
                        std::uint32_t lin = static_cast<std::uint32_t>(col);
                        const bool tail_coded = CodedZeroPhase ||
                            ((::llaminar2::nativeQuantisedLayoutRepresentation(g_lay) ==
                              ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded) &&
                             (::llaminar2::nativeQuantisedLayoutRepresentation(u_lay) ==
                              ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded));
                        const bool tail_same_phase = CodedZeroPhase ||
                            (tail_coded &&
                             (::llaminar2::nativeQuantisedLayoutPhase(g_lay) ==
                              ::llaminar2::nativeQuantisedLayoutPhase(u_lay)));
                        const std::uint32_t tail_phase = CodedZeroPhase ? 0u : ::llaminar2::nativeQuantisedLayoutPhase(g_lay);
                        const std::uint32_t pd = is_up ? p_delta_u : p_delta_g;
                        const std::uint32_t sd = is_up ? s_delta_u : s_delta_g;
                        const std::uint32_t md = is_up ? m_delta_u : m_delta_g;
                        if (bpr > 0)
                        {
                            if (__builtin_expect(tail_use_saddr, 1))
                                fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase, false, true>(
                                    base_wp, base_ws, base_wm,
                                    CodedZeroPhase ? static_cast<std::uint8_t>(0x80u) : (is_up ? u_lay : g_lay),
                                    lin, 0u, uN, wcur, pd, sd, md);
                            else
                                fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase, false, false>(
                                    is_up ? u_wp : g_wp, is_up ? u_ws : g_ws, is_up ? u_wm : g_wm,
                                    CodedZeroPhase ? static_cast<std::uint8_t>(0x80u) : (is_up ? u_lay : g_lay),
                                    lin, 0u, uN, wcur);
                        }
                        float td = 0.0f, tdmin = 0.0f;

                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kGfx9KB)
                        {
                            const int kb_len = __builtin_amdgcn_readfirstlane(min(kGfx9KB, bpr - b0));
                            const std::uint32_t tail_sb0 = CodedZeroPhase
                                ? (static_cast<std::uint32_t>(b0) >> 3)
                                : ((static_cast<std::uint32_t>(b0) + tail_phase) >> 3);
                            std::uint32_t tail_sb_word = 0u;
                            const bool reload_sb = (!kUseIq2sLDS) || (!CodedZeroPhase) || ((b0 & 4) == 0);
                            if constexpr (CodedZeroPhase)
                            {
                                if (reload_sb)
                                {
                                    const int l_b = freshTid() & 63;
                                    const std::uint32_t sb_idx =
                                        tail_sb0 * uN + static_cast<std::uint32_t>(n_dual * 64 + (l_b & 31));
                                    tail_sb_word = loadFastSuperblockWord<GateUpCB, false>((l_b >= 32) ? u_wm : g_wm, sb_idx);
                                }
                            }
                            else if (tail_same_phase)
                            {
                                const int l_b = freshTid() & 63;
                                const std::uint32_t sb_idx =
                                    tail_sb0 * uN + static_cast<std::uint32_t>(n_dual * 64 + (l_b & 31));
                                tail_sb_word = loadFastSuperblockWord<GateUpCB, false>((l_b >= 32) ? u_wm : g_wm, sb_idx);
                            }
                            stageSABlock(wave, rows, b0, kb_len);
                            if constexpr (CodedZeroPhase)
                            {
                                if (reload_sb)
                                {
                                    td = __half2float(__ushort_as_half(static_cast<std::uint16_t>(tail_sb_word & 0xFFFFu)));
                                    if constexpr (GateUpCB == 5 || GateUpCB == 7)
                                        tdmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(tail_sb_word >> 16u)));
                                }
                            }

                            #pragma unroll 1
                            for (int kb = 0; kb < kb_len; ++kb)
                            {
                                const int b = b0 + kb;
                                int32_t w[8];
                                float wf_sc = 0.0f, wf_mn = 0.0f;
                                const bool up_k = ((freshTid() & 63) >= 32);
                                const uint16_t *ws_k = up_k ? u_ws : g_ws;
                                const uint16_t *wm_k = up_k ? u_wm : g_wm;
                                const std::uint8_t lay_k = CodedZeroPhase
                                    ? static_cast<std::uint8_t>(0x80u)
                                    : (up_k ? u_lay : g_lay);
                                unpackFastWeightBlock<GateUpCB, CodedZeroPhase, CodedZeroPhase, kIq3OrQ6InLDS, false, kIq2InLDS, CodedZeroPhase>(
                                    wcur, w, wf_sc, wf_mn, wm_k, lay_k, lin, static_cast<std::uint32_t>(b), uN, tail_same_phase, tail_sb_word,
                                    iq3_lds_ptr, iq2s_grid, iq2_lds_ptr, td, tdmin);
                                const bool has_next_b = (b + 1 < bpr);
                                lin += has_next_b ? uN : 0u;
                                const std::uint32_t next_b = static_cast<std::uint32_t>(has_next_b ? (b + 1) : b);
                                if (__builtin_expect(tail_use_saddr, 1))
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase, false, true>(
                                        base_wp, base_ws, base_wm, lay_k, lin, next_b, uN, wcur,
                                        up_k ? p_delta_u : p_delta_g, up_k ? s_delta_u : s_delta_g, up_k ? m_delta_u : m_delta_g);
                                else
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase, false, false>(
                                        up_k ? u_wp : g_wp, ws_k, wm_k, lay_k, lin, next_b, uN, wcur);
                                if constexpr (!CodedZeroPhase)
                                {
                                    if (tail_same_phase && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + tail_phase) & 7u) == 0u))
                                    {
                                        const int l_b = freshTid() & 63;
                                        const std::uint32_t sb_idx =
                                            (tail_sb0 + 1u) * uN + static_cast<std::uint32_t>(n_dual * 64 + (l_b & 31));
                                        tail_sb_word = loadFastSuperblockWord<GateUpCB, false>(wm_k, sb_idx);
                                    }
                                }

                                int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                __asm__("" : "+s"(r_lim));
#endif
                                staticFor<kMoETM / 2>([&](auto P) {
                                    constexpr int r0 = P.value * 2;
                                    if (r_lim > r0)
                                    {
                                        int4 a00{}, a01{}, a10{}, a11{};
                                        float2 m0{}, m1{};
                                        if constexpr (kUseIq2sLDS)
                                        {
                                            a00 = smem.moe_iq2s.sA[wave][kb].a[r0][0];
                                            a01 = smem.moe_iq2s.sA[wave][kb].a[r0][1];
                                            a10 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][0];
                                            a11 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][1];
                                            const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                            m0 = make_float2(ms01.x, 0.0f);
                                            m1 = make_float2(ms01.y, 0.0f);
                                        }
                                        else
                                        {
                                            a00 = smem.moe.sA[wave][kb].a[r0][0];
                                            a01 = smem.moe.sA[wave][kb].a[r0][1];
                                            a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                            a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                            if constexpr (!kFastIsAsym<GateUpCB>)
                                            {
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                                m0 = make_float2(ms01.x, 0.0f);
                                                m1 = make_float2(ms01.y, 0.0f);
                                            }
                                            else
                                            {
                                                m0 = smem.moe.sMeta[wave][kb][r0];
                                                m1 = smem.moe.sMeta[wave][kb][r0 + 1];
                                            }
                                        }
                                        int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                        int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                        d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                        if constexpr (kFastIsDualSym<GateUpCB>)
                                        {
                                            int32_t h0 = rocm_integer_contract::signedDot4(a01.x, w[4], 0);
                                            int32_t h1 = rocm_integer_contract::signedDot4(a11.x, w[4], 0);
                                            h0 = rocm_integer_contract::signedDot4(a01.y, w[5], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.y, w[5], h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.z, w[6], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.z, w[6], h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.w, w[7], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.w, w[7], h1);
                                            acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                            acc[r0] = fmaf(m0.x * wf_mn, static_cast<float>(h0), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x * wf_mn, static_cast<float>(h1), acc[r0 + 1]);
                                        }
                                        else
                                        {
                                            d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                            if constexpr (kFastIsAsym<GateUpCB>)
                                            {
                                                acc[r0] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r0]);
                                                acc[r0 + 1] = fmaf(m1.x, fmaf(wf_sc, static_cast<float>(d1), wf_mn * m1.y), acc[r0 + 1]);
                                            }
                                            else
                                            {
                                                acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                                acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                            }
                                        }
                                    }
                                });
                            }
                        }
                    };
                    if constexpr (kFastIsSBCodedCapable<GateUpCB>)
                    {
                        if (__builtin_expect(g_lay == 0x80u && u_lay == 0x80u, 1))
                            runTail.template operator()<true>();
                        else
                            runTail.template operator()<false>();
                    }
                    else
                    {
                        runTail.template operator()<false>();
                    }

                    const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
                    std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                    auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                    __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
                    const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                    const std::size_t q8_bytes = align64(max_slots * N);
                    const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                    auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                    auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                    auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                    constexpr int kTailGrpRows = kUseIq2sLDS ? 8 : 16;
                    constexpr int kTailGroups = kMoETM / kTailGrpRows;
                    auto *sEx = reinterpret_cast<float (*)[kTailGrpRows][32]>(
                        kUseIq2sLDS ? static_cast<void *>(smem.moe_iq2s.sA[wave]) : static_cast<void *>(smem.moe.sA[wave]));
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int ecol = n_dual * 64 + l32;
                    #pragma unroll 1
                    for (int grp = 0; grp < kTailGroups; ++grp)
                    {
                        const int rbase = grp * kTailGrpRows;
                        if (rbase >= rows) break;
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        if constexpr (kTailGrpRows == 16)
                        {
                            staticFor<16>([&](auto R) {
                                if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                            });
                        }
                        else
                        {
                            if (grp == 0)
                            {
                                staticFor<8>([&](auto R) {
                                    if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                                });
                            }
                            else
                            {
                                staticFor<8>([&](auto R) {
                                    if (8 + R.value < rows) sEx[half][R.value][l32] = acc[8 + R.value];
                                });
                            }
                        }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const int glim = min(kTailGrpRows, rows - rbase);
                        #pragma unroll 1
                        for (int r = half; r < glim; r += 2)
                        {
                            const float g = sEx[0][r][l32];
                            const float u = sEx[1][r][l32];
                            const float val = (g / (1.0f + __expf(-g))) * u;
                            float amax = fabsf(val);
                            amax = fmaxf(amax, fastXorF32<16>(amax));
                            amax = fmaxf(amax, fastXorF32<8>(amax));
                            amax = fmaxf(amax, fastXorF32<4>(amax));
                            amax = fmaxf(amax, fastXorF32<2>(amax));
                            amax = fmaxf(amax, fastXorF32<1>(amax));
                            const float sc = fastCanonicalQ8Scale(amax);
                            const float inv_s = exactNormalRcp(sc);
                            const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                            std::int32_t s = static_cast<std::int32_t>(q);
                            s += fastXorI32<16>(s);
                            s += fastXorI32<8>(s);
                            s += fastXorI32<4>(s);
                            s += fastXorI32<2>(s);
                            s += fastXorI32<1>(s);
                            const std::size_t slot = static_cast<std::size_t>(off + frow + rbase + r);
                            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                            const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                            const std::uint32_t b2b = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                            const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                            if ((l32 & 3) == 0)
                                *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = b0 | (b1 << 8) | (b2b << 16) | (b3 << 24);
                            if (l32 == 0)
                            {
                                const std::size_t blk = slot * bpr_n + tail_nc;
                                act_sc[blk] = sc;
                                act_sm[blk] = s;
                            }
                        }
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
            }
            return true;
#endif
        }

#if defined(__GFX9__)
        if constexpr (ShortChunk && kFusedHalfWave && !kUseIq2sLDS)
        {
            const int tid_s = freshTid();
            bool local_ok = (bpr == 80 || bpr == 64) && ((N & 31) == 0);
            if (local_ok)
            {
                const auto *tiles_p = reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16]);
                for (int ti = tid_s; ti < num_tiles; ti += kThreads)
                {
                    const int eid = static_cast<int>(tiles_p[ti] & 0xFFFFu);
                    const DeviceNativeQuantisedMatrixDesc g = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
                    const DeviceNativeQuantisedMatrixDesc u = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];
                    if (g.codebook_id != GateUpCB || u.codebook_id != GateUpCB) { local_ok = false; break; }
                    if constexpr (kFastIsSBCodedCapable<GateUpCB>)
                    {
                        if (g.metadata_layout != 0x80u || u.metadata_layout != 0x80u) { local_ok = false; break; }
                    }
                    // Never branch on virtual-address distance between gate and up here:
                    // switching SK4 vs non-SK4 on pointer spacing changes K-reduction tree order
                    // across process runs. Tiles whose |up - gp| >= 0xE0000000ULL stay on the
                    // exact same 4-way SK4 tree via the 64-bit pointer fetch path below.
                }
            }
            if (tid_s == 0) smem.moe.wi = 1;
            __syncthreads();
            if (!local_ok) smem.moe.wi = 0;
            __syncthreads();
            const bool can_sk4 = (__builtin_amdgcn_readfirstlane(smem.moe.wi) != 0);
            __syncthreads();
            if (can_sk4)
            {
                // 2-barrier CTA Split-K=4 (20/20/20/20 superblock-aligned segments) + wave-uniform saddr 32-bit delta
                // + rows<=4 fast branch + in-place per-wave sA->sRed + 8-subgroup parallel SwiGLU+Q8 epilogue!
                if (tid_s == 0)
                {
                    auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                    smem.moe.wi = atomicAdd(nt, 1);
                }
                __syncthreads();

                const int wave = __builtin_amdgcn_readfirstlane(tid_s >> 6);
                const int lane = tid_s & 63;
                const bool is_up = (lane >= 32);
                const int l32 = lane & 31;
                const int n_chunks = __builtin_amdgcn_readfirstlane(N >> 5);
                const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);
                const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                const int k_seg = __builtin_amdgcn_readfirstlane(bpr >> 2);
                const int k_beg = __builtin_amdgcn_readfirstlane(wave * k_seg);
                const int k_end = __builtin_amdgcn_readfirstlane(k_beg + k_seg);
                constexpr bool kCodedZ = kFastIsSBCodedCapable<GateUpCB>;
                constexpr std::uint8_t kEffLay = kCodedZ ? static_cast<std::uint8_t>(0x80u) : static_cast<std::uint8_t>(0u);

                #pragma unroll 1
                while (true)
                {
                    const int wi = __builtin_amdgcn_readfirstlane(smem.moe.wi);
                    if (wi >= total_work) break;

                    int nc = 0, ti = 0;
                    if (__builtin_expect(n_chunks == 5, 1))
                    {
                        ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / 5u));
                        nc = __builtin_amdgcn_readfirstlane(wi - ti * 5);
                    }
                    else
                    {
                        ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_chunks)));
                        nc = __builtin_amdgcn_readfirstlane(wi - ti * n_chunks);
                    }

                    const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                        reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
                    const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
                    const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
                    const int cnt = __builtin_amdgcn_readfirstlane(
                        reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
                    const int off = __builtin_amdgcn_readfirstlane(
                        reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
                    const int rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
                    if (lane < rows)
                    {
                        const std::uint32_t orig_slot = static_cast<std::uint32_t>(
                            reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane]);
                        std::uint32_t tk = static_cast<std::uint32_t>(top_k);
                        const int src_row = __builtin_expect(tk == 10u, 1)
                            ? static_cast<int>(orig_slot / 10u)
                            : static_cast<int>(orig_slot / tk);
                        smem.moe.sIdx[wave][lane] = src_row;
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
                    const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];

                    // Compute wave-uniform min base pointers + SGPR deltas so p/s/m_delta take 0 live VGPRs across kb!
                    // If gate/up pointers exceed 32-bit unsigned delta range, stay on the exact same 4-way SK4
                    // reduction tree by reloading 64-bit pointers on the cold fallback branch (zero extra hot VGPRs).
                    const std::uintptr_t gp = reinterpret_cast<std::uintptr_t>(readfirstlanePtr(gdesc.payload));
                    const std::uintptr_t up = reinterpret_cast<std::uintptr_t>(readfirstlanePtr(udesc.payload));
                    const std::uint64_t dp64 = (gp <= up) ? (up - gp) : (gp - up);
                    const uint8_t *wp_base = readfirstlanePtr(reinterpret_cast<const uint8_t *>((gp <= up) ? gp : up));
                    const std::uint32_t dp_s = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(dp64));
                    const bool p_up_hi = (gp <= up);

                    const std::uintptr_t gs = reinterpret_cast<std::uintptr_t>(readfirstlanePtr(gdesc.scales));
                    const std::uintptr_t us = reinterpret_cast<std::uintptr_t>(readfirstlanePtr(udesc.scales));
                    const std::uint64_t ds64 = (gs && us) ? ((gs <= us) ? (us - gs) : (gs - us)) : 0ull;
                    const uint16_t *ws_base = readfirstlanePtr(reinterpret_cast<const uint16_t *>((gs <= us) ? gs : us));
                    const std::uint32_t ds_s = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(ds64));
                    const bool s_up_hi = (gs <= us);

                    const std::uintptr_t gm = reinterpret_cast<std::uintptr_t>(readfirstlanePtr(gdesc.mins));
                    const std::uintptr_t um = reinterpret_cast<std::uintptr_t>(readfirstlanePtr(udesc.mins));
                    const std::uint64_t dm64 = (gm && um) ? ((gm <= um) ? (um - gm) : (gm - um)) : 0ull;
                    const uint16_t *wm_base = readfirstlanePtr(reinterpret_cast<const uint16_t *>((gm <= um) ? gm : um));
                    const std::uint32_t dm_s = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(dm64));
                    const bool m_up_hi = (gm <= um);

                    const bool u32_delta_ok = __builtin_amdgcn_readfirstlane(
                        (dp64 < 0x70000000ULL) && (ds64 < 0xE0000000ULL) && (dm64 < 0xE0000000ULL));

                    auto curPDelta = [&]() __attribute__((always_inline)) -> std::uint32_t {
                        return (is_up == p_up_hi) ? dp_s : 0u;
                    };
                    auto curSDelta = [&]() __attribute__((always_inline)) -> std::uint32_t {
                        return (is_up == s_up_hi) ? ds_s : 0u;
                    };
                    auto curMDelta = [&]() __attribute__((always_inline)) -> std::uint32_t {
                        return (is_up == m_up_hi) ? dm_s : 0u;
                    };
                    auto fetchSK4Block = [&](std::uint32_t lin_arg, std::uint32_t blk_arg, FastWeightBlock<GateUpCB> &dst)
                        __attribute__((always_inline)) {
                        if (__builtin_expect(u32_delta_ok, 1))
                        {
                            fetchFastWeightBlockPtrsU32<GateUpCB, true, kCodedZ, false, true>(
                                wp_base, ws_base, wm_base, kEffLay, lin_arg, blk_arg, uN, dst,
                                curPDelta(), curSDelta(), curMDelta());
                        }
                        else
                        {
                            const DeviceNativeQuantisedMatrixDesc sel = is_up
                                ? (bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid])
                                : (bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid]);
                            fetchFastWeightBlockPtrsU32<GateUpCB, true, kCodedZ>(
                                sel.payload,
                                static_cast<const uint16_t *>(sel.scales),
                                static_cast<const uint16_t *>(sel.mins),
                                kEffLay, lin_arg, blk_arg, uN, dst, 0u, 0u, 0u);
                        }
                    };

                    const int col = nc * 32 + l32;
                    float acc[kMoETM];
                    staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                    FastWeightBlock<GateUpCB> wcur{};
                    std::uint32_t lin = static_cast<std::uint32_t>(k_beg) * uN + static_cast<std::uint32_t>(col);
                    fetchSK4Block(lin, static_cast<std::uint32_t>(k_beg), wcur);

                    #pragma unroll 1
                    for (int b0 = k_beg; b0 < k_end; )
                    {
                        // Exact superblock-aligned segment: always 4 or 8 blocks, zero mid-segment SB reload!
                        const int kb_len = __builtin_amdgcn_readfirstlane(min(8 - (b0 & 7), k_end - b0));
                        std::uint32_t hw_sb_word = 0u;
                        if constexpr (kCodedZ)
                        {
                            const std::uint32_t sb_idx = (static_cast<std::uint32_t>(b0) >> 3) * uN + static_cast<std::uint32_t>(col);
                            if (__builtin_expect(u32_delta_ok, 1))
                            {
                                hw_sb_word = loadFastSuperblockWord<GateUpCB, false>(wm_base, sb_idx, curMDelta());
                            }
                            else
                            {
                                const DeviceNativeQuantisedMatrixDesc sel = is_up
                                    ? (bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid])
                                    : (bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid]);
                                hw_sb_word = loadFastSuperblockWord<GateUpCB, false>(
                                    static_cast<const uint16_t *>(sel.mins), sb_idx, 0u);
                            }
                        }
                        // Stage sA for b0..b0+kb_len: burst-issue lane & lane+64 HBM/L2 loads before LDS stores!
                        {
                            const auto *mq8 = readfirstlanePtr(reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]));
                            const auto *msc = readfirstlanePtr(reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]));
                            const auto *msm = readfirstlanePtr(reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[3]));
                            const int shift = (kb_len == 8) ? 3 : 2;
                            const int mask = kb_len - 1;
                            const int total_m = rows * kb_len;
                            if constexpr (GateUpCB == 5)
                            {
                                uint4 u0a{}, u1a{}, u0b{}, u1b{};
                                float sc0 = 0.0f, sc1 = 0.0f;
                                std::int32_t sm0 = 0, sm1 = 0;
                                const bool v0 = (lane < total_m);
                                const bool v1 = (lane + 64 < total_m);
                                const int kb0 = lane & mask, r0i = lane >> shift;
                                const int i1 = lane + 64, kb1 = i1 & mask, r1i = i1 >> shift;
                                if (v0)
                                {
                                    const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb0);
                                    u0a = loadSAddrU4(mq8, alin * 32u);
                                    u1a = loadSAddrU4(mq8, alin * 32u + 16u);
                                    sc0 = __uint_as_float(loadSAddrU32(msc, alin * 4u));
                                    sm0 = static_cast<std::int32_t>(loadSAddrU32(msm, alin * 4u));
                                }
                                if (v1)
                                {
                                    const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r1i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb1);
                                    u0b = loadSAddrU4(mq8, alin * 32u);
                                    u1b = loadSAddrU4(mq8, alin * 32u + 16u);
                                    sc1 = __uint_as_float(loadSAddrU32(msc, alin * 4u));
                                    sm1 = static_cast<std::int32_t>(loadSAddrU32(msm, alin * 4u));
                                }
                                if (v0)
                                {
                                    smem.moe.sA[wave][kb0].a[r0i][0] = make_int4(u0a.x, u0a.y, u0a.z, u0a.w);
                                    smem.moe.sA[wave][kb0].a[r0i][1] = make_int4(u1a.x, u1a.y, u1a.z, u1a.w);
                                    smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                                }
                                if (v1)
                                {
                                    smem.moe.sA[wave][kb1].a[r1i][0] = make_int4(u0b.x, u0b.y, u0b.z, u0b.w);
                                    smem.moe.sA[wave][kb1].a[r1i][1] = make_int4(u1b.x, u1b.y, u1b.z, u1b.w);
                                    smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
                                }
                            }
                            else
                            {
                            if (lane < total_m)
                            {
                                const int kb0 = lane & mask, r0i = lane >> shift;
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb0);
                                const uint4 u0 = loadSAddrU4(mq8, alin * 32u);
                                const uint4 u1 = loadSAddrU4(mq8, alin * 32u + 16u);
                                const float sc0 = __uint_as_float(loadSAddrU32(msc, alin * 4u));
                                std::int32_t sm0 = 0;
                                if constexpr (kFastIsAsym<GateUpCB>)
                                    sm0 = static_cast<std::int32_t>(loadSAddrU32(msm, alin * 4u));
                                smem.moe.sA[wave][kb0].a[r0i][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                                smem.moe.sA[wave][kb0].a[r0i][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                                if constexpr (!kFastIsAsym<GateUpCB>) smem.moe.sym.sScale[wave][kb0][r0i] = sc0;
                                else smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                            }
                            if (lane + 64 < total_m)
                            {
                                const int i1 = lane + 64, kb1 = i1 & mask, r1i = i1 >> shift;
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r1i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb1);
                                const uint4 u0 = loadSAddrU4(mq8, alin * 32u);
                                const uint4 u1 = loadSAddrU4(mq8, alin * 32u + 16u);
                                const float sc1 = __uint_as_float(loadSAddrU32(msc, alin * 4u));
                                std::int32_t sm1 = 0;
                                if constexpr (kFastIsAsym<GateUpCB>)
                                    sm1 = static_cast<std::int32_t>(loadSAddrU32(msm, alin * 4u));
                                smem.moe.sA[wave][kb1].a[r1i][0] = make_int4(u0.x, u0.y, u0.z, u0.w);
                                smem.moe.sA[wave][kb1].a[r1i][1] = make_int4(u1.x, u1.y, u1.z, u1.w);
                                if constexpr (!kFastIsAsym<GateUpCB>) smem.moe.sym.sScale[wave][kb1][r1i] = sc1;
                                else smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
                            }
                            }
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
                        float hw_d = 0.0f, hw_dmin = 0.0f;
                        if constexpr (kCodedZ)
                        {
                            hw_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(hw_sb_word & 0xFFFFu)));
                            if constexpr (GateUpCB == 5 || GateUpCB == 7)
                                hw_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(hw_sb_word >> 16u)));
                        }

                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const int b = b0 + kb;
                            if constexpr (GateUpCB == 5)
                            {
                                // Hot ShortChunk C2 Q4_K SK4 path:
                                //   - Inline v_pk_add_f16 + v_fma_mix_f32
                                //   - In-place wcur prefetch overwrite (ZERO pre-prefetch vmcnt(0) stall!)
                                //   - Wave-uniform saddr for BOTH payload AND scales (zero 64-bit vaddr!)
                                //   - Anchored scalar r_lim + 2-row paired ds_read_b128 on sA & sMeta!
                                const std::uint32_t cur_lin = lin;
                                const std::uint32_t sh = (cur_lin & 1u) << 2u;
                                const std::uint32_t qc = (wcur.sc_mn >> sh) & 0xFFFu;
                                std::uint32_t q_sm_pk = 0u;
                                float wf_sc = 0.0f, wf_mn = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                q_sm_pk = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(hw_d * static_cast<float>(qc & 63u))))
                                        | (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn((-hw_dmin) * static_cast<float>((qc >> 6u) & 63u)))) << 16u);
                                __asm__("v_pk_add_f16 %0, %0, 0" : "+v"(q_sm_pk));
#else
                                wf_sc = __fadd_rn(__half2float(__float2half_rn(hw_d * static_cast<float>(qc & 63u))), 0.0f);
                                wf_mn = __fadd_rn(__half2float(__float2half_rn((-hw_dmin) * static_cast<float>((qc >> 6u) & 63u))), 0.0f);
#endif
                                int32_t w[8];
                                w[0] = static_cast<int32_t>(wcur.p0.x & 0x0F0F0F0Fu);
                                w[1] = static_cast<int32_t>(wcur.p0.y & 0x0F0F0F0Fu);
                                w[2] = static_cast<int32_t>(wcur.p0.z & 0x0F0F0F0Fu);
                                w[3] = static_cast<int32_t>(wcur.p0.w & 0x0F0F0F0Fu);
                                w[4] = static_cast<int32_t>((wcur.p0.x >> 4) & 0x0F0F0F0Fu);
                                w[5] = static_cast<int32_t>((wcur.p0.y >> 4) & 0x0F0F0F0Fu);
                                w[6] = static_cast<int32_t>((wcur.p0.z >> 4) & 0x0F0F0F0Fu);
                                w[7] = static_cast<int32_t>((wcur.p0.w >> 4) & 0x0F0F0F0Fu);
                                lin += uN;
                                if (b + 1 < k_end)
                                {
                                    const std::uint32_t next_soff = lin + (lin >> 1u);
                                    if (__builtin_expect(u32_delta_ok, 1))
                                    {
                                        wcur.p0 = loadSAddrU4NT(wp_base, curPDelta() + lin * 16u);
                                        wcur.sc_mn = static_cast<std::uint32_t>(loadSAddrU16Unaligned(ws_base, curSDelta() + next_soff));
                                    }
                                    else
                                    {
                                        const DeviceNativeQuantisedMatrixDesc sel = is_up
                                            ? (bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid])
                                            : (bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid]);
                                        wcur.p0 = loadSAddrU4NT(sel.payload, lin * 16u);
                                        wcur.sc_mn = static_cast<std::uint32_t>(loadSAddrU16Unaligned(sel.scales, next_soff));
                                    }
                                }
                                int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                __asm__("" : "+s"(r_lim));
#endif
                                auto runPair = [&](auto P) __attribute__((always_inline)) {
                                    constexpr int r0 = P.value * 2;
                                    if (r_lim > r0)
                                    {
                                        const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                        const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                        int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                        int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                        d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0); d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0); d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0); d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                        const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                        const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                        d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0); d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0); d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0); d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0); d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                        const float4 mt01 = *reinterpret_cast<const float4 *>(&smem.moe.sMeta[wave][kb][r0]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                                        auto mixScaleMin = [](std::uint32_t pk, float d_f, float mt_y) __attribute__((always_inline)) -> float {
                                            float t;
                                            __asm__("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t"
                                                    "v_fma_mix_f32 %0, %1, %3, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]"
                                                    : "=&v"(t)
                                                    : "v"(pk), "v"(mt_y), "v"(d_f));
                                            return t;
                                        };
                                        acc[r0]     = fmaf(mt01.x, mixScaleMin(q_sm_pk, static_cast<float>(d0), mt01.y), acc[r0]);
                                        acc[r0 + 1] = fmaf(mt01.z, mixScaleMin(q_sm_pk, static_cast<float>(d1), mt01.w), acc[r0 + 1]);
#else
                                        acc[r0]     = fmaf(mt01.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * mt01.y), acc[r0]);
                                        acc[r0 + 1] = fmaf(mt01.z, fmaf(wf_sc, static_cast<float>(d1), wf_mn * mt01.w), acc[r0 + 1]);
#endif
                                    }
                                };
                                staticFor<2>(runPair);
                                if (r_lim > 4)
                                {
                                    staticFor<6>([&](auto P) {
                                        runPair(std::integral_constant<int, 2 + P.value>{});
                                    });
                                }
                                continue;
                            }
                            int32_t w[8];
                            float wf_sc = 0.0f, wf_mn = 0.0f;
                            unpackFastWeightBlock<GateUpCB, kCodedZ, kCodedZ, kIq3OrQ6InLDS, false, (GateUpCB == 15), kCodedZ>(
                                wcur, w, wf_sc, wf_mn, wm_base, kEffLay, lin, static_cast<std::uint32_t>(b), uN,
                                kCodedZ, hw_sb_word, iq3_lds_ptr, iq2s_grid, iq2_lds_ptr, hw_d, hw_dmin);
                            if constexpr (kFastIsAsym<GateUpCB> || kFastIsDualSym<GateUpCB>)
                                __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                      "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                      "+v"(wf_sc), "+v"(wf_mn));
                            else if constexpr (GateUpCB != 19)
                                __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                      "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                      "+v"(wf_sc));
                            lin += uN;
                            if (b + 1 < k_end)
                            {
                                // In-place overwrite after __asm__ volatile pin eliminates wcur=wnxt vmcnt(0) stall!
                                fetchSK4Block(lin, static_cast<std::uint32_t>(b + 1), wcur);
                            }

                            if constexpr (GateUpCB == 5 || GateUpCB == 6 || GateUpCB == 7 || GateUpCB == 8 ||
                                          GateUpCB == 9 || GateUpCB == 11 || GateUpCB == 16 || GateUpCB == 19 ||
                                          GateUpCB == 24)
                            {
                                // 1-row-at-a-time dot4 saves 7 VGPRs for Q4_K/Q5_0/Q5_K/Q6_K/Q3_K/IQ3_S/IQ1_S/Q8_0/IQ4_XS -> 0B spills & 3 CTAs/CU!
                                auto runRow = [&](auto R) __attribute__((always_inline)) {
                                    constexpr int r = R.value;
                                    if (rows > r)
                                    {
                                        const int4 a0 = smem.moe.sA[wave][kb].a[r][0];
                                        const int4 a1 = smem.moe.sA[wave][kb].a[r][1];
                                        float sc_a = 0.0f;
                                        float2 m{};
                                        if constexpr (kFastIsDualSym<GateUpCB> || !kFastIsAsym<GateUpCB>)
                                            sc_a = smem.moe.sym.sScale[wave][kb][r];
                                        else
                                            m = smem.moe.sMeta[wave][kb][r];
                                        int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                                        d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
                                        d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
                                        d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
                                        if constexpr (kFastIsDualSym<GateUpCB>)
                                        {
                                            int32_t h = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                                            h = rocm_integer_contract::signedDot4(a1.y, w[5], h);
                                            h = rocm_integer_contract::signedDot4(a1.z, w[6], h);
                                            h = rocm_integer_contract::signedDot4(a1.w, w[7], h);
                                            acc[r] = fmaf(sc_a * wf_sc, static_cast<float>(d), acc[r]);
                                            acc[r] = fmaf(sc_a * wf_mn, static_cast<float>(h), acc[r]);
                                        }
                                        else
                                        {
                                            d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
                                            d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
                                            d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
                                            d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
                                            if constexpr (!kFastIsAsym<GateUpCB>)
                                            {
                                                acc[r] = fmaf(sc_a * wf_sc, static_cast<float>(d), acc[r]);
                                            }
                                            else
                                            {
                                                acc[r] = fmaf(m.x, fmaf(wf_sc, static_cast<float>(d), wf_mn * m.y), acc[r]);
                                            }
                                        }
                                    }
                                };
                                staticFor<4>(runRow);
                                if (rows > 4)
                                {
                                    staticFor<12>([&](auto I) {
                                        runRow(std::integral_constant<int, 4 + I.value>{});
                                    });
                                }
                            }
                            else
                            {
                            staticFor<2>([&](auto P) {
                                constexpr int r0 = P.value * 2;
                                if (rows > r0)
                                {
                                    const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                    const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                    const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                    const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                    float2 ms01_pre{};
                                    if constexpr (GateUpCB == 12)
                                        ms01_pre = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                    int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                    int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                    d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0); d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0); d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0); d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0); d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0); d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0); d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0); d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                    if constexpr (!kFastIsAsym<GateUpCB>)
                                    {
                                        const float2 ms01 = (GateUpCB == 12)
                                            ? ms01_pre
                                            : *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                        acc[r0] = fmaf(ms01.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                        acc[r0 + 1] = fmaf(ms01.y * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                    }
                                    else
                                    {
                                        const float2 m0 = smem.moe.sMeta[wave][kb][r0];
                                        const float2 m1 = smem.moe.sMeta[wave][kb][r0 + 1];
                                        acc[r0] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r0]);
                                        acc[r0 + 1] = fmaf(m1.x, fmaf(wf_sc, static_cast<float>(d1), wf_mn * m1.y), acc[r0 + 1]);
                                    }
                                }
                            });
                            if (rows > 4)
                            {
                                staticFor<6>([&](auto P) {
                                    constexpr int r0 = 4 + P.value * 2;
                                    if (rows > r0)
                                    {
                                        const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                        const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                        const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                        const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                        float2 ms01_pre{};
                                        if constexpr (GateUpCB == 12)
                                            ms01_pre = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                        int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                        int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                        d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0); d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0); d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0); d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0); d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0); d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0); d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0); d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                        if constexpr (!kFastIsAsym<GateUpCB>)
                                        {
                                            const float2 ms01 = (GateUpCB == 12)
                                                ? ms01_pre
                                                : *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                            acc[r0] = fmaf(ms01.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                            acc[r0 + 1] = fmaf(ms01.y * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                        }
                                        else
                                        {
                                            const float2 m0 = smem.moe.sMeta[wave][kb][r0];
                                            const float2 m1 = smem.moe.sMeta[wave][kb][r0 + 1];
                                            acc[r0] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x, fmaf(wf_sc, static_cast<float>(d1), wf_mn * m1.y), acc[r0 + 1]);
                                        }
                                    }
                                });
                            }
                            }
                        }
                        b0 += kb_len;
                    }

                    // In-place per-wave sA->sRed write (4,096 B <= 4,224 B -> ZERO pre-write barrier!).
                    auto *sRedSelf = reinterpret_cast<float (*)[kMoETM][32]>(static_cast<void *>(smem.moe.sA[wave]));
                    const int half = lane >> 5;
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows) sRedSelf[half][R.value][l32] = acc[R.value];
                    });
                    __syncthreads();

                    // All 8 32-lane subgroups reduce & publish rows r = sg, sg+8 in parallel!
                    // Anchor max_slots & b2 so LLVM LICM cannot hoist act_q8/sc/sm above the SK4 loop (0B spills!).
                    std::size_t max_slots =
                        static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(inv.row_capacity)) *
                        static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(top_k));
                    auto *b2 = const_cast<std::uint8_t *>(readfirstlanePtr(
                        static_cast<const std::uint8_t *>(inv.scratch) +
                        __builtin_amdgcn_readfirstlane(inv.scratch_off[23])));
#if defined(__HIP_DEVICE_COMPILE__)
                    __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
#endif
                    const int bpr_n = N >> 5;
                    const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                    const std::size_t q8_bytes = align64(max_slots * N);
                    const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                    auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                    auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                    auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);

                    auto *sR0 = reinterpret_cast<const float (*)[kMoETM][32]>(static_cast<const void *>(smem.moe.sA[0]));
                    auto *sR1 = reinterpret_cast<const float (*)[kMoETM][32]>(static_cast<const void *>(smem.moe.sA[1]));
                    auto *sR2 = reinterpret_cast<const float (*)[kMoETM][32]>(static_cast<const void *>(smem.moe.sA[2]));
                    auto *sR3 = reinterpret_cast<const float (*)[kMoETM][32]>(static_cast<const void *>(smem.moe.sA[3]));
                    const int sg = tid_s >> 5;
                    const int ecol = nc * 32 + l32;
                    #pragma unroll 1
                    for (int r = sg; r < rows; r += 8)
                    {
                        const float g = ((sR0[0][r][l32] + sR1[0][r][l32]) + sR2[0][r][l32]) + sR3[0][r][l32];
                        const float u = ((sR0[1][r][l32] + sR1[1][r][l32]) + sR2[1][r][l32]) + sR3[1][r][l32];
                        const float val = (g / (1.0f + __expf(-g))) * u;
                        float amax = fabsf(val);
                        amax = fmaxf(amax, fastXorF32<16>(amax));
                        amax = fmaxf(amax, fastXorF32<8>(amax));
                        amax = fmaxf(amax, fastXorF32<4>(amax));
                        amax = fmaxf(amax, fastXorF32<2>(amax));
                        amax = fmaxf(amax, fastXorF32<1>(amax));
                        const float sc = fastCanonicalQ8Scale(amax);
                        const float inv_s = exactNormalRcp(sc);
                        const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                        std::int32_t s = static_cast<std::int32_t>(q);
                        s += fastXorI32<16>(s);
                        s += fastXorI32<8>(s);
                        s += fastXorI32<4>(s);
                        s += fastXorI32<2>(s);
                        s += fastXorI32<1>(s);
                        const std::size_t slot = static_cast<std::size_t>(off + frow + r);
                        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                        const std::uint32_t b0v = static_cast<std::uint32_t>(qi);
                        const std::uint32_t b1v = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                        const std::uint32_t b2v = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                        const std::uint32_t b3v = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                        if ((l32 & 3) == 0)
                            *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = b0v | (b1v << 8) | (b2v << 16) | (b3v << 24);
                        if (l32 == 0)
                        {
                            const std::size_t blk = slot * bpr_n + nc;
                            act_sc[blk] = sc;
                            act_sm[blk] = s;
                        }
                    }
                    if (tid_s == 0)
                    {
                        auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                        smem.moe.wi = atomicAdd(nt, 1);
                    }
                    __syncthreads();
                }
                return true;
            }
        }
#endif

        const int tid = freshTid();
        const int wave = __builtin_amdgcn_readfirstlane(tid / kMoEWave);
        const int lane = tid % kMoEWave;
        const int n_chunks = kFusedHalfWave
            ? __builtin_amdgcn_readfirstlane(N >> 5)
            : __builtin_amdgcn_readfirstlane((2 * N + kMoEWave - 1) / kMoEWave);
        const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);

        #pragma unroll 1
        while (true)
        {
            int wi = 0;
            if (lane == 0)
            {
                auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                wi = atomicAdd(nt, 1);
            }
            wi = __builtin_amdgcn_readfirstlane(wi);
            if (wi >= total_work) break;

            int nc = 0, ti = 0;
            if (__builtin_expect(n_chunks == 5, 1))
            {
                ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / 5u));
                nc = __builtin_amdgcn_readfirstlane(wi - ti * 5);
            }
            else
            {
                nc = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) % static_cast<std::uint32_t>(n_chunks)));
                ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_chunks)));
            }
            int eid, frow, off, rows;
            {
                const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
                eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
                frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
                const int cnt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
                off = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
                rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
                if (lane < rows)
                {
                    const std::uint32_t orig_slot = static_cast<std::uint32_t>(
                        reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane]);
                    std::uint32_t tk = static_cast<std::uint32_t>(top_k);
                    int src_row;
                    if (__builtin_expect(tk == 10u, 1))
                        src_row = static_cast<int>(orig_slot / 10u);
                    else
                    {
#if defined(__HIP_DEVICE_COMPILE__)
                        __asm__("" : "+s"(tk));
#endif
                        src_row = static_cast<int>(orig_slot / tk);
                    }
#if defined(__GFX9__)
                    sIdxRef(wave, lane) = src_row;
#else
                    smem.moe.sIdx[wave][lane] = src_row;
#endif
                }
            }
#if defined(__GFX9__)
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            __syncwarp();
#endif

            const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
            const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];

            {
                bool is_up = false;
                int col = 0;
                bool owns = false;
                const uint8_t *wp = nullptr;
                const uint16_t *ws = nullptr;
                const uint16_t *wm = nullptr;
                std::uint8_t w_lay = 0u;
                if constexpr (kFusedHalfWave)
                {
                    is_up = (lane >= 32);
                    col = nc * 32 + (lane & 31);
                    owns = true;
                    const DeviceNativeQuantisedMatrixDesc &sel_desc = is_up ? udesc : gdesc;
                    if (sel_desc.codebook_id != GateUpCB) __builtin_trap();
                    wp = sel_desc.payload;
                    ws = static_cast<const uint16_t *>(sel_desc.scales);
                    wm = static_cast<const uint16_t *>(sel_desc.mins);
                    w_lay = sel_desc.metadata_layout;
                }
                else
                {
                    const int vcol = nc * kMoEWave + lane;
                    is_up = (vcol >= N);
                    col = is_up ? (vcol - N) : vcol;
                    owns = (vcol < 2 * N);
                    const bool uniform_gate = (nc * kMoEWave + (kMoEWave - 1) < N);
                    const bool uniform_up = (nc * kMoEWave >= N);
                    if (owns && (is_up ? udesc.codebook_id : gdesc.codebook_id) != GateUpCB) __builtin_trap();
                    const DeviceNativeQuantisedMatrixDesc &sel_desc = uniform_gate ? gdesc : (uniform_up ? udesc : (is_up ? udesc : gdesc));
                    wp = (uniform_gate || uniform_up) ? readfirstlanePtr(sel_desc.payload) : sel_desc.payload;
                    ws = (uniform_gate || uniform_up) ? readfirstlanePtr(static_cast<const uint16_t *>(sel_desc.scales)) : static_cast<const uint16_t *>(sel_desc.scales);
                    wm = (uniform_gate || uniform_up) ? readfirstlanePtr(static_cast<const uint16_t *>(sel_desc.mins)) : static_cast<const uint16_t *>(sel_desc.mins);
                    w_lay = (uniform_gate || uniform_up)
                        ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(sel_desc.metadata_layout))
                        : sel_desc.metadata_layout;
                }

                float acc[kMoETM];
                staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                std::uint32_t lin = static_cast<std::uint32_t>(col);
                const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

                if constexpr (kMoEGUKB == 8 && kMoEWave == 64)
                {
#if defined(__GFX9__)
                    // GFX9 Coalesced KB=8/4 burst staging + 2-deep wcur+wnxt HBM prefetch + hoisted SuperblockCoded(0x80)
                    // + native LDS ds_read_b64 iq2s_grid for IQ2_S!
                    const std::uint8_t g_lay_hw = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(gdesc.metadata_layout));
                    const std::uint8_t u_lay_hw = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(udesc.metadata_layout));
                    auto runHalfWave = [&]<bool CodedZeroPhase>() __attribute__((always_inline)) {
                        constexpr bool kUseTwoDeep = kFusedHalfWave && (CodedZeroPhase || (GateUpCB != 7 && GateUpCB != 8)) && (GateUpCB != 8) && (!kUseIq2sLDS);
                        FastWeightBlock<GateUpCB> wcur{};
                        FastWeightBlock<GateUpCB> wnxt{};
                        const std::uint8_t eff_lay = CodedZeroPhase ? static_cast<std::uint8_t>(0x80u) : w_lay;
                        const bool hw_same_phase = CodedZeroPhase ||
                            ((::llaminar2::nativeQuantisedLayoutRepresentation(g_lay_hw) ==
                              ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded) &&
                             (::llaminar2::nativeQuantisedLayoutRepresentation(u_lay_hw) ==
                              ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded) &&
                             (::llaminar2::nativeQuantisedLayoutPhase(g_lay_hw) ==
                              ::llaminar2::nativeQuantisedLayoutPhase(u_lay_hw)));
                        const std::uint32_t hw_phase = CodedZeroPhase ? 0u : ::llaminar2::nativeQuantisedLayoutPhase(g_lay_hw);
                        if (owns && bpr > 0)
                            fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase>(wp, ws, wm, eff_lay, lin, 0u, uN, wcur);
                        if constexpr (kUseTwoDeep)
                        {
                            if (owns && bpr > 1)
                                fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase>(wp, ws, wm, eff_lay, lin + uN, 1u, uN, wnxt);
                        }
                        float hw_d = 0.0f, hw_dmin = 0.0f;
                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kGfx9KB)
                        {
                            const int kb_len = __builtin_amdgcn_readfirstlane(min(kGfx9KB, bpr - b0));
                            const std::uint32_t hw_sb0 = CodedZeroPhase
                                ? (static_cast<std::uint32_t>(b0) >> 3)
                                : ((static_cast<std::uint32_t>(b0) + hw_phase) >> 3);
                            std::uint32_t hw_sb_word = 0u;
                            const bool reload_sb = (!kUseIq2sLDS) || (!CodedZeroPhase) || ((b0 & 4) == 0);
                            if constexpr (CodedZeroPhase)
                            {
                                if (reload_sb && owns)
                                    hw_sb_word = loadFastSuperblockWord<GateUpCB, false>(wm, hw_sb0 * uN + static_cast<std::uint32_t>(col));
                            }
                            else if (hw_same_phase && owns)
                            {
                                const std::uint32_t sb_idx = hw_sb0 * uN + static_cast<std::uint32_t>(col);
                                hw_sb_word = loadFastSuperblockWord<GateUpCB, false>(wm, sb_idx);
                            }
                            stageSABlock(wave, rows, b0, kb_len);
                            if constexpr (CodedZeroPhase)
                            {
                                if (reload_sb)
                                {
                                    hw_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(hw_sb_word & 0xFFFFu)));
                                    if constexpr (GateUpCB == 5 || GateUpCB == 7)
                                        hw_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(hw_sb_word >> 16u)));
                                }
                            }

                            #pragma unroll 1
                            for (int kb = 0; kb < kb_len; ++kb)
                            {
                                const int b = b0 + kb;
                                int32_t w[8];
                                float wf_sc = 0.0f, wf_mn = 0.0f;
                                const std::uint32_t safe_lin = owns ? lin : (static_cast<std::uint32_t>(b) * uN);
                                unpackFastWeightBlock<GateUpCB, CodedZeroPhase, CodedZeroPhase, kIq3OrQ6InLDS, false, kIq2InLDS, CodedZeroPhase>(
                                    wcur, w, wf_sc, wf_mn, wm, eff_lay, safe_lin, static_cast<std::uint32_t>(b), uN, hw_same_phase, hw_sb_word,
                                    iq3_lds_ptr, iq2s_grid, iq2_lds_ptr, hw_d, hw_dmin);
                                lin += uN;
                                if constexpr (kUseTwoDeep)
                                {
                                    wcur = wnxt;
                                    if (owns && b + 2 < bpr)
                                        fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase>(
                                            wp, ws, wm, eff_lay, lin + uN, static_cast<std::uint32_t>(b + 2), uN, wnxt);
                                }
                                else
                                {
                                    if (owns && b + 1 < bpr)
                                        fetchFastWeightBlockPtrsU32<GateUpCB, true, CodedZeroPhase>(
                                            wp, ws, wm, eff_lay, lin, static_cast<std::uint32_t>(b + 1), uN, wcur);
                                }
                                if constexpr (!CodedZeroPhase)
                                {
                                    if (hw_same_phase && owns && (kb + 1 < kb_len) && (((static_cast<std::uint32_t>(b) + 1u + hw_phase) & 7u) == 0u))
                                    {
                                        const std::uint32_t sb_idx = (hw_sb0 + 1u) * uN + static_cast<std::uint32_t>(col);
                                        hw_sb_word = loadFastSuperblockWord<GateUpCB, false>(wm, sb_idx);
                                    }
                                }

                                int r_lim_hw = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                __asm__("" : "+s"(r_lim_hw));
#endif
                                staticFor<kMoETM / 2>([&](auto P) {
                                    constexpr int r0 = P.value * 2;
                                    if (r_lim_hw > r0)
                                    {
                                        int4 a00{}, a01{}, a10{}, a11{};
                                        float2 m0{}, m1{};
                                        if constexpr (kUseIq2sLDS)
                                        {
                                            a00 = smem.moe_iq2s.sA[wave][kb].a[r0][0];
                                            a01 = smem.moe_iq2s.sA[wave][kb].a[r0][1];
                                            a10 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][0];
                                            a11 = smem.moe_iq2s.sA[wave][kb].a[r0 + 1][1];
                                            const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe_iq2s.sScale[wave][kb][r0]);
                                            m0 = make_float2(ms01.x, 0.0f);
                                            m1 = make_float2(ms01.y, 0.0f);
                                        }
                                        else
                                        {
                                            a00 = smem.moe.sA[wave][kb].a[r0][0];
                                            a01 = smem.moe.sA[wave][kb].a[r0][1];
                                            a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                            a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                            if constexpr (!kFastIsAsym<GateUpCB>)
                                            {
                                                const float2 ms01 = *reinterpret_cast<const float2 *>(&smem.moe.sym.sScale[wave][kb][r0]);
                                                m0 = make_float2(ms01.x, 0.0f);
                                                m1 = make_float2(ms01.y, 0.0f);
                                            }
                                            else
                                            {
                                                m0 = smem.moe.sMeta[wave][kb][r0];
                                                m1 = smem.moe.sMeta[wave][kb][r0 + 1];
                                            }
                                        }
                                        int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                        int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                        d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                        if constexpr (kFastIsDualSym<GateUpCB>)
                                        {
                                            int32_t h0 = rocm_integer_contract::signedDot4(a01.x, w[4], 0);
                                            int32_t h1 = rocm_integer_contract::signedDot4(a11.x, w[4], 0);
                                            h0 = rocm_integer_contract::signedDot4(a01.y, w[5], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.y, w[5], h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.z, w[6], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.z, w[6], h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.w, w[7], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.w, w[7], h1);
                                            acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                            acc[r0] = fmaf(m0.x * wf_mn, static_cast<float>(h0), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x * wf_mn, static_cast<float>(h1), acc[r0 + 1]);
                                        }
                                        else
                                        {
                                            d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                            if constexpr (!kFastIsAsym<GateUpCB>)
                                            {
                                                acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                                acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                            }
                                            else
                                            {
                                                acc[r0] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r0]);
                                                acc[r0 + 1] = fmaf(m1.x, fmaf(wf_sc, static_cast<float>(d1), wf_mn * m1.y), acc[r0 + 1]);
                                            }
                                        }
                                    }
                                });
                            }
                        }
                    };
                    if constexpr (kFastIsSBCodedCapable<GateUpCB>)
                    {
                        if (__builtin_expect(g_lay_hw == 0x80u && u_lay_hw == 0x80u, 1))
                            runHalfWave.template operator()<true>();
                        else
                            runHalfWave.template operator()<false>();
                    }
                    else
                    {
                        runHalfWave.template operator()<false>();
                    }
#endif
                }
                else
                {
#if !defined(__GFX9__)
                    FastWeightBlock<GateUpCB> wcur{};
                    if (owns && bpr > 0)
                        fetchFastWeightBlockPtrsU32<GateUpCB, true, false>(wp, ws, wm, w_lay, lin, 0u, uN, wcur);
                    #pragma unroll 1
                    for (int b0 = 0; b0 < bpr; b0 += kMoEGUKB)
                    {
                        const int kb_len = __builtin_amdgcn_readfirstlane(min(kMoEGUKB, bpr - b0));
                        {
                            const auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                            const auto *mq8 = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[1]);
                            const auto *msc = reinterpret_cast<const float *>(sb + inv.scratch_off[2]);
                            const auto *msm = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[3]);
                            const int total_m = rows * kb_len;
                            for (int idx = lane; idx < total_m; idx += kMoEWave)
                            {
                                const int kb = (kb_len == kMoEGUKB) ? (idx % kMoEGUKB) : (idx % kb_len);
                                const int r = (kb_len == kMoEGUKB) ? (idx / kMoEGUKB) : (idx / kb_len);
                                const int src_row = smem.moe.sIdx[wave][r];
                                const std::size_t alin = static_cast<std::size_t>(src_row) * bpr + (b0 + kb);
                                const int4 *ap = reinterpret_cast<const int4 *>(mq8 + alin * 32u);
                                const int4 a0 = ap[0], a1 = ap[1];
                                const float sc = msc[alin];
                                const std::int32_t sm = msm[alin];
                                smem.moe.sA[wave][kb][r][0] = a0;
                                smem.moe.sA[wave][kb][r][1] = a1;
                                if constexpr (!kFastIsAsym<GateUpCB>)
                                    smem.moe.sym.sScale[wave][kb][r] = sc;
                                else
                                    smem.moe.sMeta[wave][kb][r] = make_float2(sc, static_cast<float>(sm));
                            }
                        }
                        __syncwarp();

                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const int b = b0 + kb;
                            int32_t w[8];
                            float wf_sc = 0.0f, wf_mn = 0.0f;
                            const std::uint32_t safe_lin = owns ? static_cast<std::uint32_t>(lin) : (static_cast<std::uint32_t>(b) * uN);
                            unpackFastWeightBlock<GateUpCB, false, false, kIq3OrQ6InLDS, false, (GateUpCB == 15)>(
                                wcur, w, wf_sc, wf_mn, wm, w_lay, safe_lin, static_cast<std::uint32_t>(b), uN, false, 0u,
                                iq3_lds_ptr, iq2s_grid, iq2_lds_ptr);
                            lin += N;

                            staticFor<kMoETM / 2>([&](auto P) {
                                constexpr int r0 = P.value * 2;
                                if (rows > r0)
                                {
                                    const int4 a00 = smem.moe.sA[wave][kb][r0][0];
                                    const int4 a01 = smem.moe.sA[wave][kb][r0][1];
                                    const float2 m0 = (!kFastIsAsym<GateUpCB>)
                                        ? make_float2(smem.moe.sym.sScale[wave][kb][r0], 0.0f)
                                        : smem.moe.sMeta[wave][kb][r0];
                                    const int4 a10 = smem.moe.sA[wave][kb][r0 + 1][0];
                                    const int4 a11 = smem.moe.sA[wave][kb][r0 + 1][1];
                                    const float2 m1 = (!kFastIsAsym<GateUpCB>)
                                        ? make_float2(smem.moe.sym.sScale[wave][kb][r0 + 1], 0.0f)
                                        : smem.moe.sMeta[wave][kb][r0 + 1];
                                    int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                    int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                    d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                    if constexpr (kFastIsDualSym<GateUpCB>)
                                    {
                                        int32_t h0 = rocm_integer_contract::signedDot4(a01.x, w[4], 0);
                                        int32_t h1 = rocm_integer_contract::signedDot4(a11.x, w[4], 0);
                                        h0 = rocm_integer_contract::signedDot4(a01.y, w[5], h0);
                                        h1 = rocm_integer_contract::signedDot4(a11.y, w[5], h1);
                                        h0 = rocm_integer_contract::signedDot4(a01.z, w[6], h0);
                                        h1 = rocm_integer_contract::signedDot4(a11.z, w[6], h1);
                                        h0 = rocm_integer_contract::signedDot4(a01.w, w[7], h0);
                                        h1 = rocm_integer_contract::signedDot4(a11.w, w[7], h1);
                                        acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                        acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                        acc[r0] = fmaf(m0.x * wf_mn, static_cast<float>(h0), acc[r0]);
                                        acc[r0 + 1] = fmaf(m1.x * wf_mn, static_cast<float>(h1), acc[r0 + 1]);
                                    }
                                    else
                                    {
                                        d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                        d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                        d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                        d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                        d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                        d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                        if constexpr (!kFastIsAsym<GateUpCB>)
                                        {
                                            acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                        }
                                        else
                                        {
                                            acc[r0] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x, fmaf(wf_sc, static_cast<float>(d1), wf_mn * m1.y), acc[r0 + 1]);
                                        }
                                    }
                                }
                            });
                            if (owns && b + 1 < bpr)
                                fetchFastWeightBlockPtrs<GateUpCB>(wp, ws, wm, w_lay, static_cast<std::size_t>(lin), static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col), uN, wcur);
                        }
                    }
#endif
                }

                if constexpr (kFusedHalfWave)
                {
#if defined(__GFX9__)
                    // Wave-local 64-lane dual-half LDS exchange (1x16 for KB=8, 2x8 for IQ2_S KB=4).
                    // Anchor max_slots & b2 so LLVM LICM cannot hoist act_q8/sc/sm into the K-loop.
                    std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                    auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                    __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
                    const int bpr_n = N >> 5;
                    const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, N);
                    const std::size_t q8_bytes = align64(max_slots * N);
                    const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
                    auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                    auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                    auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                    constexpr int kHwGrpRows = kUseIq2sLDS ? 8 : 16;
                    constexpr int kHwGroups = kMoETM / kHwGrpRows;
                    auto *sEx = reinterpret_cast<float (*)[kHwGrpRows][32]>(
                        kUseIq2sLDS ? static_cast<void *>(smem.moe_iq2s.sA[wave]) : static_cast<void *>(smem.moe.sA[wave]));
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int ecol = nc * 32 + l32;
                    #pragma unroll 1
                    for (int grp = 0; grp < kHwGroups; ++grp)
                    {
                        const int rbase = grp * kHwGrpRows;
                        if (rbase >= rows) break;
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        if constexpr (kHwGrpRows == 16)
                        {
                            staticFor<16>([&](auto R) {
                                if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                            });
                        }
                        else
                        {
                            if (grp == 0)
                            {
                                staticFor<8>([&](auto R) {
                                    if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                                });
                            }
                            else
                            {
                                staticFor<8>([&](auto R) {
                                    if (8 + R.value < rows) sEx[half][R.value][l32] = acc[8 + R.value];
                                });
                            }
                        }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const int glim = min(kHwGrpRows, rows - rbase);
                        #pragma unroll 1
                        for (int r = half; r < glim; r += 2)
                        {
                            const float g = sEx[0][r][l32];
                            const float u = sEx[1][r][l32];
                            const float val = (g / (1.0f + __expf(-g))) * u;
                            float amax = fabsf(val);
                            amax = fmaxf(amax, fastXorF32<16>(amax));
                            amax = fmaxf(amax, fastXorF32<8>(amax));
                            amax = fmaxf(amax, fastXorF32<4>(amax));
                            amax = fmaxf(amax, fastXorF32<2>(amax));
                            amax = fmaxf(amax, fastXorF32<1>(amax));
                            const float sc = fastCanonicalQ8Scale(amax);
                            const float inv_s = exactNormalRcp(sc);
                            const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv_s));
                            std::int32_t s = static_cast<std::int32_t>(q);
                            s += fastXorI32<16>(s);
                            s += fastXorI32<8>(s);
                            s += fastXorI32<4>(s);
                            s += fastXorI32<2>(s);
                            s += fastXorI32<1>(s);
                            const std::size_t slot = static_cast<std::size_t>(off + frow + rbase + r);
                            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                            const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                            const std::uint32_t b2b = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                            const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                            if ((l32 & 3) == 0)
                                *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) = b0 | (b1 << 8) | (b2b << 16) | (b3 << 24);
                            if (l32 == 0)
                            {
                                const std::size_t blk = slot * bpr_n + nc;
                                act_sc[blk] = sc;
                                act_sm[blk] = s;
                            }
                        }
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                }
                else if (owns)
                {
                    auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                    const std::size_t gu_bytes = align64(static_cast<std::size_t>(inv.row_capacity) * top_k * N * sizeof(float));
                    float *dst = reinterpret_cast<float *>(sb + inv.scratch_off[23] + (is_up ? gu_bytes : 0u));
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows)
                            dst[static_cast<std::size_t>(off + frow + R.value) * N + col] = acc[R.value];
                    });
                }
            }
        }
        return kFusedHalfWave;
    }

    template <bool ShortChunk, int DownCB>
    __device__ __forceinline__ void phase8RoutedDownFast(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles_16,
        int num_tiles_24)
    {
        bank_experts = readfirstlanePtr(bank_experts);
        const int N = inv.hidden;
        const int K = inv.routed_intermediate;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const std::uint32_t *dn_iq3_grid =
            (DownCB == 12) ? readfirstlanePtr(inv.iq_tables.iq3xxs)
            : (DownCB == 11) ? readfirstlanePtr(inv.iq_tables.iq3s)
            : nullptr;
        const std::uint64_t *dn_iq2_grid =
            (DownCB == 13) ? readfirstlanePtr(inv.iq_tables.iq2s)
            : (DownCB == 14) ? readfirstlanePtr(inv.iq_tables.iq2xs)
            : (DownCB == 15) ? readfirstlanePtr(inv.iq_tables.iq2xxs)
            : (DownCB == 16) ? readfirstlanePtr(inv.iq_tables.iq1s)
            : nullptr;
#if defined(__GFX9__)
        constexpr bool kDualOutCapable =
            ((!kFastIsDualSym<DownCB>) && (!kFastIsSBCodedCapable<DownCB> || DownCB == 7 || DownCB == 5)) ||
            (DownCB == 8);
        if constexpr (kDualOutCapable)
        {
            const bool wide_bpr = (bpr > kMoEKB && bpr <= 16);
            const bool dual_ok = (bpr >= 1 && bpr <= 16 && (N & 511) == 0 && inv.route_partials_internal_fp16 &&
                                  ((reinterpret_cast<std::uintptr_t>(inv.route_partials) & 15u) == 0u));
            if (dual_ok)
            {
                // Multi-pass disjoint-LDS 2Col x TM16 Down (bpr<=6) & 1-pass wide-LDS 2Col x TM16 Down (bpr=7..16, Fr=512).
                if (num_tiles_16 <= 0) return;
                {
                    constexpr bool kUseQ2Lds = (DownCB == 26);
                    constexpr bool kUseQ6Lds = (DownCB == 8);
                    if constexpr (kUseQ2Lds)
                    {
                        // Pure-ALU 1,024 B Q2_0 LUT (0 HBM loads): maps byte -> 4 signed int8 {-1, 0, +1, +2}.
                        const std::uint32_t gt = static_cast<std::uint32_t>(freshTid());
                        constexpr std::uint32_t kQ2Map[4] = {0xFFu, 0x00u, 0x01u, 0x02u};
                        smem.moe_dn2.sQ2Lut[gt] = static_cast<std::int32_t>(
                            kQ2Map[gt & 3u] | (kQ2Map[(gt >> 2u) & 3u] << 8u) |
                            (kQ2Map[(gt >> 4u) & 3u] << 16u) | (kQ2Map[(gt >> 6u) & 3u] << 24u));
                        __syncthreads();
                    }
                    else if constexpr (kUseQ6Lds)
                    {
                        // Pure-ALU 1,024 B Q6_K qh LUT in moe_dn2.sQ2Lut (0 HBM loads, 0 extra LDS):
                        // maps qh byte -> 4 signed high-nibble offsets {0xE0, 0xF0, 0x00, 0x10}.
                        const std::uint32_t gt = static_cast<std::uint32_t>(freshTid());
                        constexpr std::uint32_t kLut4 = 0x1000F0E0u;
                        smem.moe_dn2.sQ2Lut[gt] = static_cast<std::int32_t>(
                            ((kLut4 >> ((gt & 3u) * 8u)) & 0xFFu) |
                            (((kLut4 >> (((gt >> 2u) & 3u) * 8u)) & 0xFFu) << 8u) |
                            (((kLut4 >> (((gt >> 4u) & 3u) * 8u)) & 0xFFu) << 16u) |
                            (((kLut4 >> (((gt >> 6u) & 3u) * 8u)) & 0xFFu) << 24u));
                        __syncthreads();
                    }
                    constexpr int kChunkCols = 512;
                    constexpr bool kDnMetaNT = true; // Separate raw.sc_mn & raw.mn_raw -> zero fetch-time vmcnt(0) stall!
                    const int n_512 = __builtin_amdgcn_readfirstlane(N >> 9);
                    // Full-width symmetric 1-WI/tile (all 5x512=2560 cols) on long chunks with >=2 grid waves of tiles.
                    // Wide bpr (7..16) overlays comp_wide with sOutDual so each WI processes 1 pass (512 cols) cleanly.
                    const int passes_per_wi = __builtin_amdgcn_readfirstlane(
                        (!wide_bpr && !ShortChunk && num_tiles_16 >= 360) ? n_512 : 1);
                    const int n_col_chunks = __builtin_amdgcn_readfirstlane((n_512 + passes_per_wi - 1) / passes_per_wi);
                    const int total_work = __builtin_amdgcn_readfirstlane(num_tiles_16 * n_col_chunks);
                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    const auto *sb_const = static_cast<const std::uint8_t *>(inv.scratch);

                    #pragma unroll 1
                    while (true)
                    {
                        const int tid0 = freshTid();
                        if (tid0 == 0)
                        {
                            auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]) + 1;
                            smem.moe_dn2.ti = atomicAdd(nt, 1);
                        }
                        __syncthreads();
                        const int wi = __builtin_amdgcn_readfirstlane(smem.moe_dn2.ti);
                        if (wi >= total_work) break;

                        int cc = 0, ti = 0;
                        if (n_col_chunks == 1)
                        {
                            ti = wi;
                            cc = 0;
                        }
                        else if (__builtin_expect(n_col_chunks == 5, 1))
                        {
                            ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / 5u));
                            cc = __builtin_amdgcn_readfirstlane(wi - ti * 5);
                        }
                        else
                        {
                            ti = __builtin_amdgcn_readfirstlane(static_cast<int>(static_cast<std::uint32_t>(wi) / static_cast<std::uint32_t>(n_col_chunks)));
                            cc = __builtin_amdgcn_readfirstlane(wi - ti * n_col_chunks);
                        }
                        const int p_beg = __builtin_amdgcn_readfirstlane(cc * passes_per_wi);
                        const int p_end = __builtin_amdgcn_readfirstlane(min(n_512, p_beg + passes_per_wi));

                        const std::uint32_t pt = __builtin_amdgcn_readfirstlane(
                            reinterpret_cast<const std::uint32_t *>(sb_const + inv.scratch_off[16])[ti]);
                        const int eid = __builtin_amdgcn_readfirstlane(static_cast<int>(pt & 0xFFFFu));
                        const int frow = __builtin_amdgcn_readfirstlane(static_cast<int>(pt >> 16u));
                        const int cnt = __builtin_amdgcn_readfirstlane(
                            reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[13])[eid]);
                        const int off = __builtin_amdgcn_readfirstlane(
                            reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[14])[eid]);
                        const int rows = __builtin_amdgcn_readfirstlane(min(kMoETM, cnt - frow));
                        if (tid0 < rows)
                            smem.moe_dn2.sSlot[tid0] = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + tid0];

                        const DeviceNativeQuantisedMatrixDesc desc = bank_experts ? bank_experts[eid].down : inv.direct_down_descs[eid];
                        if (desc.codebook_id != DownCB) __builtin_trap();

                        const uint8_t *wp = readfirstlanePtr(desc.payload);
                        const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(desc.scales));
                        const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(desc.mins));
                        const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.metadata_layout));
                        const bool dn_coded = kFastIsSBCodedCapable<DownCB> &&
                            (::llaminar2::nativeQuantisedLayoutRepresentation(w_lay) ==
                             ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
                        const std::uint32_t dn_sb_phase = ::llaminar2::nativeQuantisedLayoutPhase(w_lay);

                        // Division-free 2D staging:
                        //   bpr <= 6:  (r_st << 3) | kb_st covers <= 96 blocks in tid0 < 128 into comp.
                        //   bpr 7..16: (r_st << 4) | kb_st covers <= 256 blocks in tid0 < 256 into comp_wide.
                        const int r_st = wide_bpr ? (tid0 >> 4) : (tid0 >> 3);
                        const int kb_st = wide_bpr ? (tid0 & 15) : (tid0 & 7);
                        if (r_st < rows && kb_st < bpr)
                        {
                            std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                            const auto *b2 = sb_const + inv.scratch_off[23];
#if defined(__HIP_DEVICE_COMPILE__)
                            if constexpr (DownCB == 19)
                                __asm__ volatile("" : "+s"(max_slots), "+s"(b2));
#endif
                            const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, K);
                            const std::size_t q8_bytes = align64(max_slots * K);
                            const std::size_t sc_bytes = align64(max_slots * static_cast<std::size_t>(bpr) * sizeof(float));
                            const auto *act_q8 = reinterpret_cast<const int8_t *>(b2 + 2u * gu_bytes);
                            const auto *act_scales = reinterpret_cast<const float *>(b2 + 2u * gu_bytes + q8_bytes);
                            const auto *act_sums = reinterpret_cast<const std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                            const std::size_t alin = static_cast<std::size_t>(off + frow + r_st) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(kb_st);
                            const int4 *ap = reinterpret_cast<const int4 *>(act_q8 + alin * 32u);
                            const float2 mt_st = make_float2(
                                act_scales[alin], kFastIsAsym<DownCB> ? static_cast<float>(act_sums[alin]) : 0.0f);
                            // comp.sA and comp_wide.sA share offset 0 & MoEDn16SABlock stride!
                            smem.moe_dn2.comp_wide.sA[kb_st].a[r_st][0] = ap[0];
                            smem.moe_dn2.comp_wide.sA[kb_st].a[r_st][1] = ap[1];
                            if (wide_bpr)
                                smem.moe_dn2.comp_wide.sMeta[kb_st][r_st] = mt_st;
                            else
                                smem.moe_dn2.comp.sMeta[kb_st][r_st] = mt_st;
                        }
                        __syncthreads();
                        const std::uint32_t sMeta_dual_f2_off = __builtin_amdgcn_readfirstlane(wide_bpr
                            ? static_cast<std::uint32_t>(sizeof(smem.moe_dn2.comp_wide.sA) / (sizeof(float2)))
                            : static_cast<std::uint32_t>(sizeof(smem.moe_dn2.comp.sA) / (sizeof(float2))));
                        auto sMetaDualPtr = [&](int kb_i, int r_i) __attribute__((always_inline)) {
                            return reinterpret_cast<const float2 *>(&smem.moe_dn2) +
                                   (sMeta_dual_f2_off + static_cast<std::uint32_t>(kb_i * kMoETM + r_i));
                        };

                        // Hoist PerBlock vs SuperblockCoded outside the pass/kb hot loop (identical to runColStream)
                        // with UniformLayout=false (w_lay is already wave-uniform via readfirstlane!) so LLVM constant-folds
                        // Coded==true (bit 7 proven 1) -> ZERO s_bitcmp0 branches, ZERO 64-bit vaddr, ZERO vmcnt(3) kill-switch!
                        auto runDualPasses = [&]<bool Coded>() __attribute__((always_inline)) {
                            const std::uint8_t fixed_lay = Coded ? static_cast<std::uint8_t>(w_lay | 0x80u) : static_cast<std::uint8_t>(0u);
                            std::uint32_t col_init = static_cast<std::uint32_t>(p_beg * kChunkCols + freshTid());
#if defined(__HIP_DEVICE_COMPILE__)
                            __asm__("" : "+v"(col_init));
#endif
                            // Multi-tile hot experts (cnt > kMoETM) reuse weights across sibling tiles -> cache in L2;
                            // single-tile cold experts bypass L2 via aux=2 slc (L1-cached, L2-bypassed).
                            // Wave-uniform scalar branch avoids duplicating the pass/kb loop (+0 SGPR spills!).
                            const bool cache_l2 = (Coded || DownCB == 6 || DownCB == 4 || DownCB == 19 || DownCB == 26)
                                && (__builtin_amdgcn_readfirstlane(cnt) > kMoETM);
                            constexpr bool kHotMetaNT = (!Coded && kFastIsAsym<DownCB>);
                            constexpr bool kColdMetaNT = Coded ? true : kDnMetaNT;
                            FastWeightBlock<DownCB> wcur0{}, wcur1{};
                            // Keep Q5_K Coded scale words as uint16_t across the cache_l2 branch merge so LLVM
                            // NEVER emits post-merge `v_and_b32 0xffff` -> ZERO `s_waitcnt vmcnt(3/2)` before r=0..15!
                            std::uint16_t sc0_u16 = 0u, sc1_u16 = 0u;
                            std::uint32_t sc0_u32 = 0u, sc1_u32 = 0u;
                            const std::uint32_t q5k_bshift = ((DownCB == 7 || DownCB == 8) && Coded)
                                ? static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(::llaminar2::nativeQuantisedLayoutCodeBitShift(fixed_lay)))
                                : 0u;
                            const std::uint32_t q5k_bshift_bit = q5k_bshift >> 2u;
                            if constexpr (DownCB == 8 && Coded)
                            {
                                const std::uint32_t off_p0 = (col_init << 4u) + (col_init << 3u);
                                const std::uint32_t off_p1 = off_p0 + 256u * 24u;
                                const std::uint32_t off_s0 = (q5k_bshift + (col_init << 4u)) >> 3u;
                                const std::uint32_t off_s1 = (q5k_bshift + ((col_init + 256u) << 4u)) >> 3u;
                                if (cache_l2)
                                {
                                    wcur0.p0 = loadSAddrU4Align4(wp, off_p0);
                                    const uint2 qh0 = loadSAddrU2(wp, off_p0 + 16u);
                                    wcur0.p1 = make_uint4(qh0.x, qh0.y, 0u, 0u);
                                    wcur1.p0 = loadSAddrU4Align4(wp, off_p1);
                                    const uint2 qh1 = loadSAddrU2(wp, off_p1 + 16u);
                                    wcur1.p1 = make_uint4(qh1.x, qh1.y, 0u, 0u);
                                    sc0_u32 = loadSAddrU32Unaligned(ws, off_s0);
                                    sc1_u32 = loadSAddrU32Unaligned(ws, off_s1);
                                }
                                else
                                {
                                    const auto pv = makeMoESlcBufferView(wp);
                                    const auto sv = makeMoESlcBufferView(ws);
                                    wcur0.p0 = slcBufLoadU4(pv, off_p0);
                                    const uint2 qh0 = slcBufLoadU2(pv, off_p0 + 16u);
                                    wcur0.p1 = make_uint4(qh0.x, qh0.y, 0u, 0u);
                                    wcur1.p0 = slcBufLoadU4(pv, off_p1);
                                    const uint2 qh1 = slcBufLoadU2(pv, off_p1 + 16u);
                                    wcur1.p1 = make_uint4(qh1.x, qh1.y, 0u, 0u);
                                    sc0_u32 = slcBufLoadU32(sv, off_s0);
                                    sc1_u32 = slcBufLoadU32(sv, off_s1);
                                }
                                wcur0.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, col_init)
                                                        : loadFastSuperblockWord<DownCB, true>(wm, col_init);
                                wcur1.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, col_init + 256u)
                                                        : loadFastSuperblockWord<DownCB, true>(wm, col_init + 256u);
                            }
                            else if constexpr (DownCB == 7 && Coded)
                            {
                                const std::uint32_t off_p0 = (col_init << 4u) + (col_init << 2u);
                                const std::uint32_t off_p1 = off_p0 + 256u * 20u;
                                const std::uint32_t off_s0 = col_init + ((col_init + q5k_bshift_bit) >> 1u);
                                const std::uint32_t off_s1 = (col_init + 256u) + (((col_init + 256u) + q5k_bshift_bit) >> 1u);
                                if (cache_l2)
                                {
                                    wcur0.p0 = loadSAddrU4(wp, off_p0);
                                    wcur0.qh = loadSAddrU32(wp, off_p0 + 16u);
                                    wcur1.p0 = loadSAddrU4(wp, off_p1);
                                    wcur1.qh = loadSAddrU32(wp, off_p1 + 16u);
                                    sc0_u16 = loadSAddrU16Unaligned(ws, off_s0);
                                    sc1_u16 = loadSAddrU16Unaligned(ws, off_s1);
                                }
                                else
                                {
                                    const auto pv = makeMoESlcBufferView(wp);
                                    const auto sv = makeMoESlcBufferView(ws);
                                    wcur0.p0 = slcBufLoadU4(pv, off_p0);
                                    wcur0.qh = slcBufLoadU32(pv, off_p0 + 16u);
                                    wcur1.p0 = slcBufLoadU4(pv, off_p1);
                                    wcur1.qh = slcBufLoadU32(pv, off_p1 + 16u);
                                    sc0_u16 = slcBufLoadU16(sv, off_s0);
                                    sc1_u16 = slcBufLoadU16(sv, off_s1);
                                }
                                wcur0.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, col_init)
                                                        : loadFastSuperblockWord<DownCB, true>(wm, col_init);
                                wcur1.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, col_init + 256u)
                                                        : loadFastSuperblockWord<DownCB, true>(wm, col_init + 256u);
                            }
                            else
                            {
                                if (cache_l2)
                                {
                                    fetchFastWeightBlockPtrsU32<DownCB, false, false, kHotMetaNT, false>(wp, ws, wm, fixed_lay, col_init, 0u, uN, wcur0);
                                    fetchFastWeightBlockPtrsU32<DownCB, false, false, kHotMetaNT, false>(wp, ws, wm, fixed_lay, col_init + 256u, 0u, uN, wcur1);
                                }
                                else
                                {
                                    fetchFastWeightBlockPtrsU32<DownCB, true, false, kColdMetaNT, true>(wp, ws, wm, fixed_lay, col_init, 0u, uN, wcur0);
                                    fetchFastWeightBlockPtrsU32<DownCB, true, false, kColdMetaNT, true>(wp, ws, wm, fixed_lay, col_init + 256u, 0u, uN, wcur1);
                                }
                                if constexpr (Coded)
                                {
                                    // Reuse dead mn_raw slots for superblock words (-2 VGPRs -> 0B spills on Q5_K DualOut!).
                                    wcur0.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, col_init)
                                                            : loadFastSuperblockWord<DownCB, true>(wm, col_init);
                                    wcur1.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, col_init + 256u)
                                                            : loadFastSuperblockWord<DownCB, true>(wm, col_init + 256u);
                                }
                            }

                            #pragma unroll 1
                            for (int pass = p_beg; pass < p_end; ++pass)
                            {
                                const int col_start = __builtin_amdgcn_readfirstlane(pass * kChunkCols);
                                const std::uint32_t colA = static_cast<std::uint32_t>(col_start + freshTid());
                                float acc0[kMoETM], acc1[kMoETM];
                                staticFor<kMoETM>([&](auto R) { acc0[R.value] = 0.0f; acc1[R.value] = 0.0f; });

                                #pragma unroll 1
                                for (int kb = 0; kb < bpr; ++kb)
                                {
                                    const bool has_nk = (kb + 1 < bpr);
                                    if constexpr (DownCB == 19)
                                    {
                                        // Hot Q8_0 DualOut (Q8_0, UD-Q6_K_XL, UD-Q5_K_XL, UD-Q4_K_XL):
                                        // Zero unpacking, zero-spill half-overlapped prefetch (0B spills on gfx906 & gfx1100!).
                                        const float sca = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur0.sc_mn & 0xFFFFu)));
                                        const float scb = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur1.sc_mn & 0xFFFFu)));
                                        const std::int32_t wa0 = static_cast<std::int32_t>(wcur0.p0.x);
                                        const std::int32_t wa1 = static_cast<std::int32_t>(wcur0.p0.y);
                                        const std::int32_t wa2 = static_cast<std::int32_t>(wcur0.p0.z);
                                        const std::int32_t wa3 = static_cast<std::int32_t>(wcur0.p0.w);
                                        const std::int32_t wa4 = static_cast<std::int32_t>(wcur0.p1.x);
                                        const std::int32_t wa5 = static_cast<std::int32_t>(wcur0.p1.y);
                                        const std::int32_t wa6 = static_cast<std::int32_t>(wcur0.p1.z);
                                        const std::int32_t wa7 = static_cast<std::int32_t>(wcur0.p1.w);
                                        const std::int32_t wb0 = static_cast<std::int32_t>(wcur1.p0.x);
                                        const std::int32_t wb1 = static_cast<std::int32_t>(wcur1.p0.y);
                                        const std::int32_t wb2 = static_cast<std::int32_t>(wcur1.p0.z);
                                        const std::int32_t wb3 = static_cast<std::int32_t>(wcur1.p0.w);
                                        const std::int32_t wb4 = static_cast<std::int32_t>(wcur1.p1.x);
                                        const std::int32_t wb5 = static_cast<std::int32_t>(wcur1.p1.y);
                                        const std::int32_t wb6 = static_cast<std::int32_t>(wcur1.p1.z);
                                        const std::int32_t wb7 = static_cast<std::int32_t>(wcur1.p1.w);
                                        int r_lim = rows;
                                        __asm__("" : "+s"(r_lim));
                                        auto runQ8Row = [&](int r_idx, float mx) __attribute__((always_inline)) {
                                            const int4 a0 = smem.moe_dn2.comp_wide.sA[kb].a[r_idx][0];
                                            const int4 a1 = smem.moe_dn2.comp_wide.sA[kb].a[r_idx][1];
                                            int32_t d0 = rocm_integer_contract::signedDot4(a0.x, wa0, 0);
                                            int32_t d1 = rocm_integer_contract::signedDot4(a0.x, wb0, 0);
                                            d0 = rocm_integer_contract::signedDot4(a0.y, wa1, d0); d1 = rocm_integer_contract::signedDot4(a0.y, wb1, d1);
                                            d0 = rocm_integer_contract::signedDot4(a0.z, wa2, d0); d1 = rocm_integer_contract::signedDot4(a0.z, wb2, d1);
                                            d0 = rocm_integer_contract::signedDot4(a0.w, wa3, d0); d1 = rocm_integer_contract::signedDot4(a0.w, wb3, d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.x, wa4, d0); d1 = rocm_integer_contract::signedDot4(a1.x, wb4, d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.y, wa5, d0); d1 = rocm_integer_contract::signedDot4(a1.y, wb5, d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.z, wa6, d0); d1 = rocm_integer_contract::signedDot4(a1.z, wb6, d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.w, wa7, d0); d1 = rocm_integer_contract::signedDot4(a1.w, wb7, d1);
                                            acc0[r_idx] = fmaf(mx * sca, static_cast<float>(d0), acc0[r_idx]);
                                            acc1[r_idx] = fmaf(mx * scb, static_cast<float>(d1), acc1[r_idx]);
                                        };
                                        staticFor<kMoETM / 2>([&](auto P) {
                                            constexpr int r0 = P.value * 2;
                                            if (r_lim > r0)
                                            {
                                                const float4 mt01 = *reinterpret_cast<const float4 *>(sMetaDualPtr(kb, r0));
                                                runQ8Row(r0, mt01.x);
                                                if (r_lim > r0 + 1)
                                                    runQ8Row(r0 + 1, mt01.z);
                                            }
                                        });
                                        __builtin_amdgcn_sched_barrier(0);
                                        if (has_nk || (pass + 1 < p_end))
                                        {
                                            const std::uint32_t pf_col = has_nk ? colA : (colA + static_cast<std::uint32_t>(kChunkCols));
                                            const std::uint32_t pf_lin = (has_nk ? (static_cast<std::uint32_t>(kb + 1) * uN) : 0u) + pf_col;
                                            if (cache_l2)
                                            {
                                                fetchFastWeightBlockPtrsU32<19, false, false, false, false>(wp, ws, nullptr, 0u, pf_lin, 0u, uN, wcur0);
                                                fetchFastWeightBlockPtrsU32<19, false, false, false, false>(wp, ws, nullptr, 0u, pf_lin + 256u, 0u, uN, wcur1);
                                            }
                                            else
                                            {
                                                fetchFastWeightBlockPtrsU32<19, true, false, true, true>(wp, ws, nullptr, 0u, pf_lin, 0u, uN, wcur0);
                                                fetchFastWeightBlockPtrsU32<19, true, false, true, true>(wp, ws, nullptr, 0u, pf_lin + 256u, 0u, uN, wcur1);
                                            }
                                        }
                                        continue;
                                    }
                                    if constexpr (DownCB == 8 && Coded)
                                    {
                                        // Hot Q6_K DualOut (24/40 layers of Qwen4-35B-A3B UD-Q4_K_XL, Fr=512 & Fr=128):
                                        // Two-half (lo16 then hi16) pure-register fastDecodeQ6Word keeps peak VGPRs <= 68
                                        // (0B spills on gfx906 & gfx1100!) while overlapping next-kb prefetch behind hi16 dot4!
                                        const std::uint32_t sh = q5k_bshift & 7u;
                                        const std::uint16_t cw0 = static_cast<std::uint16_t>((sc0_u32 >> sh) & 0xFFFFu);
                                        const std::uint16_t cw1 = static_cast<std::uint16_t>((sc1_u32 >> sh) & 0xFFFFu);
                                        const float da = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur0.mn_raw & 0xFFFFu)));
                                        const float db = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur1.mn_raw & 0xFFFFu)));
                                        const float s_lo_a = da * static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw0));
                                        const float s_hi_a = da * static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw0));
                                        const float s_lo_b = db * static_cast<float>(::llaminar2::native_quantised_q6_scale::low(cw1));
                                        const float s_hi_b = db * static_cast<float>(::llaminar2::native_quantised_q6_scale::high(cw1));

                                        int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__("" : "+s"(r_lim));
#endif
                                        // Half 0 (low 16 elements): 1-cycle LDS qh LUT unpack wa_lo[4], wb_lo[4]
                                        {
                                            const std::uint32_t qh0 = wcur0.p1.x;
                                            const std::uint32_t qh1 = wcur1.p1.x;
                                            const std::uint32_t ha0 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh0 & 0xFFu]);
                                            const std::uint32_t ha1 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh0 >> 8u) & 0xFFu]);
                                            const std::uint32_t ha2 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh0 >> 16u) & 0xFFu]);
                                            const std::uint32_t ha3 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh0 >> 24u]);
                                            const std::uint32_t hb0 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh1 & 0xFFu]);
                                            const std::uint32_t hb1 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh1 >> 8u) & 0xFFu]);
                                            const std::uint32_t hb2 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh1 >> 16u) & 0xFFu]);
                                            const std::uint32_t hb3 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh1 >> 24u]);
                                            const std::int32_t wa0 = static_cast<std::int32_t>((wcur0.p0.x & 0x0F0F0F0Fu) | ha0);
                                            const std::int32_t wa1 = static_cast<std::int32_t>((wcur0.p0.y & 0x0F0F0F0Fu) | ha1);
                                            const std::int32_t wa2 = static_cast<std::int32_t>((wcur0.p0.z & 0x0F0F0F0Fu) | ha2);
                                            const std::int32_t wa3 = static_cast<std::int32_t>((wcur0.p0.w & 0x0F0F0F0Fu) | ha3);
                                            const std::int32_t wb0 = static_cast<std::int32_t>((wcur1.p0.x & 0x0F0F0F0Fu) | hb0);
                                            const std::int32_t wb1 = static_cast<std::int32_t>((wcur1.p0.y & 0x0F0F0F0Fu) | hb1);
                                            const std::int32_t wb2 = static_cast<std::int32_t>((wcur1.p0.z & 0x0F0F0F0Fu) | hb2);
                                            const std::int32_t wb3 = static_cast<std::int32_t>((wcur1.p0.w & 0x0F0F0F0Fu) | hb3);
                                            staticFor<kMoETM / 2>([&](auto P) {
                                                constexpr int r0 = P.value * 2;
                                                if (r_lim > r0)
                                                {
                                                    const float4 mt01 = *reinterpret_cast<const float4 *>(sMetaDualPtr(kb, r0));
                                                    const int4 a0 = smem.moe_dn2.comp_wide.sA[kb].a[r0][0];
                                                    int32_t d0 = rocm_integer_contract::signedDot4(a0.x, wa0, 0);
                                                    int32_t d1 = rocm_integer_contract::signedDot4(a0.x, wb0, 0);
                                                    d0 = rocm_integer_contract::signedDot4(a0.y, wa1, d0); d1 = rocm_integer_contract::signedDot4(a0.y, wb1, d1);
                                                    d0 = rocm_integer_contract::signedDot4(a0.z, wa2, d0); d1 = rocm_integer_contract::signedDot4(a0.z, wb2, d1);
                                                    d0 = rocm_integer_contract::signedDot4(a0.w, wa3, d0); d1 = rocm_integer_contract::signedDot4(a0.w, wb3, d1);
                                                    acc0[r0] = fmaf(mt01.x * s_lo_a, static_cast<float>(d0), acc0[r0]);
                                                    acc1[r0] = fmaf(mt01.x * s_lo_b, static_cast<float>(d1), acc1[r0]);
                                                    if (r_lim > r0 + 1)
                                                    {
                                                        const int4 b0 = smem.moe_dn2.comp_wide.sA[kb].a[r0 + 1][0];
                                                        int32_t e0 = rocm_integer_contract::signedDot4(b0.x, wa0, 0);
                                                        int32_t e1 = rocm_integer_contract::signedDot4(b0.x, wb0, 0);
                                                        e0 = rocm_integer_contract::signedDot4(b0.y, wa1, e0); e1 = rocm_integer_contract::signedDot4(b0.y, wb1, e1);
                                                        e0 = rocm_integer_contract::signedDot4(b0.z, wa2, e0); e1 = rocm_integer_contract::signedDot4(b0.z, wb2, e1);
                                                        e0 = rocm_integer_contract::signedDot4(b0.w, wa3, e0); e1 = rocm_integer_contract::signedDot4(b0.w, wb3, e1);
                                                        acc0[r0 + 1] = fmaf(mt01.z * s_lo_a, static_cast<float>(e0), acc0[r0 + 1]);
                                                        acc1[r0 + 1] = fmaf(mt01.z * s_lo_b, static_cast<float>(e1), acc1[r0 + 1]);
                                                    }
                                                }
                                            });
                                        }
                                        // Half 1 (high 16 elements): 1-cycle LDS qh LUT unpack wa_hi[4], wb_hi[4], then prefetch next kb!
                                        {
                                            const std::uint32_t qh0 = wcur0.p1.y;
                                            const std::uint32_t qh1 = wcur1.p1.y;
                                            const std::uint32_t ha4 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh0 & 0xFFu]);
                                            const std::uint32_t ha5 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh0 >> 8u) & 0xFFu]);
                                            const std::uint32_t ha6 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh0 >> 16u) & 0xFFu]);
                                            const std::uint32_t ha7 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh0 >> 24u]);
                                            const std::uint32_t hb4 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh1 & 0xFFu]);
                                            const std::uint32_t hb5 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh1 >> 8u) & 0xFFu]);
                                            const std::uint32_t hb6 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[(qh1 >> 16u) & 0xFFu]);
                                            const std::uint32_t hb7 = static_cast<std::uint32_t>(smem.moe_dn2.sQ2Lut[qh1 >> 24u]);
                                            std::int32_t wa4 = static_cast<std::int32_t>(((wcur0.p0.x >> 4u) & 0x0F0F0F0Fu) | ha4);
                                            std::int32_t wa5 = static_cast<std::int32_t>(((wcur0.p0.y >> 4u) & 0x0F0F0F0Fu) | ha5);
                                            std::int32_t wa6 = static_cast<std::int32_t>(((wcur0.p0.z >> 4u) & 0x0F0F0F0Fu) | ha6);
                                            std::int32_t wa7 = static_cast<std::int32_t>(((wcur0.p0.w >> 4u) & 0x0F0F0F0Fu) | ha7);
                                            std::int32_t wb4 = static_cast<std::int32_t>(((wcur1.p0.x >> 4u) & 0x0F0F0F0Fu) | hb4);
                                            std::int32_t wb5 = static_cast<std::int32_t>(((wcur1.p0.y >> 4u) & 0x0F0F0F0Fu) | hb5);
                                            std::int32_t wb6 = static_cast<std::int32_t>(((wcur1.p0.z >> 4u) & 0x0F0F0F0Fu) | hb6);
                                            std::int32_t wb7 = static_cast<std::int32_t>(((wcur1.p0.w >> 4u) & 0x0F0F0F0Fu) | hb7);
                                            __asm__ volatile("" : "+v"(wa4), "+v"(wa5), "+v"(wa6), "+v"(wa7),
                                                                  "+v"(wb4), "+v"(wb5), "+v"(wb6), "+v"(wb7));

                                            if (has_nk || (pass + 1 < p_end))
                                            {
                                                const std::uint32_t pf_col = has_nk ? colA : (colA + static_cast<std::uint32_t>(kChunkCols));
                                                const std::uint32_t pf_lin = (has_nk ? (static_cast<std::uint32_t>(kb + 1) * uN) : 0u) + pf_col;
                                                const std::uint32_t off_p0 = (pf_lin << 4u) + (pf_lin << 3u);
                                                const std::uint32_t off_p1 = off_p0 + 256u * 24u;
                                                const std::uint32_t off_s0 = (q5k_bshift + (pf_lin << 4u)) >> 3u;
                                                const std::uint32_t off_s1 = (q5k_bshift + ((pf_lin + 256u) << 4u)) >> 3u;
                                                if (cache_l2)
                                                {
                                                    wcur0.p0 = loadSAddrU4Align4(wp, off_p0);
                                                    const uint2 nqh0 = loadSAddrU2(wp, off_p0 + 16u);
                                                    wcur0.p1 = make_uint4(nqh0.x, nqh0.y, 0u, 0u);
                                                    wcur1.p0 = loadSAddrU4Align4(wp, off_p1);
                                                    const uint2 nqh1 = loadSAddrU2(wp, off_p1 + 16u);
                                                    wcur1.p1 = make_uint4(nqh1.x, nqh1.y, 0u, 0u);
                                                    sc0_u32 = loadSAddrU32Unaligned(ws, off_s0);
                                                    sc1_u32 = loadSAddrU32Unaligned(ws, off_s1);
                                                }
                                                else
                                                {
                                                    const auto pv = makeMoESlcBufferView(wp);
                                                    const auto sv = makeMoESlcBufferView(ws);
                                                    wcur0.p0 = slcBufLoadU4(pv, off_p0);
                                                    const uint2 nqh0 = slcBufLoadU2(pv, off_p0 + 16u);
                                                    wcur0.p1 = make_uint4(nqh0.x, nqh0.y, 0u, 0u);
                                                    wcur1.p0 = slcBufLoadU4(pv, off_p1);
                                                    const uint2 nqh1 = slcBufLoadU2(pv, off_p1 + 16u);
                                                    wcur1.p1 = make_uint4(nqh1.x, nqh1.y, 0u, 0u);
                                                    sc0_u32 = slcBufLoadU32(sv, off_s0);
                                                    sc1_u32 = slcBufLoadU32(sv, off_s1);
                                                }
                                                const std::uint32_t nxt_kb_ph = static_cast<std::uint32_t>(kb + 1) + dn_sb_phase;
                                                if (!has_nk || (nxt_kb_ph & 7u) == 0u)
                                                {
                                                    const std::uint32_t sb_base = has_nk ? ((nxt_kb_ph >> 3u) * uN) : 0u;
                                                    wcur0.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, sb_base + pf_col)
                                                                            : loadFastSuperblockWord<DownCB, true>(wm, sb_base + pf_col);
                                                    wcur1.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, sb_base + pf_col + 256u)
                                                                            : loadFastSuperblockWord<DownCB, true>(wm, sb_base + pf_col + 256u);
                                                }
                                            }

                                            staticFor<kMoETM / 2>([&](auto P) {
                                                constexpr int r0 = P.value * 2;
                                                if (r_lim > r0)
                                                {
                                                    const float4 mt01 = *reinterpret_cast<const float4 *>(sMetaDualPtr(kb, r0));
                                                    const int4 a1 = smem.moe_dn2.comp_wide.sA[kb].a[r0][1];
                                                    int32_t h0 = rocm_integer_contract::signedDot4(a1.x, wa4, 0);
                                                    int32_t h1 = rocm_integer_contract::signedDot4(a1.x, wb4, 0);
                                                    h0 = rocm_integer_contract::signedDot4(a1.y, wa5, h0); h1 = rocm_integer_contract::signedDot4(a1.y, wb5, h1);
                                                    h0 = rocm_integer_contract::signedDot4(a1.z, wa6, h0); h1 = rocm_integer_contract::signedDot4(a1.z, wb6, h1);
                                                    h0 = rocm_integer_contract::signedDot4(a1.w, wa7, h0); h1 = rocm_integer_contract::signedDot4(a1.w, wb7, h1);
                                                    acc0[r0] = fmaf(mt01.x * s_hi_a, static_cast<float>(h0), acc0[r0]);
                                                    acc1[r0] = fmaf(mt01.x * s_hi_b, static_cast<float>(h1), acc1[r0]);
                                                    if (r_lim > r0 + 1)
                                                    {
                                                        const int4 b1 = smem.moe_dn2.comp_wide.sA[kb].a[r0 + 1][1];
                                                        int32_t g0 = rocm_integer_contract::signedDot4(b1.x, wa4, 0);
                                                        int32_t g1 = rocm_integer_contract::signedDot4(b1.x, wb4, 0);
                                                        g0 = rocm_integer_contract::signedDot4(b1.y, wa5, g0); g1 = rocm_integer_contract::signedDot4(b1.y, wb5, g1);
                                                        g0 = rocm_integer_contract::signedDot4(b1.z, wa6, g0); g1 = rocm_integer_contract::signedDot4(b1.z, wb6, g1);
                                                        g0 = rocm_integer_contract::signedDot4(b1.w, wa7, g0); g1 = rocm_integer_contract::signedDot4(b1.w, wb7, g1);
                                                        acc0[r0 + 1] = fmaf(mt01.z * s_hi_a, static_cast<float>(g0), acc0[r0 + 1]);
                                                        acc1[r0 + 1] = fmaf(mt01.z * s_hi_b, static_cast<float>(g1), acc1[r0 + 1]);
                                                    }
                                                }
                                            });
                                        }
                                        continue;
                                    }
                                    if constexpr (DownCB == 7 && Coded)
                                    {
                                        // Hot Q5_K DualOut (43/48 layers of UD-Q4_K_XL):
                                        //   - Pure uint16_t sc0_u16/sc1_u16 across cache_l2 merge -> ZERO post-prefetch vmcnt stall!
                                        //   - GFX9 v_pk_add_f16 + v_fma_mix_f32 (-2 VGPRs, exact 0-ULP scale/min!)
                                        //   - Paired float4 ds_read_b128 on sMeta (2x fewer sMeta LDS reads!)
                                        // (N & 511) == 0 guarantees (kb * uN + colA) & 1u == colA & 1u!
                                        const std::uint32_t sh = (q5k_bshift + ((colA & 1u) << 2u)) & 7u;
                                        const std::uint32_t ca = (static_cast<std::uint32_t>(sc0_u16) >> sh) & 0xFFFu;
                                        const std::uint32_t cb = (static_cast<std::uint32_t>(sc1_u16) >> sh) & 0xFFFu;
                                        const float da = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur0.mn_raw & 0xFFFFu)));
                                        const float dmina = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur0.mn_raw >> 16u)));
                                        const float db_f = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur1.mn_raw & 0xFFFFu)));
                                        const float dminb = __half2float(__ushort_as_half(static_cast<std::uint16_t>(wcur1.mn_raw >> 16u)));
                                        std::uint32_t pk_a = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(da * static_cast<float>(ca & 63u))))
                                                           | (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn((-dmina) * static_cast<float>((ca >> 6u) & 63u)))) << 16u);
                                        std::uint32_t pk_b = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(db_f * static_cast<float>(cb & 63u))))
                                                           | (static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn((-dminb) * static_cast<float>((cb >> 6u) & 63u)))) << 16u);
                                        __asm__("v_pk_add_f16 %0, %0, 0\n\t"
                                                "v_pk_add_f16 %1, %1, 0"
                                                : "+v"(pk_a), "+v"(pk_b));
                                        int32_t wa[8], wb[8];
                                        auto unpackQ5Payload = [](const uint4 &p0, std::uint32_t qh, int32_t w[8]) __attribute__((always_inline)) {
                                            const std::uint32_t r[4] = {p0.x, p0.y, p0.z, p0.w};
                                            #pragma unroll
                                            for (int g = 0; g < 4; ++g)
                                            {
                                                const std::uint32_t lo = r[g] & 0x0F0F0F0Fu;
                                                const std::uint32_t hi = (r[g] >> 4u) & 0x0F0F0F0Fu;
                                                const std::uint32_t h_lo = (qh >> (g * 4)) & 0xFu;
                                                const std::uint32_t h_hi = (qh >> (g * 4 + 16)) & 0xFu;
                                                std::uint32_t m_lo, m_hi;
                                                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_lo) : "s"(0x00204081u), "v"(h_lo));
                                                __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(m_hi) : "s"(0x00204081u), "v"(h_hi));
                                                w[g]     = static_cast<int32_t>(lo | ((m_lo & 0x01010101u) << 4u));
                                                w[g + 4] = static_cast<int32_t>(hi | ((m_hi & 0x01010101u) << 4u));
                                            }
                                        };
                                        unpackQ5Payload(wcur0.p0, wcur0.qh, wa);
                                        unpackQ5Payload(wcur1.p0, wcur1.qh, wb);
                                        __asm__ volatile("" : "+v"(wa[0]), "+v"(wa[1]), "+v"(wa[2]), "+v"(wa[3]),
                                                              "+v"(wa[4]), "+v"(wa[5]), "+v"(wa[6]), "+v"(wa[7]), "+v"(pk_a),
                                                              "+v"(wb[0]), "+v"(wb[1]), "+v"(wb[2]), "+v"(wb[3]),
                                                              "+v"(wb[4]), "+v"(wb[5]), "+v"(wb[6]), "+v"(wb[7]), "+v"(pk_b));

                                        if (has_nk || (pass + 1 < p_end))
                                        {
                                            const std::uint32_t pf_col = has_nk ? colA : (colA + static_cast<std::uint32_t>(kChunkCols));
                                            const std::uint32_t pf_lin = (has_nk ? (static_cast<std::uint32_t>(kb + 1) * uN) : 0u) + pf_col;
                                            const std::uint32_t off_p0 = (pf_lin << 4u) + (pf_lin << 2u);
                                            const std::uint32_t off_p1 = off_p0 + 256u * 20u;
                                            const std::uint32_t off_s0 = pf_lin + ((pf_lin + q5k_bshift_bit) >> 1u);
                                            const std::uint32_t off_s1 = (pf_lin + 256u) + (((pf_lin + 256u) + q5k_bshift_bit) >> 1u);
                                            if (cache_l2)
                                            {
                                                wcur0.p0 = loadSAddrU4(wp, off_p0);
                                                wcur0.qh = loadSAddrU32(wp, off_p0 + 16u);
                                                wcur1.p0 = loadSAddrU4(wp, off_p1);
                                                wcur1.qh = loadSAddrU32(wp, off_p1 + 16u);
                                                sc0_u16 = loadSAddrU16Unaligned(ws, off_s0);
                                                sc1_u16 = loadSAddrU16Unaligned(ws, off_s1);
                                            }
                                            else
                                            {
                                                const auto pv = makeMoESlcBufferView(wp);
                                                const auto sv = makeMoESlcBufferView(ws);
                                                wcur0.p0 = slcBufLoadU4(pv, off_p0);
                                                wcur0.qh = slcBufLoadU32(pv, off_p0 + 16u);
                                                wcur1.p0 = slcBufLoadU4(pv, off_p1);
                                                wcur1.qh = slcBufLoadU32(pv, off_p1 + 16u);
                                                sc0_u16 = slcBufLoadU16(sv, off_s0);
                                                sc1_u16 = slcBufLoadU16(sv, off_s1);
                                            }
                                            const std::uint32_t nxt_kb_ph = static_cast<std::uint32_t>(kb + 1) + dn_sb_phase;
                                            if (!has_nk || (nxt_kb_ph & 7u) == 0u)
                                            {
                                                const std::uint32_t sb_base = has_nk ? ((nxt_kb_ph >> 3u) * uN) : 0u;
                                                wcur0.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, sb_base + pf_col)
                                                                        : loadFastSuperblockWord<DownCB, true>(wm, sb_base + pf_col);
                                                wcur1.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, sb_base + pf_col + 256u)
                                                                        : loadFastSuperblockWord<DownCB, true>(wm, sb_base + pf_col + 256u);
                                            }
                                        }

                                        int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                        __asm__("" : "+s"(r_lim));
#endif
                                        auto mixScaleMin = [](std::uint32_t pk, float d_f, float mt_y) __attribute__((always_inline)) -> float {
                                            float t;
                                            __asm__("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]\n\t"
                                                    "v_fma_mix_f32 %0, %1, %3, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]"
                                                    : "=&v"(t)
                                                    : "v"(pk), "v"(mt_y), "v"(d_f));
                                            return t;
                                        };
                                        auto runOneRow = [&](int r_idx, float mx, float my) __attribute__((always_inline)) {
                                            const int4 a0 = smem.moe_dn2.comp_wide.sA[kb].a[r_idx][0];
                                            const int4 a1 = smem.moe_dn2.comp_wide.sA[kb].a[r_idx][1];
                                            int32_t d0 = rocm_integer_contract::signedDot4(a0.x, wa[0], 0);
                                            int32_t d1 = rocm_integer_contract::signedDot4(a0.x, wb[0], 0);
                                            d0 = rocm_integer_contract::signedDot4(a0.y, wa[1], d0); d1 = rocm_integer_contract::signedDot4(a0.y, wb[1], d1);
                                            d0 = rocm_integer_contract::signedDot4(a0.z, wa[2], d0); d1 = rocm_integer_contract::signedDot4(a0.z, wb[2], d1);
                                            d0 = rocm_integer_contract::signedDot4(a0.w, wa[3], d0); d1 = rocm_integer_contract::signedDot4(a0.w, wb[3], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.x, wa[4], d0); d1 = rocm_integer_contract::signedDot4(a1.x, wb[4], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.y, wa[5], d0); d1 = rocm_integer_contract::signedDot4(a1.y, wb[5], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.z, wa[6], d0); d1 = rocm_integer_contract::signedDot4(a1.z, wb[6], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.w, wa[7], d0); d1 = rocm_integer_contract::signedDot4(a1.w, wb[7], d1);
                                            acc0[r_idx] = fmaf(mx, mixScaleMin(pk_a, static_cast<float>(d0), my), acc0[r_idx]);
                                            acc1[r_idx] = fmaf(mx, mixScaleMin(pk_b, static_cast<float>(d1), my), acc1[r_idx]);
                                        };
                                        staticFor<kMoETM / 2>([&](auto P) {
                                            constexpr int r0 = P.value * 2;
                                            if (r_lim > r0)
                                            {
                                                const float4 mt01 = *reinterpret_cast<const float4 *>(sMetaDualPtr(kb, r0));
                                                runOneRow(r0, mt01.x, mt01.y);
                                                if (r_lim > r0 + 1)
                                                    runOneRow(r0 + 1, mt01.z, mt01.w);
                                            }
                                        });
                                        continue;
                                    }
                                    int32_t wa[8], wb[8];
                                    float sca = 0.0f, mna = 0.0f, scb = 0.0f, mnb = 0.0f;
                                    const std::uint32_t sb0_cur = Coded ? wcur0.mn_raw : 0u;
                                    const std::uint32_t sb1_cur = Coded ? wcur1.mn_raw : 0u;
                                    const auto *q2_lut_p = kUseQ2Lds
                                        ? reinterpret_cast<const std::uint32_t *>(smem.moe_dn2.sQ2Lut)
                                        : nullptr;
                                    unpackFastWeightBlock<DownCB, false, Coded, kUseQ2Lds, kDnMetaNT, false, false>(
                                        wcur0, wa, sca, mna, wm, fixed_lay, colA, static_cast<std::uint32_t>(kb), uN,
                                        Coded, sb0_cur, q2_lut_p, nullptr, nullptr, 0.0f, 0.0f);
                                    unpackFastWeightBlock<DownCB, false, Coded, kUseQ2Lds, kDnMetaNT, false, false>(
                                        wcur1, wb, scb, mnb, wm, fixed_lay, colA + 256u, static_cast<std::uint32_t>(kb), uN,
                                        Coded, sb1_cur, q2_lut_p, nullptr, nullptr, 0.0f, 0.0f);
                                    if constexpr (kFastIsAsym<DownCB>)
                                        __asm__ volatile("" : "+v"(wa[0]), "+v"(wa[1]), "+v"(wa[2]), "+v"(wa[3]),
                                                              "+v"(wa[4]), "+v"(wa[5]), "+v"(wa[6]), "+v"(wa[7]), "+v"(sca), "+v"(mna),
                                                              "+v"(wb[0]), "+v"(wb[1]), "+v"(wb[2]), "+v"(wb[3]),
                                                              "+v"(wb[4]), "+v"(wb[5]), "+v"(wb[6]), "+v"(wb[7]), "+v"(scb), "+v"(mnb));
                                    else
                                        __asm__ volatile("" : "+v"(wa[0]), "+v"(wa[1]), "+v"(wa[2]), "+v"(wa[3]),
                                                              "+v"(wa[4]), "+v"(wa[5]), "+v"(wa[6]), "+v"(wa[7]), "+v"(sca),
                                                              "+v"(wb[0]), "+v"(wb[1]), "+v"(wb[2]), "+v"(wb[3]),
                                                              "+v"(wb[4]), "+v"(wb[5]), "+v"(wb[6]), "+v"(wb[7]), "+v"(scb));

                                    // Overwrite wcur0/wcur1 (reusing mn_raw for superblock words when coded -> 0B spills!).
                                    if (has_nk || (pass + 1 < p_end))
                                    {
                                        const std::uint32_t pf_col = has_nk ? colA : (colA + static_cast<std::uint32_t>(kChunkCols));
                                        const std::uint32_t pf_lin = (has_nk ? (static_cast<std::uint32_t>(kb + 1) * uN) : 0u) + pf_col;
                                        if (cache_l2)
                                        {
                                            fetchFastWeightBlockPtrsU32<DownCB, false, false, kHotMetaNT, false>(wp, ws, wm, fixed_lay, pf_lin, 0u, uN, wcur0);
                                            fetchFastWeightBlockPtrsU32<DownCB, false, false, kHotMetaNT, false>(wp, ws, wm, fixed_lay, pf_lin + 256u, 0u, uN, wcur1);
                                        }
                                        else
                                        {
                                            fetchFastWeightBlockPtrsU32<DownCB, true, false, kColdMetaNT, true>(wp, ws, wm, fixed_lay, pf_lin, 0u, uN, wcur0);
                                            fetchFastWeightBlockPtrsU32<DownCB, true, false, kColdMetaNT, true>(wp, ws, wm, fixed_lay, pf_lin + 256u, 0u, uN, wcur1);
                                        }
                                        if constexpr (Coded)
                                        {
                                            const std::uint32_t nxt_kb_ph = static_cast<std::uint32_t>(kb + 1) + dn_sb_phase;
                                            if (!has_nk || (nxt_kb_ph & 7u) == 0u)
                                            {
                                                const std::uint32_t sb_base = has_nk ? ((nxt_kb_ph >> 3u) * uN) : 0u;
                                                wcur0.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, sb_base + pf_col)
                                                                        : loadFastSuperblockWord<DownCB, true>(wm, sb_base + pf_col);
                                                wcur1.mn_raw = cache_l2 ? loadFastSuperblockWord<DownCB, false>(wm, sb_base + pf_col + 256u)
                                                                        : loadFastSuperblockWord<DownCB, true>(wm, sb_base + pf_col + 256u);
                                            }
                                        }
                                    }

                                    int r_lim = rows;
#if defined(__HIP_DEVICE_COMPILE__)
                                    __asm__("" : "+s"(r_lim));
#endif
                                    if constexpr (DownCB == 4 || DownCB == 26 || DownCB == 19)
                                    {
                                        auto runDnRow = [&](int r_idx, float mx) __attribute__((always_inline)) {
                                            const int4 a0 = smem.moe_dn2.comp_wide.sA[kb].a[r_idx][0];
                                            const int4 a1 = smem.moe_dn2.comp_wide.sA[kb].a[r_idx][1];
                                            int32_t d0 = rocm_integer_contract::signedDot4(a0.x, wa[0], 0);
                                            int32_t d1 = rocm_integer_contract::signedDot4(a0.x, wb[0], 0);
                                            d0 = rocm_integer_contract::signedDot4(a0.y, wa[1], d0); d1 = rocm_integer_contract::signedDot4(a0.y, wb[1], d1);
                                            d0 = rocm_integer_contract::signedDot4(a0.z, wa[2], d0); d1 = rocm_integer_contract::signedDot4(a0.z, wb[2], d1);
                                            d0 = rocm_integer_contract::signedDot4(a0.w, wa[3], d0); d1 = rocm_integer_contract::signedDot4(a0.w, wb[3], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.x, wa[4], d0); d1 = rocm_integer_contract::signedDot4(a1.x, wb[4], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.y, wa[5], d0); d1 = rocm_integer_contract::signedDot4(a1.y, wb[5], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.z, wa[6], d0); d1 = rocm_integer_contract::signedDot4(a1.z, wb[6], d1);
                                            d0 = rocm_integer_contract::signedDot4(a1.w, wa[7], d0); d1 = rocm_integer_contract::signedDot4(a1.w, wb[7], d1);
                                            if constexpr (DownCB == 26)
                                            {
                                                acc0[r_idx] = device_fp32_contract::add(
                                                    acc0[r_idx], device_fp32_contract::multiply(
                                                        device_fp32_contract::multiply(mx, sca), static_cast<float>(d0)));
                                                acc1[r_idx] = device_fp32_contract::add(
                                                    acc1[r_idx], device_fp32_contract::multiply(
                                                        device_fp32_contract::multiply(mx, scb), static_cast<float>(d1)));
                                            }
                                            else
                                            {
                                                acc0[r_idx] = fmaf(mx * sca, static_cast<float>(d0), acc0[r_idx]);
                                                acc1[r_idx] = fmaf(mx * scb, static_cast<float>(d1), acc1[r_idx]);
                                            }
                                        };
                                        staticFor<kMoETM / 2>([&](auto P) {
                                            constexpr int r0 = P.value * 2;
                                            if (r_lim > r0)
                                            {
                                                const float4 mt01 = *reinterpret_cast<const float4 *>(sMetaDualPtr(kb, r0));
                                                runDnRow(r0, mt01.x);
                                                if (r_lim > r0 + 1)
                                                    runDnRow(r0 + 1, mt01.z);
                                            }
                                        });
                                    }
                                    else
                                    {
                                        staticFor<kMoETM>([&](auto R) {
                                            constexpr int r = R.value;
                                            if (r_lim > r)
                                            {
                                                const int4 a0 = smem.moe_dn2.comp_wide.sA[kb].a[r][0];
                                                const int4 a1 = smem.moe_dn2.comp_wide.sA[kb].a[r][1];
                                                const float2 mt = *sMetaDualPtr(kb, r);
                                                int32_t d0 = rocm_integer_contract::signedDot4(a0.x, wa[0], 0);
                                                int32_t d1 = rocm_integer_contract::signedDot4(a0.x, wb[0], 0);
                                                d0 = rocm_integer_contract::signedDot4(a0.y, wa[1], d0); d1 = rocm_integer_contract::signedDot4(a0.y, wb[1], d1);
                                                d0 = rocm_integer_contract::signedDot4(a0.z, wa[2], d0); d1 = rocm_integer_contract::signedDot4(a0.z, wb[2], d1);
                                                d0 = rocm_integer_contract::signedDot4(a0.w, wa[3], d0); d1 = rocm_integer_contract::signedDot4(a0.w, wb[3], d1);
                                                if constexpr (kFastIsDualSym<DownCB>)
                                                {
                                                    int32_t h0 = rocm_integer_contract::signedDot4(a1.x, wa[4], 0);
                                                    int32_t h1 = rocm_integer_contract::signedDot4(a1.x, wb[4], 0);
                                                    h0 = rocm_integer_contract::signedDot4(a1.y, wa[5], h0); h1 = rocm_integer_contract::signedDot4(a1.y, wb[5], h1);
                                                    h0 = rocm_integer_contract::signedDot4(a1.z, wa[6], h0); h1 = rocm_integer_contract::signedDot4(a1.z, wb[6], h1);
                                                    h0 = rocm_integer_contract::signedDot4(a1.w, wa[7], h0); h1 = rocm_integer_contract::signedDot4(a1.w, wb[7], h1);
                                                    acc0[r] = fmaf(mt.x * sca, static_cast<float>(d0), acc0[r]);
                                                    acc1[r] = fmaf(mt.x * scb, static_cast<float>(d1), acc1[r]);
                                                    acc0[r] = fmaf(mt.x * mna, static_cast<float>(h0), acc0[r]);
                                                    acc1[r] = fmaf(mt.x * mnb, static_cast<float>(h1), acc1[r]);
                                                }
                                                else
                                                {
                                                    d0 = rocm_integer_contract::signedDot4(a1.x, wa[4], d0); d1 = rocm_integer_contract::signedDot4(a1.x, wb[4], d1);
                                                    d0 = rocm_integer_contract::signedDot4(a1.y, wa[5], d0); d1 = rocm_integer_contract::signedDot4(a1.y, wb[5], d1);
                                                    d0 = rocm_integer_contract::signedDot4(a1.z, wa[6], d0); d1 = rocm_integer_contract::signedDot4(a1.z, wb[6], d1);
                                                    d0 = rocm_integer_contract::signedDot4(a1.w, wa[7], d0); d1 = rocm_integer_contract::signedDot4(a1.w, wb[7], d1);
                                                    if constexpr (!kFastIsAsym<DownCB>)
                                                    {
                                                        acc0[r] = fmaf(mt.x * sca, static_cast<float>(d0), acc0[r]);
                                                        acc1[r] = fmaf(mt.x * scb, static_cast<float>(d1), acc1[r]);
                                                    }
                                                    else
                                                    {
                                                        acc0[r] = fmaf(mt.x, fmaf(sca, static_cast<float>(d0), mna * mt.y), acc0[r]);
                                                        acc1[r] = fmaf(mt.x, fmaf(scb, static_cast<float>(d1), mnb * mt.y), acc1[r]);
                                                    }
                                                }
                                            }
                                        });
                                    }
                                }

                                // Disjoint sOutDual is strictly per-wave for bpr<=6 -> ZERO __syncthreads() between 512-col passes!
                                // Wide bpr (7..16) overlays comp_wide with sOutDual (1 pass/WI) -> 1 __syncthreads() before writing sOutDual.
                                if (wide_bpr)
                                    __syncthreads();
                                using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                                const int st_tid = freshTid();
                                const int wv = st_tid >> 6;
                                const int ln = st_tid & 63;
                                staticFor<kMoETM>([&](auto R) {
                                    if (R.value < rows)
                                    {
                                        const __half h0 = __float2half_rn(acc0[R.value]);
                                        const __half h1 = __float2half_rn(acc1[R.value]);
                                        std::uint16_t b0, b1;
                                        std::memcpy(&b0, &h0, sizeof(b0));
                                        std::memcpy(&b1, &h1, sizeof(b1));
                                        const int dc = ln ^ ((R.value & 7) << 3);
                                        smem.moe_dn2.sOutDual[0][wv][R.value][dc] = b0;
                                        smem.moe_dn2.sOutDual[1][wv][R.value][dc] = b1;
                                    }
                                });
                                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                auto *rp_h = reinterpret_cast<std::uint16_t *>(inv.route_partials);
                                const int r_loc = ln >> 3;
                                const int c8 = (ln & 7) << 3;
                                staticFor<kMoETM / 8>([&](auto I) {
                                    const int r = r_loc + I.value * 8;
                                    if (r < rows)
                                    {
                                        const int orig_slot = smem.moe_dn2.sSlot[r];
                                        const int sc = c8 ^ ((r & 7) << 3);
                                        const u32x4 v0 = *reinterpret_cast<const u32x4 *>(&smem.moe_dn2.sOutDual[0][wv][r][sc]);
                                        const u32x4 v1 = *reinterpret_cast<const u32x4 *>(&smem.moe_dn2.sOutDual[1][wv][r][sc]);
                                        __builtin_nontemporal_store(
                                            v0,
                                            reinterpret_cast<u32x4 *>(
                                                &rp_h[static_cast<std::size_t>(orig_slot) * static_cast<std::size_t>(N) + col_start + wv * 64 + c8]));
                                        __builtin_nontemporal_store(
                                            v1,
                                            reinterpret_cast<u32x4 *>(
                                                &rp_h[static_cast<std::size_t>(orig_slot) * static_cast<std::size_t>(N) + col_start + kThreads + wv * 64 + c8]));
                                    }
                                });
                                if (pass + 1 < p_end)
                                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            }
                        };
                        if constexpr (kFastIsSBCodedCapable<DownCB>)
                        {
                            if (dn_coded)
                                runDualPasses.template operator()<true>();
                            else
                                runDualPasses.template operator()<false>();
                        }
                        else
                        {
                            runDualPasses.template operator()<false>();
                        }
                        __syncthreads();
                    }
                    return;
                }
            }
        }
#endif
#if defined(__GFX9__)
        const bool use_tm24 = (!ShortChunk && bpr >= 1 && bpr <= kMoEKB && !kDualOutCapable && DownCB != 24);
#else
        const bool use_tm24 = (!ShortChunk && bpr >= 1 && bpr <= kMoEKB);
#endif
        const int num_tiles = use_tm24 ? num_tiles_24 : num_tiles_16;
        if (num_tiles <= 0) return;
        const std::size_t tile_stride = static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.top_k) +
                                        static_cast<std::size_t>(inv.num_experts);
        constexpr int kDownChunkCols = kThreads * 5;
        const int n_col_chunks = (N + kDownChunkCols - 1) / kDownChunkCols;
        const int total_work = num_tiles * n_col_chunks;

        #pragma unroll 1
        while (true)
        {
            const int tid0 = freshTid();
            if (tid0 == 0)
            {
                auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]) + 1;
                smem.moe_dn.ti = atomicAdd(nt, 1);
            }
            __syncthreads();
            const int wi = __builtin_amdgcn_readfirstlane(smem.moe_dn.ti);
            if (wi >= total_work) break;

            const int cc = wi % n_col_chunks;
            const int ti = wi / n_col_chunks;
            const int col_start = cc * kDownChunkCols;
            const int col_end = min(N, col_start + kDownChunkCols);

#if defined(__GFX9__)
            constexpr int kFastTM = (!ShortChunk && DownCB != 24) ? kMoEDnTM : kMoETM;
#else
            constexpr int kFastTM = (!ShortChunk) ? kMoEDnTM : kMoETM;
#endif
            const int cur_tm = use_tm24 ? kFastTM : kMoETM;
            int eid, frow, cnt, off, rows;
            {
                auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                const auto *tiles_ptr = reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[16]) +
                                        (use_tm24 ? tile_stride : 0u);
                const std::uint32_t pt = __builtin_amdgcn_readfirstlane(tiles_ptr[ti]);
                eid = static_cast<int>(pt & 0xFFFFu);
                frow = static_cast<int>(pt >> 16u);
                cnt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[13])[eid]);
                off = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14])[eid]);
                rows = __builtin_amdgcn_readfirstlane(min(cur_tm, cnt - frow));
                if (tid0 < rows)
                {
                    const int orig_slot = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[17])[off + frow + tid0];
                    smem.moe_dn.sSlot[tid0] = orig_slot;
                    if (!inv.route_partials_internal_fp16)
                        smem.moe_dn.sW[tid0] = inv.route_partials_unweighted ? 1.0f : inv.routing_weights_out[orig_slot];
                }
            }
            const DeviceNativeQuantisedMatrixDesc desc = bank_experts ? bank_experts[eid].down : inv.direct_down_descs[eid];

            {
                if (desc.codebook_id != DownCB) __builtin_trap();
#if defined(__GFX9__)
                // DualOut handles both PerBlock & SuperblockCoded on all kDualOutCapable codebooks (incl. Q4_K/Q5_K)
                // for all bpr=1..16; non-DualOut codebooks use runColStream. On wide-block Q6_K/IQ4_XS (always
                // SuperblockCoded in GGUF), instantiating only Coded=true in runColStream keeps SGPR spill lanes <= 128
                // (2 spill VGPRs -> 0B spills on gfx906); rare PerBlock Q6_K/IQ4_XS uses the general 1Col loop below.
                constexpr bool kUseRunColStreamPath = (!kDualOutCapable);
                constexpr bool kRcsCodedOnly = (DownCB == 8 || DownCB == 24);
                const bool use_rcs = kUseRunColStreamPath && (bpr >= 1 && bpr <= kMoEKB) &&
                    (!kRcsCodedOnly ||
                     (::llaminar2::nativeQuantisedLayoutRepresentation(desc.metadata_layout) ==
                      ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded));
#else
                constexpr bool kUseRunColStreamPath = true;
                constexpr bool kRcsCodedOnly = false;
                const bool use_rcs = (bpr >= 1 && bpr <= kMoEKB);
#endif
                if (use_rcs)
                {
                    if constexpr (kUseRunColStreamPath)
                    {
                    // Hoist col_init kb=0 weight HBM fetch BEFORE sA staging so it overlaps with sA loads + __syncthreads()!
                    const uint8_t *wp = readfirstlanePtr(desc.payload);
                    const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(desc.scales));
                    const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(desc.mins));
                    const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.metadata_layout));
                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    const bool dn_coded = kFastIsSBCodedCapable<DownCB> &&
                        (::llaminar2::nativeQuantisedLayoutRepresentation(w_lay) ==
                         ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded);
                    FastWeightBlock<DownCB> wcur{};
                    std::uint32_t sb_cur = 0u;
                    {
                        const int col_init = col_start + freshTid();
                        if (col_init < col_end)
                        {
                            fetchFastWeightBlockPtrsU32<DownCB, true, true, true, true>(wp, ws, wm, w_lay, static_cast<std::uint32_t>(col_init), 0u, uN, wcur);
                            if (dn_coded) sb_cur = loadFastSuperblockWord<DownCB, true>(wm, static_cast<std::uint32_t>(col_init));
                        }
                    }
                    // General K <= 192 (1 <= bpr <= 6): division-free burst staging into [0..bpr-1]!
                    const int r_st = tid0 >> 3;
                    const int kb_st = tid0 & 7;
                    if (r_st < rows && kb_st < bpr)
                    {
                        const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                        const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, K);
                        const std::size_t q8_bytes = align64(max_slots * K);
                        const std::size_t sc_bytes = align64(max_slots * static_cast<std::size_t>(bpr) * sizeof(float));
                        const auto *b2 = static_cast<const std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                        const auto *act_q8 = reinterpret_cast<const int8_t *>(b2 + 2u * gu_bytes);
                        const auto *act_scales = reinterpret_cast<const float *>(b2 + 2u * gu_bytes + q8_bytes);
                        const auto *act_sums = reinterpret_cast<const std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                        const std::size_t alin = static_cast<std::size_t>(off + frow + r_st) * static_cast<std::size_t>(bpr) + static_cast<std::size_t>(kb_st);
                        const int4 *ap = reinterpret_cast<const int4 *>(act_q8 + alin * 32u);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const float sc = act_scales[alin];
                        const std::int32_t sm = kFastIsAsym<DownCB> ? act_sums[alin] : 0;
                        smem.moe_dn.sA[kb_st].a[r_st][0] = a0;
                        smem.moe_dn.sA[kb_st].a[r_st][1] = a1;
                        smem.moe_dn.sMeta[kb_st][r_st] = make_float2(sc, static_cast<float>(sm));
                    }
                    __syncthreads();

                    // Hoist PerBlock vs SuperblockCoded outside the col0/kb hot loop so Q5_1/Q5_K/IQ4_XS
                    // each compile to 100% branch-free saddr global_load ISA with zero 64-bit vaddr fallback!
                    auto runColStream = [&]<bool Coded>() __attribute__((always_inline)) {
                        const std::uint8_t fixed_lay = Coded ? static_cast<std::uint8_t>(w_lay | 0x80u) : static_cast<std::uint8_t>(0u);
                        const std::uint32_t dn_sb_split = 8u - ::llaminar2::nativeQuantisedLayoutPhase(w_lay);
                        #pragma unroll 1
                        for (int col0 = col_start; col0 < col_end; col0 += kThreads)
                        {
                            const int col = col0 + freshTid();
                            const bool owns = (col < col_end);
                            float acc[kFastTM];
                            staticFor<kFastTM>([&](auto R) { acc[R.value] = 0.0f; });
                            float pre_d = 0.0f, pre_dmin = 0.0f;
                            if constexpr (Coded)
                            {
                                pre_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_cur & 0xFFFFu)));
                                if constexpr (kFastSBHasDmin<DownCB>)
                                    pre_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_cur >> 16u)));
                            }

                            #pragma unroll 1
                            for (int kb = 0; kb < bpr; ++kb)
                            {
                                if constexpr (Coded)
                                {
                                    if (static_cast<std::uint32_t>(kb) == dn_sb_split)
                                    {
                                        pre_d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_cur & 0xFFFFu)));
                                        if constexpr (kFastSBHasDmin<DownCB>)
                                            pre_dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_cur >> 16u)));
                                    }
                                }
                                // Materialize w[0..7] + wf_sc before issuing the next-kb prefetch into a distinct wnext
                                // so LLVM SIInsertWaitcnts waits on wcur before issuing wnext instead of draining wnext inside v_dot4.
                                int32_t w[8];
                                float wf_sc = 0.0f, wf_mn = 0.0f;
                                const std::uint32_t cur_lin = static_cast<std::uint32_t>(kb) * uN + (owns ? static_cast<std::uint32_t>(col) : 0u);
                                unpackFastWeightBlock<DownCB, true, true, false, true, false, Coded>(
                                    wcur, w, wf_sc, wf_mn, wm, fixed_lay, cur_lin, static_cast<std::uint32_t>(kb), uN,
                                    true, sb_cur, dn_iq3_grid, dn_iq2_grid, nullptr, pre_d, pre_dmin);
#if defined(__HIP_DEVICE_COMPILE__)
                                if constexpr (kFastIsAsym<DownCB> || kFastIsDualSym<DownCB>)
                                    __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                          "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                          "+v"(wf_sc), "+v"(wf_mn));
                                else
                                    __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                          "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                          "+v"(wf_sc));
#endif
#if defined(__GFX9__)
                                FastWeightBlock<DownCB> wnext;
                                const bool has_nk = (kb + 1 < bpr);
                                const bool pf_uniform = has_nk ? (col0 + kThreads <= col_end) : (col0 + 2 * kThreads <= col_end);
                                if (__builtin_expect(pf_uniform, 1) || (has_nk ? owns : (col + kThreads < col_end)))
                                {
                                    const std::uint32_t pf_blk = has_nk ? static_cast<std::uint32_t>(kb + 1) : 0u;
                                    const std::uint32_t pf_col = has_nk ? static_cast<std::uint32_t>(col) : static_cast<std::uint32_t>(col + kThreads);
                                    const std::uint32_t pf_lin = pf_blk * uN + pf_col;
                                    fetchFastWeightBlockPtrsU32<DownCB, true, true, true, true>(wp, ws, wm, fixed_lay, pf_lin, pf_blk, uN, wnext);
                                    if constexpr (Coded)
                                    {
                                        if (!has_nk || static_cast<std::uint32_t>(kb + 1) == dn_sb_split)
                                        {
                                            const std::uint32_t sb_idx = has_nk ? (uN + pf_col) : pf_col;
                                            sb_cur = loadFastSuperblockWord<DownCB, true>(wm, sb_idx);
                                        }
                                    }
                                }
#endif

#if defined(__GFX9__)
                                staticFor<kFastTM / 2>([&](auto P) {
                                    constexpr int r0 = P.value * 2;
                                    if (rows > r0)
                                    {
                                        const int4 a00 = smem.moe_dn.sA[kb].a[r0][0];
                                        const int4 a10 = smem.moe_dn.sA[kb].a[r0 + 1][0];
                                        int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                        int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                        d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                        d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                        d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                        const int4 a01 = smem.moe_dn.sA[kb].a[r0][1];
                                        const int4 a11 = smem.moe_dn.sA[kb].a[r0 + 1][1];
                                        if constexpr (kFastIsDualSym<DownCB>)
                                        {
                                            int32_t h0 = rocm_integer_contract::signedDot4(a01.x, w[4], 0);
                                            int32_t h1 = rocm_integer_contract::signedDot4(a11.x, w[4], 0);
                                            h0 = rocm_integer_contract::signedDot4(a01.y, w[5], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.y, w[5], h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.z, w[6], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.z, w[6], h1);
                                            h0 = rocm_integer_contract::signedDot4(a01.w, w[7], h0);
                                            h1 = rocm_integer_contract::signedDot4(a11.w, w[7], h1);
                                            const float2 m0 = smem.moe_dn.sMeta[kb][r0];
                                            const float2 m1 = smem.moe_dn.sMeta[kb][r0 + 1];
                                            acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                            acc[r0] = fmaf(m0.x * wf_mn, static_cast<float>(h0), acc[r0]);
                                            acc[r0 + 1] = fmaf(m1.x * wf_mn, static_cast<float>(h1), acc[r0 + 1]);
                                        }
                                        else
                                        {
                                            d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                            d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                            d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                            const float2 m0 = smem.moe_dn.sMeta[kb][r0];
                                            const float2 m1 = smem.moe_dn.sMeta[kb][r0 + 1];
                                            if constexpr (!kFastIsAsym<DownCB>)
                                            {
                                                acc[r0] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r0]);
                                                acc[r0 + 1] = fmaf(m1.x * wf_sc, static_cast<float>(d1), acc[r0 + 1]);
                                            }
                                            else
                                            {
                                                acc[r0] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r0]);
                                                acc[r0 + 1] = fmaf(m1.x, fmaf(wf_sc, static_cast<float>(d1), wf_mn * m1.y), acc[r0 + 1]);
                                            }
                                        }
                                    }
                                });
                                wcur = wnext;
#else
                                // Single-row LDS staging + sched_barrier keeps wcur non-overlapping with w[0..7]+a0 on gfx1100 (0B spills!).
                                staticFor<kFastTM>([&](auto R) {
                                    constexpr int r = R.value;
                                    if (rows > r)
                                    {
                                        const int4 a0 = smem.moe_dn.sA[kb].a[r][0];
                                        int32_t d0 = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                                        d0 = rocm_integer_contract::signedDot4(a0.y, w[1], d0);
                                        d0 = rocm_integer_contract::signedDot4(a0.z, w[2], d0);
                                        d0 = rocm_integer_contract::signedDot4(a0.w, w[3], d0);
                                        const int4 a1 = smem.moe_dn.sA[kb].a[r][1];
                                        if constexpr (kFastIsDualSym<DownCB>)
                                        {
                                            int32_t h0 = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                                            h0 = rocm_integer_contract::signedDot4(a1.y, w[5], h0);
                                            h0 = rocm_integer_contract::signedDot4(a1.z, w[6], h0);
                                            h0 = rocm_integer_contract::signedDot4(a1.w, w[7], h0);
                                            const float2 m0 = smem.moe_dn.sMeta[kb][r];
                                            acc[r] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r]);
                                            acc[r] = fmaf(m0.x * wf_mn, static_cast<float>(h0), acc[r]);
                                        }
                                        else
                                        {
                                            d0 = rocm_integer_contract::signedDot4(a1.x, w[4], d0);
                                            d0 = rocm_integer_contract::signedDot4(a1.y, w[5], d0);
                                            d0 = rocm_integer_contract::signedDot4(a1.z, w[6], d0);
                                            d0 = rocm_integer_contract::signedDot4(a1.w, w[7], d0);
                                            const float2 m0 = smem.moe_dn.sMeta[kb][r];
                                            if constexpr (!kFastIsAsym<DownCB>)
                                                acc[r] = fmaf(m0.x * wf_sc, static_cast<float>(d0), acc[r]);
                                            else
                                                acc[r] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r]);
                                        }
                                    }
                                });
#if defined(__HIP_DEVICE_COMPILE__)
                                __builtin_amdgcn_sched_barrier(0);
#endif
                                const bool has_nk = (kb + 1 < bpr);
                                const bool pf_uniform = has_nk ? (col0 + kThreads <= col_end) : (col0 + 2 * kThreads <= col_end);
                                if (__builtin_expect(pf_uniform, 1) || (has_nk ? owns : (col + kThreads < col_end)))
                                {
                                    const std::uint32_t pf_blk = has_nk ? static_cast<std::uint32_t>(kb + 1) : 0u;
                                    const std::uint32_t pf_col = has_nk ? static_cast<std::uint32_t>(col) : static_cast<std::uint32_t>(col + kThreads);
                                    const std::uint32_t pf_lin = pf_blk * uN + pf_col;
                                    fetchFastWeightBlockPtrsU32<DownCB, true, true, true, true>(wp, ws, wm, fixed_lay, pf_lin, pf_blk, uN, wcur);
                                    if constexpr (Coded)
                                    {
                                        if (!has_nk || static_cast<std::uint32_t>(kb + 1) == dn_sb_split)
                                        {
                                            const std::uint32_t sb_idx = has_nk ? (uN + pf_col) : pf_col;
                                            sb_cur = loadFastSuperblockWord<DownCB, true>(wm, sb_idx);
                                        }
                                    }
                                }
#endif
                            }
#if defined(__GFX9__)
                            if (inv.route_partials_internal_fp16 && (col0 + kThreads <= col_end) &&
                                ((N & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(inv.route_partials) & 15u) == 0u))
                            {
                                // Barrier-free wave64 LDS transpose -> coalesced 128-bit uint4 NT stores (0 s_barrier/256 cols!).
                                using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
                                const int st_tid = freshTid();
                                const int wv = st_tid >> 6;
                                const int ln = st_tid & 63;
                                staticFor<kFastTM>([&](auto R) {
                                    if (R.value < rows)
                                    {
                                        const __half hv = __float2half_rn(acc[R.value]);
                                        std::uint16_t bits;
                                        std::memcpy(&bits, &hv, sizeof(bits));
                                        smem.moe_dn.sOutW[wv][R.value][ln] = bits;
                                    }
                                });
                                __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                                auto *rp_h = reinterpret_cast<std::uint16_t *>(inv.route_partials);
                                const int r_loc = ln >> 3;
                                const int c8 = (ln & 7) << 3;
                                staticFor<kFastTM / 8>([&](auto I) {
                                    const int r = r_loc + I.value * 8;
                                    if (r < rows)
                                    {
                                        const int orig_slot = smem.moe_dn.sSlot[r];
                                        const u32x4 v = *reinterpret_cast<const u32x4 *>(&smem.moe_dn.sOutW[wv][r][c8]);
                                        __builtin_nontemporal_store(
                                            v,
                                            reinterpret_cast<u32x4 *>(
                                                &rp_h[static_cast<std::size_t>(orig_slot) * static_cast<std::size_t>(N) + col0 + wv * 64 + c8]));
                                    }
                                });
                                if (col0 + kThreads < col_end)
                                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            }
                            else
#endif
                            if (owns)
                            {
                                // Prevent LLVM from hoisting sSlot/sW LDS loads across the kb loop (guarantees 0B spills!).
                                __asm__ volatile("" ::: "memory");
                                if (inv.route_partials_internal_fp16)
                                {
                                    auto *rp_h = reinterpret_cast<std::uint16_t *>(inv.route_partials);
                                    staticFor<kFastTM>([&](auto R) {
                                        if (R.value < rows)
                                        {
                                            const int orig_slot = smem.moe_dn.sSlot[R.value];
                                            const __half hv = __float2half_rn(acc[R.value]);
                                            std::uint16_t bits;
                                            std::memcpy(&bits, &hv, sizeof(bits));
                                            __builtin_nontemporal_store(bits, &rp_h[static_cast<std::size_t>(orig_slot) * N + col]);
                                        }
                                    });
                                }
                                else
                                {
                                    staticFor<kFastTM>([&](auto R) {
                                        if (R.value < rows)
                                        {
                                            const int orig_slot = smem.moe_dn.sSlot[R.value];
                                            const float rw = smem.moe_dn.sW[R.value];
                                            const float val = device_fp32_contract::multiply(acc[R.value], rw);
                                            __builtin_nontemporal_store(val, &inv.route_partials[static_cast<std::size_t>(orig_slot) * N + col]);
                                        }
                                    });
                                }
                            }
                        }
                    };
                    if constexpr (kRcsCodedOnly)
                    {
                        runColStream.template operator()<true>();
                    }
                    else if constexpr (kFastIsSBCodedCapable<DownCB>)
                    {
                        if (dn_coded)
                            runColStream.template operator()<true>();
                        else
                            runColStream.template operator()<false>();
                    }
                    else
                    {
                        runColStream.template operator()<false>();
                    }
                    __syncthreads();
                    }
                }
                else
                {
                    // Arbitrary K (non-160 TP topologies!)
                    const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                    const std::size_t gu_bytes = routedGateUpScratchBytes(max_slots, K);
                    const std::size_t q8_bytes = align64(max_slots * K);
                    const std::size_t sc_bytes = align64(max_slots * (K >> 5) * sizeof(float));
                    const auto *b2 = static_cast<const std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                    const auto *act_q8 = reinterpret_cast<const int8_t *>(b2 + 2u * gu_bytes);
                    const auto *act_scales = reinterpret_cast<const float *>(b2 + 2u * gu_bytes + q8_bytes);
                    const auto *act_sums = reinterpret_cast<const std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                    __syncthreads();
                    #pragma unroll 1
                    for (int col0 = col_start; col0 < col_end; col0 += kThreads)
                    {
        const int tid = freshTid();
                        const int col = col0 + tid;
                        const bool owns = (col < col_end);
                        float acc[kMoETM];
                        staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });
                        #pragma unroll 1
                        for (int b0 = 0; b0 < bpr; b0 += kMoEKB)
                        {
                            const int kb_len = min(kMoEKB, bpr - b0);
                            const int total_m = rows * kb_len;
                            for (int idx = tid; idx < total_m; idx += kThreads)
                            {
                                const int kb = idx % kb_len;
                                const int r = idx / kb_len;
                                const std::size_t alin = static_cast<std::size_t>(off + frow + r) * bpr + (b0 + kb);
                                const int4 *ap = reinterpret_cast<const int4 *>(act_q8 + alin * 32u);
                                smem.moe_dn.sA[kb].a[r][0] = ap[0];
                                smem.moe_dn.sA[kb].a[r][1] = ap[1];
                                smem.moe_dn.sMeta[kb][r] = make_float2(act_scales[alin], static_cast<float>(act_sums[alin]));
                            }
                            __syncthreads();
                            #pragma unroll 1
                            for (int kb = 0; kb < kb_len; ++kb)
                            {
                                FastWeightBlock<DownCB> wcur{};
                                if (owns) fetchFastWeightBlock<DownCB>(desc, static_cast<std::uint32_t>(b0 + kb), static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N), wcur);
                                int32_t w[8]; float wf_sc = 0.0f, wf_mn = 0.0f;
                                const std::uint32_t cur_lin =
                                    static_cast<std::uint32_t>(b0 + kb) * static_cast<std::uint32_t>(N) +
                                    (owns ? static_cast<std::uint32_t>(col) : 0u);
                                unpackFastWeightBlock<DownCB>(
                                    wcur, w, wf_sc, wf_mn, static_cast<const uint16_t *>(desc.mins),
                                    desc.metadata_layout, cur_lin, static_cast<std::uint32_t>(b0 + kb),
                                    static_cast<std::uint32_t>(N), false, 0u, dn_iq3_grid, dn_iq2_grid);
                                staticFor<kMoETM>([&](auto R) {
                                    constexpr int r = R.value;
                                    if (r < rows)
                                    {
                                        const int4 a0 = smem.moe_dn.sA[kb].a[r][0];
                                        int32_t d = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
                                        d = rocm_integer_contract::signedDot4(a0.y, w[1], d);
                                        d = rocm_integer_contract::signedDot4(a0.z, w[2], d);
                                        d = rocm_integer_contract::signedDot4(a0.w, w[3], d);
                                        const int4 a1 = smem.moe_dn.sA[kb].a[r][1];
                                        const float2 mt = smem.moe_dn.sMeta[kb][r];
                                        if constexpr (kFastIsDualSym<DownCB>)
                                        {
                                            int32_t h = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                                            h = rocm_integer_contract::signedDot4(a1.y, w[5], h);
                                            h = rocm_integer_contract::signedDot4(a1.z, w[6], h);
                                            h = rocm_integer_contract::signedDot4(a1.w, w[7], h);
                                            acc[r] = device_fp32_contract::add(
                                                acc[r], device_native_quantised_contract::dualScaleBlock(d, h, wf_sc, wf_mn, mt.x));
                                        }
                                        else
                                        {
                                            d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
                                            d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
                                            d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
                                            d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
                                            if constexpr (DownCB == 19)
                                                acc[r] = fmaf(mt.x * wf_sc, static_cast<float>(d), acc[r]);
                                            else if constexpr (!kFastIsAsym<DownCB>)
                                                acc[r] = device_fp32_contract::add(
                                                    acc[r], device_fp32_contract::multiply(
                                                        device_fp32_contract::multiply(mt.x, wf_sc), static_cast<float>(d)));
                                            else
                                                acc[r] = fmaf(mt.x, fmaf(wf_sc, static_cast<float>(d), wf_mn * mt.y), acc[r]);
                                        }
                                    }
                                });
                            }
                            __syncthreads();
                        }
                        if (owns)
                        {
                            if (inv.route_partials_internal_fp16)
                            {
                                auto *rp_h = reinterpret_cast<std::uint16_t *>(inv.route_partials);
                                staticFor<kMoETM>([&](auto R) {
                                    if (R.value < rows)
                                    {
                                        const int orig_slot = smem.moe_dn.sSlot[R.value];
                                        const __half hv = __float2half_rn(acc[R.value]);
                                        std::uint16_t bits;
                                        std::memcpy(&bits, &hv, sizeof(bits));
                                        rp_h[static_cast<std::size_t>(orig_slot) * N + col] = bits;
                                    }
                                });
                            }
                            else
                            {
                                staticFor<kMoETM>([&](auto R) {
                                    if (R.value < rows)
                                    {
                                        const int orig_slot = smem.moe_dn.sSlot[R.value];
                                        const float rw = smem.moe_dn.sW[R.value];
                                        inv.route_partials[static_cast<std::size_t>(orig_slot) * N + col] =
                                            device_fp32_contract::multiply(acc[R.value], rw);
                                    }
                                });
                            }
                        }
                    }
                }
            }
        }
    }
