/**
 * @file ROCmMappedFollowerMoEPrefillFast.hip.inc
 * @brief Self-contained roofline GFX9/GFX11 weight-fetch and unpack primitives for
 *        `ROCmMappedFollowerMoEPrefill` (`M = 17..512`).
 *
 * Implements wave-uniform `saddr` + GFX9 `aux=2` SLC (`L1`-cached / `L2`-bypassed) streaming loads,
 * hoisted `SuperblockCoded` (`0x80`) scale/min extraction, pure-register `v_perm_b32` IQ4/MXFP4
 * decoders, pure-ALU LDS `sQ2Lut`/`sQhLut` tables, and LDS-resident `IQ2_S`/`IQ2_XS`/`IQ2_XXS`/
 * `IQ3_S`/`IQ3_XXS` grid lookup with 3-cycle branchless `v_perm_b32` + `v_xad_u32` sign application.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/rocm/gemm/ROCmFastFullNativeHCFFNBody.hip.inc"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

namespace llaminar2::rocm::mapped_follower_moe_prefill
{
    template <int N, typename Fn>
    __device__ __forceinline__ void staticFor(Fn &&fn) noexcept
    {
        [&]<int... I>(std::integer_sequence<int, I...>) __attribute__((always_inline)) {
            (fn(std::integral_constant<int, I>{}), ...);
        }(std::make_integer_sequence<int, N>{});
    }

    template <typename T>
    __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const std::uint64_t raw = reinterpret_cast<std::uintptr_t>(p);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw >> 32)));
        return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
#else
        return p;
#endif
    }

    template <typename T>
    __device__ __forceinline__ T *readfirstlaneMutPtr(T *p) noexcept
    {
        return const_cast<T *>(readfirstlanePtr(static_cast<const T *>(p)));
    }

    __device__ __forceinline__ int freshTid() noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        int t = static_cast<int>(threadIdx.x);
        __asm__("" : "+v"(t));
        return t;
#else
        return static_cast<int>(threadIdx.x);
#endif
    }

    // =========================================================================
    // Explicit addrspace(1) + 32-bit byte-offset saddr loads & GFX9 SLC helpers
    // =========================================================================
    __device__ __forceinline__ uint4 loadSAddrU4(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        uint4 v{};
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    __device__ __forceinline__ uint4 loadSAddrU4NT(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4 v = __builtin_nontemporal_load(
            reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off));
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return loadSAddrU4(base, off);
#endif
    }

    __device__ __forceinline__ uint4 loadSAddrU4Align4(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32x4_a4 = std::uint32_t __attribute__((ext_vector_type(4), aligned(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4_a4 v = *reinterpret_cast<const u32x4_a4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return loadSAddrU4(base, off);
#endif
    }

    __device__ __forceinline__ uint2 loadSAddrU2(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x2 v = *reinterpret_cast<const u32x2 __attribute__((address_space(1))) *>(p + off);
        return make_uint2(v[0], v[1]);
#else
        uint2 v{};
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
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
        return loadSAddrU2(base, off);
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off);
#else
        std::uint32_t v = 0u;
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32NT(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(
            reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off));
#else
        return loadSAddrU32(base, off);
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32Unaligned(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u32_a1 = std::uint32_t __attribute__((aligned(1)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const u32_a1 __attribute__((address_space(1))) *>(p + off);
#else
        return loadSAddrU32(base, off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off);
#else
        std::uint16_t v = 0u;
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16NT(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(
            reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off));
#else
        return loadSAddrU16(base, off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16Unaligned(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u16_a1 = std::uint16_t __attribute__((aligned(1)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const u16_a1 __attribute__((address_space(1))) *>(p + off);
#else
        return loadSAddrU16(base, off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16UnalignedNT(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using u16_a1 = std::uint16_t __attribute__((aligned(1)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(
            reinterpret_cast<const u16_a1 __attribute__((address_space(1))) *>(p + off));
#else
        return loadSAddrU16(base, off);
#endif
    }

    __device__ __forceinline__ std::uint8_t loadSAddrU8(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return p[off];
#else
        return static_cast<const std::uint8_t *>(base)[off];
#endif
    }

    __device__ __forceinline__ std::uint8_t loadSAddrU8NT(const void *base, std::uint32_t off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(p + off);
#else
        return loadSAddrU8(base, off);
#endif
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    struct PrefillSlcBufferView { __amdgpu_buffer_rsrc_t rsrc; };
    using PrefillSlcRawU4 = std::uint32_t __attribute__((ext_vector_type(4)));
    using PrefillSlcRawU3 = std::uint32_t __attribute__((ext_vector_type(3)));
    using PrefillSlcRawU2 = std::uint32_t __attribute__((ext_vector_type(2)));

    __device__ __forceinline__ PrefillSlcBufferView makePrefillSlcView(const void *base) noexcept
    {
        const auto bits = reinterpret_cast<std::uintptr_t>(base);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(bits >> 32)));
        void *uniform_base = reinterpret_cast<void *>((static_cast<std::uintptr_t>(hi) << 32) | static_cast<std::uintptr_t>(lo));
        return {__builtin_amdgcn_make_buffer_rsrc(uniform_base, 0, 0x7FFFFFFFu, 0x00020000u)};
    }
    __device__ __forceinline__ uint4 slcBufLoadU4(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        const PrefillSlcRawU4 r = __builtin_amdgcn_raw_buffer_load_b128(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
        return make_uint4(r[0], r[1], r[2], r[3]);
    }
    __device__ __forceinline__ uint3 slcBufLoadU3(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        const PrefillSlcRawU3 r = __builtin_amdgcn_raw_buffer_load_b96(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
        return make_uint3(r[0], r[1], r[2]);
    }
    __device__ __forceinline__ uint2 slcBufLoadU2(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        const PrefillSlcRawU2 r = __builtin_amdgcn_raw_buffer_load_b64(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
        return make_uint2(r[0], r[1]);
    }
    __device__ __forceinline__ std::uint32_t slcBufLoadU32(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b32(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
    }
    __device__ __forceinline__ std::uint16_t slcBufLoadU16(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b16(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
    }
    __device__ __forceinline__ std::uint8_t slcBufLoadU8(PrefillSlcBufferView v, std::uint32_t voff) noexcept
    {
        return __builtin_amdgcn_raw_buffer_load_b8(v.rsrc, static_cast<std::int32_t>(voff), 0, 2);
    }
#endif

    // =========================================================================
    // Codebook traits & fast operand block
    // =========================================================================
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
        std::uint32_t qh = 0u;
        std::uint32_t sc_mn = 0u;
        std::uint32_t mn_raw = 0u;
    };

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

    __device__ __forceinline__ void fastIQ4NLDecodeWord(
        std::uint32_t w, std::uint32_t &out_lo, std::uint32_t &out_hi) noexcept
    {
        constexpr std::uint32_t kLut0 = 0xbfad9881u;
        constexpr std::uint32_t kLut1 = 0xf6eaddcfu;
        constexpr std::uint32_t kLut2 = 0x26190d01u;
        constexpr std::uint32_t kLut3 = 0x71594535u;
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
        constexpr std::int8_t kTable[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        out_lo = 0u; out_hi = 0u;
        for (int i = 0; i < 4; ++i)
        {
            const std::uint32_t bv = (w >> (i * 8)) & 0xFFu;
            out_lo |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kTable[bv & 0xFu])) << (i * 8);
            out_hi |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kTable[bv >> 4u])) << (i * 8);
        }
#endif
    }

    __device__ __forceinline__ void fastMXFP4DecodeWord(
        std::uint32_t w, std::uint32_t &out_lo, std::uint32_t &out_hi) noexcept
    {
        constexpr std::uint32_t kLut0 = 0x03020100u;
        constexpr std::uint32_t kLut1 = 0x0c080604u;
        constexpr std::uint32_t kLut2 = 0xfdfeff00u;
        constexpr std::uint32_t kLut3 = 0xf4f8fafcu;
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
        constexpr std::int8_t kTable[16] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        out_lo = 0u; out_hi = 0u;
        for (int i = 0; i < 4; ++i)
        {
            const std::uint32_t bv = (w >> (i * 8)) & 0xFFu;
            out_lo |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kTable[bv & 0xFu])) << (i * 8);
            out_hi |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(kTable[bv >> 4u])) << (i * 8);
        }
#endif
    }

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
            ((qh_byte & 0x03u) << 4u) | ((qh_byte & 0x0Cu) << 10u) |
            ((qh_byte & 0x30u) << 16u) | ((qh_byte & 0xC0u) << 22u);
        const std::uint32_t u = (raw_unmasked & 0x0F0F0F0Fu) | qh4;
        return static_cast<std::int32_t>((u + 0x60606060u) ^ 0x80808080u);
#endif
    }

    __device__ __forceinline__ std::uint32_t fastIQApplySigns4(
        std::uint32_t grid4, std::uint32_t sign_lo4) noexcept
    {
#if defined(__GFX9__)
        std::uint32_t spread, sign_mask, out;
        __asm__("v_mul_u32_u24 %0, %1, %2" : "=v"(spread) : "s"(0x00204081u), "v"(sign_lo4));
        const std::uint32_t sign_bits = spread & 0x01010101u;
        __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(sign_mask) : "s"(0x0000FF00u), "v"(sign_bits));
        __asm__("v_xad_u32 %0, %1, %2, %3" : "=v"(out) : "v"(grid4), "v"(sign_mask), "v"(sign_bits));
        return out;
#else
        const std::uint32_t sign_bits = ((sign_lo4 & 0x0Fu) * 0x00204081u) & 0x01010101u;
        const std::uint32_t sign_mask = (sign_bits << 8u) - sign_bits;
        return (grid4 ^ sign_mask) + sign_bits;
#endif
    }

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

    // =========================================================================
    // Fetch one quantized weight block using wave-uniform saddr / GFX9 SLC
    // =========================================================================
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
        std::uint32_t m_delta = 0u) noexcept
    {
        (void)p_delta; (void)s_delta; (void)m_delta;
        if constexpr (CB == 5 || CB == 7)
        {
            if constexpr (CB == 5)
            {
                const std::uint32_t off_p = p_delta + lin * 16u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (SlcPayload)
                    raw.p0 = slcBufLoadU4(makePrefillSlcView(payload), off_p);
                else
#endif
                    raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
            }
            else
            {
                const std::uint32_t off_p = p_delta + (lin << 4u) + (lin << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (SlcPayload)
                {
                    const auto pv = makePrefillSlcView(payload);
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
                const std::uint32_t bshift = ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout);
                const std::uint32_t byte_off = s_delta + ((__builtin_constant_p(bshift) && bshift == 0u)
                    ? (lin + (lin >> 1u))
                    : (lin + ((lin + (bshift >> 2u)) >> 1u)));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (MetaNT && SlcPayload)
                    raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makePrefillSlcView(scales), byte_off));
                else
#endif
                    raw.sc_mn = MetaNT
                        ? static_cast<std::uint32_t>(loadSAddrU16UnalignedNT(scales, byte_off))
                        : static_cast<std::uint32_t>(loadSAddrU16Unaligned(scales, byte_off));
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (MetaNT && SlcPayload)
                {
                    raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makePrefillSlcView(scales), s_delta + off_s));
                    raw.mn_raw = static_cast<std::uint32_t>(slcBufLoadU16(makePrefillSlcView(mins), m_delta + off_s));
                }
                else
#endif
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
                const auto pv = makePrefillSlcView(payload);
                raw.p0 = slcBufLoadU4(pv, off_p);
                raw.p1 = slcBufLoadU4(pv, off_p + 16u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? slcBufLoadU16(makePrefillSlcView(scales), s_delta + lin * 2u)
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
            const std::uint32_t off_p = p_delta + (lin << 4u) + (lin << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makePrefillSlcView(payload);
                raw.p0 = slcBufLoadU4(pv, off_p);
                raw.qh = slcBufLoadU32(pv, off_p + 16u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? slcBufLoadU16(makePrefillSlcView(scales), s_delta + lin * 2u)
                           : loadSAddrU16(scales, s_delta + lin * 2u));
            }
            else
#endif
            {
                raw.p0 = loadSAddrU4(payload, off_p);
                raw.qh = loadSAddrU32(payload, off_p + 16u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
            }
        }
        else if constexpr (CB == 0 || CB == 4)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + lin * 16u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                raw.p0 = slcBufLoadU4(makePrefillSlcView(payload), off_p);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? slcBufLoadU16(makePrefillSlcView(scales), s_delta + lin * 2u)
                           : loadSAddrU16(scales, s_delta + lin * 2u));
            }
            else
#endif
            {
                raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? loadSAddrU16NT(scales, s_delta + lin * 2u) : loadSAddrU16(scales, s_delta + lin * 2u));
            }
        }
        else if constexpr (CB == 25)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + lin * 16u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                raw.p0 = slcBufLoadU4(makePrefillSlcView(payload), off_p);
                raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU8(makePrefillSlcView(scales), s_delta + lin));
            }
            else
#endif
            {
                raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? loadSAddrU8NT(scales, s_delta + lin) : loadSAddrU8(scales, s_delta + lin));
            }
        }
        else if constexpr (CB == 8)
        {
            (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + (lin << 4u) + (lin << 3u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makePrefillSlcView(payload);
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (MetaNT && SlcPayload)
                        raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makePrefillSlcView(scales), s_delta + lin * 2u));
                    else
#endif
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
                const uint3 p3 = slcBufLoadU3(makePrefillSlcView(payload), off_p);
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (MetaNT && SlcPayload)
                    raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makePrefillSlcView(scales), byte_off));
                else
#endif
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
            const std::uint32_t off_p = p_delta + (lin << 3u) + (lin << 2u);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const uint3 p3 = slcBufLoadU3(makePrefillSlcView(payload), off_p);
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
            const std::uint32_t off_p = p_delta + (lin << 3u) + lin;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makePrefillSlcView(payload);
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
                    raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU8(makePrefillSlcView(scales), s_delta + lin));
                else
#endif
                    raw.sc_mn = static_cast<std::uint32_t>(
                        MetaNT ? loadSAddrU8NT(scales, s_delta + lin) : loadSAddrU8(scales, s_delta + lin));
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
        else if constexpr (CB == 14)
        {
            (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + (lin << 3u) + lin;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makePrefillSlcView(payload);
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
            const std::uint32_t off_p = p_delta + lin * 8u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            const uint2 v = SlcPayload ? slcBufLoadU2(makePrefillSlcView(payload), off_p)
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const auto pv = makePrefillSlcView(payload);
                raw.p0 = make_uint4(
                    slcBufLoadU32(pv, off_p),
                    static_cast<std::uint32_t>(slcBufLoadU16(pv, off_p + 4u)), 0u, 0u);
            }
            else
#endif
            {
                raw.p0 = make_uint4(
                    loadSAddrU32Unaligned(payload, off_p),
                    static_cast<std::uint32_t>(loadSAddrU16(payload, off_p + 4u)), 0u, 0u);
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
        else if constexpr (CB == 26)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            const std::uint32_t off_p = p_delta + lin * 8u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
            {
                const uint2 v = slcBufLoadU2(makePrefillSlcView(payload), off_p);
                raw.p0 = make_uint4(v.x, v.y, 0u, 0u);
                raw.sc_mn = static_cast<std::uint32_t>(
                    MetaNT ? slcBufLoadU16(makePrefillSlcView(scales), s_delta + lin * 2u)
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (SlcPayload)
                raw.p0 = slcBufLoadU4(makePrefillSlcView(payload), off_p);
            else
#endif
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (MetaNT && SlcPayload)
                    raw.sc_mn = static_cast<std::uint32_t>(slcBufLoadU16(makePrefillSlcView(scales), byte_off));
                else
#endif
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

    // =========================================================================
    // Unpack one quantized weight block into 8x packed int8 words + scale/min
    // =========================================================================
    template <int CB, bool UniformLayout = true, bool CachedSB = false, bool Iq3GridInLDS = false,
              bool SplitMeta = false, bool Iq2sGridInLDS = false, bool PreconvertedSB = false>
    __device__ __forceinline__ void unpackFastWeightBlock(
        const FastWeightBlock<CB> &raw,
        std::int32_t w[8],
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
        float pre_dmin = 0.0f) noexcept
    {
        (void)iq2s_lds_grid; (void)pre_d; (void)pre_dmin;
        if constexpr (CB == 5 || CB == 7)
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
                coeff_word = static_cast<std::uint16_t>(SplitMeta ? (raw.mn_raw & 0xFFFFu) : (raw.sc_mn >> 16u));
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
                fastPreparedHalfPairF32(raw_lo, raw_hi, wf_sc, wf_mn);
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
                const float d = resolveFastSuperblockD<12, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code)), 0.5f);
                wf_sc = fastPreparedHalfF32(raw_sc);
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
                d = resolveFastSuperblockD<13, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
            }
            else
            {
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
                code = (SplitMeta ? raw.mn_raw : (raw.sc_mn >> 16u)) & 0xFFu;
            }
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
                fastPreparedHalfPairF32(dl, device_fp32_contract::multiply(dl, delta), wf_sc, wf_mn);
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
                const float d = resolveFastSuperblockD<24, CachedSB, PreconvertedSB>(
                    mins, layout, lin, blk, uN, has_cached_sb, cached_sb_word, pre_d);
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
            (void)has_cached_sb; (void)cached_sb_word; (void)iq3xxs_grid; (void)iq2s_grid;
            wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
            wf_mn = 0.0f;
        }

        // Payload unpack -> 8x packed int8 words
        if constexpr (CB == 0)
        {
            const std::uint32_t r[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t lo = r[g] & 0x0F0F0F0Fu;
                const std::uint32_t hi = (r[g] >> 4u) & 0x0F0F0F0Fu;
                w[g] = static_cast<std::int32_t>((lo + 0x78787878u) ^ 0x80808080u);
                w[g + 4] = static_cast<std::int32_t>((hi + 0x78787878u) ^ 0x80808080u);
            }
        }
        else if constexpr (CB == 5)
        {
            w[0] = static_cast<std::int32_t>(raw.p0.x & 0x0F0F0F0Fu);
            w[1] = static_cast<std::int32_t>(raw.p0.y & 0x0F0F0F0Fu);
            w[2] = static_cast<std::int32_t>(raw.p0.z & 0x0F0F0F0Fu);
            w[3] = static_cast<std::int32_t>(raw.p0.w & 0x0F0F0F0Fu);
            w[4] = static_cast<std::int32_t>((raw.p0.x >> 4) & 0x0F0F0F0Fu);
            w[5] = static_cast<std::int32_t>((raw.p0.y >> 4) & 0x0F0F0F0Fu);
            w[6] = static_cast<std::int32_t>((raw.p0.z >> 4) & 0x0F0F0F0Fu);
            w[7] = static_cast<std::int32_t>((raw.p0.w >> 4) & 0x0F0F0F0Fu);
        }
        else if constexpr (CB == 6 || CB == 7)
        {
            const std::uint32_t qh = raw.qh;
            const std::uint32_t r[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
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
                if constexpr (CB == 6)
                {
                    std::uint32_t hi_mask_lo, hi_mask_hi;
                    __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(hi_mask_lo) : "s"(0x000000F0u), "v"(m_lo & 0x01010101u));
                    __asm__("v_perm_b32 %0, 0, %1, %2" : "=v"(hi_mask_hi) : "s"(0x000000F0u), "v"(m_hi & 0x01010101u));
                    w[g] = static_cast<std::int32_t>(lo | hi_mask_lo);
                    w[g + 4] = static_cast<std::int32_t>(hi | hi_mask_hi);
                    continue;
                }
                const std::uint32_t u_lo = lo | ((m_lo & 0x01010101u) << 4u);
                const std::uint32_t u_hi = hi | ((m_hi & 0x01010101u) << 4u);
#else
                std::uint32_t u_lo = lo | ((h_lo * 0x02040810u) & 0x10101010u);
                std::uint32_t u_hi = hi | ((h_hi * 0x02040810u) & 0x10101010u);
                if constexpr (CB == 6)
                {
                    u_lo = (u_lo + 0x70707070u) ^ 0x80808080u;
                    u_hi = (u_hi + 0x70707070u) ^ 0x80808080u;
                }
#endif
                w[g] = static_cast<std::int32_t>(u_lo);
                w[g + 4] = static_cast<std::int32_t>(u_hi);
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
                w[g] = static_cast<std::int32_t>(lo);
                w[g + 4] = static_cast<std::int32_t>(hi);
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
                w[g] = static_cast<std::int32_t>(lo);
                w[g + 4] = static_cast<std::int32_t>(hi);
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
                    w[g] = static_cast<std::int32_t>((r[g] & 0x0F0F0F0Fu) | iq3xxs_grid[(qhl >> (g * 8)) & 0xFFu]);
                    w[g + 4] = static_cast<std::int32_t>(((r[g] >> 4u) & 0x0F0F0F0Fu) | iq3xxs_grid[(qhh >> (g * 8)) & 0xFFu]);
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
                    w[half * 4 + g] = static_cast<std::int32_t>((packed + 0x7C7C7C7Cu) ^ 0x80808080u);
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
                w[g] = static_cast<std::int32_t>(fastIQApplySigns4(g0[g], (signs32 >> (g * 4)) & 0xFu));
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                w[g + 4] = static_cast<std::int32_t>(fastIQApplySigns4(g1[g], (signs32 >> ((g + 4) * 4)) & 0xFu));
        }
        else if constexpr (CB == 12)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t idx_hi = raw.p0.y;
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
            #pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t idx = (idx_hi >> (g * 8)) & 0xFFu;
                g1[g] = Iq3GridInLDS ? iq3xxs_grid[idx] : loadSAddrU32(iq3xxs_grid, idx * 4u);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                w[g] = static_cast<std::int32_t>(fastIQApplySigns4(g0[g], (signs32 >> (g * 4)) & 0xFu));
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                w[g + 4] = static_cast<std::int32_t>(fastIQApplySigns4(g1[g], (signs32 >> ((g + 4) * 4)) & 0xFu));
        }
        else if constexpr (CB == 13)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t qh_s012 = raw.p0.y;
            const std::uint32_t qh_byte = qh_s012 & 0xFFu;
            const std::uint32_t s3 = raw.p0.z & 0xFFu;
            uint2 grid8[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t idx = ((idx_lo >> (l * 8)) & 0xFFu) | (((qh_byte >> (2 * l)) & 3u) << 8u);
                grid8[l] = Iq2sGridInLDS ? iq2s_lds_grid[idx] : loadSAddrU2(iq2s_grid, idx * 8u);
            }
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t signs = (l < 3) ? ((qh_s012 >> ((l + 1) * 8)) & 0xFFu) : s3;
                w[l * 2] = static_cast<std::int32_t>(fastIQApplySigns4(grid8[l].x, signs & 0xFu));
                w[l * 2 + 1] = static_cast<std::int32_t>(fastIQApplySigns4(grid8[l].y, signs >> 4u));
            }
        }
        else if constexpr (CB == 14)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            const std::uint32_t qh_s012 = raw.p0.y;
            const std::uint32_t qh_byte = qh_s012 & 0xFFu;
            uint2 grid8[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t idx = ((idx_lo >> (l * 8)) & 0xFFu) | (((qh_byte >> l) & 1u) << 8u);
                grid8[l] = Iq2sGridInLDS ? iq2s_lds_grid[idx] : loadSAddrU2(iq2s_grid, idx * 8u);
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
                w[l * 2] = static_cast<std::int32_t>(fastIQApplySigns4(grid8[l].x, signs & 0xFu));
                w[l * 2 + 1] = static_cast<std::int32_t>(fastIQApplySigns4(grid8[l].y, signs >> 4u));
            }
        }
        else if constexpr (CB == 15)
        {
            const std::uint32_t idx_lo = raw.p0.x;
            uint2 grid8[4];
            #pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const std::uint32_t idx = (idx_lo >> (l * 8)) & 0xFFu;
                grid8[l] = Iq2sGridInLDS ? iq2s_lds_grid[idx] : loadSAddrU2(iq2s_grid, idx * 8u);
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
                w[l * 2] = static_cast<std::int32_t>(fastIQApplySigns4(grid8[l].x, signs & 0xFu));
                w[l * 2 + 1] = static_cast<std::int32_t>(fastIQApplySigns4(grid8[l].y, signs >> 4u));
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
                w[l * 2] = static_cast<std::int32_t>(g8.x);
                w[l * 2 + 1] = static_cast<std::int32_t>(g8.y);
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
                        w[wi * 4 + b] = static_cast<std::int32_t>(iq3xxs_grid[(words[wi] >> (b * 8)) & 0xFFu]);
            }
            else
            {
                #pragma unroll
                for (int wi = 0; wi < 2; ++wi)
                {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    const std::uint32_t wd = words[wi];
                    constexpr std::uint32_t kQ2Signed = 0x020100FFu;
                    const std::uint32_t s0 = __builtin_amdgcn_perm(0u, kQ2Signed, wd & 0x03030303u);
                    const std::uint32_t s1 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 2u) & 0x03030303u);
                    const std::uint32_t s2 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 4u) & 0x03030303u);
                    const std::uint32_t s3 = __builtin_amdgcn_perm(0u, kQ2Signed, (wd >> 6u) & 0x03030303u);
                    const std::uint32_t t01 = __builtin_amdgcn_perm(s1, s0, 0x05010400u);
                    const std::uint32_t t23 = __builtin_amdgcn_perm(s3, s2, 0x05010400u);
                    w[wi * 4 + 0] = static_cast<std::int32_t>(__builtin_amdgcn_perm(t23, t01, 0x05040100u));
                    w[wi * 4 + 1] = static_cast<std::int32_t>(__builtin_amdgcn_perm(t23, t01, 0x07060302u));
                    const std::uint32_t u01 = __builtin_amdgcn_perm(s1, s0, 0x07030602u);
                    const std::uint32_t u23 = __builtin_amdgcn_perm(s3, s2, 0x07030602u);
                    w[wi * 4 + 2] = static_cast<std::int32_t>(__builtin_amdgcn_perm(u23, u01, 0x05040100u));
                    w[wi * 4 + 3] = static_cast<std::int32_t>(__builtin_amdgcn_perm(u23, u01, 0x07060302u));
#else
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        const std::uint32_t bv = (words[wi] >> (b * 8)) & 0xFFu;
                        const std::uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6u) | ((bv & 0x30u) << 12u) | ((bv & 0xC0u) << 18u);
                        w[wi * 4 + b] = static_cast<std::int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
                    }
#endif
                }
            }
        }
        else if constexpr (CB == 19)
        {
            w[0] = static_cast<std::int32_t>(raw.p0.x); w[1] = static_cast<std::int32_t>(raw.p0.y);
            w[2] = static_cast<std::int32_t>(raw.p0.z); w[3] = static_cast<std::int32_t>(raw.p0.w);
            w[4] = static_cast<std::int32_t>(raw.p1.x); w[5] = static_cast<std::int32_t>(raw.p1.y);
            w[6] = static_cast<std::int32_t>(raw.p1.z); w[7] = static_cast<std::int32_t>(raw.p1.w);
            wf_mn = 0.0f;
        }
    }

} // namespace llaminar2::rocm::mapped_follower_moe_prefill
