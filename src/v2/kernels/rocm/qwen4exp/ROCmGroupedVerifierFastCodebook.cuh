/**
 * @file ROCmGroupedVerifierFastCodebook.cuh
 * @brief Hardware-optimal, 0-ULP, spill-free gfx906/gfx1100 NativeQuantised codebook
 *        prefetch, decode, and multi-row INT8 dot-product helpers for ROCm Grouped
 *        MTP Verifier persistent megakernels (HCFFN, GDN, QSA).
 *
 * Key performance properties (strictly preserving 0-ULP serial-M1 equivalence):
 *   - Explicit `address_space(1)` global loads (`global_load_*`) eliminate `flat_load`
 *     `lgkmcnt` serialization against LDS reads and save VGPR address pairs.
 *   - Non-temporal (`NT = true`) streaming loads keep small `mixed_q8` / `routed_q8`
 *     activations hot in MI50's 8 MB L2 across streaming MoE expert weights.
 *   - Compile-time codebook specialization (`CB >= 0`) eliminates runtime codebook
 *     switches and dead metadata branches, with hardware-optimal unpackers:
 *       * Q8_0 (19): zero-unpack direct `v_dot4_i32_i8`
 *       * Q4_K / Q4_1 (5): 8-op nibble mask/shift + precomputed sum32 correction
 *       * Q5_K / Q5_1 (7), Q5_0 (6): `v_mul_u32_u24` high-bit expand
 *       * Q6_K (8): `v_mul_u32_u24 + v_mad_u32_u24 + v_perm_b32` pure-register unpack
 *       * IQ4_NL (4), IQ4_XS (24), MXFP4 (25): 6-op `v_perm_b32` nibble-LUT unpack
 *       * IQ3_XXS (12), IQ3_S (11), IQ2_S (13): AS3 LDS IQ-grid + 3-cycle `fastIQApplySigns4`
 *       * Q2_0 (26), Q4_0 (0): direct bit-extract unpack
 *   - 2-in-flight software pipelining (`FastBlockRaw<CB>` prefetch -> decode+dot).
 *   - Universal fallback (`CB < 0`) delegates cleanly to `decodeUniversalWeightBlock`
 *     for complete 19-codebook coverage with zero silent degradation.
 */
#pragma once

#if defined(__HIPCC__)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"

namespace llaminar2::rocm::grouped_verifier::fast_cb
{
    using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
    using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
    using u32x4_a4 = std::uint32_t __attribute__((ext_vector_type(4), aligned(4)));
    using u32_u = std::uint32_t __attribute__((aligned(1)));
    using i32x4 = int __attribute__((ext_vector_type(4)));
    using i32x3 = int __attribute__((ext_vector_type(3)));
    using i32x2 = int __attribute__((ext_vector_type(2)));
    using f32x4 = float __attribute__((ext_vector_type(4)));

    template <typename T>
    __device__ __forceinline__ const T *uniformPtr(const T *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const std::uintptr_t v = reinterpret_cast<std::uintptr_t>(ptr);
        const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(v));
        const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(v >> 32u));
        return reinterpret_cast<const T *>(
            static_cast<std::uintptr_t>(lo) | (static_cast<std::uintptr_t>(hi) << 32u));
#else
        return ptr;
#endif
    }

    /**
     * @brief GFX9 `slc`-only (aux=2, NO `glc`!) raw buffer load helpers.
     *
     * On MI50 (`gfx906`), standard `__builtin_nontemporal_load` emits `glc + slc`,
     * bypassing CU L1 and breaking 64B coalescing on 12B/20B/24B/32B codebooks.
     * `buffer_load_* ... slc` keeps CU L1 100% enabled while bypassing the 4 MB L2,
     * preserving hot `M=2..16` activations and KV cache in L2 and cutting 64-bit
     * address arithmetic to 32-bit `voff`.
     */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    __device__ __forceinline__ __amdgpu_buffer_rsrc_t makeSlcBufferRsrc(const void *uniform_ptr) noexcept
    {
        return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(uniform_ptr), 0, 0xFFFFFFFFu, 0x00020000u);
    }

    __device__ __forceinline__ uint4 loadBufSlc4(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_off, static_cast<int>(soff), 2);
        return make_uint4(
            static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
            static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
    }

    __device__ __forceinline__ uint4 loadBufSlc3(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
    {
        const i32x3 v = __builtin_amdgcn_raw_buffer_load_b96(rsrc, byte_off, 0, 2);
        return make_uint4(
            static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
            static_cast<std::uint32_t>(v[2]), 0u);
    }

    __device__ __forceinline__ uint2 loadBufSlc2(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        const i32x2 v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, byte_off, static_cast<int>(soff), 2);
        return make_uint2(static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]));
    }

    __device__ __forceinline__ std::uint32_t loadBufSlc32(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        return static_cast<std::uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(rsrc, byte_off, static_cast<int>(soff), 2));
    }

    __device__ __forceinline__ std::uint16_t loadBufSlc16(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        return static_cast<std::uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(rsrc, byte_off, static_cast<int>(soff), 2));
    }

    __device__ __forceinline__ std::uint8_t loadBufSlc8(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        return static_cast<std::uint8_t>(__builtin_amdgcn_raw_buffer_load_b8(rsrc, byte_off, static_cast<int>(soff), 2));
    }

    /**
     * @brief GFX9 `glc|slc` (aux=3) streaming raw buffer loads bypassing BOTH 16 KB TCP L1D and 4 MB L2.
     *
     * Use ONLY for contiguous zero-hole wave accesses (e.g., 32-col x 2-half Q8_0 = 1024 B/wave,
     * 64-col Q4_K = 1024 B/wave, 64-lane FP32 float4 = 1024 B/wave) where 16 waves/CU would
     * otherwise thrash MI50's 16 KB TCP L1D with zero intra-CU reuse.
     */
    __device__ __forceinline__ uint4 loadBufNt4(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        const i32x4 v = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_off, static_cast<int>(soff), 3);
        return make_uint4(
            static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]),
            static_cast<std::uint32_t>(v[2]), static_cast<std::uint32_t>(v[3]));
    }

    __device__ __forceinline__ std::uint32_t loadBufNt32(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        return static_cast<std::uint32_t>(
            __builtin_amdgcn_raw_buffer_load_b32(rsrc, byte_off, static_cast<int>(soff), 3));
    }

    __device__ __forceinline__ std::uint16_t loadBufNt16(
        __amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off, std::uint32_t soff = 0u) noexcept
    {
        return static_cast<std::uint16_t>(
            __builtin_amdgcn_raw_buffer_load_b16(rsrc, byte_off, static_cast<int>(soff), 3));
    }
#endif

    /**
     * @brief Forced VMEM L1D-cached buffer loads (`aux = 0`, NEVER promoted to K$ `s_load_*` on GFX9!).
     *
     * Sharing ONE caller-owned `r_scratch = makeSlcBufferRsrc(inv.scratch)` across all scratch
     * tables costs only 4 SGPRs total, avoids `s_waitcnt vmcnt(0)` stalls, and permits
     * `gridBarrier1024<false>` (omitting `s_dcache_inv` to keep `bank`/`rt`/`inv` hot in K$).
     */
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    __device__ __forceinline__ uint4 loadBufL1D4(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
    {
        using U4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const U4 r = __builtin_amdgcn_raw_buffer_load_b128(rsrc, byte_off, 0, 0);
        return make_uint4(r[0], r[1], r[2], r[3]);
    }

    __device__ __forceinline__ uint2 loadBufL1D2(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
    {
        const i32x2 v = __builtin_amdgcn_raw_buffer_load_b64(rsrc, byte_off, 0, 0);
        return make_uint2(static_cast<std::uint32_t>(v[0]), static_cast<std::uint32_t>(v[1]));
    }

    __device__ __forceinline__ std::uint32_t loadBufL1D32(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
    {
        return static_cast<std::uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(rsrc, byte_off, 0, 0));
    }

    __device__ __forceinline__ std::uint16_t loadBufL1D16(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
    {
        return static_cast<std::uint16_t>(__builtin_amdgcn_raw_buffer_load_b16(rsrc, byte_off, 0, 0));
    }

    __device__ __forceinline__ std::uint8_t loadBufL1D8(__amdgpu_buffer_rsrc_t rsrc, std::uint32_t byte_off) noexcept
    {
        return static_cast<std::uint8_t>(__builtin_amdgcn_raw_buffer_load_b8(rsrc, byte_off, 0, 0));
    }
#endif

    __device__ __forceinline__ std::uint32_t loadVecL1D32(const void *uniform_base, std::uint32_t byte_off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const std::uint64_t addr =
            static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(uniform_base)) +
            static_cast<std::uint64_t>(byte_off);
        std::uint32_t v;
        __asm__ volatile("global_load_dword %0, %1, off\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(v) : "v"(addr) : "memory");
        return v;
#elif defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(uniform_base) + static_cast<std::uintptr_t>(byte_off));
        return *p;
#else
        return *reinterpret_cast<const std::uint32_t *>(
            static_cast<const std::uint8_t *>(uniform_base) + byte_off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadVecL1D16(const void *uniform_base, std::uint32_t byte_off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const std::uint64_t addr =
            static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(uniform_base)) +
            static_cast<std::uint64_t>(byte_off);
        std::uint32_t v;
        __asm__ volatile("global_load_ushort %0, %1, off\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(v) : "v"(addr) : "memory");
        return static_cast<std::uint16_t>(v);
#elif defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(uniform_base) + static_cast<std::uintptr_t>(byte_off));
        return *p;
#else
        return *reinterpret_cast<const std::uint16_t *>(
            static_cast<const std::uint8_t *>(uniform_base) + byte_off);
#endif
    }

    __device__ __forceinline__ std::uint8_t loadVecL1D8(const void *uniform_base, std::uint32_t byte_off) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        const std::uint64_t addr =
            static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(uniform_base)) +
            static_cast<std::uint64_t>(byte_off);
        std::uint32_t v;
        __asm__ volatile("global_load_ubyte %0, %1, off\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(v) : "v"(addr) : "memory");
        return static_cast<std::uint8_t>(v);
#elif defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(uniform_base) + static_cast<std::uintptr_t>(byte_off));
        return *p;
#else
        return *(static_cast<const std::uint8_t *>(uniform_base) + byte_off);
#endif
    }

    /** @brief Non-temporal 16B float4 store (`glc+slc`) for streaming recurrent state writes. */
    __device__ __forceinline__ void storeG4NT(void *ptr, float4 v) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        auto *p = reinterpret_cast<f32x4 __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        const f32x4 raw = {v.x, v.y, v.z, v.w};
        __builtin_nontemporal_store(raw, p);
#else
        *reinterpret_cast<float4 *>(ptr) = v;
#endif
    }

    template <bool NT>
    __device__ __forceinline__ uint4 loadG4(const void *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        const u32x4 v = NT ? __builtin_nontemporal_load(p) : *p;
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const uint4 *>(ptr);
#endif
    }

    template <bool NT>
    __device__ __forceinline__ uint4 loadG4Align4(const void *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const u32x4_a4 __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        const u32x4_a4 v = NT ? __builtin_nontemporal_load(p) : *p;
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        uint4 v{};
        std::memcpy(&v, ptr, sizeof(v));
        return v;
#endif
    }

    template <bool NT>
    __device__ __forceinline__ uint2 loadG2(const void *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const u32x2 __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        const u32x2 v = NT ? __builtin_nontemporal_load(p) : *p;
        return make_uint2(v[0], v[1]);
#else
        return *reinterpret_cast<const uint2 *>(ptr);
#endif
    }

    template <bool NT>
    __device__ __forceinline__ std::uint32_t loadG32(const void *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        return NT ? __builtin_nontemporal_load(p) : *p;
#else
        return *reinterpret_cast<const std::uint32_t *>(ptr);
#endif
    }

    template <bool NT>
    __device__ __forceinline__ std::uint32_t loadG32Unaligned(const void *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const u32_u __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        return NT ? __builtin_nontemporal_load(p) : *p;
#else
        std::uint32_t v = 0u;
        std::memcpy(&v, ptr, sizeof(v));
        return v;
#endif
    }

    template <bool NT>
    __device__ __forceinline__ std::uint16_t loadG16(const void *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        return NT ? __builtin_nontemporal_load(p) : *p;
#else
        return *reinterpret_cast<const std::uint16_t *>(ptr);
#endif
    }

    template <bool NT>
    __device__ __forceinline__ std::uint8_t loadG8(const void *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        return NT ? __builtin_nontemporal_load(p) : *p;
#else
        return *reinterpret_cast<const std::uint8_t *>(ptr);
#endif
    }

    __device__ __forceinline__ int4 loadActInt4(const std::int8_t *ptr) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        using i32x4 = std::int32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const i32x4 __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(ptr));
        const i32x4 v = *p;
        return make_int4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const int4 *>(ptr);
#endif
    }

    /** @brief Fast 6-instruction `v_perm_b32` nibble-LUT unpack for IQ4_NL (4), IQ4_XS (24), MXFP4 (25). */
    template <int CB>
    __device__ __forceinline__ void decodeNibbleLutWord(
        std::uint32_t w, std::uint32_t &out_lo, std::uint32_t &out_hi) noexcept
    {
        constexpr bool kMxfp4 = (CB == kNativeQuantisedMXFP4Codebook);
        constexpr std::uint32_t kLut0 = kMxfp4 ? 0x03020100u : 0xbfad9881u;
        constexpr std::uint32_t kLut1 = kMxfp4 ? 0x0c080604u : 0xf6eaddcfu;
        constexpr std::uint32_t kLut2 = kMxfp4 ? 0xfdfeff00u : 0x26190d01u;
        constexpr std::uint32_t kLut3 = kMxfp4 ? 0xf4f8fafcu : 0x71594535u;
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

    /** @brief Fast pure-register Q6_K 4-element word unpack matching NativeDecoder bit-for-bit. */
    __device__ __forceinline__ std::int32_t decodeQ6Word(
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

    /**
     * @brief 2-cycle GFX9 bit-exact Q5 high-bit scatter (`nib` in 0..15 -> `0x10` per set bit across 4 bytes).
     *
     * All 16 partial-product bit positions of `nib * 0x00204081` are pairwise disjoint, so
     * `((nib * 0x00204081) & 0x01010101) << 4` is 100% bit-exact to `q5HighBitsToPackedBytes`
     * while collapsing 11 VALU ops -> 2 ops (`v_mul_u32_u24` + `v_and_b32` + fused `v_lshl_or_b32`)
     * and slashing Q5_K/Q5_0 register pressure by ~20 VGPRs.
     */
    __device__ __forceinline__ std::uint32_t q5HighBitsFast(std::uint32_t nib) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        std::uint32_t prod;
        __asm__("v_mul_u32_u24 %0, 0x00204081, %1" : "=v"(prod) : "v"(nib));
        return (prod & 0x01010101u) << 4u;
#else
        return native_quantised::q5HighBitsToPackedBytes(nib);
#endif
    }

    /** @brief 3-cycle exact packed-byte sign negation for strictly positive IQ grids (IQ3_XXS, IQ2_S). */
    __device__ __forceinline__ std::uint32_t applySigns4NonZero(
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

    /**
     * @brief 2-instruction extraction of 4 scale-code bits from sign byte bit-7 lanes
     *        (`b0 | (b1<<1) | (b2<<2) | (b3<<3)`) via native `signedDot4` (0-ULP).
     */
    __device__ __forceinline__ std::uint32_t fastCode4FromSigns(std::uint32_t sgn) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        const std::int32_t hi = static_cast<std::int32_t>((sgn >> 7u) & 0x01010101u);
        return static_cast<std::uint32_t>(rocm_integer_contract::signedDot4(hi, 0x08040201, 0));
#else
        return ((sgn >> 7u) & 1u) | (((sgn >> 15u) & 1u) << 1u) |
               (((sgn >> 23u) & 1u) << 2u) | (((sgn >> 31u) & 1u) << 3u);
#endif
    }

    /**
     * @brief Exact 0-ULP FP16-rounded superblock scale decode matching `preparedHalfBits(raw_sc)`.
     *
     * When `d_non_nan` is wave-uniformly true (`__ballot((d_bits & 0x7FFFu) > 0x7C00u) == 0ull`),
     * `raw_sc = (d * (0.5 + code)) * {0.25, 0.5}` is guaranteed non-NaN, so `__fadd_rn(f16(raw_sc), 0.0f)`
     * matches `__half2float(preparedHalfBits(raw_sc))` bitwise across all zeros (`-0 -> +0`),
     * subnormals, normals, and infinities; rare NaNs preserve exact quiet payload via `preparedHalfBits`.
     */
    __device__ __forceinline__ float fastPreparedHalfScale(float raw_sc, bool d_non_nan) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        if (__builtin_expect(d_non_nan, 1))
            return __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
#else
        (void)d_non_nan;
#endif
        return __half2float(__ushort_as_half(
            ::llaminar2::native_quantised_superblock::preparedHalfBits(raw_sc)));
    }

    /**
     * @brief 19-instruction 4-byte-parallel `v_perm_b32` unpack for 16 `Q2_0` weights (4 bytes -> 4 `int8x4`).
     *
     * Maps each 2-bit code `{0,1,2,3} -> {-1,0,1,2}` (`{0xFF,0x00,0x01,0x02}`) and performs an exact
     * 4x4 byte transpose; bit-identical to the scalar per-byte shift/mask/add/xor loop for all 2^32 inputs.
     */
    __device__ __forceinline__ void fastDecodeQ2_0Word(
        std::uint32_t w,
        std::int32_t &q0,
        std::int32_t &q1,
        std::int32_t &q2,
        std::int32_t &q3) noexcept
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
            const std::uint32_t u =
                (bv & 0x03u) | ((bv & 0x0Cu) << 6u) | ((bv & 0x30u) << 12u) | ((bv & 0xC0u) << 18u);
            return static_cast<std::int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
        };
        q0 = dec(0u);
        q1 = dec(1u);
        q2 = dec(2u);
        q3 = dec(3u);
#endif
    }

    /** @brief Matrix-uniform descriptor hoisted into SGPRs once per projection tile. */
    struct UniformMatrixPlanes
    {
        const std::uint8_t *payload;
        const void *scales;
        const void *mins;
        std::uint32_t n;
        std::uint8_t layout;
        std::uint32_t is_sb;
        std::uint32_t sb_phase;
        std::uint32_t code_shift;
    };

    __device__ __forceinline__ UniformMatrixPlanes hoistUniformPlanes(
        const DeviceNativeQuantisedMatrixDesc &desc, std::uint32_t n_cols) noexcept
    {
        UniformMatrixPlanes p{};
        p.payload = uniformPtr(desc.payload);
        p.scales = uniformPtr(desc.scales);
        p.mins = uniformPtr(desc.mins);
        p.n = __builtin_amdgcn_readfirstlane(n_cols);
        // Load metadata_layout via its 4-byte-aligned enclosing word (offset 48 in
        // DeviceNativeQuantisedMatrixDesc) so LLVM uses scalar `s_load_dword` instead of
        // hoisting a vector `global_load_ubyte` across the entire persistent megakernel!
        const std::uint32_t meta_word = __builtin_amdgcn_readfirstlane(
            *reinterpret_cast<const std::uint32_t *>(&desc.source_codebook_id));
        p.layout = static_cast<std::uint8_t>(meta_word >> 24u);
        p.is_sb = __builtin_amdgcn_readfirstlane(
            static_cast<std::uint32_t>(
                ::llaminar2::nativeQuantisedLayoutRepresentation(p.layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded));
        p.sb_phase = __builtin_amdgcn_readfirstlane(::llaminar2::nativeQuantisedLayoutPhase(p.layout));
        p.code_shift = __builtin_amdgcn_readfirstlane(::llaminar2::nativeQuantisedLayoutCodeBitShift(p.layout));
        return p;
    }

    /** @brief Whether codebook CB has a dedicated zero-overhead fast path here. */
    template <int CB>
    inline constexpr bool kHasFastPath =
        (CB == 0 || CB == 4 || CB == 5 || CB == 6 || CB == 7 || CB == 8 ||
         CB == 12 || CB == 13 || CB == 14 || CB == 15 || CB == 19 ||
         CB == 24 || CB == 25 || CB == 26);

    /** @brief Whether codebook CB can use SuperblockCoded metadata layout. */
    template <int CB>
    inline constexpr bool kHasSuperblockLayout =
        (CB == 5 || CB == 7 || CB == 8 || CB == 12 || CB == 13 || CB == 14 || CB == 15 || CB == 24);

    /** @brief Hoisted superblock scale words for any partition span `b1 - b0 <= 8` (eliminates per-block `mins` loads!). */
    struct HoistedSuperblock
    {
        std::uint32_t sb_idx0 = 0u;
        std::uint32_t w0 = 0u;
        std::uint32_t w1 = 0u;
    };

    template <int CB>
    __device__ __forceinline__ HoistedSuperblock hoistSuperblockWords(
        const UniformMatrixPlanes &p, std::uint32_t b0, std::uint32_t b1, std::uint32_t col) noexcept
    {
        HoistedSuperblock h{};
        if constexpr (kHasSuperblockLayout<CB>)
        {
            const std::uint32_t idx0 = (b0 + p.sb_phase) >> 3;
            const std::uint32_t idx1 = (b1 - 1u + p.sb_phase) >> 3;
            h.sb_idx0 = idx0;
            const std::size_t off0 = static_cast<std::size_t>(idx0) * static_cast<std::size_t>(p.n) + col;
            const std::size_t off1 = static_cast<std::size_t>(idx1) * static_cast<std::size_t>(p.n) + col;
            if constexpr (CB == 5 || CB == 7)
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const auto r_mins = makeSlcBufferRsrc(p.mins);
                h.w0 = loadBufL1D32(r_mins, static_cast<std::uint32_t>(off0) * 4u);
                h.w1 = (idx1 != idx0) ? loadBufL1D32(r_mins, static_cast<std::uint32_t>(off1) * 4u) : h.w0;
#else
                h.w0 = loadG32<false>(static_cast<const std::uint32_t *>(p.mins) + off0);
                h.w1 = (idx1 != idx0) ? loadG32<false>(static_cast<const std::uint32_t *>(p.mins) + off1) : h.w0;
#endif
            }
            else
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                const auto r_mins = makeSlcBufferRsrc(p.mins);
                std::uint32_t lo, hi;
                if constexpr (CB == 13 || CB == 14 || CB == 15)
                {
                    lo = loadBufSlc16(r_mins, static_cast<std::uint32_t>(off0) * 2u);
                    hi = (idx1 != idx0) ? loadBufSlc16(r_mins, static_cast<std::uint32_t>(off1) * 2u) : lo;
                }
                else
                {
                    lo = loadBufL1D16(r_mins, static_cast<std::uint32_t>(off0) * 2u);
                    hi = (idx1 != idx0) ? loadBufL1D16(r_mins, static_cast<std::uint32_t>(off1) * 2u) : lo;
                }
                h.w0 = lo | (hi << 16u);
#else
                const std::uint32_t lo = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + off0);
                const std::uint32_t hi = (idx1 != idx0) ? loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + off1) : lo;
                h.w0 = lo | (hi << 16u);
#endif
            }
        }
        return h;
    }

    /** @brief Raw prefetched payload + metadata words for 2-in-flight software pipelining (tightly sized per CB). */
    template <int CB>
    struct FastBlockRaw
    {
        uint4 p0{};
        std::uint32_t sc_raw = 0u;
        std::uint32_t aux = 0u; ///< Per-block: mn_raw; SuperblockCoded: sb_word (never both live!).
    };

    template <>
    struct FastBlockRaw<19>
    {
        uint4 p0{};
        uint4 p1{};
        std::uint32_t sc_raw = 0u;
    };

    template <>
    struct FastBlockRaw<8>
    {
        uint4 p0{};
        uint2 p1{};
        std::uint32_t sc_raw = 0u;
        std::uint32_t aux = 0u;
    };

    template <>
    struct FastBlockRaw<6>
    {
        uint4 p0{};
        std::uint32_t qh = 0u;
        std::uint32_t sc_raw = 0u;
    };

    template <>
    struct FastBlockRaw<7>
    {
        uint4 p0{};
        std::uint32_t qh = 0u;
        std::uint32_t sc_raw = 0u;
        std::uint32_t aux = 0u;
    };

    template <>
    struct FastBlockRaw<13>
    {
        uint2 p0{};
        std::uint32_t b8 = 0u;
        std::uint32_t sc_raw = 0u;
        std::uint32_t aux = 0u;
    };

    template <>
    struct FastBlockRaw<14>
    {
        uint2 p0{};
        std::uint32_t b8 = 0u;
        std::uint32_t sc_raw = 0u;
        std::uint32_t aux = 0u;
    };

    template <>
    struct FastBlockRaw<15>
    {
        uint2 p0{};
        std::uint32_t sc_raw = 0u;
        std::uint32_t aux = 0u;
    };

    template <>
    struct FastBlockRaw<26>
    {
        uint2 p0{};
        std::uint32_t sc_raw = 0u;
    };

    /**
     * @brief Issue asynchronous non-blocking global loads for K32 block `(blk, col)`.
     *
     * @tparam SbMode 0 = runtime `p.is_sb`, 1 = compile-time SuperblockCoded (load `mins`),
     *                2 = compile-time SuperblockCoded with hoisted `HoistedSuperblock` (skip `mins` load!),
     *               -1 = compile-time flat PerBlock.
     */
    template <int CB, bool NT, int SbMode = 0>
    __device__ __forceinline__ FastBlockRaw<CB> prefetchFastBlock(
        const UniformMatrixPlanes &p,
        std::uint32_t blk,
        std::uint32_t col) noexcept
    {
        FastBlockRaw<CB> r{};
        const std::size_t lin = static_cast<std::size_t>(blk) * static_cast<std::size_t>(p.n) + col;
        const std::uint32_t lin32 = static_cast<std::uint32_t>(lin);
        auto isSb = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (SbMode > 0 && SbMode != 4) return true;
            else if constexpr (SbMode < 0) return false;
            else return __builtin_amdgcn_readfirstlane(p.is_sb) != 0u;
        };
        if constexpr (CB == 19)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                const auto r_pay = makeSlcBufferRsrc(p.payload);
                const std::uint32_t off = lin32 * 32u;
                r.p0 = loadBufSlc4(r_pay, off);
                r.p1 = loadBufSlc4(r_pay, off + 16u);
                r.sc_raw = loadBufL1D16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
            }
            else
#endif
            {
                const std::uint8_t *src = p.payload + lin * 32u;
                r.p0 = loadG4<false>(src);
                r.p1 = loadG4<false>(src + 16u);
                r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
            }
        }
        else if constexpr (CB == 5 || CB == 7)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                const auto r_pay = makeSlcBufferRsrc(p.payload);
                if constexpr (CB == 5)
                {
                    r.p0 = loadBufSlc4(r_pay, lin32 * 16u);
                }
                else
                {
                    const std::uint32_t off = lin32 * 20u;
                    r.p0 = loadBufSlc4(r_pay, off);
                    r.qh = loadBufSlc32(r_pay, off + 16u);
                }
            }
            else
#endif
            {
                if constexpr (CB == 5)
                {
                    r.p0 = loadG4<NT>(p.payload + lin * 16u);
                }
                else
                {
                    const std::uint8_t *src = p.payload + lin * 20u;
                    r.p0 = loadG4Align4<NT>(src);
                    r.qh = loadG32<false>(src + 16u);
                }
            }
            if (isSb())
            {
                if constexpr (SbMode == 2 || SbMode == 3)
                {
                    const std::uint32_t bit32 = static_cast<std::uint32_t>(p.code_shift) + lin32 * 12u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (NT)
                        r.sc_raw = loadBufL1D32(makeSlcBufferRsrc(p.scales), bit32 >> 3u);
                    else
#endif
                        r.sc_raw = loadG32Unaligned<false>(static_cast<const std::uint8_t *>(p.scales) + (bit32 >> 3u));
                }
                else
                {
                    const std::size_t bit = static_cast<std::size_t>(p.code_shift) + lin * 12u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (NT)
                        r.sc_raw = loadBufL1D32(makeSlcBufferRsrc(p.scales), static_cast<std::uint32_t>(bit >> 3));
                    else
#endif
                        r.sc_raw = loadG32Unaligned<false>(static_cast<const std::uint8_t *>(p.scales) + (bit >> 3));
                    if constexpr (SbMode != 2 && SbMode != 4)
                    {
                        const std::size_t sb =
                            static_cast<std::size_t>((blk + p.sb_phase) >> 3) * static_cast<std::size_t>(p.n) + col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                        if constexpr (NT)
                            r.aux = loadBufL1D32(makeSlcBufferRsrc(p.mins), static_cast<std::uint32_t>(sb) * 4u);
                        else
#endif
                            r.aux = loadG32<false>(static_cast<const std::uint32_t *>(p.mins) + sb);
                    }
                }
            }
            else
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                {
                    r.sc_raw = loadBufL1D16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
                    r.aux = loadBufL1D16(makeSlcBufferRsrc(p.mins), lin32 * 2u);
                }
                else
#endif
                {
                    r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
                    r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + lin);
                }
            }
        }
        else if constexpr (CB == 6)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                const auto r_pay = makeSlcBufferRsrc(p.payload);
                const std::uint32_t off = lin32 * 20u;
                r.p0 = loadBufSlc4(r_pay, off);
                r.qh = loadBufSlc32(r_pay, off + 16u);
                r.sc_raw = loadBufL1D16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
            }
            else
#endif
            {
                const std::uint8_t *src = p.payload + lin * 20u;
                r.p0 = loadG4Align4<NT>(src);
                r.qh = loadG32<false>(src + 16u);
                r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
            }
        }
        else if constexpr (CB == 8)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                const auto r_pay = makeSlcBufferRsrc(p.payload);
                const std::uint32_t off = lin32 * 24u;
                r.p0 = loadBufSlc4(r_pay, off);
                r.p1 = loadBufSlc2(r_pay, off + 16u);
            }
            else
#endif
            {
                const std::uint8_t *src = p.payload + lin * 24u;
                r.p0 = loadG4Align4<NT>(src);
                r.p1 = loadG2<false>(src + 16u);
            }
            if (isSb())
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                {
                    if (__builtin_expect(p.code_shift == 0u && (p.n & 1u) == 0u, 1))
                    {
                        const std::uint32_t sw =
                            loadBufSlc32(makeSlcBufferRsrc(p.scales), (lin32 & ~1u) << 1u);
                        r.sc_raw = (lin32 & 1u) ? (sw >> 16u) : (sw & 0xFFFFu);
                    }
                    else
                    {
                        const std::size_t bit = static_cast<std::size_t>(p.code_shift) + lin * 16u;
                        r.sc_raw = loadG32Unaligned<false>(
                            static_cast<const std::uint8_t *>(p.scales) + (bit >> 3));
                    }
                }
                else
#endif
                {
                    const std::size_t bit = static_cast<std::size_t>(p.code_shift) + lin * 16u;
                    r.sc_raw = loadG32Unaligned<false>(
                        static_cast<const std::uint8_t *>(p.scales) + (bit >> 3));
                }
                if constexpr (SbMode != 2 && SbMode != 3 && SbMode != 4)
                {
                    const std::size_t sb =
                        static_cast<std::size_t>((blk + p.sb_phase) >> 3) * static_cast<std::size_t>(p.n) + col;
                    r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + sb);
                }
            }
            else
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                {
                    r.sc_raw = loadBufL1D16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
                    r.aux = loadBufL1D16(makeSlcBufferRsrc(p.mins), lin32 * 2u);
                }
                else
#endif
                {
                    r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
                    r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + lin);
                }
            }
        }
        else if constexpr (CB == 0 || CB == 4)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                r.p0 = loadBufSlc4(makeSlcBufferRsrc(p.payload), lin32 * 16u);
                r.sc_raw = loadBufL1D16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
            }
            else
#endif
            {
                r.p0 = loadG4<NT>(p.payload + lin * 16u);
                r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
            }
        }
        else if constexpr (CB == 25)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                r.p0 = loadBufSlc4(makeSlcBufferRsrc(p.payload), lin32 * 16u);
                r.sc_raw = loadBufL1D8(makeSlcBufferRsrc(p.scales), lin32);
            }
            else
#endif
            {
                r.p0 = loadG4<NT>(p.payload + lin * 16u);
                r.sc_raw = loadG8<false>(static_cast<const std::uint8_t *>(p.scales) + lin);
            }
        }
        else if constexpr (CB == 24)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
                r.p0 = loadBufSlc4(makeSlcBufferRsrc(p.payload), lin32 * 16u);
            else
#endif
                r.p0 = loadG4<NT>(p.payload + lin * 16u);
            if (isSb())
            {
                const std::uint32_t bit32 = static_cast<std::uint32_t>(p.code_shift) + lin32 * 6u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                    r.sc_raw = loadBufL1D32(makeSlcBufferRsrc(p.scales), bit32 >> 3u);
                else
#endif
                    r.sc_raw = loadG32Unaligned<false>(static_cast<const std::uint8_t *>(p.scales) + (bit32 >> 3u));
                if constexpr (SbMode != 2 && SbMode != 3 && SbMode != 4)
                {
                    const std::size_t sb =
                        static_cast<std::size_t>((blk + p.sb_phase) >> 3) * static_cast<std::size_t>(p.n) + col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (NT)
                        r.aux = loadBufL1D16(makeSlcBufferRsrc(p.mins), static_cast<std::uint32_t>(sb) * 2u);
                    else
#endif
                        r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + sb);
                }
            }
            else
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                {
                    r.sc_raw = loadBufL1D16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
                    r.aux = loadBufL1D16(makeSlcBufferRsrc(p.mins), lin32 * 2u);
                }
                else
#endif
                {
                    r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
                    r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + lin);
                }
            }
        }
        else if constexpr (CB == 12)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                r.p0 = loadBufSlc3(makeSlcBufferRsrc(p.payload), lin32 * 12u);
            }
            else
#endif
            {
                const std::uint8_t *src = p.payload + lin * 12u;
                const uint2 idx = loadG2<false>(src);
                r.p0 = make_uint4(idx.x, idx.y, loadG32<false>(src + 8u), 0u);
            }
            if (isSb())
            {
                if constexpr (SbMode != 2 && SbMode != 3 && SbMode != 4)
                {
                    const std::size_t sb =
                        static_cast<std::size_t>((blk + p.sb_phase) >> 3) * static_cast<std::size_t>(p.n) + col;
                    r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + sb);
                }
            }
            else
            {
                r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
            }
        }
        else if constexpr (CB == 13)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                // Alignment-1 safe L1-cached L2-bypass raw buffer loads for 9B IQ2_S payload.
                const auto r_pay = makeSlcBufferRsrc(p.payload);
                const std::uint32_t off = lin32 * 9u;
                r.p0 = loadBufSlc2(r_pay, off);
                r.b8 = static_cast<std::uint32_t>(loadBufSlc8(r_pay, off + 8u));
            }
            else
#endif
            {
                const std::uint8_t *src = p.payload + lin * 9u;
                r.p0 = make_uint2(loadG32Unaligned<false>(src), loadG32Unaligned<false>(src + 4u));
                r.b8 = static_cast<std::uint32_t>(loadG8<false>(src + 8u));
            }
            if (isSb())
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                    r.sc_raw = static_cast<std::uint32_t>(loadBufSlc8(makeSlcBufferRsrc(p.scales), lin32));
                else
#endif
                    r.sc_raw = loadG8<false>(static_cast<const std::uint8_t *>(p.scales) + lin);
                if constexpr (SbMode != 2 && SbMode != 3 && SbMode != 4)
                {
                    const std::size_t sb =
                        static_cast<std::size_t>((blk + p.sb_phase) >> 3) * static_cast<std::size_t>(p.n) + col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (NT)
                        r.aux = loadBufSlc16(makeSlcBufferRsrc(p.mins), static_cast<std::uint32_t>(sb) * 2u);
                    else
#endif
                        r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + sb);
                }
            }
            else
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                {
                    r.sc_raw = loadBufSlc16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
                    r.aux = loadBufSlc16(makeSlcBufferRsrc(p.mins), lin32 * 2u);
                }
                else
#endif
                {
                    r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
                    r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + lin);
                }
            }
        }
        else if constexpr (CB == 14)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                // Alignment-1 safe L1-cached L2-bypass raw buffer loads for 9B IQ2_XS payload.
                const auto r_pay = makeSlcBufferRsrc(p.payload);
                const std::uint32_t off = lin32 * 9u;
                r.p0 = loadBufSlc2(r_pay, off);
                r.b8 = static_cast<std::uint32_t>(loadBufSlc8(r_pay, off + 8u));
            }
            else
#endif
            {
                const std::uint8_t *src = p.payload + lin * 9u;
                r.p0 = make_uint2(loadG32Unaligned<false>(src), loadG32Unaligned<false>(src + 4u));
                r.b8 = static_cast<std::uint32_t>(loadG8<false>(src + 8u));
            }
            if (isSb())
            {
                if constexpr (SbMode != 2 && SbMode != 3 && SbMode != 4)
                {
                    const std::size_t sb =
                        static_cast<std::size_t>((blk + p.sb_phase) >> 3) * static_cast<std::size_t>(p.n) + col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (NT)
                        r.aux = loadBufSlc16(makeSlcBufferRsrc(p.mins), static_cast<std::uint32_t>(sb) * 2u);
                    else
#endif
                        r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + sb);
                }
            }
            else
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                {
                    r.sc_raw = loadBufSlc16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
                    r.aux = loadBufSlc16(makeSlcBufferRsrc(p.mins), lin32 * 2u);
                }
                else
#endif
                {
                    r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
                    r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + lin);
                }
            }
        }
        else if constexpr (CB == 15)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
                r.p0 = loadBufSlc2(makeSlcBufferRsrc(p.payload), lin32 * 8u);
            else
#endif
                r.p0 = loadG2<false>(p.payload + lin * 8u);
            if (isSb())
            {
                if constexpr (SbMode != 2 && SbMode != 3 && SbMode != 4)
                {
                    const std::size_t sb =
                        static_cast<std::size_t>((blk + p.sb_phase) >> 3) * static_cast<std::size_t>(p.n) + col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                    if constexpr (NT)
                        r.aux = loadBufSlc16(makeSlcBufferRsrc(p.mins), static_cast<std::uint32_t>(sb) * 2u);
                    else
#endif
                        r.aux = loadG16<false>(static_cast<const std::uint16_t *>(p.mins) + sb);
                }
            }
            else
            {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
                if constexpr (NT)
                    r.sc_raw = loadBufSlc16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
                else
#endif
                    r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
            }
        }
        else if constexpr (CB == 26)
        {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
            if constexpr (NT)
            {
                r.p0 = loadBufSlc2(makeSlcBufferRsrc(p.payload), lin32 * 8u);
                r.sc_raw = loadBufSlc16(makeSlcBufferRsrc(p.scales), lin32 * 2u);
            }
            else
#endif
            {
                r.p0 = loadG2<false>(p.payload + lin * 8u);
                r.sc_raw = loadG16<false>(static_cast<const std::uint16_t *>(p.scales) + lin);
            }
        }
        return r;
    }

    /** @brief Decode prefetched `FastBlockRaw<CB>` into packed `int32_t w[8]` and exact FP32 scale(s). */
    template <int CB, int SbMode = 0>
    __device__ __forceinline__ void decodeFastBlock(
        const FastBlockRaw<CB> &raw,
        const UniformMatrixPlanes &p,
        std::size_t lin,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        std::int32_t w[8],
        float &s_lo,
        float &s_hi_or_min,
        std::uint32_t blk = 0u,
        HoistedSuperblock hoisted_sb = {}) noexcept
    {
        (void)decoder; (void)iq3_lds_grid; (void)iq2_lds_grid; (void)blk; (void)hoisted_sb;
        auto isSb = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (SbMode > 0 && SbMode != 4) return true;
            else if constexpr (SbMode < 0) return false;
            else return __builtin_amdgcn_readfirstlane(p.is_sb) != 0u;
        };
        auto sbWord = [&]() __attribute__((always_inline)) -> std::uint32_t {
            if constexpr (!kHasSuperblockLayout<CB>)
                return 0u;
            else if constexpr (SbMode == 3)
                return hoisted_sb.w0;
            else if constexpr (SbMode == 2 || SbMode == 4)
            {
                const bool first = (((blk + p.sb_phase) >> 3) == hoisted_sb.sb_idx0);
                if constexpr (CB == 5 || CB == 7)
                    return first ? hoisted_sb.w0 : hoisted_sb.w1;
                else
                    return first ? (hoisted_sb.w0 & 0xFFFFu) : (hoisted_sb.w0 >> 16u);
            }
            else
                return raw.aux;
        };
        s_hi_or_min = 0.0f;
        if constexpr (CB == 19)
        {
            w[0] = static_cast<std::int32_t>(raw.p0.x);
            w[1] = static_cast<std::int32_t>(raw.p0.y);
            w[2] = static_cast<std::int32_t>(raw.p0.z);
            w[3] = static_cast<std::int32_t>(raw.p0.w);
            w[4] = static_cast<std::int32_t>(raw.p1.x);
            w[5] = static_cast<std::int32_t>(raw.p1.y);
            w[6] = static_cast<std::int32_t>(raw.p1.z);
            w[7] = static_cast<std::int32_t>(raw.p1.w);
            s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
        }
        else if constexpr (CB == 5 || CB == 7)
        {
            const std::uint32_t words[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            if constexpr (CB == 5)
            {
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    w[g] = static_cast<std::int32_t>(words[g] & 0x0F0F0F0Fu);
                    w[g + 4] = static_cast<std::int32_t>((words[g] >> 4u) & 0x0F0F0F0Fu);
                }
            }
            else
            {
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    const std::uint32_t hb_lo = q5HighBitsFast((raw.qh >> (g * 4)) & 0xFu);
                    const std::uint32_t hb_hi = q5HighBitsFast((raw.qh >> (g * 4 + 16)) & 0xFu);
                    w[g] = static_cast<std::int32_t>((words[g] & 0x0F0F0F0Fu) | hb_lo);
                    w[g + 4] = static_cast<std::int32_t>(((words[g] >> 4u) & 0x0F0F0F0Fu) | hb_hi);
                }
            }
            if (isSb())
            {
                const std::uint32_t shift = (p.code_shift + ((static_cast<std::uint32_t>(lin) & 1u) << 2u)) & 7u;
                const std::uint32_t code = (raw.sc_raw >> shift) & 0xFFFu;
                const std::uint32_t sbw = sbWord();
                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw >> 16u)));
                const float raw_sc = d * static_cast<float>(code & 63u);
                const float raw_mn = (-dmin) * static_cast<float>((code >> 6u) & 63u);
                s_lo = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
                s_hi_or_min = __fadd_rn(__half2float(__float2half_rn(raw_mn)), 0.0f);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_hi_or_min = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
            }
        }
        else if constexpr (CB == 6)
        {
            const std::uint32_t words[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t hb_lo = q5HighBitsFast((raw.qh >> (g * 4)) & 0xFu);
                const std::uint32_t hb_hi = q5HighBitsFast((raw.qh >> (g * 4 + 16)) & 0xFu);
                const std::uint32_t lo = (words[g] & 0x0F0F0F0Fu) | hb_lo;
                const std::uint32_t hi = ((words[g] >> 4u) & 0x0F0F0F0Fu) | hb_hi;
                w[g] = static_cast<std::int32_t>((lo + 0x70707070u) ^ 0x80808080u);
                w[g + 4] = static_cast<std::int32_t>((hi + 0x70707070u) ^ 0x80808080u);
            }
            s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
        }
        else if constexpr (CB == 8)
        {
            const std::uint32_t ql[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            const std::uint32_t qh0 = raw.p1.x;
            const std::uint32_t qh1 = raw.p1.y;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t hb_lo = (qh0 >> (g * 8)) & 0xFFu;
                const std::uint32_t hb_hi = (qh1 >> (g * 8)) & 0xFFu;
                w[g] = decodeQ6Word(ql[g], hb_lo);
                w[g + 4] = decodeQ6Word(ql[g] >> 4u, hb_hi);
            }
            float d = 0.0f;
            std::uint16_t coeff_word = 0u;
            if (isSb())
            {
                const std::uint32_t shift = p.code_shift & 7u;
                coeff_word = static_cast<std::uint16_t>((raw.sc_raw >> shift) & 0xFFFFu);
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
            }
            else
            {
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                coeff_word = static_cast<std::uint16_t>(raw.aux);
            }
            s_lo = device_fp32_contract::multiply(d, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(coeff_word)));
            s_hi_or_min = device_fp32_contract::multiply(d, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(coeff_word)));
        }
        else if constexpr (CB == 0)
        {
            const std::uint32_t words[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const std::uint32_t lo = words[g] & 0x0F0F0F0Fu;
                const std::uint32_t hi = (words[g] >> 4u) & 0x0F0F0F0Fu;
                w[g] = static_cast<std::int32_t>((lo + 0x78787878u) ^ 0x80808080u);
                w[g + 4] = static_cast<std::int32_t>((hi + 0x78787878u) ^ 0x80808080u);
            }
            s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
        }
        else if constexpr (CB == 4 || CB == 24 || CB == 25)
        {
            const std::uint32_t words[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                std::uint32_t lo = 0u, hi = 0u;
                decodeNibbleLutWord<CB>(words[g], lo, hi);
                w[g] = static_cast<std::int32_t>(lo);
                w[g + 4] = static_cast<std::int32_t>(hi);
            }
            if constexpr (CB == 4)
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            }
            else if constexpr (CB == 25)
            {
                s_lo = ::llaminar2::native_quantised_scale::e8m0Scale(static_cast<std::uint8_t>(raw.sc_raw & 0xFFu));
            }
            else
            {
                if (isSb())
                {
                    const std::uint32_t ulin = static_cast<std::uint32_t>(lin);
                    const std::uint32_t shift = (p.code_shift + ((ulin << 2u) + (ulin << 1u))) & 7u;
                    const std::uint32_t ls = (raw.sc_raw >> shift) & 63u;
                    const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
                    s_lo = device_fp32_contract::multiply(d, static_cast<float>(static_cast<int>(ls) - 32));
                }
                else
                {
                    const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                    s_lo = device_fp32_contract::multiply(
                        d, static_cast<float>(::llaminar2::native_quantised_iq4xs_scale::coefficient(
                               static_cast<std::uint16_t>(raw.aux))));
                }
            }
        }
        else if constexpr (CB == 12)
        {
            const std::uint32_t idx0 = raw.p0.x;
            const std::uint32_t idx1 = raw.p0.y;
            const std::uint32_t raw_signs = raw.p0.z;
            const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<12u>(raw_signs);
            const std::uint32_t *grid32 = iq3_lds_grid ? iq3_lds_grid : decoder.d_iq3xxs_grid;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                const std::uint32_t src_w = (g < 4) ? idx0 : idx1;
                const int idx = static_cast<int>((src_w >> ((g & 3) * 8)) & 0xFFu);
                w[g] = static_cast<std::int32_t>(applySigns4NonZero(grid32[idx], (signs32 >> (g * 4)) & 0x0Fu));
            }
            if (isSb())
            {
                const std::uint32_t code =
                    ((raw_signs >> 7u) & 1u) | ((raw_signs >> 14u) & 2u) |
                    ((raw_signs >> 21u) & 4u) | ((raw_signs >> 28u) & 8u);
                const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code)), 0.5f);
                s_lo = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            }
        }
        else if constexpr (CB == 13)
        {
            const std::uint32_t idx_w = raw.p0.x;
            const std::uint32_t qh_byte = raw.p0.y & 0xFFu;
            const std::uint32_t signs32 = (raw.p0.y >> 8u) | (raw.b8 << 24u);
            const std::uint64_t *grid64 = iq2_lds_grid ? iq2_lds_grid : decoder.d_iq2s_grid;
#pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const int idx = static_cast<int>((idx_w >> (l * 8)) & 0xFFu) |
                                (static_cast<int>((qh_byte >> (2 * l)) & 0x3u) << 8);
                const std::uint64_t grid8 = grid64[idx];
                const std::uint32_t signs = (signs32 >> (l * 8)) & 0xFFu;
                w[l * 2] = static_cast<std::int32_t>(
                    applySigns4NonZero(static_cast<std::uint32_t>(grid8), signs & 0x0Fu));
                w[l * 2 + 1] = static_cast<std::int32_t>(
                    applySigns4NonZero(static_cast<std::uint32_t>(grid8 >> 32u), signs >> 4u));
            }
            float d = 0.0f;
            std::uint32_t code = 0u;
            if (isSb())
            {
                code = raw.sc_raw & 0xFFu;
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
            }
            else
            {
                d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                code = raw.aux & 0xFFu;
            }
            s_lo = device_fp32_contract::multiply(
                device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code & 15u)), 0.25f);
            s_hi_or_min = device_fp32_contract::multiply(
                device_fp32_contract::multiply(d, 0.5f + static_cast<float>((code >> 4u) & 15u)), 0.25f);
        }
        else if constexpr (CB == 14)
        {
            const std::uint32_t idx_w = raw.p0.x;
            const std::uint32_t qh_byte = raw.p0.y & 0xFFu;
            const std::uint32_t raw_signs = (raw.p0.y >> 8u) | ((raw.b8 & 0xFFu) << 24u);
            const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<14u>(raw_signs);
            const std::uint64_t *grid64 = iq2_lds_grid ? iq2_lds_grid : decoder.d_iq2xs_grid;
#pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const int idx = static_cast<int>((idx_w >> (l * 8)) & 0xFFu) |
                                (static_cast<int>((qh_byte >> l) & 0x1u) << 8);
                const std::uint64_t grid8 = grid64[idx];
                const std::uint32_t signs = (signs32 >> (l * 8)) & 0xFFu;
                w[l * 2] = static_cast<std::int32_t>(
                    applySigns4NonZero(static_cast<std::uint32_t>(grid8), signs & 0x0Fu));
                w[l * 2 + 1] = static_cast<std::int32_t>(
                    applySigns4NonZero(static_cast<std::uint32_t>(grid8 >> 32u), signs >> 4u));
            }
            if (isSb())
            {
                const std::uint32_t code_lo = fastCode4FromSigns(raw_signs);
                const std::uint32_t code_hi = (qh_byte >> 4u) & 15u;
                const std::uint16_t db = static_cast<std::uint16_t>(sbWord());
                const bool non_nan = (__ballot((db & 0x7FFFu) > 0x7C00u) == 0ull);
                const float d = __half2float(__ushort_as_half(db));
                const float raw_lo = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code_lo)), 0.25f);
                const float raw_hi = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code_hi)), 0.25f);
                s_lo = fastPreparedHalfScale(raw_lo, non_nan);
                s_hi_or_min = fastPreparedHalfScale(raw_hi, non_nan);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_hi_or_min = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
            }
        }
        else if constexpr (CB == 15)
        {
            const std::uint32_t idx_w = raw.p0.x;
            const std::uint32_t raw_signs = raw.p0.y;
            const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<15u>(raw_signs);
            const std::uint64_t *grid64 = iq2_lds_grid ? iq2_lds_grid : decoder.d_iq2xxs_grid;
#pragma unroll
            for (int l = 0; l < 4; ++l)
            {
                const int idx = static_cast<int>((idx_w >> (l * 8)) & 0xFFu);
                const std::uint64_t grid8 = grid64[idx];
                const std::uint32_t signs = (signs32 >> (l * 8)) & 0xFFu;
                w[l * 2] = static_cast<std::int32_t>(
                    applySigns4NonZero(static_cast<std::uint32_t>(grid8), signs & 0x0Fu));
                w[l * 2 + 1] = static_cast<std::int32_t>(
                    applySigns4NonZero(static_cast<std::uint32_t>(grid8 >> 32u), signs >> 4u));
            }
            if (isSb())
            {
                const std::uint32_t code = fastCode4FromSigns(raw_signs);
                const std::uint16_t db = static_cast<std::uint16_t>(sbWord());
                const bool non_nan = (__ballot((db & 0x7FFFu) > 0x7C00u) == 0ull);
                const float d = __half2float(__ushort_as_half(db));
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(d, 0.5f + static_cast<float>(code)), 0.25f);
                s_lo = fastPreparedHalfScale(raw_sc, non_nan);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            }
        }
        else if constexpr (CB == 26)
        {
            fastDecodeQ2_0Word(raw.p0.x, w[0], w[1], w[2], w[3]);
            fastDecodeQ2_0Word(raw.p0.y, w[4], w[5], w[6], w[7]);
            s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
        }
    }

    /** @brief Exact 0-ULP single-row K32 block contribution (preserves signed zero before ascending fold). */
    template <int CB>
    __device__ __forceinline__ float fastBlockContributionSingleRow(
        const std::int32_t (&w)[8],
        float s_lo,
        float s_hi_or_min,
        int4 a0,
        int4 a1,
        float2 meta) noexcept
    {
        constexpr std::uint32_t kind = prefill_universal::codebookContributionKind(CB);
        std::int32_t dlo = rocm_integer_contract::signedDot4(a0.x, w[0], 0);
        dlo = rocm_integer_contract::signedDot4(a0.y, w[1], dlo);
        dlo = rocm_integer_contract::signedDot4(a0.z, w[2], dlo);
        dlo = rocm_integer_contract::signedDot4(a0.w, w[3], dlo);
        if constexpr (kind == prefill_universal::kKindSingleSym)
        {
            dlo = rocm_integer_contract::signedDot4(a1.x, w[4], dlo);
            dlo = rocm_integer_contract::signedDot4(a1.y, w[5], dlo);
            dlo = rocm_integer_contract::signedDot4(a1.z, w[6], dlo);
            dlo = rocm_integer_contract::signedDot4(a1.w, w[7], dlo);
            return device_native_quantised_contract::singleScaleBlock(dlo, s_lo, meta.x);
        }
        else if constexpr (kind == prefill_universal::kKindSingleAsym)
        {
            dlo = rocm_integer_contract::signedDot4(a1.x, w[4], dlo);
            dlo = rocm_integer_contract::signedDot4(a1.y, w[5], dlo);
            dlo = rocm_integer_contract::signedDot4(a1.z, w[6], dlo);
            dlo = rocm_integer_contract::signedDot4(a1.w, w[7], dlo);
            const float c = device_native_quantised_contract::singleScaleBlock(dlo, s_lo, meta.x);
            const float corr = device_native_quantised_contract::singleScaleCorrection(
                static_cast<std::int32_t>(meta.y), s_hi_or_min, meta.x);
            return device_native_quantised_contract::accumulate(c, corr);
        }
        else
        {
            std::int32_t dhi = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
            dhi = rocm_integer_contract::signedDot4(a1.y, w[5], dhi);
            dhi = rocm_integer_contract::signedDot4(a1.z, w[6], dhi);
            dhi = rocm_integer_contract::signedDot4(a1.w, w[7], dhi);
            return device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi_or_min, meta.x);
        }
    }

    /** @brief Exact 0-ULP single-row dot-product + accumulate for a decoded fast block `CB`. */
    template <int CB>
    __device__ __forceinline__ float accumulateFastBlockSingleRow(
        float acc,
        const std::int32_t (&w)[8],
        float s_lo,
        float s_hi_or_min,
        int4 a0,
        int4 a1,
        float2 meta) noexcept
    {
        return device_fp32_contract::add(
            acc, fastBlockContributionSingleRow<CB>(w, s_lo, s_hi_or_min, a0, a1, meta));
    }

    /**
     * @brief Register-lean 0-ULP fused decode+dot+accumulate directly from `FastBlockRaw<CB>`.
     *
     * Avoids materializing `int32_t w[8]` AND consumes `a0` (low 16B) before loading `a1`
     * (high 16B), saving 12 VGPRs on `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` so 3-in-flight and
     * 2-in-flight pipelines compile with 0B spills on `gfx906;gfx1100`!
     */
    template <int CB, int SbMode = 0, typename LoadA0, typename LoadA1, typename LoadMeta>
    __device__ __forceinline__ float accumulateFastBlockRawSingleRowLazy(
        float acc,
        const FastBlockRaw<CB> &raw,
        const UniformMatrixPlanes &p,
        std::uint32_t lin,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        LoadA0 &&loadA0,
        LoadA1 &&loadA1,
        LoadMeta &&loadMeta,
        std::uint32_t blk = 0u,
        HoistedSuperblock hoisted_sb = {}) noexcept
    {
        auto sbWord = [&]() __attribute__((always_inline)) -> std::uint32_t {
            if constexpr (!kHasSuperblockLayout<CB>)
                return 0u;
            else if constexpr (SbMode == 3)
                return hoisted_sb.w0;
            else if constexpr (SbMode == 2 || SbMode == 4)
            {
                const bool first = (((blk + p.sb_phase) >> 3) == hoisted_sb.sb_idx0);
                if constexpr (CB == 5 || CB == 7)
                    return first ? hoisted_sb.w0 : hoisted_sb.w1;
                else
                    return first ? (hoisted_sb.w0 & 0xFFFFu) : (hoisted_sb.w0 >> 16u);
            }
            else
                return raw.aux;
        };
        auto isSb = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (SbMode > 0 && SbMode != 4) return true;
            else if constexpr (SbMode < 0) return false;
            else return __builtin_amdgcn_readfirstlane(p.is_sb) != 0u;
        };

        if constexpr (CB == 5)
        {
            std::int32_t d = 0;
            {
                const int4 a0 = loadA0();
                d = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(raw.p0.x & 0x0F0F0F0Fu), d);
                d = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(raw.p0.y & 0x0F0F0F0Fu), d);
                d = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(raw.p0.z & 0x0F0F0F0Fu), d);
                d = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(raw.p0.w & 0x0F0F0F0Fu), d);
            }
            {
                const int4 a1 = loadA1();
                d = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>((raw.p0.x >> 4u) & 0x0F0F0F0Fu), d);
                d = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>((raw.p0.y >> 4u) & 0x0F0F0F0Fu), d);
                d = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>((raw.p0.z >> 4u) & 0x0F0F0F0Fu), d);
                d = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>((raw.p0.w >> 4u) & 0x0F0F0F0Fu), d);
            }
            float s_lo, s_mn;
            if (isSb())
            {
                const std::uint32_t shift = (p.code_shift + ((lin & 1u) << 2u)) & 7u;
                const std::uint32_t code = (raw.sc_raw >> shift) & 0xFFFu;
                const std::uint32_t sbw = sbWord();
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw >> 16u)));
                s_lo = __fadd_rn(__half2float(__float2half_rn(df * static_cast<float>(code & 63u))), 0.0f);
                s_mn = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
            }
            const float2 meta = loadMeta();
            const float c = device_native_quantised_contract::singleScaleBlock(d, s_lo, meta.x);
            const float corr = device_native_quantised_contract::singleScaleCorrection(
                static_cast<std::int32_t>(meta.y), s_mn, meta.x);
            return device_fp32_contract::add(acc, device_native_quantised_contract::accumulate(c, corr));
        }
        else if constexpr (CB == 7)
        {
            const std::uint32_t words[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            std::int32_t d = 0;
            {
                const int4 a0 = loadA0();
                const std::int32_t a_lo[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    const std::uint32_t hb_lo = q5HighBitsFast((raw.qh >> (g * 4)) & 0xFu);
                    d = rocm_integer_contract::signedDot4(
                        a_lo[g], static_cast<std::int32_t>((words[g] & 0x0F0F0F0Fu) | hb_lo), d);
                }
            }
            {
                const int4 a1 = loadA1();
                const std::int32_t a_hi[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
                    const std::uint32_t hb_hi = q5HighBitsFast((raw.qh >> (g * 4 + 16)) & 0xFu);
                    d = rocm_integer_contract::signedDot4(
                        a_hi[g], static_cast<std::int32_t>(((words[g] >> 4u) & 0x0F0F0F0Fu) | hb_hi), d);
                }
            }
            float s_lo, s_mn;
            if (isSb())
            {
                const std::uint32_t shift = (p.code_shift + ((lin & 1u) << 2u)) & 7u;
                const std::uint32_t code = (raw.sc_raw >> shift) & 0xFFFu;
                const std::uint32_t sbw = sbWord();
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw >> 16u)));
                s_lo = __fadd_rn(__half2float(__float2half_rn(df * static_cast<float>(code & 63u))), 0.0f);
                s_mn = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
            }
            const float2 meta = loadMeta();
            const float c = device_native_quantised_contract::singleScaleBlock(d, s_lo, meta.x);
            const float corr = device_native_quantised_contract::singleScaleCorrection(
                static_cast<std::int32_t>(meta.y), s_mn, meta.x);
            return device_fp32_contract::add(acc, device_native_quantised_contract::accumulate(c, corr));
        }
        else if constexpr (CB == 8)
        {
            const std::uint32_t ql[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            std::int32_t dlo = 0, dhi = 0;
            {
                const int4 a0 = loadA0();
                const std::int32_t a_lo[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    dlo = rocm_integer_contract::signedDot4(
                        a_lo[g], decodeQ6Word(ql[g], (raw.p1.x >> (g * 8)) & 0xFFu), dlo);
            }
            {
                const int4 a1 = loadA1();
                const std::int32_t a_hi[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    dhi = rocm_integer_contract::signedDot4(
                        a_hi[g], decodeQ6Word(ql[g] >> 4u, (raw.p1.y >> (g * 8)) & 0xFFu), dhi);
            }
            float df = 0.0f;
            std::uint16_t coeff_word = 0u;
            if (isSb())
            {
                const std::uint32_t shift = p.code_shift & 7u;
                coeff_word = static_cast<std::uint16_t>((raw.sc_raw >> shift) & 0xFFFFu);
                df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
            }
            else
            {
                df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                coeff_word = static_cast<std::uint16_t>(raw.aux);
            }
            const float2 meta = loadMeta();
            const float s_lo = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::low(coeff_word)));
            const float s_hi = device_fp32_contract::multiply(df, static_cast<float>(::llaminar2::native_quantised_q6_scale::high(coeff_word)));
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, meta.x));
        }
        else if constexpr (CB == 24)
        {
            const std::uint32_t words[4] = {raw.p0.x, raw.p0.y, raw.p0.z, raw.p0.w};
            std::int32_t d = 0;
            constexpr std::uint32_t kLut0 = 0xbfad9881u;
            constexpr std::uint32_t kLut1 = 0xf6eaddcfu;
            constexpr std::uint32_t kLut2 = 0x26190d01u;
            constexpr std::uint32_t kLut3 = 0x71594535u;
            {
                const int4 a0 = loadA0();
                const std::int32_t a_lo[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
#if defined(__HIP_DEVICE_COMPILE__)
                    const std::uint32_t lo_idx = words[g] & 0x07070707u;
                    const std::uint32_t lo_p0 = __builtin_amdgcn_perm(kLut1, kLut0, lo_idx);
                    const std::uint32_t lo_p1 = __builtin_amdgcn_perm(kLut3, kLut2, lo_idx);
                    const std::uint32_t lo_sel = 0x03020100u | ((words[g] >> 1u) & 0x04040404u);
                    const std::uint32_t lo = __builtin_amdgcn_perm(lo_p1, lo_p0, lo_sel);
#else
                    std::uint32_t lo = 0u, hi = 0u;
                    decodeNibbleLutWord<24>(words[g], lo, hi);
#endif
                    d = rocm_integer_contract::signedDot4(a_lo[g], static_cast<std::int32_t>(lo), d);
                }
            }
            {
                const int4 a1 = loadA1();
                const std::int32_t a_hi[4] = {a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int g = 0; g < 4; ++g)
                {
#if defined(__HIP_DEVICE_COMPILE__)
                    const std::uint32_t hi_idx = (words[g] >> 4u) & 0x07070707u;
                    const std::uint32_t hi_p0 = __builtin_amdgcn_perm(kLut1, kLut0, hi_idx);
                    const std::uint32_t hi_p1 = __builtin_amdgcn_perm(kLut3, kLut2, hi_idx);
                    const std::uint32_t hi_sel = 0x03020100u | ((words[g] >> 5u) & 0x04040404u);
                    const std::uint32_t hi = __builtin_amdgcn_perm(hi_p1, hi_p0, hi_sel);
#else
                    std::uint32_t lo = 0u, hi = 0u;
                    decodeNibbleLutWord<24>(words[g], lo, hi);
#endif
                    d = rocm_integer_contract::signedDot4(a_hi[g], static_cast<std::int32_t>(hi), d);
                }
            }
            float s_lo;
            if (isSb())
            {
                const std::uint32_t shift = (p.code_shift + ((lin << 2u) + (lin << 1u))) & 7u;
                const std::uint32_t ls = (raw.sc_raw >> shift) & 63u;
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
                s_lo = device_fp32_contract::multiply(df, static_cast<float>(static_cast<int>(ls) - 32));
            }
            else
            {
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_lo = device_fp32_contract::multiply(
                    df, static_cast<float>(::llaminar2::native_quantised_iq4xs_scale::coefficient(
                           static_cast<std::uint16_t>(raw.aux))));
            }
            const float2 meta = loadMeta();
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(d, s_lo, meta.x));
        }
        else if constexpr (CB == 12)
        {
            const std::uint32_t idx0 = raw.p0.x;
            const std::uint32_t idx1 = raw.p0.y;
            const std::uint32_t raw_signs = raw.p0.z;
            const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<12u>(raw_signs);
            const std::uint32_t *grid32 = iq3_lds_grid ? iq3_lds_grid : decoder.d_iq3xxs_grid;
            std::int32_t d = 0;
            {
                const int4 a0 = loadA0();
                const std::uint32_t g0 = grid32[idx0 & 0xFFu];
                const std::uint32_t g1 = grid32[(idx0 >> 8u) & 0xFFu];
                const std::uint32_t g2 = grid32[(idx0 >> 16u) & 0xFFu];
                const std::uint32_t g3 = grid32[(idx0 >> 24u) & 0xFFu];
                d = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(applySigns4NonZero(g0, signs32 & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(applySigns4NonZero(g1, (signs32 >> 4u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(applySigns4NonZero(g2, (signs32 >> 8u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(applySigns4NonZero(g3, (signs32 >> 12u) & 0x0Fu)), d);
            }
            {
                const int4 a1 = loadA1();
                const std::uint32_t g4 = grid32[idx1 & 0xFFu];
                const std::uint32_t g5 = grid32[(idx1 >> 8u) & 0xFFu];
                const std::uint32_t g6 = grid32[(idx1 >> 16u) & 0xFFu];
                const std::uint32_t g7 = grid32[(idx1 >> 24u) & 0xFFu];
                d = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(applySigns4NonZero(g4, (signs32 >> 16u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(applySigns4NonZero(g5, (signs32 >> 20u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(applySigns4NonZero(g6, (signs32 >> 24u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(applySigns4NonZero(g7, (signs32 >> 28u) & 0x0Fu)), d);
            }
            float s_lo;
            if (isSb())
            {
                const std::uint32_t code =
                    ((raw_signs >> 7u) & 1u) | ((raw_signs >> 14u) & 2u) |
                    ((raw_signs >> 21u) & 4u) | ((raw_signs >> 28u) & 8u);
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(df, 0.5f + static_cast<float>(code)), 0.5f);
                s_lo = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            }
            const float2 meta = loadMeta();
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(d, s_lo, meta.x));
        }
        else if constexpr (CB == 13)
        {
            const std::uint32_t idx_w = raw.p0.x;
            const std::uint32_t qh_byte = raw.p0.y & 0xFFu;
            const std::uint32_t signs32 = (raw.p0.y >> 8u) | (raw.b8 << 24u);
            const std::uint64_t *grid64 = iq2_lds_grid ? iq2_lds_grid : decoder.d_iq2s_grid;
            std::int32_t dlo = 0;
            {
                const int4 a0 = loadA0();
                const std::uint64_t g0 = grid64[(idx_w & 0xFFu) | ((qh_byte & 0x3u) << 8u)];
                const std::uint64_t g1 = grid64[((idx_w >> 8u) & 0xFFu) | (((qh_byte >> 2u) & 0x3u) << 8u)];
                dlo = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu)), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu)), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu)), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu)), dlo);
            }
            std::int32_t dhi = 0;
            {
                const int4 a1 = loadA1();
                const std::uint64_t g2 = grid64[((idx_w >> 16u) & 0xFFu) | (((qh_byte >> 4u) & 0x3u) << 8u)];
                const std::uint64_t g3 = grid64[((idx_w >> 24u) & 0xFFu) | (((qh_byte >> 6u) & 0x3u) << 8u)];
                dhi = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu)), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu)), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu)), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu)), dhi);
            }
            float df = 0.0f;
            std::uint32_t code = 0u;
            if (isSb())
            {
                code = raw.sc_raw & 0xFFu;
                df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
            }
            else
            {
                df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                code = raw.aux & 0xFFu;
            }
            const float s_lo = device_fp32_contract::multiply(
                device_fp32_contract::multiply(df, 0.5f + static_cast<float>(code & 15u)), 0.25f);
            const float s_hi = device_fp32_contract::multiply(
                device_fp32_contract::multiply(df, 0.5f + static_cast<float>((code >> 4u) & 15u)), 0.25f);
            const float2 meta = loadMeta();
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, meta.x));
        }
        else if constexpr (CB == 14)
        {
            const std::uint32_t idx_w = raw.p0.x;
            const std::uint32_t qh_byte = raw.p0.y & 0xFFu;
            const std::uint32_t raw_signs = (raw.p0.y >> 8u) | ((raw.b8 & 0xFFu) << 24u);
            const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<14u>(raw_signs);
            const std::uint64_t *grid64 = iq2_lds_grid ? iq2_lds_grid : decoder.d_iq2xs_grid;
            std::int32_t dlo = 0;
            {
                const int4 a0 = loadA0();
                const std::uint64_t g0 = grid64[(idx_w & 0xFFu) | ((qh_byte & 0x1u) << 8u)];
                const std::uint64_t g1 = grid64[((idx_w >> 8u) & 0xFFu) | (((qh_byte >> 1u) & 0x1u) << 8u)];
                dlo = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu)), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu)), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu)), dlo);
                dlo = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu)), dlo);
            }
            std::int32_t dhi = 0;
            {
                const int4 a1 = loadA1();
                const std::uint64_t g2 = grid64[((idx_w >> 16u) & 0xFFu) | (((qh_byte >> 2u) & 0x1u) << 8u)];
                const std::uint64_t g3 = grid64[((idx_w >> 24u) & 0xFFu) | (((qh_byte >> 3u) & 0x1u) << 8u)];
                dhi = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu)), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu)), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu)), dhi);
                dhi = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu)), dhi);
            }
            float s_lo, s_hi;
            if (isSb())
            {
                const std::uint32_t code_lo = fastCode4FromSigns(raw_signs);
                const std::uint32_t code_hi = (qh_byte >> 4u) & 15u;
                const std::uint16_t db = static_cast<std::uint16_t>(sbWord());
                const bool non_nan = (__ballot((db & 0x7FFFu) > 0x7C00u) == 0ull);
                const float df = __half2float(__ushort_as_half(db));
                const float raw_lo = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(df, 0.5f + static_cast<float>(code_lo)), 0.25f);
                const float raw_hi = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(df, 0.5f + static_cast<float>(code_hi)), 0.25f);
                s_lo = fastPreparedHalfScale(raw_lo, non_nan);
                s_hi = fastPreparedHalfScale(raw_hi, non_nan);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_hi = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
            }
            const float2 meta = loadMeta();
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi, meta.x));
        }
        else if constexpr (CB == 15)
        {
            const std::uint32_t idx_w = raw.p0.x;
            const std::uint32_t raw_signs = raw.p0.y;
            const std::uint32_t signs32 = ::llaminar2::rocm_native_metadata::restoreSignParityWord<15u>(raw_signs);
            const std::uint64_t *grid64 = iq2_lds_grid ? iq2_lds_grid : decoder.d_iq2xxs_grid;
            std::int32_t d = 0;
            {
                const int4 a0 = loadA0();
                const std::uint64_t g0 = grid64[idx_w & 0xFFu];
                const std::uint64_t g1 = grid64[(idx_w >> 8u) & 0xFFu];
                d = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g0), signs32 & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g0 >> 32u), (signs32 >> 4u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g1), (signs32 >> 8u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g1 >> 32u), (signs32 >> 12u) & 0x0Fu)), d);
            }
            {
                const int4 a1 = loadA1();
                const std::uint64_t g2 = grid64[(idx_w >> 16u) & 0xFFu];
                const std::uint64_t g3 = grid64[(idx_w >> 24u) & 0xFFu];
                d = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g2), (signs32 >> 16u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g2 >> 32u), (signs32 >> 20u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g3), (signs32 >> 24u) & 0x0Fu)), d);
                d = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(applySigns4NonZero(static_cast<std::uint32_t>(g3 >> 32u), (signs32 >> 28u) & 0x0Fu)), d);
            }
            float s_lo;
            if (isSb())
            {
                const std::uint32_t code = fastCode4FromSigns(raw_signs);
                const std::uint16_t db = static_cast<std::uint16_t>(sbWord());
                const bool non_nan = (__ballot((db & 0x7FFFu) > 0x7C00u) == 0ull);
                const float df = __half2float(__ushort_as_half(db));
                const float raw_sc = device_fp32_contract::multiply(
                    device_fp32_contract::multiply(df, 0.5f + static_cast<float>(code)), 0.25f);
                s_lo = fastPreparedHalfScale(raw_sc, non_nan);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            }
            const float2 meta = loadMeta();
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(d, s_lo, meta.x));
        }
        else if constexpr (CB == 26)
        {
            std::int32_t d = 0;
            {
                std::int32_t w0, w1, w2, w3;
                fastDecodeQ2_0Word(raw.p0.x, w0, w1, w2, w3);
                const int4 a0 = loadA0();
                d = rocm_integer_contract::signedDot4(a0.x, w0, d);
                d = rocm_integer_contract::signedDot4(a0.y, w1, d);
                d = rocm_integer_contract::signedDot4(a0.z, w2, d);
                d = rocm_integer_contract::signedDot4(a0.w, w3, d);
            }
            {
                std::int32_t w4, w5, w6, w7;
                fastDecodeQ2_0Word(raw.p0.y, w4, w5, w6, w7);
                const int4 a1 = loadA1();
                d = rocm_integer_contract::signedDot4(a1.x, w4, d);
                d = rocm_integer_contract::signedDot4(a1.y, w5, d);
                d = rocm_integer_contract::signedDot4(a1.z, w6, d);
                d = rocm_integer_contract::signedDot4(a1.w, w7, d);
            }
            const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            const float2 meta = loadMeta();
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(d, s_lo, meta.x));
        }
        else if constexpr (CB == 19)
        {
            std::int32_t d = 0;
            {
                const int4 a0 = loadA0();
                d = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(raw.p0.x), d);
                d = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(raw.p0.y), d);
                d = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(raw.p0.z), d);
                d = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(raw.p0.w), d);
            }
            {
                const int4 a1 = loadA1();
                d = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(raw.p1.x), d);
                d = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(raw.p1.y), d);
                d = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(raw.p1.z), d);
                d = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(raw.p1.w), d);
            }
            const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            const float2 meta = loadMeta();
            return device_fp32_contract::add(
                acc, device_native_quantised_contract::singleScaleBlock(d, s_lo, meta.x));
        }
        else
        {
            std::int32_t w[8];
            float s_lo = 0.0f, s_hi = 0.0f;
            decodeFastBlock<CB, SbMode>(
                raw, p, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, blk, hoisted_sb);
            return accumulateFastBlockSingleRow<CB>(acc, w, s_lo, s_hi, loadA0(), loadA1(), loadMeta());
        }
    }

    /** @brief Exact 0-ULP multi-row dot-product + accumulate across `rows <= RMax` rows (consumes a0 before a1!). */
    template <int CB, int RMax, typename ReadA0, typename ReadA1, typename ReadMeta>
    __device__ __forceinline__ void accumulateFastBlockRows(
        float (&acc)[RMax],
        int rows,
        std::int32_t (&w)[8],
        float s_lo,
        float s_hi_or_min,
        ReadA0 &&readA0,
        ReadA1 &&readA1,
        ReadMeta &&readMeta) noexcept
    {
        constexpr std::uint32_t kind = prefill_universal::codebookContributionKind(CB);
        prefill_universal::staticFor<RMax>([&](auto R) {
            constexpr int r = R.value;
            if (r < rows)
            {
                std::int32_t dlo = 0;
                {
                    const int4 a0 = readA0(r);
                    dlo = rocm_integer_contract::signedDot4(a0.x, w[0], dlo);
                    dlo = rocm_integer_contract::signedDot4(a0.y, w[1], dlo);
                    dlo = rocm_integer_contract::signedDot4(a0.z, w[2], dlo);
                    dlo = rocm_integer_contract::signedDot4(a0.w, w[3], dlo);
                }
                float contrib;
                if constexpr (kind == prefill_universal::kKindSingleSym)
                {
                    const int4 a1 = readA1(r);
                    dlo = rocm_integer_contract::signedDot4(a1.x, w[4], dlo);
                    dlo = rocm_integer_contract::signedDot4(a1.y, w[5], dlo);
                    dlo = rocm_integer_contract::signedDot4(a1.z, w[6], dlo);
                    dlo = rocm_integer_contract::signedDot4(a1.w, w[7], dlo);
                    const float2 mt = readMeta(r);
                    contrib = device_native_quantised_contract::singleScaleBlock(dlo, s_lo, mt.x);
                }
                else if constexpr (kind == prefill_universal::kKindSingleAsym)
                {
                    const int4 a1 = readA1(r);
                    dlo = rocm_integer_contract::signedDot4(a1.x, w[4], dlo);
                    dlo = rocm_integer_contract::signedDot4(a1.y, w[5], dlo);
                    dlo = rocm_integer_contract::signedDot4(a1.z, w[6], dlo);
                    dlo = rocm_integer_contract::signedDot4(a1.w, w[7], dlo);
                    const float2 mt = readMeta(r);
                    const float c = device_native_quantised_contract::singleScaleBlock(dlo, s_lo, mt.x);
                    const float corr = device_native_quantised_contract::singleScaleCorrection(
                        static_cast<std::int32_t>(mt.y), s_hi_or_min, mt.x);
                    contrib = device_native_quantised_contract::accumulate(c, corr);
                }
                else
                {
                    const int4 a1 = readA1(r);
                    std::int32_t dhi = rocm_integer_contract::signedDot4(a1.x, w[4], 0);
                    dhi = rocm_integer_contract::signedDot4(a1.y, w[5], dhi);
                    dhi = rocm_integer_contract::signedDot4(a1.z, w[6], dhi);
                    dhi = rocm_integer_contract::signedDot4(a1.w, w[7], dhi);
                    const float2 mt = readMeta(r);
                    contrib = device_native_quantised_contract::dualScaleBlock(dlo, dhi, s_lo, s_hi_or_min, mt.x);
                }
                acc[r] = device_fp32_contract::add(acc[r], contrib);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            if constexpr (RMax >= 4 && r == 1)
                asm volatile("" : "+v"(w[0]), "+v"(w[4]));
#endif
        });
    }

    /**
     * @brief Register-lean split-4+4 0-ULP multi-row decode+dot+accumulate directly from `FastBlockRaw<CB>`.
     *
     * Unpacks ONLY 4 weight words (`w0..w3`) for low 16 elements across all `rows <= RMax`, then
     * reuses those 4 VGPRs for `w4..w7` (high 16 elements), cutting live weight VGPRs in half so
     * `RMax = 8` multi-row MoE `P5_RoutedGU` (`Q4_K`/`IQ4_XS`/`Q5_1`/`Q8_0`) and `P6_Down`
     * (`Q5_1`/`Q5_0`/`Q8_0`) compile with `0B` spills and `PRIV=0` on `gfx906;gfx1100`!
     */
    template <int CB, int SbMode, int RMax, typename ReadA0, typename ReadA1, typename ReadMeta>
    __device__ __forceinline__ void accumulateFastBlockRawMultiRowSplit44(
        float (&acc)[RMax],
        int rows,
        const FastBlockRaw<CB> &raw,
        const UniformMatrixPlanes &p,
        std::uint32_t lin,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        ReadA0 &&readA0,
        ReadA1 &&readA1,
        ReadMeta &&readMeta,
        std::uint32_t blk = 0u,
        HoistedSuperblock hoisted_sb = {}) noexcept
    {
        auto isSb = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (SbMode > 0 && SbMode != 4) return true;
            else if constexpr (SbMode < 0) return false;
            else return __builtin_amdgcn_readfirstlane(p.is_sb) != 0u;
        };
        auto sbWord = [&]() __attribute__((always_inline)) -> std::uint32_t {
            if constexpr (!kHasSuperblockLayout<CB>)
                return 0u;
            else if constexpr (SbMode == 3)
                return hoisted_sb.w0;
            else if constexpr (SbMode == 2 || SbMode == 4)
            {
                const bool first = (((blk + p.sb_phase) >> 3) == hoisted_sb.sb_idx0);
                if constexpr (CB == 5 || CB == 7)
                    return first ? hoisted_sb.w0 : hoisted_sb.w1;
                else
                    return first ? (hoisted_sb.w0 & 0xFFFFu) : (hoisted_sb.w0 >> 16u);
            }
            else
                return raw.aux;
        };

        if constexpr (CB == 5 || CB == 7)
        {
            std::int32_t d[RMax]{};
            {
                std::int32_t w0, w1, w2, w3;
                if constexpr (CB == 5)
                {
                    w0 = static_cast<std::int32_t>(raw.p0.x & 0x0F0F0F0Fu);
                    w1 = static_cast<std::int32_t>(raw.p0.y & 0x0F0F0F0Fu);
                    w2 = static_cast<std::int32_t>(raw.p0.z & 0x0F0F0F0Fu);
                    w3 = static_cast<std::int32_t>(raw.p0.w & 0x0F0F0F0Fu);
                }
                else
                {
                    w0 = static_cast<std::int32_t>((raw.p0.x & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 0) & 0xFu));
                    w1 = static_cast<std::int32_t>((raw.p0.y & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 4) & 0xFu));
                    w2 = static_cast<std::int32_t>((raw.p0.z & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 8) & 0xFu));
                    w3 = static_cast<std::int32_t>((raw.p0.w & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 12) & 0xFu));
                }
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int r = R.value;
                    if (r < rows)
                    {
                        const int4 a0 = readA0(r);
                        std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                        dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                        dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                        dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
#if defined(__HIP_DEVICE_COMPILE__)
                        if constexpr (RMax >= 4 && (r & 1) == 1)
                            asm volatile("" : "+v"(dv));
#endif
                        d[r] = dv;
                    }
                });
            }
            {
                std::int32_t w4, w5, w6, w7;
                if constexpr (CB == 5)
                {
                    w4 = static_cast<std::int32_t>((raw.p0.x >> 4u) & 0x0F0F0F0Fu);
                    w5 = static_cast<std::int32_t>((raw.p0.y >> 4u) & 0x0F0F0F0Fu);
                    w6 = static_cast<std::int32_t>((raw.p0.z >> 4u) & 0x0F0F0F0Fu);
                    w7 = static_cast<std::int32_t>((raw.p0.w >> 4u) & 0x0F0F0F0Fu);
                }
                else
                {
                    w4 = static_cast<std::int32_t>(((raw.p0.x >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 16) & 0xFu));
                    w5 = static_cast<std::int32_t>(((raw.p0.y >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 20) & 0xFu));
                    w6 = static_cast<std::int32_t>(((raw.p0.z >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 24) & 0xFu));
                    w7 = static_cast<std::int32_t>(((raw.p0.w >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 28) & 0xFu));
                }
                float s_lo, s_mn;
                if (isSb())
                {
                    const std::uint32_t shift = (p.code_shift + ((lin & 1u) << 2u)) & 7u;
                    const std::uint32_t code = (raw.sc_raw >> shift) & 0xFFFu;
                    const std::uint32_t sbw = sbWord();
                    const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw & 0xFFFFu)));
                    const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw >> 16u)));
                    s_lo = __fadd_rn(__half2float(__float2half_rn(df * static_cast<float>(code & 63u))), 0.0f);
                    s_mn = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
                }
                else
                {
                    s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                    s_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
                }
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int r = R.value;
                    if (r < rows)
                    {
                        const int4 a1 = readA1(r);
                        std::int32_t dv = rocm_integer_contract::signedDot4(a1.x, w4, d[r]);
                        dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                        dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                        dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                        const float2 mt = readMeta(r);
                        const float c = device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x);
                        const float corr = device_native_quantised_contract::singleScaleCorrection(
                            static_cast<std::int32_t>(mt.y), s_mn, mt.x);
                        float nv = device_fp32_contract::add(
                            acc[r], device_native_quantised_contract::accumulate(c, corr));
#if defined(__HIP_DEVICE_COMPILE__)
                        if constexpr (RMax >= 4 && (r & 1) == 1)
                            asm volatile("" : "+v"(nv));
#endif
                        acc[r] = nv;
                    }
                });
            }
        }
        else if constexpr (CB == 6)
        {
            std::int32_t d[RMax]{};
            {
                const std::int32_t w0 = static_cast<std::int32_t>((((raw.p0.x & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 0) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                const std::int32_t w1 = static_cast<std::int32_t>((((raw.p0.y & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 4) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                const std::int32_t w2 = static_cast<std::int32_t>((((raw.p0.z & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 8) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                const std::int32_t w3 = static_cast<std::int32_t>((((raw.p0.w & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 12) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int r = R.value;
                    if (r < rows)
                    {
                        const int4 a0 = readA0(r);
                        std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                        dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                        dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                        dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
#if defined(__HIP_DEVICE_COMPILE__)
                        if constexpr (RMax >= 4 && (r & 1) == 1)
                            asm volatile("" : "+v"(dv));
#endif
                        d[r] = dv;
                    }
                });
            }
            {
                const std::int32_t w4 = static_cast<std::int32_t>(((((raw.p0.x >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 16) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                const std::int32_t w5 = static_cast<std::int32_t>(((((raw.p0.y >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 20) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                const std::int32_t w6 = static_cast<std::int32_t>(((((raw.p0.z >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 24) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                const std::int32_t w7 = static_cast<std::int32_t>(((((raw.p0.w >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 28) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
                const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int r = R.value;
                    if (r < rows)
                    {
                        const int4 a1 = readA1(r);
                        std::int32_t dv = rocm_integer_contract::signedDot4(a1.x, w4, d[r]);
                        dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                        dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                        dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                        const float2 mt = readMeta(r);
                        float nv = device_fp32_contract::add(
                            acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x));
#if defined(__HIP_DEVICE_COMPILE__)
                        if constexpr (RMax >= 4 && (r & 1) == 1)
                            asm volatile("" : "+v"(nv));
#endif
                        acc[r] = nv;
                    }
                });
            }
        }
        else if constexpr (CB == 19)
        {
            std::int32_t d[RMax]{};
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a0 = readA0(r);
                    std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(raw.p0.x), 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(raw.p0.y), dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(raw.p0.z), dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(raw.p0.w), dv);
#if defined(__HIP_DEVICE_COMPILE__)
                    if constexpr (RMax >= 4 && (r & 1) == 1)
                        asm volatile("" : "+v"(dv));
#endif
                    d[r] = dv;
                }
            });
            const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a1 = readA1(r);
                    std::int32_t dv = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(raw.p1.x), d[r]);
                    dv = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(raw.p1.y), dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(raw.p1.z), dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(raw.p1.w), dv);
                    const float2 mt = readMeta(r);
                    float nv = device_fp32_contract::add(
                        acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x));
#if defined(__HIP_DEVICE_COMPILE__)
                    if constexpr (RMax >= 4 && (r & 1) == 1)
                        asm volatile("" : "+v"(nv));
#endif
                    acc[r] = nv;
                }
            });
        }
        else if constexpr (CB == 24 || CB == 4)
        {
            constexpr std::uint32_t kLut0 = 0xbfad9881u;
            constexpr std::uint32_t kLut1 = 0xf6eaddcfu;
            constexpr std::uint32_t kLut2 = 0x26190d01u;
            constexpr std::uint32_t kLut3 = 0x71594535u;
            auto lutLo = [&](std::uint32_t w) __attribute__((always_inline)) -> std::int32_t {
#if defined(__HIP_DEVICE_COMPILE__)
                const std::uint32_t idx = w & 0x07070707u;
                const std::uint32_t p0 = __builtin_amdgcn_perm(kLut1, kLut0, idx);
                const std::uint32_t p1 = __builtin_amdgcn_perm(kLut3, kLut2, idx);
                return static_cast<std::int32_t>(__builtin_amdgcn_perm(p1, p0, 0x03020100u | ((w >> 1u) & 0x04040404u)));
#else
                std::uint32_t lo = 0u, hi = 0u;
                decodeNibbleLutWord<CB>(w, lo, hi);
                return static_cast<std::int32_t>(lo);
#endif
            };
            auto lutHi = [&](std::uint32_t w) __attribute__((always_inline)) -> std::int32_t {
#if defined(__HIP_DEVICE_COMPILE__)
                const std::uint32_t idx = (w >> 4u) & 0x07070707u;
                const std::uint32_t p0 = __builtin_amdgcn_perm(kLut1, kLut0, idx);
                const std::uint32_t p1 = __builtin_amdgcn_perm(kLut3, kLut2, idx);
                return static_cast<std::int32_t>(__builtin_amdgcn_perm(p1, p0, 0x03020100u | ((w >> 5u) & 0x04040404u)));
#else
                std::uint32_t lo = 0u, hi = 0u;
                decodeNibbleLutWord<CB>(w, lo, hi);
                return static_cast<std::int32_t>(hi);
#endif
            };
            std::int32_t d[RMax]{};
            {
                const std::int32_t w0 = lutLo(raw.p0.x), w1 = lutLo(raw.p0.y), w2 = lutLo(raw.p0.z), w3 = lutLo(raw.p0.w);
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int r = R.value;
                    if (r < rows)
                    {
                        const int4 a0 = readA0(r);
                        std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                        dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                        dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                        dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
#if defined(__HIP_DEVICE_COMPILE__)
                        if constexpr (RMax >= 4 && (r & 1) == 1)
                            asm volatile("" : "+v"(dv));
#endif
                        d[r] = dv;
                    }
                });
            }
            {
                const std::int32_t w4 = lutHi(raw.p0.x), w5 = lutHi(raw.p0.y), w6 = lutHi(raw.p0.z), w7 = lutHi(raw.p0.w);
                float s_lo;
                if constexpr (CB == 4)
                {
                    s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                }
                else if (isSb())
                {
                    const std::uint32_t shift = (p.code_shift + ((lin << 2u) + (lin << 1u))) & 7u;
                    const std::uint32_t ls = (raw.sc_raw >> shift) & 63u;
                    const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
                    s_lo = device_fp32_contract::multiply(df, static_cast<float>(static_cast<int>(ls) - 32));
                }
                else
                {
                    const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                    s_lo = device_fp32_contract::multiply(
                        df, static_cast<float>(::llaminar2::native_quantised_iq4xs_scale::coefficient(
                               static_cast<std::uint16_t>(raw.aux))));
                }
                prefill_universal::staticFor<RMax>([&](auto R) {
                    constexpr int r = R.value;
                    if (r < rows)
                    {
                        const int4 a1 = readA1(r);
                        std::int32_t dv = rocm_integer_contract::signedDot4(a1.x, w4, d[r]);
                        dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                        dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                        dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                        const float2 mt = readMeta(r);
                        float nv = device_fp32_contract::add(
                            acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x));
#if defined(__HIP_DEVICE_COMPILE__)
                        if constexpr (RMax >= 4 && (r & 1) == 1)
                            asm volatile("" : "+v"(nv));
#endif
                        acc[r] = nv;
                    }
                });
            }
        }
        else
        {
            std::int32_t w[8];
            float s_lo = 0.0f, s_hi = 0.0f;
            decodeFastBlock<CB, SbMode>(
                raw, p, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, blk, hoisted_sb);
            accumulateFastBlockRows<CB, RMax>(acc, rows, w, s_lo, s_hi, readA0, readA1, readMeta);
        }
    }

    /**
     * @brief Zero-`d[RMax]` 0-ULP multi-row decode+dot+accumulate directly from `FastBlockRaw<CB>`.
     *
     * Consumes `a0` then `a1` into a single scalar `dv` per row `r < rows` instead of holding
     * `int32_t d[RMax]` across both halves (-8 VGPRs for `RMax = 8`), enabling 2-in-flight
     * software pipelining (`Pipe = 2`) with `V <= 60`, `0B` spills, and `PRIV = 0` on `gfx906;gfx1100`
     * while supporting unified `SbMode = 4` (runtime `is_sb` with hoisted superblock) with zero
     * loop duplication!
     */
    template <int CB, int SbMode, int RMax, typename ReadA0, typename ReadA1, typename ReadMeta>
    __device__ __forceinline__ void accumulateFastBlockRawMultiRowNoD8(
        float (&acc)[RMax],
        int rows,
        const FastBlockRaw<CB> &raw,
        const UniformMatrixPlanes &p,
        std::uint32_t lin,
        const rocm_q8_residual::NativeDecoder &decoder,
        const std::uint32_t *iq3_lds_grid,
        const std::uint64_t *iq2_lds_grid,
        ReadA0 &&readA0,
        ReadA1 &&readA1,
        ReadMeta &&readMeta,
        std::uint32_t blk = 0u,
        HoistedSuperblock hoisted_sb = {}) noexcept
    {
        auto isSb = [&]() __attribute__((always_inline)) -> bool {
            if constexpr (SbMode > 0 && SbMode != 4) return true;
            else if constexpr (SbMode < 0) return false;
            else return __builtin_amdgcn_readfirstlane(p.is_sb) != 0u;
        };
        auto sbWord = [&]() __attribute__((always_inline)) -> std::uint32_t {
            if constexpr (!kHasSuperblockLayout<CB>)
                return 0u;
            else if constexpr (SbMode == 3)
                return hoisted_sb.w0;
            else if constexpr (SbMode == 2 || SbMode == 4)
            {
                const bool first = (((blk + p.sb_phase) >> 3) == hoisted_sb.sb_idx0);
                if constexpr (CB == 5 || CB == 7)
                    return first ? hoisted_sb.w0 : hoisted_sb.w1;
                else
                    return first ? (hoisted_sb.w0 & 0xFFFFu) : (hoisted_sb.w0 >> 16u);
            }
            else
                return raw.aux;
        };

        if constexpr (CB == 5)
        {
            float s_lo, s_mn;
            if (__builtin_expect(isSb(), 1))
            {
                const std::uint32_t shift = (p.code_shift + ((lin & 1u) << 2u)) & 7u;
                const std::uint32_t code = (raw.sc_raw >> shift) & 0xFFFu;
                const std::uint32_t sbw = sbWord();
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw >> 16u)));
                s_lo = __fadd_rn(__half2float(__float2half_rn(df * static_cast<float>(code & 63u))), 0.0f);
                s_mn = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
            }
            const std::int32_t l0 = static_cast<std::int32_t>(raw.p0.x & 0x0F0F0F0Fu);
            const std::int32_t l1 = static_cast<std::int32_t>(raw.p0.y & 0x0F0F0F0Fu);
            const std::int32_t l2 = static_cast<std::int32_t>(raw.p0.z & 0x0F0F0F0Fu);
            const std::int32_t l3 = static_cast<std::int32_t>(raw.p0.w & 0x0F0F0F0Fu);
            const std::int32_t h0 = static_cast<std::int32_t>((raw.p0.x >> 4u) & 0x0F0F0F0Fu);
            const std::int32_t h1 = static_cast<std::int32_t>((raw.p0.y >> 4u) & 0x0F0F0F0Fu);
            const std::int32_t h2 = static_cast<std::int32_t>((raw.p0.z >> 4u) & 0x0F0F0F0Fu);
            const std::int32_t h3 = static_cast<std::int32_t>((raw.p0.w >> 4u) & 0x0F0F0F0Fu);
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a0 = readA0(r);
                    std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, l0, 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, l1, dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, l2, dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, l3, dv);
                    const int4 a1 = readA1(r);
                    dv = rocm_integer_contract::signedDot4(a1.x, h0, dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, h1, dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, h2, dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, h3, dv);
                    const float2 mt = readMeta(r);
                    const float c = device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x);
                    const float corr = device_native_quantised_contract::singleScaleCorrection(
                        static_cast<std::int32_t>(mt.y), s_mn, mt.x);
                    acc[r] = device_fp32_contract::add(
                        acc[r], device_native_quantised_contract::accumulate(c, corr));
                }
            });
        }
        else if constexpr (CB == 7)
        {
            float s_lo, s_mn;
            if (__builtin_expect(isSb(), 1))
            {
                const std::uint32_t shift = (p.code_shift + ((lin & 1u) << 2u)) & 7u;
                const std::uint32_t code = (raw.sc_raw >> shift) & 0xFFFu;
                const std::uint32_t sbw = sbWord();
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw & 0xFFFFu)));
                const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbw >> 16u)));
                s_lo = __fadd_rn(__half2float(__float2half_rn(df * static_cast<float>(code & 63u))), 0.0f);
                s_mn = __fadd_rn(__half2float(__float2half_rn((-dmin) * static_cast<float>((code >> 6u) & 63u))), 0.0f);
            }
            else
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.aux)));
            }
            const std::int32_t w0 = static_cast<std::int32_t>((raw.p0.x & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 0) & 0xFu));
            const std::int32_t w1 = static_cast<std::int32_t>((raw.p0.y & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 4) & 0xFu));
            const std::int32_t w2 = static_cast<std::int32_t>((raw.p0.z & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 8) & 0xFu));
            const std::int32_t w3 = static_cast<std::int32_t>((raw.p0.w & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 12) & 0xFu));
            const std::int32_t w4 = static_cast<std::int32_t>(((raw.p0.x >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 16) & 0xFu));
            const std::int32_t w5 = static_cast<std::int32_t>(((raw.p0.y >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 20) & 0xFu));
            const std::int32_t w6 = static_cast<std::int32_t>(((raw.p0.z >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 24) & 0xFu));
            const std::int32_t w7 = static_cast<std::int32_t>(((raw.p0.w >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 28) & 0xFu));
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a0 = readA0(r);
                    std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
                    const int4 a1 = readA1(r);
                    dv = rocm_integer_contract::signedDot4(a1.x, w4, dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                    const float2 mt = readMeta(r);
                    const float c = device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x);
                    const float corr = device_native_quantised_contract::singleScaleCorrection(
                        static_cast<std::int32_t>(mt.y), s_mn, mt.x);
                    acc[r] = device_fp32_contract::add(
                        acc[r], device_native_quantised_contract::accumulate(c, corr));
                }
            });
        }
        else if constexpr (CB == 6)
        {
            const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            const std::int32_t w0 = static_cast<std::int32_t>((((raw.p0.x & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 0) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            const std::int32_t w1 = static_cast<std::int32_t>((((raw.p0.y & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 4) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            const std::int32_t w2 = static_cast<std::int32_t>((((raw.p0.z & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 8) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            const std::int32_t w3 = static_cast<std::int32_t>((((raw.p0.w & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 12) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            const std::int32_t w4 = static_cast<std::int32_t>(((((raw.p0.x >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 16) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            const std::int32_t w5 = static_cast<std::int32_t>(((((raw.p0.y >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 20) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            const std::int32_t w6 = static_cast<std::int32_t>(((((raw.p0.z >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 24) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            const std::int32_t w7 = static_cast<std::int32_t>(((((raw.p0.w >> 4u) & 0x0F0F0F0Fu) | q5HighBitsFast((raw.qh >> 28) & 0xFu)) + 0x70707070u) ^ 0x80808080u);
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a0 = readA0(r);
                    std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
                    const int4 a1 = readA1(r);
                    dv = rocm_integer_contract::signedDot4(a1.x, w4, dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                    const float2 mt = readMeta(r);
                    acc[r] = device_fp32_contract::add(
                        acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x));
                }
            });
        }
        else if constexpr (CB == 19)
        {
            const float s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a0 = readA0(r);
                    std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(raw.p0.x), 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(raw.p0.y), dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(raw.p0.z), dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(raw.p0.w), dv);
                    const int4 a1 = readA1(r);
                    dv = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(raw.p1.x), dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(raw.p1.y), dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(raw.p1.z), dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(raw.p1.w), dv);
                    const float2 mt = readMeta(r);
                    acc[r] = device_fp32_contract::add(
                        acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x));
                }
            });
        }
        else if constexpr (CB == 24 || CB == 4)
        {
            constexpr std::uint32_t kLut0 = 0xbfad9881u;
            constexpr std::uint32_t kLut1 = 0xf6eaddcfu;
            constexpr std::uint32_t kLut2 = 0x26190d01u;
            constexpr std::uint32_t kLut3 = 0x71594535u;
            auto lutLo = [&](std::uint32_t w) __attribute__((always_inline)) -> std::int32_t {
#if defined(__HIP_DEVICE_COMPILE__)
                const std::uint32_t idx = w & 0x07070707u;
                const std::uint32_t p0 = __builtin_amdgcn_perm(kLut1, kLut0, idx);
                const std::uint32_t p1 = __builtin_amdgcn_perm(kLut3, kLut2, idx);
                return static_cast<std::int32_t>(__builtin_amdgcn_perm(p1, p0, 0x03020100u | ((w >> 1u) & 0x04040404u)));
#else
                std::uint32_t lo = 0u, hi = 0u;
                decodeNibbleLutWord<CB>(w, lo, hi);
                return static_cast<std::int32_t>(lo);
#endif
            };
            auto lutHi = [&](std::uint32_t w) __attribute__((always_inline)) -> std::int32_t {
#if defined(__HIP_DEVICE_COMPILE__)
                const std::uint32_t idx = (w >> 4u) & 0x07070707u;
                const std::uint32_t p0 = __builtin_amdgcn_perm(kLut1, kLut0, idx);
                const std::uint32_t p1 = __builtin_amdgcn_perm(kLut3, kLut2, idx);
                return static_cast<std::int32_t>(__builtin_amdgcn_perm(p1, p0, 0x03020100u | ((w >> 5u) & 0x04040404u)));
#else
                std::uint32_t lo = 0u, hi = 0u;
                decodeNibbleLutWord<CB>(w, lo, hi);
                return static_cast<std::int32_t>(hi);
#endif
            };
            float s_lo;
            if constexpr (CB == 4)
            {
                s_lo = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
            }
            else if (__builtin_expect(isSb(), 1))
            {
                const std::uint32_t shift = (p.code_shift + ((lin << 2u) + (lin << 1u))) & 7u;
                const std::uint32_t ls = (raw.sc_raw >> shift) & 63u;
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbWord())));
                s_lo = device_fp32_contract::multiply(df, static_cast<float>(static_cast<int>(ls) - 32));
            }
            else
            {
                const float df = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_raw)));
                s_lo = device_fp32_contract::multiply(
                    df, static_cast<float>(::llaminar2::native_quantised_iq4xs_scale::coefficient(
                           static_cast<std::uint16_t>(raw.aux))));
            }
            const std::int32_t w0 = lutLo(raw.p0.x), w1 = lutLo(raw.p0.y), w2 = lutLo(raw.p0.z), w3 = lutLo(raw.p0.w);
            const std::int32_t w4 = lutHi(raw.p0.x), w5 = lutHi(raw.p0.y), w6 = lutHi(raw.p0.z), w7 = lutHi(raw.p0.w);
            prefill_universal::staticFor<RMax>([&](auto R) {
                constexpr int r = R.value;
                if (r < rows)
                {
                    const int4 a0 = readA0(r);
                    std::int32_t dv = rocm_integer_contract::signedDot4(a0.x, w0, 0);
                    dv = rocm_integer_contract::signedDot4(a0.y, w1, dv);
                    dv = rocm_integer_contract::signedDot4(a0.z, w2, dv);
                    dv = rocm_integer_contract::signedDot4(a0.w, w3, dv);
                    const int4 a1 = readA1(r);
                    dv = rocm_integer_contract::signedDot4(a1.x, w4, dv);
                    dv = rocm_integer_contract::signedDot4(a1.y, w5, dv);
                    dv = rocm_integer_contract::signedDot4(a1.z, w6, dv);
                    dv = rocm_integer_contract::signedDot4(a1.w, w7, dv);
                    const float2 mt = readMeta(r);
                    acc[r] = device_fp32_contract::add(
                        acc[r], device_native_quantised_contract::singleScaleBlock(dv, s_lo, mt.x));
                }
            });
        }
        else
        {
            std::int32_t w[8];
            float s_lo = 0.0f, s_hi = 0.0f;
            decodeFastBlock<CB, SbMode>(
                raw, p, lin, decoder, iq3_lds_grid, iq2_lds_grid, w, s_lo, s_hi, blk, hoisted_sb);
            accumulateFastBlockRows<CB, RMax>(acc, rows, w, s_lo, s_hi, readA0, readA1, readMeta);
        }
    }

} // namespace llaminar2::rocm::grouped_verifier::fast_cb

#endif // defined(__HIPCC__)
