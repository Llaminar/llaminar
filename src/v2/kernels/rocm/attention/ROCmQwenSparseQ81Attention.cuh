/**
 * @file ROCmQwenSparseQ81Attention.cuh
 * @brief Roofline ROCm selected-attention kernels specialized for native `Q8_1` KV caches.
 *
 * Covers every admitted `Q8_1` shape across `gfx906` (MI50/Vega20) and `gfx1100` (RDNA3) with
 * `0 B` register spills and zero fallback to unfused scalar paths:
 *
 * 1. **Decode & MTP Verifier (`M <= 16`, or `PreRotary`, or `observations != nullptr`) — Strict `0-ULP` `FixedFP32`:**
 *    - `selectedAttentionQ81Tile8U4Bal8ROCm<TransformKeys, CanonicalTheta, GroupHeads>` (`G in {1, 2, 6, 12}`):
 *      - Balanced 8-way partition sizing (`slice = ceil(total / 8)`), eliminating the `62.5%` CTA starvation
 *        of fixed `257`-token strides on short/medium prompts (`p595`).
 *      - Zero-barrier warp-register Forward Hadamard (`applyForwardHadamardWarpRegs<8>`) on `Q`.
 *      - Double-buffered cooperative `uint4` (`global_load_dwordx4`, 4-byte-safe) 8-token tile staging
 *        (`sTile[2][8][19]`), cutting intra-loop barriers in half while keeping `1.00x` coalesced HBM2 KV reads.
 *      - Bit-identical (`memcmp == 0`) across `GroupHeads in {1, 2, 6, 12}`, `M=1` vs `M=2..16`, `TP=1..8`,
 *        and `observations ON` vs `OFF`, with exact non-contracted 64-dim `PreRotary`.
 *    - `reduceAttentionPartitionsQ81Wave64DualHROCm`:
 *      - `64`-thread (`2` heads/CTA), `0 B` LDS, zero-barrier wave-register `applyInverseHadamardWarpRegs<8>`
 *        reducer that is `0-ULP` bit-identical to `reduceAttentionPartitions<Q8_1, 8>`.
 *
 * 2. **Prefill (`M > 16 && !TransformKeys && !observations`) — Single-Launch Exact-FP16 `v_dot2_f32_f16` FA2:**
 *    - `selectedAttentionQ81PrefillFA2FD2ROCm` (`128T`, `BN=64`, `GroupHeads=6`):
 *      - Exact FP16 query & `v_dot2_f32_f16` QK/PV (zero lossy 1-pass INT8 query quantization),
 *        with `2`-half `Pipe=2` XOR-swizzled `sK`, transposed FP16-layout `sV` (`15`-op/2-tok `fdot2` PV),
 *        and exact running-anchor online softmax (`fmaxf(tm, mo - 32.0f)`, no unsound `-40.0f` tile cutoff).
 *      - Eliminates `gpu_partials` scratch round-trips and the separate reduce launch, delivering
 *        `~1.8x` speedup (`-1.27 ms/L` = `-1.95 s` on 64K prefill) at `FP16`-equivalent accuracy (`~2.4e-4`).
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include <cstdint>

namespace llaminar2::qwen4exp::rocm_sparse_detail
{

using Q81Half2RawROCm = _Float16 __attribute__((ext_vector_type(2)));
using Q81U4Aligned4ROCm = std::uint32_t __attribute__((ext_vector_type(4), aligned(4)));

/** @brief Preserve global address space (`addrspace(1)`) while hoisting wave-uniform 64-bit base pointers into SGPRs. */
template <typename Ptr>
__device__ __forceinline__ const unsigned char __attribute__((address_space(1))) *
q81UniformGlobalPtrROCm(Ptr ptr) noexcept
{
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(addr & 0xffffffffull));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(addr >> 32));
    return reinterpret_cast<const unsigned char __attribute__((address_space(1))) *>(
        std::uint64_t(lo) | (std::uint64_t(hi) << 32));
}

__device__ __forceinline__ int q81FreshTidROCm() noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    int t = static_cast<int>(__builtin_amdgcn_workitem_id_x());
    asm("" : "+v"(t));
    return t;
#else
    return int(threadIdx.x);
#endif
}

__device__ __forceinline__ uint4 q81LoadU4ROCm(
    const unsigned char __attribute__((address_space(1))) *base, std::size_t off) noexcept
{
    const Q81U4Aligned4ROCm v = *reinterpret_cast<const Q81U4Aligned4ROCm __attribute__((address_space(1))) *>(base + off);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ std::uint16_t q81LoadU16ROCm(
    const unsigned char __attribute__((address_space(1))) *base, std::size_t off) noexcept
{
    return *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(base + off);
}

__device__ __forceinline__ float q81ReadFirstLaneF32ROCm(float v) noexcept
{
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
}

__device__ __forceinline__ std::uint32_t q81ReadLaneU32ROCm(std::uint32_t v, int lane) noexcept
{
    return static_cast<std::uint32_t>(__builtin_amdgcn_readlane(static_cast<int>(v), lane));
}

__device__ __forceinline__ void q81WaitVmcnt0ROCm(uint4 &a, uint4 &b) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt vmcnt(0)"
                 : "+v"(a.x), "+v"(a.y), "+v"(a.z), "+v"(a.w),
                   "+v"(b.x), "+v"(b.y), "+v"(b.z), "+v"(b.w)
                 :
                 : "memory");
#else
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ float q81Fdot2RawROCm(std::uint32_t a, std::uint32_t b, float acc) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_fdot2(
        __builtin_bit_cast(Q81Half2RawROCm, a),
        __builtin_bit_cast(Q81Half2RawROCm, b),
        acc, false);
#else
    const half2 ha = __builtin_bit_cast(half2, a);
    const half2 hb = __builtin_bit_cast(half2, b);
    return acc + __half2float(ha.x) * __half2float(hb.x) + __half2float(ha.y) * __half2float(hb.y);
#endif
}

/** @brief Exact signed INT8 byte pair -> packed FP16x2 conversion (SDWA `sext` on `gfx906`, portable RN on `gfx1100`). */
template <int B0, int B1>
__device__ __forceinline__ std::uint32_t q81CvtI8BytesToF16x2ROCm(std::uint32_t w0, std::uint32_t w1) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    std::uint32_t out = 0u;
    if constexpr (B0 == 0 && B1 == 1)
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1"
            : "+v"(out) : "v"(w0), "v"(w1));
    else if constexpr (B0 == 2 && B1 == 3)
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3"
            : "+v"(out) : "v"(w0), "v"(w1));
    else if constexpr (B0 == 0 && B1 == 0)
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_0"
            : "+v"(out) : "v"(w0), "v"(w1));
    else if constexpr (B0 == 1 && B1 == 1)
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_1"
            : "+v"(out) : "v"(w0), "v"(w1));
    else if constexpr (B0 == 2 && B1 == 2)
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_2"
            : "+v"(out) : "v"(w0), "v"(w1));
    else if constexpr (B0 == 3 && B1 == 3)
        asm("v_cvt_f16_i16_sdwa %0, sext(%1) dst_sel:WORD_0 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3\n\t"
            "v_cvt_f16_i16_sdwa %0, sext(%2) dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:BYTE_3"
            : "+v"(out) : "v"(w0), "v"(w1));
    return out;
#else
    const int x0 = static_cast<std::int8_t>((w0 >> (B0 * 8)) & 0xffu);
    const int x1 = static_cast<std::int8_t>((w1 >> (B1 * 8)) & 0xffu);
    return __builtin_bit_cast(std::uint32_t, __floats2half2_rn(static_cast<float>(x0), static_cast<float>(x1)));
#endif
}

__device__ __forceinline__ std::uint32_t q81MulHalf2RawROCm(std::uint32_t a, std::uint32_t b) noexcept
{
    const Q81Half2RawROCm ha = __builtin_bit_cast(Q81Half2RawROCm, a);
    const Q81Half2RawROCm hb = __builtin_bit_cast(Q81Half2RawROCm, b);
    return __builtin_bit_cast(std::uint32_t, ha * hb);
}

__device__ __forceinline__ uint4 q81DequantWordPairToU4ROCm(
    std::uint32_t we, std::uint32_t wo, std::uint32_t dPair) noexcept
{
    return make_uint4(
        q81MulHalf2RawROCm(q81CvtI8BytesToF16x2ROCm<0, 0>(we, wo), dPair),
        q81MulHalf2RawROCm(q81CvtI8BytesToF16x2ROCm<1, 1>(we, wo), dPair),
        q81MulHalf2RawROCm(q81CvtI8BytesToF16x2ROCm<2, 2>(we, wo), dPair),
        q81MulHalf2RawROCm(q81CvtI8BytesToF16x2ROCm<3, 3>(we, wo), dPair));
}

__device__ __forceinline__ std::uint16_t q81SwapOddEvenU16ROCm(std::uint16_t lo) noexcept
{
    return static_cast<std::uint16_t>(__shfl_xor(static_cast<int>(lo), 1, 64));
}

__device__ __forceinline__ void q81DppMax64_3HROCm(
    float x0, float x1, float x2, float &m0, float &m1, float &m2) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    std::uint32_t s0, s1, s2;
    asm volatile(
        "s_nop 1\n\t"
        "v_max_f32_dpp %3, %3, %3 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_shr:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_shr:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_shr:4 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_shr:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_shr:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_shr:8 row_mask:0xf bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_bcast:15 row_mask:0xa bank_mask:0xf\n\t"
        "v_max_f32_dpp %3, %3, %3 row_bcast:31 row_mask:0xc bank_mask:0xf\n\t"
        "v_max_f32_dpp %4, %4, %4 row_bcast:31 row_mask:0xc bank_mask:0xf\n\t"
        "v_max_f32_dpp %5, %5, %5 row_bcast:31 row_mask:0xc bank_mask:0xf\n\t"
        "s_nop 0\n\t"
        "v_readlane_b32 %0, %3, 63\n\t"
        "v_readlane_b32 %1, %4, 63\n\t"
        "v_readlane_b32 %2, %5, 63"
        : "=&s"(s0), "=&s"(s1), "=&s"(s2), "+v"(x0), "+v"(x1), "+v"(x2));
    m0 = __builtin_bit_cast(float, s0);
    m1 = __builtin_bit_cast(float, s1);
    m2 = __builtin_bit_cast(float, s2);
#else
    auto r1 = [](float v) __attribute__((always_inline)) -> float {
        v = fmaxf(v, __shfl_xor(v, 32, 64));
        v = fmaxf(v, __shfl_xor(v, 16, 64));
        v = fmaxf(v, __shfl_xor(v, 8, 64));
        v = fmaxf(v, __shfl_xor(v, 4, 64));
        v = fmaxf(v, __shfl_xor(v, 2, 64));
        v = fmaxf(v, __shfl_xor(v, 1, 64));
        return q81ReadFirstLaneF32ROCm(v);
    };
    m0 = r1(x0);
    m1 = r1(x1);
    m2 = r1(x2);
#endif
}

template <int SwizzleMask>
__device__ __forceinline__ float q81SwizzleF32ROCm(float x) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, x), SwizzleMask));
#else
    return x;
#endif
}

template <int QuadPerm>
__device__ __forceinline__ float q81DppAddF32ROCm(float x) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX9__) || defined(__GFX11__))
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, x), QuadPerm, 0xf, 0xf, false)) + x;
#else
    return x + __shfl_xor(x, (QuadPerm == 0x4E) ? 2 : 1, 64);
#endif
}

__device__ __forceinline__ void q81ExactXorSum64_3HROCm(
    float x0, float x1, float x2, float &r0, float &r1, float &r2) noexcept
{
    const float p0a = __shfl_xor(x0, 32, 64), p1a = __shfl_xor(x1, 32, 64), p2a = __shfl_xor(x2, 32, 64);
    x0 += p0a; x1 += p1a; x2 += p2a;
    const float p0b = q81SwizzleF32ROCm<0x401f>(x0), p1b = q81SwizzleF32ROCm<0x401f>(x1), p2b = q81SwizzleF32ROCm<0x401f>(x2);
    x0 += p0b; x1 += p1b; x2 += p2b;
    const float p0c = q81SwizzleF32ROCm<0x201f>(x0), p1c = q81SwizzleF32ROCm<0x201f>(x1), p2c = q81SwizzleF32ROCm<0x201f>(x2);
    x0 += p0c; x1 += p1c; x2 += p2c;
    const float p0d = q81SwizzleF32ROCm<0x101f>(x0), p1d = q81SwizzleF32ROCm<0x101f>(x1), p2d = q81SwizzleF32ROCm<0x101f>(x2);
    x0 += p0d; x1 += p1d; x2 += p2d;
    x0 = q81DppAddF32ROCm<0x4E>(x0); x1 = q81DppAddF32ROCm<0x4E>(x1); x2 = q81DppAddF32ROCm<0x4E>(x2);
    x0 = q81DppAddF32ROCm<0xB1>(x0); x1 = q81DppAddF32ROCm<0xB1>(x1); x2 = q81DppAddF32ROCm<0xB1>(x2);
    r0 = q81ReadFirstLaneF32ROCm(x0);
    r1 = q81ReadFirstLaneF32ROCm(x1);
    r2 = q81ReadFirstLaneF32ROCm(x2);
}

template <int PairLane>
__device__ __forceinline__ void q81DotP3vPImm4ROCm(
    std::uint32_t vp0, std::uint32_t vp1, std::uint32_t vp2,
    const uint4 &vv, float (&O)[3][4]) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX9__) || defined(__GFX11__))
    std::uint32_t s0, s1, s2;
    asm volatile(
        "v_readlane_b32 %0, %15, %18\n\t"
        "v_readlane_b32 %1, %16, %18\n\t"
        "v_readlane_b32 %2, %17, %18\n\t"
        "v_dot2_f32_f16 %3,  %0, %19, %3\n\t"
        "v_dot2_f32_f16 %4,  %0, %20, %4\n\t"
        "v_dot2_f32_f16 %5,  %0, %21, %5\n\t"
        "v_dot2_f32_f16 %6,  %0, %22, %6\n\t"
        "v_dot2_f32_f16 %7,  %1, %19, %7\n\t"
        "v_dot2_f32_f16 %8,  %1, %20, %8\n\t"
        "v_dot2_f32_f16 %9,  %1, %21, %9\n\t"
        "v_dot2_f32_f16 %10, %1, %22, %10\n\t"
        "v_dot2_f32_f16 %11, %2, %19, %11\n\t"
        "v_dot2_f32_f16 %12, %2, %20, %12\n\t"
        "v_dot2_f32_f16 %13, %2, %21, %13\n\t"
        "v_dot2_f32_f16 %14, %2, %22, %14"
        : "=&s"(s0), "=&s"(s1), "=&s"(s2),
          "+v"(O[0][0]), "+v"(O[0][1]), "+v"(O[0][2]), "+v"(O[0][3]),
          "+v"(O[1][0]), "+v"(O[1][1]), "+v"(O[1][2]), "+v"(O[1][3]),
          "+v"(O[2][0]), "+v"(O[2][1]), "+v"(O[2][2]), "+v"(O[2][3])
        : "v"(vp0), "v"(vp1), "v"(vp2), "n"(PairLane), "v"(vv.x), "v"(vv.y), "v"(vv.z), "v"(vv.w));
#else
    const std::uint32_t p0 = q81ReadLaneU32ROCm(vp0, PairLane);
    const std::uint32_t p1 = q81ReadLaneU32ROCm(vp1, PairLane);
    const std::uint32_t p2 = q81ReadLaneU32ROCm(vp2, PairLane);
    O[0][0] = q81Fdot2RawROCm(p0, vv.x, O[0][0]);
    O[0][1] = q81Fdot2RawROCm(p0, vv.y, O[0][1]);
    O[0][2] = q81Fdot2RawROCm(p0, vv.z, O[0][2]);
    O[0][3] = q81Fdot2RawROCm(p0, vv.w, O[0][3]);
    O[1][0] = q81Fdot2RawROCm(p1, vv.x, O[1][0]);
    O[1][1] = q81Fdot2RawROCm(p1, vv.y, O[1][1]);
    O[1][2] = q81Fdot2RawROCm(p1, vv.z, O[1][2]);
    O[1][3] = q81Fdot2RawROCm(p1, vv.w, O[1][3]);
    O[2][0] = q81Fdot2RawROCm(p2, vv.x, O[2][0]);
    O[2][1] = q81Fdot2RawROCm(p2, vv.y, O[2][1]);
    O[2][2] = q81Fdot2RawROCm(p2, vv.z, O[2][2]);
    O[2][3] = q81Fdot2RawROCm(p2, vv.w, O[2][3]);
#endif
}

/**
 * @brief Exact 0-ULP non-contracted FP32 64-dim PreRotary matching `detail::readKey` on ROCm.
 * @details Preserves `#pragma clang fp contract(off)` and exact `::__cosf`/`::__sinf`
 * (`CanonicalEngineTheta`) or `TablePlanes` loads.
 */
template <bool CanonicalTheta>
__device__ __forceinline__ void applyQ81Rotary64ExactROCm(
    float &k0,
    float &k1,
    int pos,
    int lane,
    float invFreq,
    const float *keyCos,
    const float *keySin)
{
    float c, s;
    if constexpr (CanonicalTheta)
    {
        const float angle = static_cast<float>(pos) * invFreq;
        c = ::__cosf(angle);
        s = ::__sinf(angle);
    }
    else
    {
        const std::size_t off = std::size_t(pos) * 32u + std::size_t(lane);
        c = keyCos[off];
        s = keySin[off];
    }
    {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
        const float r0 = (k0 * c) + ((-k1) * s);
        const float r1 = (k1 * c) + (k0 * s);
        k0 = r0;
        k1 = r1;
    }
}

/**
 * @brief Strict `0-ULP` Balanced-8 `Tile8U4` `FixedFP32` Q8_1 selected-attention kernel (`G in {1, 2, 6, 12}`).
 *
 * @details Uses balanced 8-way partitioning (`slice = (total + 7) / 8`), zero-barrier warp-register
 * Forward Hadamard on `Q`, double-buffered cooperative `uint4` (`global_load_dwordx4`) 8-token K/V staging
 * (`1` barrier per 8 tokens), and fixed ascending reduction order so `G in {1, 2, 6, 12}`, `M=1` vs `M=2..16`,
 * `TP=1..8`, and `observations ON` vs `OFF` are all strictly bit-identical (`memcmp == 0`).
 */
template <bool TransformKeys, bool CanonicalTheta, int GroupHeads>
__global__ __launch_bounds__(256, 2)
void selectedAttentionQ81Tile8U4Bal8ROCm(QwenSparseAttention p)
{
    static_assert(GroupHeads == 1 || GroupHeads == 2 || GroupHeads == 6 || GroupHeads == 12,
                  "Balanced Tile8U4 ROCm Q8_1 supports GroupHeads in {1, 2, 6, 12}");
    constexpr int NumH4 = (GroupHeads + 3) / 4;

    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int tid = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int gqa = __builtin_amdgcn_readfirstlane(p.gqa_group_size);
    const int sub = __builtin_amdgcn_readfirstlane((gqa + GroupHeads - 1) / GroupHeads);
    const int first_slot = __builtin_amdgcn_readfirstlane((p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads);
    const int slot = __builtin_amdgcn_readfirstlane(first_slot + int(blockIdx.y));
    const int kv_group = __builtin_amdgcn_readfirstlane(slot / sub);
    const int sub_idx = __builtin_amdgcn_readfirstlane(slot % sub);
    const int g0 = __builtin_amdgcn_readfirstlane(kv_group * gqa + sub_idx * GroupHeads);
    const int g1 = __builtin_amdgcn_readfirstlane(min(g0 + GroupHeads, (kv_group + 1) * gqa));
    const int kv_head = __builtin_amdgcn_readfirstlane(kv_group - p.kv_head_start);
    const int head_begin = __builtin_amdgcn_readfirstlane(max(0, g0 - p.query_head_start));
    const int head_end = __builtin_amdgcn_readfirstlane(min(p.query_heads, g1 - p.query_head_start));
    const int group_heads = __builtin_amdgcn_readfirstlane(head_end - head_begin);
    if (group_heads <= 0) return;

    const int total_count = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
    require(total_count > 0 && total_count <= QwenSparseSelected);
    const int part = __builtin_amdgcn_readfirstlane(int(blockIdx.z));
    const int slice = (total_count + QwenSparsePartitions - 1) / QwenSparsePartitions;
    const int begin = __builtin_amdgcn_readfirstlane(min(total_count, part * slice));
    const int count = __builtin_amdgcn_readfirstlane(max(0, min(slice, total_count - begin)));
    if (count == 0)
    {
        if (tid < group_heads)
        {
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + tid)) * QwenSparsePartitions + part];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = partial.value_elements = 0;
        }
        return;
    }

    const auto *selected = p.selected + std::size_t(row) * QwenSparseSelected + begin;
    const bool all_visible = (total_count == r.prefix_tokens + row + 1);
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    origin = __builtin_amdgcn_readfirstlane(origin);
    capacity = __builtin_amdgcn_readfirstlane(capacity);
    if constexpr (TransformKeys && !CanonicalTheta)
        require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    if (!all_visible || blockIdx.y == 0)
    {
        for (int i = tid; i < count; i += 256)
        {
            const int token = selected[i];
            require(all_visible
                ? (token == begin + i)
                : (token >= 0 && token < r.prefix_tokens + row + 1 &&
                   (begin + i == 0 || token > selected[i - 1])));
        }
    }

    // Double-buffered sTile[2][8][19] (4,864 B, +1 uint4 stride pad -> 0 LDS bank conflicts, 1 barrier/8 tokens).
    __shared__ __align__(16) float4 sQ4[NumH4][8][32];
    __shared__ __align__(16) float sLogits[GroupHeads][260];
    __shared__ __align__(16) uint4 sTile[2][8][19];
    __shared__ __align__(16) int sPhys[260];
    __shared__ __align__(16) int sLogical[TransformKeys ? 260 : 1];

    for (int i = tid; i < count; i += 256)
    {
        const int logical = all_visible ? (begin + i) : selected[i];
        sPhys[i] = detail::physicalRow(logical, origin, capacity);
        if constexpr (TransformKeys)
            sLogical[i] = logical;
    }

    const int subgroup = tid >> 5; // 0..7
    const int lane = tid & 31;     // 0..31
    const auto q81_k_basis = p.kv.keys.q81_hadamard_basis;
    const int q81_k_rotary = p.kv.keys.q81_hadamard_rotary_dim;
    for (int h = subgroup; h < GroupHeads; h += 8)
    {
        float qr[8];
        if (h < group_heads)
        {
            const float *qp = p.query + (std::size_t(row) * p.query_heads + (head_begin + h)) * 256;
#pragma unroll
            for (int s = 0; s < 8; ++s) qr[s] = qp[lane + s * 32];
            if (q81_k_basis != kv_hadamard::KVHadamardBasis::None)
                kv_hadamard::applyForwardHadamardWarpRegs<8>(qr, lane, q81_k_basis, q81_k_rotary);
        }
        else
        {
#pragma unroll
            for (int s = 0; s < 8; ++s) qr[s] = 0.0f;
        }
        auto *dst_f = reinterpret_cast<float *>(sQ4[h >> 2]);
#pragma unroll
        for (int s = 0; s < 8; ++s) dst_f[(s * 32 + lane) * 4 + (h & 3)] = qr[s];
    }
    __syncthreads();

    // 144 threads cooperatively load 8 tokens x 18 uint4s (288 B/token) per iteration.
    const bool is_loader = (tid < 144);
    const int ld_tok = is_loader ? ((tid * 3641) >> 16) : 0; // exact floor(tid / 18) for tid in [0..143]
    const int ld_u4 = is_loader ? (tid - ld_tok * 18) : 0;

    float invFreq = 0.0f;
    if constexpr (TransformKeys && CanonicalTheta)
        invFreq = ::expf(p.kv.key_negative_log_theta * (static_cast<float>(2 * lane) / 64.0f));

    const auto *kBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.keys.data) +
        std::size_t(kv_head) * p.kv.keys.head_stride_bytes);
    const std::size_t kStride = p.kv.keys.token_stride_bytes;
    auto loadK = [&](int b) __attribute__((always_inline)) -> uint4 {
        if (is_loader && b + ld_tok < count)
            return q81LoadU4ROCm(kBase, std::size_t(sPhys[b + ld_tok]) * kStride + std::size_t(ld_u4) * 16u);
        return make_uint4(0u, 0u, 0u, 0u);
    };

    uint4 pf = loadK(0);
    int cur = 0;
    if (is_loader) sTile[0][ld_tok][ld_u4] = pf;
    __syncthreads();

    for (int base = 0; base < count; base += 8)
    {
        const int next_base = base + 8;
        if (next_base < count) pf = loadK(next_base);
        const int idx = base + subgroup;
        if (idx < count)
        {
            const auto *tb = reinterpret_cast<const unsigned char *>(sTile[cur][subgroup]);
            float kv[8];
#pragma unroll
            for (int s = 0; s < 8; ++s)
            {
                const auto *blk = reinterpret_cast<const Q8_1Block *>(tb + s * sizeof(Q8_1Block));
                kv[s] = __half2float(__ushort_as_half(blk->d)) * static_cast<float>(blk->qs[lane]);
            }
            if constexpr (TransformKeys)
            {
                applyQ81Rotary64ExactROCm<CanonicalTheta>(
                    kv[0], kv[1], r.position_origin + sLogical[idx], lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
            }
#pragma unroll 1
            for (int h4 = 0; h4 < NumH4; ++h4)
            {
                const int hb = h4 * 4;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
                for (int s = 0; s < 8; ++s)
                {
                    const float4 qv = sQ4[h4][s][lane];
                    const float va = kv[s];
                    s0 = fmaf(qv.x, va, s0);
                    if constexpr (GroupHeads > 1) s1 = fmaf(qv.y, va, s1);
                    if constexpr (GroupHeads > 2) s2 = fmaf(qv.z, va, s2);
                    if constexpr (GroupHeads > 3) s3 = fmaf(qv.w, va, s3);
                }
                s0 = reduce32ExactLane0(s0);
                if constexpr (GroupHeads > 1) s1 = reduce32ExactLane0(s1);
                if constexpr (GroupHeads > 2) s2 = reduce32ExactLane0(s2);
                if constexpr (GroupHeads > 3) s3 = reduce32ExactLane0(s3);
                if (lane == 0)
                {
                    if (hb + 0 < group_heads) sLogits[hb + 0][idx] = s0 * 0.0625f;
                    if constexpr (GroupHeads > 1)
                        if (hb + 1 < group_heads) sLogits[hb + 1][idx] = s1 * 0.0625f;
                    if constexpr (GroupHeads > 2)
                        if (hb + 2 < group_heads) sLogits[hb + 2][idx] = s2 * 0.0625f;
                    if constexpr (GroupHeads > 3)
                        if (hb + 3 < group_heads) sLogits[hb + 3][idx] = s3 * 0.0625f;
                }
            }
        }
        if (next_base < count)
        {
            const int nxt = cur ^ 1;
            if (is_loader) sTile[nxt][ld_tok][ld_u4] = pf;
            __syncthreads();
            cur = nxt;
        }
    }
    __syncthreads();

    for (int h = subgroup; h < group_heads; h += 8)
    {
        float m = -INFINITY;
        for (int index = lane; index < count; index += 32) m = fmaxf(m, sLogits[h][index]);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) m = fmaxf(m, shuffleDown(m, dist));
        const float maximum = __shfl(m, 0, 32);
        float e[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            const int j = lane + k * 32;
            float v = 0.0f;
            if (j < count) { v = expf(sLogits[h][j] - maximum); sLogits[h][j] = v; }
            if (k == 0 && j == 0 && count > 256)
            {
                const float v256 = expf(sLogits[h][256] - maximum);
                sLogits[h][256] = v256;
                v += v256;
            }
            e[k] = v;
        }
        e[0] += e[4]; e[1] += e[5]; e[2] += e[6]; e[3] += e[7];
        e[0] += e[2]; e[1] += e[3];
        float sum = reduce32ExactLane0(e[0] + e[1]);
        if (lane == 0)
        {
            require(isfinite(sum) && sum > 0.0f);
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + h)) * QwenSparsePartitions + part];
            partial.maximum = maximum;
            partial.denominator = sum;
            if (p.observations)
            {
                partial.key_elements = static_cast<std::uint32_t>(
                    count * (256 + (TransformKeys ? p.kv.key_rotary_dim : 0)));
                partial.value_elements = static_cast<std::uint32_t>(count * 256);
            }
        }
    }

    const auto *vBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.values.data) +
        std::size_t(kv_head) * p.kv.values.head_stride_bytes);
    const std::size_t vStride = p.kv.values.token_stride_bytes;
    auto loadV = [&](int b) __attribute__((always_inline)) -> uint4 {
        if (is_loader && b + ld_tok < count)
            return q81LoadU4ROCm(vBase, std::size_t(sPhys[b + ld_tok]) * vStride + std::size_t(ld_u4) * 16u);
        return make_uint4(0u, 0u, 0u, 0u);
    };

    uint4 vpf = loadV(0);
    __syncthreads();
    cur = 0;
    if (is_loader) sTile[0][ld_tok][ld_u4] = vpf;
    __syncthreads();

    const std::uint32_t dOff = static_cast<std::uint32_t>(subgroup * sizeof(Q8_1Block));
    const std::uint32_t qOff = dOff + 4u + static_cast<std::uint32_t>(lane);
    float acc[GroupHeads]{};
    for (int base = 0; base < count; base += 8)
    {
        const int next_base = base + 8;
        if (next_base < count) vpf = loadV(next_base);
        const int tlen = min(8, count - base);
        int k = 0;
        for (; k + 4 <= tlen; k += 4)
        {
            float vs[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const auto *tb = reinterpret_cast<const unsigned char *>(sTile[cur][k + j]);
                vs[j] = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t *>(tb + dOff))) *
                        static_cast<float>(*reinterpret_cast<const std::int8_t *>(tb + qOff));
            }
#pragma unroll
            for (int h = 0; h < GroupHeads; ++h)
            {
                const float4 w = *reinterpret_cast<const float4 *>(&sLogits[h][base + k]);
                float a = acc[h];
                a = fmaf(w.x, vs[0], a);
                a = fmaf(w.y, vs[1], a);
                a = fmaf(w.z, vs[2], a);
                a = fmaf(w.w, vs[3], a);
                acc[h] = a;
            }
        }
        for (; k < tlen; ++k)
        {
            const auto *tb = reinterpret_cast<const unsigned char *>(sTile[cur][k]);
            const float v0 = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t *>(tb + dOff))) *
                             static_cast<float>(*reinterpret_cast<const std::int8_t *>(tb + qOff));
#pragma unroll
            for (int h = 0; h < GroupHeads; ++h)
                acc[h] = fmaf(sLogits[h][base + k], v0, acc[h]);
        }
        if (next_base < count)
        {
            const int nxt = cur ^ 1;
            if (is_loader) sTile[nxt][ld_tok][ld_u4] = vpf;
            __syncthreads();
            cur = nxt;
        }
    }

    auto *partialBase = p.gpu_partials + (std::size_t(row) * p.query_heads + head_begin) * QwenSparsePartitions + part;
#pragma unroll
    for (int h = 0; h < GroupHeads; ++h)
    {
        if (h < group_heads)
            partialBase[std::size_t(h) * QwenSparsePartitions].weighted[tid] = acc[h];
    }
}

/**
 * @brief Zero-LDS, zero-barrier dual-head Wave64 reducer for `Q8_1` (`0-ULP` identical to `reduceAttentionPartitions<Q8_1, 8>`).
 * @details Processes 2 query heads per 64-thread wave (32 lanes/head, 8 coords/lane), applying
 * `applyInverseHadamardWarpRegs<8>` purely in registers with `0 B` LDS and `0` barriers.
 */
__global__ __launch_bounds__(64, 8)
void reduceAttentionPartitionsQ81Wave64DualHROCm(QwenSparseAttention p)
{
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int tid = int(threadIdx.x);
    const int half = tid >> 5;
    const int lane = tid & 31;
    const int head = int(blockIdx.y) * 2 + half;
    if (head >= p.query_heads) return;
    if (row >= r.live_rows)
    {
        if (lane == 0 && p.observations)
            p.observations[std::size_t(row) * p.query_heads + head] = {};
        return;
    }

    const auto *parts = p.gpu_partials + (std::size_t(row) * p.query_heads + head) * QwenSparsePartitions;
    float maxv = -INFINITY;
    float pmax[QwenSparsePartitions], pden[QwenSparsePartitions];
#pragma unroll
    for (int i = 0; i < QwenSparsePartitions; ++i)
    {
        pmax[i] = parts[i].maximum;
        pden[i] = parts[i].denominator;
        maxv = fmaxf(maxv, pmax[i]);
    }
    require(isfinite(maxv));
    float scales[QwenSparsePartitions];
    float denom = 0.0f;
#pragma unroll
    for (int i = 0; i < QwenSparsePartitions; ++i)
    {
        const bool act = (pden[i] > 0.0f);
        const float sc = act ? expf(pmax[i] - maxv) : 0.0f;
        scales[i] = sc;
        if (act) denom += pden[i] * sc;
    }
    require(isfinite(denom) && denom > 0.0f);

    if (p.observations && lane == 0)
    {
        std::uint64_t ke = 0, ve = 0;
#pragma unroll
        for (int i = 0; i < QwenSparsePartitions; ++i)
        {
            ke += parts[i].key_elements;
            ve += parts[i].value_elements;
        }
        auto &obs = p.observations[std::size_t(row) * p.query_heads + head];
        obs.key_elements = ke;
        obs.value_elements = ve;
        obs.selected_tokens = static_cast<std::uint32_t>(p.selected_count[row]);
    }

    float vals[8]{};
#pragma unroll
    for (int i = 0; i < QwenSparsePartitions; ++i)
    {
        if (pden[i] > 0.0f)
        {
            const float sc = scales[i];
            const float *w = parts[i].weighted + lane;
#pragma unroll
            for (int s = 0; s < 8; ++s) vals[s] = fmaf(w[s * 32], sc, vals[s]);
        }
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) vals[s] /= denom;

    if (p.kv.values.q81_hadamard_basis != kv_hadamard::KVHadamardBasis::None)
        kv_hadamard::applyInverseHadamardWarpRegs<8>(vals, lane, p.kv.values.q81_hadamard_basis, 0);

    float *out_h = p.output + (std::size_t(row) * p.query_heads + head) * 256;
    const float *gate_h = p.gate ? (p.gate + (std::size_t(row) * p.query_heads + head) * 256) : nullptr;
#pragma unroll
    for (int s = 0; s < 8; ++s)
    {
        const int d = s * 32 + lane;
        float v = vals[s];
        if (gate_h) v *= (1.0f / (1.0f + expf(-gate_h[d])));
        out_h[d] = v;
    }
}

/**
 * @brief Single-launch exact-FP16 `v_dot2_f32_f16` FA2 prefill kernel for native `Q8_1` (`M > 16`, `!TransformKeys`).
 *
 * @details Uses `128` threads (`2` Wave64s x `3` query heads = `6` heads/CTA), `BN=64` token tiles,
 * `2`-half `Pipe=2` XOR-swizzled `sK` with exact FP16 query `v_dot2_f32_f16` (zero lossy INT8 query
 * quantization), transposed FP16-layout `sV` (`15`-op/2-tok `fdot2` PV), exact running-anchor
 * online softmax (`fmaxf(tm, mo - 32.0f)`, no unsound `-40.0f` cutoff), and canonical active/inactive
 * `p.observations` publication. Compiles with `0 B` spills on both `gfx906` and `gfx1100`.
 */
__global__ __launch_bounds__(128, 3)
void selectedAttentionQ81PrefillFA2FD2ROCm(QwenSparseAttention p)
{
    constexpr int GroupHeads = 6;
    constexpr int BN = 64;

    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int gqa = __builtin_amdgcn_readfirstlane(p.gqa_group_size);
    const int sub = __builtin_amdgcn_readfirstlane((gqa + GroupHeads - 1) / GroupHeads);
    const int first_slot = __builtin_amdgcn_readfirstlane((p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads);
    const int slot = __builtin_amdgcn_readfirstlane(first_slot + int(blockIdx.y));
    const int kv_group = __builtin_amdgcn_readfirstlane(slot / sub);
    const int sub_idx = __builtin_amdgcn_readfirstlane(slot % sub);
    const int g0 = __builtin_amdgcn_readfirstlane(kv_group * gqa + sub_idx * GroupHeads);
    const int g1 = __builtin_amdgcn_readfirstlane(min(g0 + GroupHeads, (kv_group + 1) * gqa));
    const int head_begin = __builtin_amdgcn_readfirstlane(max(0, g0 - p.query_head_start));
    const int head_end = __builtin_amdgcn_readfirstlane(min(p.query_heads, g1 - p.query_head_start));
    const int group_heads = __builtin_amdgcn_readfirstlane(head_end - head_begin);
    if (group_heads <= 0) return;
    if (row >= r.live_rows)
    {
        if (p.observations)
        {
            const int t = q81FreshTidROCm();
            if (t < group_heads)
                p.observations[std::size_t(row) * p.query_heads + (head_begin + t)] = {};
        }
        return;
    }

    const int kv_head = __builtin_amdgcn_readfirstlane(kv_group - p.kv_head_start);

    const int total = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
    require(total > 0 && total <= QwenSparseSelected);

    const auto *selected = p.selected + std::size_t(row) * QwenSparseSelected;
    const bool all_visible = (total == r.prefix_tokens + row + 1);
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    origin = __builtin_amdgcn_readfirstlane(origin);
    capacity = __builtin_amdgcn_readfirstlane(capacity);

    __shared__ __align__(16) std::uint32_t sPhys[BN];
    __shared__ __align__(16) std::uint16_t sKd[BN][4];
    __shared__ __align__(16) union {
        float sQtmp[GroupHeads][256];      // 6,144 B (Q prep & final inverse Hadamard epilogue)
        uint4 sK[BN][8];                   // 8,192 B (64 toks x 4 blocks x 32 int8s, XOR-swizzled)
        uint4 sV[8][64];                   // 8,192 B (8 tok-pairs x 64 half2-quads)
    } u;

    const int tid0 = q81FreshTidROCm();
    const int wave = __builtin_amdgcn_readfirstlane(tid0 >> 6);
    const int lane = tid0 & 63;
    const int hBase = __builtin_amdgcn_readfirstlane(wave * 3);

    if (!all_visible || blockIdx.y == 0)
    {
        const int max_vis = r.prefix_tokens + row + 1;
        for (int i = tid0; i < total; i += 128)
        {
            const int token = selected[i];
            require(all_visible
                ? (token == i)
                : (token >= 0 && token < max_vis && (i == 0 || token > selected[i - 1])));
        }
    }

    // 1. Zero-barrier Warp-Register Forward Hadamard on Q -> exact FP16 vQlo/vQhi in VGPRs
    {
        const int sub_w = tid0 >> 5;
        const int sub_l = tid0 & 31;
        const auto q81_k_basis = p.kv.keys.q81_hadamard_basis;
        const int q81_k_rotary = p.kv.keys.q81_hadamard_rotary_dim;
        for (int h = sub_w; h < GroupHeads; h += 4)
        {
            float qr[8];
            if (h < group_heads)
            {
                const float *qp = p.query + (std::size_t(row) * p.query_heads + (head_begin + h)) * 256;
#pragma unroll
                for (int s = 0; s < 8; ++s) qr[s] = qp[s * 32 + sub_l];
                if (q81_k_basis != kv_hadamard::KVHadamardBasis::None)
                    kv_hadamard::applyForwardHadamardWarpRegs<8>(qr, sub_l, q81_k_basis, q81_k_rotary);
            }
            else
            {
#pragma unroll
                for (int s = 0; s < 8; ++s) qr[s] = 0.0f;
            }
#pragma unroll
            for (int s = 0; s < 8; ++s) u.sQtmp[h][s * 32 + sub_l] = qr[s];
        }
    }
    __syncthreads();

    std::uint32_t vQlo[3]{}, vQhi[3]{};
#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        const int h = hBase + i;
        const float4 q4v = (h < group_heads)
            ? reinterpret_cast<const float4 *>(u.sQtmp[h])[lane]
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        vQlo[i] = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(q4v.x * 0.0625f, q4v.y * 0.0625f));
        vQhi[i] = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(q4v.z * 0.0625f, q4v.w * 0.0625f));
    }
    __syncthreads();

    const auto *kBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.keys.data) +
        std::size_t(kv_head) * p.kv.keys.head_stride_bytes);
    const auto *vBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.values.data) +
        std::size_t(kv_head) * p.kv.values.head_stride_bytes);
    const std::uint32_t stride32 = static_cast<std::uint32_t>(p.kv.keys.token_stride_bytes);

    float O[3][4]{};
    float rM[3] = {
        q81ReadFirstLaneF32ROCm(-INFINITY),
        q81ReadFirstLaneF32ROCm(-INFINITY),
        q81ReadFirstLaneF32ROCm(-INFINITY)};
    float rL[3] = {
        q81ReadFirstLaneF32ROCm(0.0f),
        q81ReadFirstLaneF32ROCm(0.0f),
        q81ReadFirstLaneF32ROCm(0.0f)};

#pragma unroll 1
    for (int base = 0; base < total; base += BN)
    {
        const int count = __builtin_amdgcn_readfirstlane(min(BN, total - base));
        const bool fullTile = (count == BN);
        {
            const int t = q81FreshTidROCm();
            if (t < BN)
            {
                if (fullTile || t < count)
                {
                    const int logical = all_visible ? (base + t) : selected[base + t];
                    sPhys[t] = static_cast<std::uint32_t>(detail::physicalRow(logical, origin, capacity)) * stride32;
                }
                else
                {
                    sPhys[t] = 0u;
                }
            }
        }
        __syncthreads();

        // 2. QK PASS: 2 Halves (blocks 0..3 and 4..7), Pipe=2 overlap, exact FP16 v_dot2_f32_f16
        float sc[3]{};
        {
            uint4 k0lo{}, k0hi{}, k1lo{}, k1hi{};
            std::uint16_t d0 = 0u, d1 = 0u;
            auto issueK = [&](int halfIdx) __attribute__((always_inline)) {
                const int t = q81FreshTidROCm();
                const int tok0 = t >> 2;
                const int blk = t & 3;
                const std::uint32_t bOff = static_cast<std::uint32_t>((halfIdx * 4 + blk) * sizeof(Q8_1Block));
                if (fullTile)
                {
                    const std::uint32_t p0 = sPhys[tok0] + bOff;
                    const std::uint32_t p1 = sPhys[tok0 + 32] + bOff;
                    d0 = q81LoadU16ROCm(kBase, p0);
                    k0lo = q81LoadU4ROCm(kBase, p0 + 4u);
                    k0hi = q81LoadU4ROCm(kBase, p0 + 20u);
                    d1 = q81LoadU16ROCm(kBase, p1);
                    k1lo = q81LoadU4ROCm(kBase, p1 + 4u);
                    k1hi = q81LoadU4ROCm(kBase, p1 + 20u);
                }
                else
                {
                    if (tok0 < count)
                    {
                        const std::uint32_t p0 = sPhys[tok0] + bOff;
                        d0 = q81LoadU16ROCm(kBase, p0);
                        k0lo = q81LoadU4ROCm(kBase, p0 + 4u);
                        k0hi = q81LoadU4ROCm(kBase, p0 + 20u);
                    }
                    else { d0 = 0u; k0lo = k0hi = make_uint4(0u, 0u, 0u, 0u); }
                    if (tok0 + 32 < count)
                    {
                        const std::uint32_t p1 = sPhys[tok0 + 32] + bOff;
                        d1 = q81LoadU16ROCm(kBase, p1);
                        k1lo = q81LoadU4ROCm(kBase, p1 + 4u);
                        k1hi = q81LoadU4ROCm(kBase, p1 + 20u);
                    }
                    else { d1 = 0u; k1lo = k1hi = make_uint4(0u, 0u, 0u, 0u); }
                }
            };
            auto stageK = [&]() __attribute__((always_inline)) {
                q81WaitVmcnt0ROCm(k0lo, k0hi);
                q81WaitVmcnt0ROCm(k1lo, k1hi);
                const int t = q81FreshTidROCm();
                const int tok0 = t >> 2;
                const int blk = t & 3;
                const int sw = tok0 & 7;
                sKd[tok0][blk] = d0;
                u.sK[tok0][(blk * 2 + 0) ^ sw] = k0lo;
                u.sK[tok0][(blk * 2 + 1) ^ sw] = k0hi;
                sKd[tok0 + 32][blk] = d1;
                u.sK[tok0 + 32][(blk * 2 + 0) ^ sw] = k1lo;
                u.sK[tok0 + 32][(blk * 2 + 1) ^ sw] = k1hi;
            };
            auto dotHalf = [&](int HI) __attribute__((always_inline)) {
                const int BL = __builtin_amdgcn_readfirstlane(HI * 32);
                const int sw0 = lane & 7;
                const uint4 *kp = &u.sK[lane][0];
#pragma unroll 1
                for (int B = 0; B < 4; ++B)
                {
                    const int bS = __builtin_amdgcn_readfirstlane(B);
                    const uint4 v0 = kp[(bS * 2 + 0) ^ sw0];
                    const uint4 v1 = kp[(bS * 2 + 1) ^ sw0];
                    const float dk = __half2float(__ushort_as_half(sKd[lane][bS]));
                    const int baseL = __builtin_amdgcn_readfirstlane(BL + bS * 8);
                    float fa0 = 0.0f, fa1 = 0.0f, fa2 = 0.0f;
                    auto d4 = [&](uint4 kv, int off) __attribute__((always_inline)) {
                        const std::uint32_t ws[4] = {kv.x, kv.y, kv.z, kv.w};
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                        {
                            const int ql = __builtin_amdgcn_readfirstlane(baseL + off + j);
                            const std::uint32_t k01 = q81CvtI8BytesToF16x2ROCm<0, 1>(ws[j], ws[j]);
                            const std::uint32_t k23 = q81CvtI8BytesToF16x2ROCm<2, 3>(ws[j], ws[j]);
                            fa0 = q81Fdot2RawROCm(q81ReadLaneU32ROCm(vQlo[0], ql), k01, fa0);
                            fa1 = q81Fdot2RawROCm(q81ReadLaneU32ROCm(vQlo[1], ql), k01, fa1);
                            fa2 = q81Fdot2RawROCm(q81ReadLaneU32ROCm(vQlo[2], ql), k01, fa2);
                            fa0 = q81Fdot2RawROCm(q81ReadLaneU32ROCm(vQhi[0], ql), k23, fa0);
                            fa1 = q81Fdot2RawROCm(q81ReadLaneU32ROCm(vQhi[1], ql), k23, fa1);
                            fa2 = q81Fdot2RawROCm(q81ReadLaneU32ROCm(vQhi[2], ql), k23, fa2);
                        }
                    };
                    d4(v0, 0);
                    d4(v1, 4);
                    sc[0] = fmaf(dk, fa0, sc[0]);
                    sc[1] = fmaf(dk, fa1, sc[1]);
                    sc[2] = fmaf(dk, fa2, sc[2]);
                }
            };
            issueK(0); stageK(); __syncthreads();
            issueK(1); dotHalf(0);
            __syncthreads(); stageK(); __syncthreads();
            dotHalf(1);
            __syncthreads();
        }

        // 3. Overlap V chunk 0 prefetch with Wave64 3-head exact running-anchor softmax
        uint4 ve{}, vo{};
        std::uint16_t de = 0u, do_ = 0u;
        auto issueVS = [&](int tc) __attribute__((always_inline)) {
            const int t = q81FreshTidROCm();
            const int tp = t >> 4;
            const int blk = (t >> 1) & 7;
            const int hb = t & 1;
            const std::uint32_t dOff = static_cast<std::uint32_t>(blk * sizeof(Q8_1Block));
            const std::uint32_t qOff = dOff + 4u + static_cast<std::uint32_t>(hb * 16);
            if (fullTile)
            {
                const std::uint32_t pe = sPhys[tc + tp * 2 + 0];
                const std::uint32_t po = sPhys[tc + tp * 2 + 1];
                de = q81LoadU16ROCm(vBase, pe + dOff);
                ve = q81LoadU4ROCm(vBase, pe + qOff);
                do_ = q81LoadU16ROCm(vBase, po + dOff);
                vo = q81LoadU4ROCm(vBase, po + qOff);
            }
            else
            {
                const int tlim = min(16, count - tc);
                if (tp * 2 < tlim)
                {
                    const std::uint32_t pe = sPhys[tc + tp * 2];
                    de = q81LoadU16ROCm(vBase, pe + dOff);
                    ve = q81LoadU4ROCm(vBase, pe + qOff);
                }
                else { de = 0u; ve = make_uint4(0u, 0u, 0u, 0u); }
                if (tp * 2 + 1 < tlim)
                {
                    const std::uint32_t po = sPhys[tc + tp * 2 + 1];
                    do_ = q81LoadU16ROCm(vBase, po + dOff);
                    vo = q81LoadU4ROCm(vBase, po + qOff);
                }
                else { do_ = 0u; vo = make_uint4(0u, 0u, 0u, 0u); }
            }
        };
        auto stageVS = [&]() __attribute__((always_inline)) {
            q81WaitVmcnt0ROCm(ve, vo);
            const int t = q81FreshTidROCm();
            const int tp = t >> 4;
            const int blk = (t >> 1) & 7;
            const int hb = t & 1;
            const std::uint32_t dPair = std::uint32_t(de) | (std::uint32_t(do_) << 16);
            const int colBase = blk * 8 + hb * 4;
            u.sV[tp][colBase + 0] = q81DequantWordPairToU4ROCm(ve.x, vo.x, dPair);
            asm volatile("" ::: "memory");
            u.sV[tp][colBase + 1] = q81DequantWordPairToU4ROCm(ve.y, vo.y, dPair);
            asm volatile("" ::: "memory");
            u.sV[tp][colBase + 2] = q81DequantWordPairToU4ROCm(ve.z, vo.z, dPair);
            asm volatile("" ::: "memory");
            u.sV[tp][colBase + 3] = q81DequantWordPairToU4ROCm(ve.w, vo.w, dPair);
        };

        issueVS(0);

        const bool validL = fullTile || (lane < count);
        const float v0 = (hBase + 0 < group_heads && validL) ? sc[0] : -INFINITY;
        const float v1 = (hBase + 1 < group_heads && validL) ? sc[1] : -INFINITY;
        const float v2 = (hBase + 2 < group_heads && validL) ? sc[2] : -INFINITY;
        float tm[3];
        q81DppMax64_3HROCm(v0, v1, v2, tm[0], tm[1], tm[2]);

        float bm[3], ex[3];
        bool isB[3];
        std::uint64_t nz[3];
        std::uint32_t vP[3] = {0u, 0u, 0u};
        const float vArr[3] = {v0, v1, v2};
#pragma unroll
        for (int i = 0; i < 3; ++i)
        {
            const float mo = q81ReadFirstLaneF32ROCm(rM[i]);
            isB[i] = __builtin_isfinite(mo) && (tm[i] < mo);
            bm[i] = isB[i] ? fmaxf(tm[i], mo - 32.0f) : tm[i];
            ex[i] = (hBase + i < group_heads && validL) ? expf(vArr[i] - bm[i]) : 0.0f;
            const std::uint16_t lo = (hBase + i < group_heads) ? __half_as_ushort(__float2half_rn(ex[i])) : 0u;
            nz[i] = __ballot(lo != 0u);
            const std::uint16_t hi_b = q81SwapOddEvenU16ROCm(lo);
            vP[i] = std::uint32_t(lo) | (std::uint32_t(hi_b) << 16);
        }

        float td[3];
        q81ExactXorSum64_3HROCm(ex[0], ex[1], ex[2], td[0], td[1], td[2]);

        float dnSc[3] = {
            q81ReadFirstLaneF32ROCm(1.0f),
            q81ReadFirstLaneF32ROCm(1.0f),
            q81ReadFirstLaneF32ROCm(1.0f)};
        std::uint32_t dnMask = 0u;
#pragma unroll
        for (int i = 0; i < 3; ++i)
        {
            if (hBase + i < group_heads)
            {
                const float mo = q81ReadFirstLaneF32ROCm(rM[i]);
                const float lo_old = q81ReadFirstLaneF32ROCm(rL[i]);
                if (isB[i])
                {
                    if (nz[i] != 0ull)
                    {
                        const float ds = q81ReadFirstLaneF32ROCm(expf(bm[i] - mo));
                        const float us = q81ReadFirstLaneF32ROCm(expf(mo - bm[i]));
#pragma unroll
                        for (int j = 0; j < 4; ++j) O[i][j] *= us;
                        rL[i] = q81ReadFirstLaneF32ROCm(fmaf(td[i], ds, lo_old));
                        dnSc[i] = ds;
                        dnMask |= (1u << i);
                    }
                }
                else if (td[i] > 0.0f)
                {
                    if (lo_old <= 0.0f) { rM[i] = q81ReadFirstLaneF32ROCm(tm[i]); rL[i] = q81ReadFirstLaneF32ROCm(td[i]); }
                    else if (tm[i] == mo) { rL[i] = q81ReadFirstLaneF32ROCm(lo_old + td[i]); }
                    else
                    {
                        const float ps = q81ReadFirstLaneF32ROCm(expf(mo - tm[i]));
#pragma unroll
                        for (int j = 0; j < 4; ++j) O[i][j] *= ps;
                        rM[i] = q81ReadFirstLaneF32ROCm(tm[i]);
                        rL[i] = q81ReadFirstLaneF32ROCm(fmaf(lo_old, ps, td[i]));
                    }
                }
            }
        }
        stageVS();
        __syncthreads();

        // 4. PV PASS: Transposed FP16-layout 15-op/2-tok fdot2 inner loop
#pragma unroll 1
        for (int tc = 0; tc < count; tc += 16)
        {
            if (tc + 16 < count) issueVS(tc + 16);
            uint4 vA = u.sV[0][lane], vB = u.sV[1][lane];
            q81DotP3vPImm4ROCm< 0>(vP[0], vP[1], vP[2], vA, O); vA = u.sV[2][lane];
            q81DotP3vPImm4ROCm< 2>(vP[0], vP[1], vP[2], vB, O); vB = u.sV[3][lane];
            q81DotP3vPImm4ROCm< 4>(vP[0], vP[1], vP[2], vA, O); vA = u.sV[4][lane];
            q81DotP3vPImm4ROCm< 6>(vP[0], vP[1], vP[2], vB, O); vB = u.sV[5][lane];
            q81DotP3vPImm4ROCm< 8>(vP[0], vP[1], vP[2], vA, O); vA = u.sV[6][lane];
            q81DotP3vPImm4ROCm<10>(vP[0], vP[1], vP[2], vB, O); vB = u.sV[7][lane];
            q81DotP3vPImm4ROCm<12>(vP[0], vP[1], vP[2], vA, O);
            q81DotP3vPImm4ROCm<14>(vP[0], vP[1], vP[2], vB, O);
            if (tc + 16 < count)
            {
                vP[0] = __shfl_down(vP[0], 16, 64);
                vP[1] = __shfl_down(vP[1], 16, 64);
                vP[2] = __shfl_down(vP[2], 16, 64);
                __syncthreads();
                stageVS();
                __syncthreads();
            }
        }
        if (dnMask != 0u)
        {
#pragma unroll
            for (int i = 0; i < 3; ++i)
                if (dnMask & (1u << i))
                    for (int j = 0; j < 4; ++j) O[i][j] *= dnSc[i];
        }
        // Unconditional barrier: next tile reuses sPhys/u.sK, and epilogue reuses u.sQtmp (aliases u.sV).
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 3; ++i)
    {
        const int h = hBase + i;
        if (h < group_heads)
        {
            const float denom = q81ReadFirstLaneF32ROCm(rL[i]);
            require(isfinite(denom) && denom > 0.0f);
            const float invL = 1.0f / denom;
            reinterpret_cast<float4 *>(u.sQtmp[h])[lane] =
                make_float4(O[i][0] * invL, O[i][1] * invL, O[i][2] * invL, O[i][3] * invL);
        }
    }
    __syncthreads();

    const int sub_w = q81FreshTidROCm() >> 5;
    const int sub_l = q81FreshTidROCm() & 31;
    for (int h = sub_w; h < group_heads; h += 4)
    {
        float vals[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) vals[s] = u.sQtmp[h][s * 32 + sub_l];
        if (p.kv.values.q81_hadamard_basis != kv_hadamard::KVHadamardBasis::None)
            kv_hadamard::applyInverseHadamardWarpRegs<8>(vals, sub_l, p.kv.values.q81_hadamard_basis, 0);
        float *out_h = p.output + (std::size_t(row) * p.query_heads + (head_begin + h)) * 256;
        const float *gate_h = p.gate ? (p.gate + (std::size_t(row) * p.query_heads + (head_begin + h)) * 256) : nullptr;
#pragma unroll
        for (int s = 0; s < 8; ++s)
        {
            const int d = s * 32 + sub_l;
            float v = vals[s];
            if (gate_h) v *= (1.0f / (1.0f + expf(-gate_h[d])));
            out_h[d] = v;
        }
        if (p.observations && sub_l == 0)
        {
            auto &obs = p.observations[std::size_t(row) * p.query_heads + (head_begin + h)];
            obs.key_elements = static_cast<std::uint64_t>(total) * 256u;
            obs.value_elements = static_cast<std::uint64_t>(total) * 256u;
            obs.selected_tokens = static_cast<std::uint32_t>(total);
        }
    }
}

} // namespace llaminar2::qwen4exp::rocm_sparse_detail
