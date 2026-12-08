/**
 * @file ROCmFastFullNativeHCFFNBody.hip.inc
 * @brief Sharded L1-I-cache-resident all-codebook HC + Router + MoE FFN megakernel body.
 *
 * Included by ROCmFastFullNativeHCFFNShard{0,1a,1b,2}.hip. Each specialization instantiates
 * only its sealed (GateCB, DownCB, SharedCB, AllowExpanded) physical decoders for production
 * AcquiredBankOnly decode (zero observation/printf overhead), delivering:
 *   - Compact L1-I-cache-resident code, zero VGPR spills, minimal SGPR spills via
 *     scalar-uniform control flow and phase-local kernarg reloads (phaseKernargField)
 *   - Bank-conflict-free 48-byte AS3 LDS Q8 blocks (2x ds_read_b128 + 1x ds_read_b64)
 *   - Single-validation runtime bank with cached histogram pointers (zero printf/FLAT bloat)
 *   - Idle-CTA-prefetched HC down + 1-pass register-folded HC up across arbitrary gridDim.x
 *   - 4-way load-ahead Router (AS3 FP16 hidden) + 2-col parallel Shared Gate/Up + Gate
 *   - Compile-time UsePanel Gate+Up inner loop with running payload pointers & zero-branch P=16 fold
 *   - Scalar-dispatched 1-wave-per-route 64-col coalesced Down with unit-width fast path
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmFastFullNativeHCFFN.h"
#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmMappedRetainedHCFFN.h"
#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmFullNativeHCFFNPrefix.h"
#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmNativeLayoutDownGeometry.h"
#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmNativeQuantisedBlockMetadata.h"
#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmNativeQuantisedDecodeEquivalentMath.h"
#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#include "/home/vscode/.gemini/antigravity-cli/worktrees/28e9799a-06d2-42c3-b7c6-70f522a2bdf9/swarm-rocm-prefix-gdn-5e28768a/src/v2/kernels/rocm/gemm/ROCmFullNativeHCFFNPrefixBody.hip.inc"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/common/ROCmQ4PairedDot.h"
#include "kernels/rocm/common/ROCmWorkgroupJoin.h"
#include "kernels/rocm/common/ROCmWaveAddress.h"
#include "kernels/rocm/common/ROCmKernargField.h"
#include "kernels/rocm/ops/ROCmSwiGLUDecodeEquivalentMath.h"
#include "kernels/rocm/moe/ROCmNativeRuntimeBankView.h"
#include "kernels/rocm/moe/ROCmOriginalRouterPhase.hip.inc"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/DeviceOrderedRouteFold.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/common/NativeQuantisedDescriptorValidation.h"

namespace llaminar2::rocm::fast_full_hc_ffn {

using DeviceMoELayerRuntimeView = native_runtime_abi::DeviceMoELayerRuntimeView;
using DeviceMoEPlacementBankView = native_runtime_abi::DeviceMoEPlacementBankView;
using DeviceMoEExpertDescriptorView = native_runtime_abi::DeviceMoEExpertDescriptorView;

#if defined(__HIP_DEVICE_COMPILE__)
template<class T> using LdsValue = T __attribute__((opencl_local));
template<class T> using LdsPtr = T __attribute__((opencl_local))*;
template<class T> using GlobalPtr = T __attribute__((address_space(1)))*;
#else
template<class T> using LdsValue = T;
template<class T> using LdsPtr = T*;
template<class T> using GlobalPtr = T*;
#endif

using RawInt4 = int __attribute__((ext_vector_type(4)));
using RawFloat4 = float __attribute__((ext_vector_type(4)));
using RawUint2 = std::uint32_t __attribute__((ext_vector_type(2)));

/** @brief Cast a __shared__ base address to an explicit 32-bit AS3 pointer. */
template<class T, class U>
__device__ __forceinline__ LdsPtr<T> asLds(U* ptr)
{
    return (LdsPtr<T>)((LdsPtr<unsigned char>)ptr);
}

/** @brief Cast a globally resident address to an explicit 64-bit AS1 pointer. */
template<class T>
__device__ __forceinline__ GlobalPtr<T> asGlobal(T* ptr)
{
    return reinterpret_cast<GlobalPtr<T>>(reinterpret_cast<std::uintptr_t>(ptr));
}

/** @brief Load 128-bit int4 from AS3 LDS via native ds_read_b128. */
__device__ __forceinline__ int4 ldsLoadInt4(LdsPtr<const RawInt4> ptr, unsigned index)
{
    const RawInt4 v = ptr[index];
    return make_int4(v[0], v[1], v[2], v[3]);
}

/** @brief Load 128-bit float4 from AS3 LDS via native ds_read_b128. */
__device__ __forceinline__ float4 ldsLoadFloat4(LdsPtr<const RawFloat4> ptr, unsigned index)
{
    const RawFloat4 v = ptr[index];
    return make_float4(v[0], v[1], v[2], v[3]);
}

/** @brief Store 128-bit float4 to AS3 LDS via native ds_write_b128. */
__device__ __forceinline__ void ldsStoreFloat4(LdsPtr<RawFloat4> ptr, unsigned index, float4 v)
{
    RawFloat4 raw;
    raw[0] = v.x;
    raw[1] = v.y;
    raw[2] = v.z;
    raw[3] = v.w;
    ptr[index] = raw;
}

/** @brief Store 128-bit int4 to AS3 LDS via native ds_write_b128. */
__device__ __forceinline__ void ldsStoreInt4(LdsPtr<RawInt4> ptr, unsigned index, int4 v)
{
    RawInt4 raw;
    raw[0] = v.x;
    raw[1] = v.y;
    raw[2] = v.z;
    raw[3] = v.w;
    ptr[index] = raw;
}

/** @brief Load 64-bit uint2 from AS3 LDS via native ds_read_b64. */
__device__ __forceinline__ uint2 ldsLoadUint2(LdsPtr<const RawUint2> ptr)
{
    const RawUint2 v = ptr[0];
    return make_uint2(v[0], v[1]);
}

/** @brief Store 64-bit uint2 to AS3 LDS via native ds_write_b64. */
__device__ __forceinline__ void ldsStoreUint2(LdsPtr<RawUint2> ptr, std::uint32_t lo, std::uint32_t hi)
{
    RawUint2 raw;
    raw[0] = lo;
    raw[1] = hi;
    ptr[0] = raw;
}

/** @brief Load 32-bit packed __half2 from AS3 LDS via native ds_read_b32. */
__device__ __forceinline__ __half2 ldsLoadHalf2(LdsPtr<const std::uint32_t> ptr, unsigned index)
{
    return __builtin_bit_cast(__half2, ptr[index]);
}

/** @brief Store 32-bit packed __half2 to AS3 LDS via native ds_write_b32. */
__device__ __forceinline__ void ldsStoreHalf2(LdsPtr<std::uint32_t> ptr, unsigned index, __half2 v)
{
    ptr[index] = __builtin_bit_cast(std::uint32_t, v);
}

/**
 * @brief 16-byte-aligned, 0%-bank-conflict 48-byte AS3 LDS Q8 activation block.
 *
 * Stride = 12 dwords: across 8 concurrent 5-block Gate/Up partitions,
 * (part * 5 * 12) % 32 visits {0, 28, 24, 20, 16, 12, 8, 4} — a bijection of
 * all 8 four-bank 128-bit LDS groups — while packing {scale, sum} at offset +32
 * for a single ds_read_b64 and removing two live LDS base pointers across all phases.
 */
struct alignas(16) FastQ8Block48 {
    std::int8_t codes[32];  ///< 32 INT8 activation codes (2x ds_read_b128).
    float scale;            ///< Positive finite FP16-rounded activation scale (+32).
    std::int32_t sum;       ///< Exact integer sum of the 32 quantized codes (+36).
    std::uint32_t pad[2];   ///< Padding to 48 B (12 dwords) for bank-conflict bijection.
};
static_assert(sizeof(FastQ8Block48) == 48u && alignof(FastQ8Block48) == 16u &&
              offsetof(FastQ8Block48, scale) == 32u && offsetof(FastQ8Block48, sum) == 36u);

/** @brief Fast 16-bit fixed-point division for small divisors (d <= 64, n < 65536). */
struct FastDiv16 {
    unsigned d;
    unsigned m;

    __device__ __forceinline__ static FastDiv16 make(unsigned divisor)
    {
        return {divisor, (divisor <= 1u) ? 65536u : ((65536u + divisor - 1u) / divisor)};
    }

    __device__ __forceinline__ unsigned div(unsigned n) const
    {
        return (d <= 1u) ? n : ((n * m) >> 16);
    }

    __device__ __forceinline__ void divmod(unsigned n, unsigned& q, unsigned& r) const
    {
        q = div(n);
        r = n - q * d;
    }
};

/** @brief Exact 32-bit unsigned division/remainder using a precomputed __umulhi reciprocal. */
struct FastDiv32 {
    unsigned d;
    unsigned magic;

    __device__ __forceinline__ static FastDiv32 make(unsigned divisor)
    {
        FastDiv32 fd;
        fd.d = divisor;
        fd.magic = (divisor <= 1u) ? 0xFFFFFFFFu : (0xFFFFFFFFu / divisor);
        return fd;
    }

    __device__ __forceinline__ unsigned div(unsigned n) const
    {
        if (d <= 1u) return n;
        unsigned q = __umulhi(n, magic);
        if (n - q * d >= d) ++q;
        return q;
    }

    __device__ __forceinline__ void divmod(unsigned n, unsigned& q, unsigned& r) const
    {
        if (d <= 1u) { q = n; r = 0u; return; }
        q = __umulhi(n, magic);
        r = n - q * d;
        if (r >= d) { ++q; r -= d; }
    }
};

/** @brief Bank-conflict-free AS3 LDS index for packed scale|min words in 64-row Gate/Up tiles. */
__device__ __forceinline__ constexpr unsigned fastMetaPanelIndex(unsigned row, unsigned block)
{
    return (block >> 4) * 1024u + (row >> 2) * 64u + (((block & 15u) ^ (row >> 3)) << 2) + (row & 3u);
}

/** @brief Recover wave-uniform scalar, float, or 64-bit address via SGPR readfirstlane. */
template<class T>
__device__ __forceinline__ T waveUniform(T value)
{
    if constexpr (std::is_pointer_v<T>)
        return reinterpret_cast<T>(waveUniformAddress(reinterpret_cast<std::uintptr_t>(value)));
    else if constexpr (std::is_same_v<T, float>)
        return __builtin_bit_cast(float, static_cast<unsigned>(__builtin_amdgcn_readfirstlane(__builtin_bit_cast(unsigned, value))));
    else
        return static_cast<T>(__builtin_amdgcn_readfirstlane(static_cast<unsigned>(value)));
}

/** @brief Materialize exact physical wave64 lane without extending prior lifetimes. */
__device__ __forceinline__ unsigned lane64()
{
#if defined(__HIP_DEVICE_COMPILE__)
    unsigned lane;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\t"
                 "v_mbcnt_hi_u32_b32 %0, -1, %0" : "=&v"(lane));
    return lane;
#else
    return static_cast<unsigned>(threadIdx.x) & 63u;
#endif
}

/** @brief Bit-exact absolute wave64 lane transfer. */
__device__ __forceinline__ float waveShuffleAbs(float value, unsigned source)
{
    const auto bits = __builtin_bit_cast(std::int32_t, value);
#if __has_builtin(__builtin_amdgcn_wave_shuffle)
    const auto moved = __builtin_amdgcn_wave_shuffle(bits, static_cast<int>(source));
#else
    const auto moved = __builtin_amdgcn_ds_bpermute(static_cast<int>(source << 2), bits);
#endif
    return __builtin_bit_cast(float, moved);
}

/** @brief Branch-free 4-bank ascending fold for P=16 + tiny unlikely loop for P!=16 (L1I-compact). */
__device__ __forceinline__ float fastFoldFourColumns(float partial, unsigned parts, unsigned lane)
{
    const unsigned u_parts = waveUniform(parts);
    if (__builtin_expect(u_parts == 16u, 1)) {
        float acc = 0.0f;
        acc = rocm_native_quantised_accumulate_rn(acc, partial);
        acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<4>(partial));
        acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<8>(partial));
        acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<12>(partial));
        {
            unsigned cur = lane;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(cur) : "v"(acc));
#endif
            const float b1 = waveShuffleAbs(partial, (cur + 16u) & 63u);
            acc = rocm_native_quantised_accumulate_rn(acc, b1);
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<4>(b1));
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<8>(b1));
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<12>(b1));
        }
        {
            unsigned cur = lane;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(cur) : "v"(acc));
#endif
            const float b2 = waveShuffleAbs(partial, (cur + 32u) & 63u);
            acc = rocm_native_quantised_accumulate_rn(acc, b2);
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<4>(b2));
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<8>(b2));
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<12>(b2));
        }
        {
            unsigned cur = lane;
#if defined(__HIP_DEVICE_COMPILE__)
            asm volatile("" : "+v"(cur) : "v"(acc));
#endif
            const float b3 = waveShuffleAbs(partial, (cur + 48u) & 63u);
            acc = rocm_native_quantised_accumulate_rn(acc, b3);
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<4>(b3));
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<8>(b3));
            acc = rocm_native_quantised_accumulate_rn(acc, moe_wave_contract::rowShiftNativeBits<12>(b3));
        }
        return acc;
    }
    if (u_parts == 1u) return waveShuffleAbs(partial, lane & 3u);
    float acc = 0.0f;
    const unsigned col = lane & 3u;
#pragma unroll 1
    for (unsigned p = 0u; p < u_parts; ++p)
        acc = rocm_native_quantised_accumulate_rn(acc, waveShuffleAbs(partial, (p << 2) + col));
    return acc;
}

/** @brief Fold 1..16 ascending K-partitions from strided lanes for odd-row tails. */
__device__ __forceinline__ float fastFoldStrided(float partial, unsigned parts, unsigned col, unsigned stride)
{
    const unsigned u_parts = waveUniform(parts);
    if (u_parts == 1u) return waveShuffleAbs(partial, col);
    float acc = 0.0f;
#pragma unroll 1
    for (unsigned p = 0u; p < u_parts; ++p)
        acc = rocm_native_quantised_accumulate_rn(acc, waveShuffleAbs(partial, stride * p + col));
    return acc;
}

/** @brief Exact AS1 global load for immutable weight/activation bytes. */
template<class T>
__device__ __forceinline__ T globalWeight(const void* pointer)
{
    const auto* source = reinterpret_cast<const unsigned char __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(pointer));
    T value;
    __builtin_memcpy(&value, source, sizeof(T));
    return value;
}

/** @brief Single-instruction unaligned AS1 32-bit load (avoids 3-byte code-plane scalarization). */
__device__ __forceinline__ std::uint32_t globalWeightUnalignedU32(const void* pointer)
{
#if defined(__HIP_DEVICE_COMPILE__)
    using u32_u = std::uint32_t __attribute__((aligned(1)));
    return *reinterpret_cast<const u32_u __attribute__((address_space(1)))*>(
        reinterpret_cast<std::uintptr_t>(pointer));
#else
    std::uint32_t value = 0u;
    std::memcpy(&value, pointer, sizeof(value));
    return value;
#endif
}

/**
 * @brief Branchless 0-ULP FP16-rounded Q4_K/Q5_K superblock decode directly to FP32.
 *
 * Matches `__half2float(decodeSuperblockMetadata<5|7>(code, sb_word).{primary,secondary})`
 * bit-for-bit for all finite/infinite scales (including `-0.0h -> +0.0f` via `__fadd_rn(..., 0.0f)`)
 * in 8 branchless VALU instructions without LLVM's NaN EXEC-mask diamond (0 extra VGPRs).
 */
__device__ __forceinline__ void decodeCodedQ4K5KToFloat(
    std::uint32_t code12, std::uint32_t sb_word, float& sc_f, float& mn_f)
{
    const float d = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sb_word >> 16)));
    const float raw_sc = d * static_cast<float>(code12 & 63u);
    const float raw_mn = (-dmin) * static_cast<float>((code12 >> 6) & 63u);
    sc_f = __fadd_rn(__half2float(__float2half_rn(raw_sc)), 0.0f);
    mn_f = __fadd_rn(__half2float(__float2half_rn(raw_mn)), 0.0f);
}

/** @brief Single-RMW weighted scalar resident grid barrier across arbitrary gridDim.x <= 65536. */
struct FastWeightedGridBarrier {
    static constexpr unsigned kStride = 65536u;
    static constexpr unsigned kMask = kStride - 1u;
    std::uint32_t* words;

    /** @brief Validate words and gridDim.x ONCE at kernel entry (eliminates 10 s_trap CFG diamonds). */
    __device__ __forceinline__ void validateEntry() const
    {
        if (__builtin_expect(!words || gridDim.x == 0u || gridDim.x > kStride, 0))
            __builtin_trap();
    }

    template<unsigned Phase>
    __device__ __forceinline__ void syncEx(bool drain_vm) const
    {
        static_assert(Phase < 5u);
        constexpr unsigned kWord = (Phase < 3u)
            ? (2u * Phase)
            : (FullNativeHCFFNBarrierLayout::suffix_word_offset + 2u * (Phase - 3u));
        std::uint32_t* counter = words + kWord;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        // gfx906 L1 vector cache is write-through to L2; s_waitcnt vmcnt(0) drains
        // stores to L2 before the barrier (omitted when a CTA only issued read-only prefetches),
        // and one wave-0 buffer_wbinvl1_vol invalidates CU L1 on exit.
        if (drain_vm) asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        else          asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (__builtin_amdgcn_readfirstlane(threadIdx.x) < 64u) {
            const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
            const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
            const unsigned inc = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            unsigned old = inc;
            asm volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                         : "+&s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            while (true) {
                unsigned cur = 0u;
                asm volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "=&s"(cur) : "s"(counter) : "memory");
                if ((cur & ~kMask) != before) break;
                __builtin_amdgcn_s_sleep(1);
            }
            asm volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
#else
        (void)drain_vm;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0u) {
            const unsigned members = gridDim.x;
            const unsigned inc = (blockIdx.x == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = __hip_atomic_fetch_add(counter, inc, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
                __builtin_amdgcn_s_sleep(1);
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        }
        __syncthreads();
#endif
    }

    template<unsigned Phase>
    __device__ __forceinline__ void sync() const { syncEx<Phase>(true); }
};

/** @brief Phase-local kernarg field loaders for arg 0 (NativeLayoutRouterFFNArgs). */
#define LLAMINAR_FAST_ROUTER_FIELD(Field) \
    phaseKernargField<NativeLayoutRouterFFNArgs, decltype(NativeLayoutRouterFFNArgs::Field), \
        offsetof(NativeLayoutRouterFFNArgs, Field)>()

#define LLAMINAR_FAST_FFN_FIELD(Field) \
    phaseKernargField<NativeLayoutRouterFFNArgs, decltype(ResidentMoEFFNArgs::Field), \
        offsetof(NativeLayoutRouterFFNArgs, ffn) + offsetof(ResidentMoEFFNArgs, Field)>()

#define LLAMINAR_FAST_SUFFIX_POLICY_MAX(Field) \
    phaseKernargField<NativeLayoutRouterFFNArgs, unsigned, \
        offsetof(NativeLayoutRouterFFNArgs, ffn) + offsetof(ResidentMoEFFNArgs, Field) + \
        offsetof(ResidentMoEPartitionPolicy, maximum)>()

#define LLAMINAR_FAST_SUFFIX_MASK(Field) \
    phaseKernargField<NativeLayoutRouterFFNArgs, std::uint32_t, \
        offsetof(NativeLayoutRouterFFNArgs, ffn) + offsetof(ResidentMoEFFNArgs, execution) + \
        offsetof(ResidentMoEFFNExecutionMasks, Field)>()

/** @brief Compact phase-local projection metadata held in wave-uniform SGPRs or static LDS. */
struct FastPhaseProjection {
    const std::uint8_t* payload;
    const std::uint16_t* scales;
    const std::uint16_t* mins;
    const std::uint32_t* emins;
    unsigned parts;
    unsigned partition_blocks;
    std::uint8_t codebook;
    std::uint8_t metadata_layout;
    bool ready;
};
static_assert(sizeof(FastPhaseProjection) == 48u, "FastPhaseProjection host/device layout must match");

/** @brief Validated immutable execution-bank & histogram pointers acquired ONCE per invocation. */
struct FastValidatedRuntimeBank {
    DeviceMoELayerRuntimeView* runtime;
    const DeviceMoEExpertDescriptorView* experts;
    const std::uint8_t* local_compute_mask;
    std::uint64_t* hist_selected;
    std::uint64_t* hist_local;
    unsigned expert_count;
    int participant_id;
};

/** @brief 2-cycle GFX906 `v_mul_u32_u24` high-bit spread for Q5_K / Q5_0 (0-ULP bit-exact vs 4-cycle v_mul_lo_u32). */
__device__ __forceinline__ std::uint32_t fastQ5HighBitsToPackedBytes(std::uint32_t nibble4) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    std::uint32_t spread;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(spread) : "s"(0x00204081u), "v"(nibble4));
    return (spread << 4) & 0x10101010u;
#else
    return native_quantised::q5HighBitsToPackedBytes(nibble4);
#endif
}

/** @brief Publish a validated projection record via 1x s_load_dwordx8 + 2x s_load_dword on __GFX9__. */
__device__ __forceinline__ FastPhaseProjection makeFastProjectionDesc(
    const DeviceNativeQuantisedMatrixDesc* desc,
    unsigned policy_parts,
    std::uint32_t execution_mask,
    unsigned reduction)
{
    FastPhaseProjection r{};
    r.parts = 1u;
    r.partition_blocks = reduction >> 5;
    const auto* udesc = waveUniform(desc);
    if (!udesc) return r;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    static_assert(offsetof(DeviceNativeQuantisedMatrixDesc, payload) == 0 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, scales) == 8 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, mins) == 16 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, emins) == 24 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, codebook_id) == 44 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, metadata_layout) == 51 &&
                  sizeof(DeviceNativeQuantisedMatrixDesc) >= 52);
    using ScalarWords8 = unsigned __attribute__((ext_vector_type(8)));
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(udesc);
    ScalarWords8 ptr_words;
    unsigned cb_word = 0u, lay_word = 0u;
    asm volatile("s_load_dwordx8 %0, %3, 0\n\t"
                 "s_load_dword %1, %3, 44\n\t"
                 "s_load_dword %2, %3, 48\n\t"
                 "s_waitcnt lgkmcnt(0)"
                 : "=&s"(ptr_words), "=&s"(cb_word), "=&s"(lay_word)
                 : "s"(addr)
                 : "memory");
    const auto* pay = reinterpret_cast<const std::uint8_t*>(
        std::uint64_t(ptr_words[0]) | (std::uint64_t(ptr_words[1]) << 32));
    const auto* sc = reinterpret_cast<const std::uint16_t*>(
        std::uint64_t(ptr_words[2]) | (std::uint64_t(ptr_words[3]) << 32));
    if (__builtin_expect(!pay || !sc, 0)) return r;
    const std::uint8_t cb = static_cast<std::uint8_t>(cb_word & 0xFFu);
    if (__builtin_expect(!residentMoEFFNDecoderAllows(execution_mask, cb), 0))
        __builtin_trap();
    r.parts = policy_parts;
    r.partition_blocks = ((reduction >> 5) + policy_parts - 1u) / policy_parts;
    r.payload = pay;
    r.scales = sc;
    r.mins = reinterpret_cast<const std::uint16_t*>(
        std::uint64_t(ptr_words[4]) | (std::uint64_t(ptr_words[5]) << 32));
    r.emins = reinterpret_cast<const std::uint32_t*>(
        std::uint64_t(ptr_words[6]) | (std::uint64_t(ptr_words[7]) << 32));
    r.codebook = cb;
    r.metadata_layout = static_cast<std::uint8_t>(lay_word >> 24);
    r.ready = true;
    return r;
#else
    const auto& d = *udesc;
    if (!d.payload || !d.scales) return r;
    if (!residentMoEFFNDecoderAllows(execution_mask, d.codebook_id))
        __builtin_trap();
    r.parts = policy_parts;
    r.partition_blocks = ((reduction >> 5) + policy_parts - 1u) / policy_parts;
    r.payload = d.payload;
    r.scales = static_cast<const std::uint16_t*>(d.scales);
    r.mins = static_cast<const std::uint16_t*>(d.mins);
    r.emins = static_cast<const std::uint32_t*>(d.emins);
    r.codebook = d.codebook_id;
    r.metadata_layout = d.metadata_layout;
    r.ready = true;
    return r;
#endif
}

/** @brief Sentinel codebook selecting runtime all-codebook dispatch for arbitrary mixed GGUF quants. */
constexpr std::uint8_t kFastDynamicCodebook = 0xFFu;

/** @brief Single-flight scalar load of local_mask + proj_set + weight_format + gate/up descriptors on __GFX9__. */
struct FastGateUpDescPair {
    FastPhaseProjection gate;
    FastPhaseProjection up;
    bool local_native;
};

template<std::uint8_t GateCB, bool AllowExpanded, std::uint8_t UpCB = GateCB>
__device__ __forceinline__ FastGateUpDescPair makeFastGateUpDescPair(
    const DeviceMoEExpertDescriptorView* experts_table,
    const std::uint8_t* local_mask,
    unsigned expert,
    unsigned policy_parts,
    std::uint32_t execution_mask,
    unsigned reduction)
{
    constexpr bool kDynamic = (GateCB == kFastDynamicCodebook || UpCB == kFastDynamicCodebook);
    using TraitsG = rocm_q8_residual::NativeDecoder::CodebookTraits<kDynamic ? 19u : GateCB>;
    using TraitsU = rocm_q8_residual::NativeDecoder::CodebookTraits<kDynamic ? 19u : UpCB>;
    constexpr bool kNeedMins =
        kDynamic || TraitsG::requires_secondary_metadata || TraitsU::requires_secondary_metadata ||
        nativeQuantisedSuperblockCodable(kDynamic ? 19u : GateCB) ||
        nativeQuantisedSuperblockCodable(kDynamic ? 19u : UpCB);
    constexpr bool kNeedEmins = kDynamic || (GateCB == 10u) || (UpCB == 10u);
    FastGateUpDescPair out{};
    out.gate.parts = 1u;
    out.gate.partition_blocks = reduction >> 5;
    out.up.parts = 1u;
    out.up.partition_blocks = reduction >> 5;
    const unsigned u_exp = waveUniform(expert);
    const auto* row = waveUniform(experts_table) + u_exp;
    const auto* mask_base = waveUniform(local_mask);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    static_assert(offsetof(DeviceMoEExpertDescriptorView, gate) == 0 &&
                  offsetof(DeviceMoEExpertDescriptorView, up) == 56 &&
                  offsetof(DeviceMoEExpertDescriptorView, weight_format) == 232 &&
                  offsetof(DeviceMoEExpertDescriptorView, projection_set) == 236 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, payload) == 0 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, scales) == 8 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, mins) == 16 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, emins) == 24 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, codebook_id) == 44 &&
                  offsetof(DeviceNativeQuantisedMatrixDesc, metadata_layout) == 51);
    using ScalarWords4 = unsigned __attribute__((ext_vector_type(4)));
    using ScalarWords2 = unsigned __attribute__((ext_vector_type(2)));
    const std::uint64_t row_addr = reinterpret_cast<std::uint64_t>(row);
    const std::uint64_t mask_word_addr = reinterpret_cast<std::uint64_t>(mask_base + (u_exp & ~3u));
    ScalarWords4 g_ps, u_ps;
    ScalarWords2 g_m{}, u_m{}, g_em{}, u_em{}, meta_words;
    unsigned g_cb_word = 0u, u_cb_word = 0u, g_lay_word = 0u, u_lay_word = 0u, mask_word = 0u;
    if constexpr (kNeedEmins) {
        asm volatile("s_load_dword %11, %13, 0\n\t"
                     "s_load_dwordx2 %10, %12, 232\n\t"
                     "s_load_dwordx4 %0, %12, 0\n\t"
                     "s_load_dwordx2 %2, %12, 16\n\t"
                     "s_load_dwordx2 %4, %12, 24\n\t"
                     "s_load_dword %6, %12, 44\n\t"
                     "s_load_dword %8, %12, 48\n\t"
                     "s_load_dwordx4 %1, %12, 56\n\t"
                     "s_load_dwordx2 %3, %12, 72\n\t"
                     "s_load_dwordx2 %5, %12, 80\n\t"
                     "s_load_dword %7, %12, 100\n\t"
                     "s_load_dword %9, %12, 104\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&s"(g_ps), "=&s"(u_ps), "=&s"(g_m), "=&s"(u_m), "=&s"(g_em), "=&s"(u_em),
                       "=&s"(g_cb_word), "=&s"(u_cb_word), "=&s"(g_lay_word), "=&s"(u_lay_word),
                       "=&s"(meta_words), "=&s"(mask_word)
                     : "s"(row_addr), "s"(mask_word_addr)
                     : "memory");
    } else if constexpr (kNeedMins) {
        asm volatile("s_load_dword %9, %11, 0\n\t"
                     "s_load_dwordx2 %8, %10, 232\n\t"
                     "s_load_dwordx4 %0, %10, 0\n\t"
                     "s_load_dwordx2 %2, %10, 16\n\t"
                     "s_load_dword %4, %10, 44\n\t"
                     "s_load_dword %6, %10, 48\n\t"
                     "s_load_dwordx4 %1, %10, 56\n\t"
                     "s_load_dwordx2 %3, %10, 72\n\t"
                     "s_load_dword %5, %10, 100\n\t"
                     "s_load_dword %7, %10, 104\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&s"(g_ps), "=&s"(u_ps), "=&s"(g_m), "=&s"(u_m),
                       "=&s"(g_cb_word), "=&s"(u_cb_word), "=&s"(g_lay_word), "=&s"(u_lay_word),
                       "=&s"(meta_words), "=&s"(mask_word)
                     : "s"(row_addr), "s"(mask_word_addr)
                     : "memory");
    } else {
        asm volatile("s_load_dword %7, %9, 0\n\t"
                     "s_load_dwordx2 %6, %8, 232\n\t"
                     "s_load_dwordx4 %0, %8, 0\n\t"
                     "s_load_dword %2, %8, 44\n\t"
                     "s_load_dword %4, %8, 48\n\t"
                     "s_load_dwordx4 %1, %8, 56\n\t"
                     "s_load_dword %3, %8, 100\n\t"
                     "s_load_dword %5, %8, 104\n\t"
                     "s_waitcnt lgkmcnt(0)"
                     : "=&s"(g_ps), "=&s"(u_ps),
                       "=&s"(g_cb_word), "=&s"(u_cb_word), "=&s"(g_lay_word), "=&s"(u_lay_word),
                       "=&s"(meta_words), "=&s"(mask_word)
                     : "s"(row_addr), "s"(mask_word_addr)
                     : "memory");
    }
    const std::uint8_t is_local = static_cast<std::uint8_t>((mask_word >> ((u_exp & 3u) * 8u)) & 0xFFu);
    if (is_local == 0u) return out;
    const unsigned wt_fmt = meta_words[0] & 0xFFFFu;
    const unsigned proj_set = meta_words[1];
    if (__builtin_expect(proj_set != static_cast<unsigned>(DeviceMoEProjectionSet::IntermediateShard), 0))
        __builtin_trap();
    if (__builtin_expect(wt_fmt != static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised), 0))
        return out;
    out.local_native = true;
    const auto decode_one = [&](const ScalarWords4& ps, const ScalarWords2& mn, const ScalarWords2& em,
                                unsigned cb_word, unsigned lay_word, FastPhaseProjection& r) {
        const auto* pay = reinterpret_cast<const std::uint8_t*>(
            std::uint64_t(ps[0]) | (std::uint64_t(ps[1]) << 32));
        const auto* sc = reinterpret_cast<const std::uint16_t*>(
            std::uint64_t(ps[2]) | (std::uint64_t(ps[3]) << 32));
        if (__builtin_expect(!pay || !sc, 0)) return;
        const std::uint8_t cb = static_cast<std::uint8_t>(cb_word & 0xFFu);
        if (__builtin_expect(!residentMoEFFNDecoderAllows(execution_mask, cb), 0))
            __builtin_trap();
        r.parts = policy_parts;
        r.partition_blocks = ((reduction >> 5) + policy_parts - 1u) / policy_parts;
        r.payload = pay;
        r.scales = sc;
        if constexpr (kNeedMins)
            r.mins = reinterpret_cast<const std::uint16_t*>(std::uint64_t(mn[0]) | (std::uint64_t(mn[1]) << 32));
        if constexpr (kNeedEmins)
            r.emins = reinterpret_cast<const std::uint32_t*>(std::uint64_t(em[0]) | (std::uint64_t(em[1]) << 32));
        r.codebook = cb;
        r.metadata_layout = static_cast<std::uint8_t>(lay_word >> 24);
        r.ready = true;
    };
    decode_one(g_ps, g_m, g_em, g_cb_word, g_lay_word, out.gate);
    decode_one(u_ps, u_m, u_em, u_cb_word, u_lay_word, out.up);
    return out;
#else
    if (globalWeight<std::uint8_t>(mask_base + u_exp) == 0u) return out;
    const auto* row_g = asGlobal(row);
    if (static_cast<unsigned>(row_g->projection_set) != static_cast<unsigned>(DeviceMoEProjectionSet::IntermediateShard))
        __builtin_trap();
    if (static_cast<unsigned>(row_g->weight_format) != static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised))
        return out;
    out.local_native = true;
    out.gate = makeFastProjectionDesc(&row->gate, policy_parts, execution_mask, reduction);
    out.up = makeFastProjectionDesc(&row->up, policy_parts, execution_mask, reduction);
    return out;
#endif
}

/** @brief Store FastPhaseProjection fieldwise into AS3 LDS without generic assignment. */
__device__ __forceinline__ void ldsStoreProj(LdsPtr<FastPhaseProjection> dst, const FastPhaseProjection& src)
{
    dst->payload = src.payload;
    dst->scales = src.scales;
    dst->mins = src.mins;
    dst->emins = src.emins;
    dst->parts = src.parts;
    dst->partition_blocks = src.partition_blocks;
    dst->codebook = src.codebook;
    dst->metadata_layout = src.metadata_layout;
    dst->ready = src.ready;
}

/** @brief Trivially-constructible LDS copy of IQ table pointers (keeps union FastFullNativeHCFFNShared trivial). */
struct FastIQTablesLds {
    const std::uint32_t* iq3s;
    const std::uint32_t* iq3xxs;
    const std::uint64_t* iq2s;
    const std::uint64_t* iq2xs;
    const std::uint64_t* iq2xxs;
    const std::uint64_t* iq1s;
};

/** @brief Static LDS for fast suffix phases (fits strictly inside FullNativeHCFFNPrefixScratch). */
struct FastFFNSuffixScratch {
    router_native::RouterSelectionShared selection;
    float route_weights[router_native::kDeviceMoEMaxTopK];
    int route_experts[router_native::kDeviceMoEMaxTopK];
    float shared_gate_value;
    FastValidatedRuntimeBank bank;
    FastIQTablesLds iq_tables;
    float split_gate[32];
    float split_up[32];
};

/** @brief Phase-exclusive static LDS union; strictly <= 3456 B (FullNativeHCFFNShared). */
union FastFullNativeHCFFNShared {
    FullNativeHCFFNPrefixScratch hc;
    FastFFNSuffixScratch ffn;
};
static_assert(sizeof(FastFullNativeHCFFNShared) <= 3456u,
              "FastFullNativeHCFFNShared must not exceed canonical FullNativeHCFFNShared capacity");

/**
 * @brief Wave-uniform scalar K-cache runtime-bank + histogram acquisition (zero printf, zero FLAT).
 *
 * Called by wave 15 (overlapped with hidden quantization on waves 0..9) or wave 0 on inactive rows.
 * Uses scalar uniform reads (L1K) so all 60 CTAs share the immutable runtime metadata without VMEM contention.
 */
__device__ __forceinline__ void fastAcquireValidatedBank(
    LdsPtr<FastValidatedRuntimeBank> dst,
    DeviceMoELayerRuntimeView* runtime,
    unsigned expected_experts,
    unsigned expected_top_k,
    bool live,
    const DeviceMoEIntermediateShardBinding& expected_shard,
    unsigned lane)
{
    auto* u_rt = waveUniform(runtime);
    if (!u_rt) __builtin_trap();
    const auto* rt = asGlobal(u_rt);
    const std::uint32_t active_bank = waveUniform(rt->active_bank);
    const std::uint32_t active_epoch = waveUniform(rt->active_epoch);
    const std::uint32_t rt_experts = waveUniform(rt->expert_count);
    const std::uint32_t rt_topk = waveUniform(rt->top_k);
    const auto shard = rt->intermediate_shard;
    const std::uint32_t llep_transient = waveUniform(rt->current_batch_llep_transient_bank_active);
    const std::int32_t* route_parts = waveUniform(rt->route_participant_ids);
    const std::uint32_t participant_id = waveUniform(rt->participant_id);
    const auto* ticket = waveUniform(rt->overlay_epoch_ticket);
    const auto* overlay_banks = waveUniform(rt->overlay_placement_banks);
    auto* hist_banks = waveUniform(rt->runtime_histogram_banks);
    const std::uint32_t* hist_active = waveUniform(rt->runtime_histogram_active_bank);

    const bool invalid = (active_epoch == 0u) |
                         (rt_experts != expected_experts) |
                         (rt_topk != expected_top_k) |
                         (!shard.enabled()) |
                         (llep_transient != 0u) |
                         (live && !shard.sameIdentity(expected_shard)) |
                         (route_parts == nullptr);
    if (__builtin_expect(invalid, 0)) __builtin_trap();

    std::uint32_t bank_idx = active_bank;
    const DeviceMoEPlacementBankView* banks_ptr = overlay_banks ? overlay_banks : u_rt->banks;
    std::uint64_t expected_bank_epoch = 0u;
    bool bank_invalid = false;
    if (ticket) {
        const auto* gt = asGlobal(ticket);
        const std::uint64_t t_epoch = gt->epoch;
        const std::uint64_t t_selector = gt->selector;
        const std::uint32_t t_bank = static_cast<std::uint32_t>(t_selector & 1u);
        const std::uint64_t t_gen = t_selector >> 1u;
        bank_invalid |= (t_epoch == 0u) | (t_gen == 0u) | (t_bank > 1u) | (banks_ptr == nullptr);
        bank_idx = t_bank;
        expected_bank_epoch = t_epoch;
    } else {
        bank_invalid |= (bank_idx > 1u);
    }
    if (__builtin_expect(bank_invalid, 0)) __builtin_trap();
    const auto* bank_g = asGlobal(banks_ptr + bank_idx);
    const std::uint32_t bank_epoch = waveUniform(bank_g->epoch);
    const std::uint32_t bank_experts = waveUniform(bank_g->expert_count);
    bool tail_invalid = (bank_experts != expected_experts) |
                        (expected_bank_epoch != 0u && std::uint64_t(bank_epoch) != expected_bank_epoch);

    std::uint64_t* h_sel = u_rt->decode_histogram;
    std::uint64_t* h_loc = u_rt->decode_local_histogram;
    if (hist_banks || hist_active) {
        if (__builtin_expect(!hist_banks || !hist_active, 0)) __builtin_trap();
        const std::uint32_t state = waveUniform(*asGlobal(hist_active));
        tail_invalid |= !llaminar2::moe_runtime_abi::validHistogramWriterState(state);
        if (!tail_invalid) {
            if ((state & llaminar2::moe_runtime_abi::kHistogramWriterQuarantineBit) != 0u) {
                h_sel = nullptr;
                h_loc = nullptr;
            } else {
                auto& writer = asGlobal(hist_banks)[state & llaminar2::moe_runtime_abi::kHistogramWriterBankMask];
                h_sel = waveUniform(writer.selected[0]);
                h_loc = waveUniform(writer.local[0]);
            }
        }
    }
    if (__builtin_expect(tail_invalid, 0)) __builtin_trap();
    if (lane == 0u) {
        dst->runtime = u_rt;
        dst->experts = banks_ptr[bank_idx].experts;
        dst->local_compute_mask = banks_ptr[bank_idx].local_compute_mask;
        dst->hist_selected = h_sel;
        dst->hist_local = h_loc;
        dst->expert_count = bank_experts;
        dst->participant_id = static_cast<int>(participant_id);
    }
}

/**
 * @brief Ultra-lean CTA-0 single-slot IntermediateShardLocal route + histogram publisher (zero FLAT).
 */
__device__ __forceinline__ void fastPublishLiveRouteSlot(
    LdsPtr<const FastValidatedRuntimeBank> bank,
    int slot,
    LdsPtr<const int> selected_ids,
    LdsPtr<const float> selected_weights,
    unsigned num_experts,
    float* legacy_indices,
    float* legacy_weights,
    bool write_legacy_outputs,
    bool observe_histogram = true)
{
    auto* runtime = asGlobal(bank->runtime);
    const int expert_id = selected_ids[slot];
    const float weight = selected_weights[slot];
    bool local_compute = false;
    int participant = -1;
    if (expert_id != -1) {
        if (__builtin_expect(expert_id < 0 || static_cast<unsigned>(expert_id) >= num_experts, 0))
            __builtin_trap();
        if (globalWeight<std::uint8_t>(bank->local_compute_mask + expert_id) != 0u) {
            local_compute = true;
            participant = bank->participant_id;
        }
    }
    asGlobal(runtime->topk_expert_ids)[slot] = local_compute ? expert_id : -1;
    asGlobal(runtime->topk_weights)[slot] = local_compute ? weight : 0.0f;
    asGlobal(runtime->route_participant_ids)[slot] = participant;
    if (write_legacy_outputs && legacy_indices && legacy_weights) {
        asGlobal(legacy_indices)[slot] = static_cast<float>(expert_id);
        asGlobal(legacy_weights)[slot] = weight;
    }
    std::uint64_t* hist_sel = observe_histogram ? bank->hist_selected : nullptr;
    if (hist_sel && expert_id >= 0) {
        __hip_atomic_fetch_add(
            asGlobal(reinterpret_cast<unsigned long long*>(hist_sel + expert_id)),
            1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (local_compute) {
            std::uint64_t* hist_loc = bank->hist_local;
            if (hist_loc)
                __hip_atomic_fetch_add(
                    asGlobal(reinterpret_cast<unsigned long long*>(hist_loc + expert_id)),
                    1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/** @brief Word-packed block operand holding raw payload + metadata words for codebook CB. */
template<bool HasEmin> struct FastBlockEmin {};
template<> struct FastBlockEmin<true> { std::uint32_t extended; };

template<std::uint8_t CB>
struct FastBlockOperand : FastBlockEmin<CB == 10u> {
    using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
    static constexpr unsigned kWordCount = (static_cast<unsigned>(Traits::payload_bytes) + 3u) / 4u;
    std::uint32_t words[kWordCount];
    std::uint32_t scale_pair;
    __device__ __forceinline__ std::uint16_t primary() const { return static_cast<std::uint16_t>(scale_pair); }
    __device__ __forceinline__ std::uint16_t secondary() const { return static_cast<std::uint16_t>(scale_pair >> 16); }
};

/**
 * @brief Fused single-flight Gate + Up scale/min metadata panel preload into swizzled AS3 LDS.
 *
 * Issues all four global_load_dwordx4 packets (Gate scales, Gate mins, Up scales, Up mins)
 * concurrently before any vmcnt(0) wait, reducing panel preload latency from 4 round-trips to 1.
 */
template<std::uint8_t CB>
__device__ __forceinline__ void fastPublishMetaPanelPair(
    const std::uint16_t* g_scales,
    const std::uint16_t* g_mins,
    std::uint8_t g_layout,
    const std::uint16_t* u_scales,
    const std::uint16_t* u_mins,
    std::uint8_t u_layout,
    unsigned N,
    unsigned first_row,
    unsigned rows,
    unsigned tid,
    unsigned panel_blocks,
    LdsPtr<std::uint32_t> g_panel,
    LdsPtr<std::uint32_t> u_panel)
{
    if (rows == 0u) return;
    using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
    constexpr bool HasSecondary = Traits::requires_secondary_metadata;
    if (waveUniform(g_layout != 0u || u_layout != 0u || nativeQuantisedScalePlaneBytes(CB) == 1u)) {
        const unsigned total_elems = panel_blocks * rows;
        if (tid >= total_elems) return;
        const auto g_planes = rocm_native_metadata::planesFromLayout(g_scales, g_mins, nullptr, g_layout);
        const auto u_planes = rocm_native_metadata::planesFromLayout(u_scales, u_mins, nullptr, u_layout);
        const FastDiv32 row_div = FastDiv32::make(rows);
#pragma unroll 1
        for (unsigned task = tid; task < total_elems; task += 1024u) {
            unsigned block = 0u, row = 0u;
            row_div.divmod(task, block, row);
            const unsigned col = first_row + row;
            const auto gm = rocm_native_metadata::blockMetadata<CB>(g_planes, block, col, N);
            const auto um = rocm_native_metadata::blockMetadata<CB>(u_planes, block, col, N);
            const unsigned idx = fastMetaPanelIndex(row, block);
            g_panel[idx] = std::uint32_t(gm.primary) | (std::uint32_t(gm.secondary) << 16);
            u_panel[idx] = std::uint32_t(um.primary) | (std::uint32_t(um.secondary) << 16);
        }
        return;
    }
    constexpr unsigned kPacket = 8u;
    const unsigned packets = (rows + kPacket - 1u) >> 3;
    const unsigned total = panel_blocks * packets;
    if (tid >= total) return;
    // Exact zero-division 16-bit reciprocal for packets in [1..8] (rows <= 64).
    const unsigned m16 = (packets == 1u) ? 65536u : (packets == 2u) ? 32768u : (packets == 3u) ? 21846u
                       : (packets == 4u) ? 16384u : (packets == 5u) ? 13108u : (packets == 6u) ? 10923u
                       : (packets == 7u) ? 9363u  : 8192u;
    auto g_panel4 = asLds<RawInt4>(g_panel);
    auto u_panel4 = asLds<RawInt4>(u_panel);
#pragma unroll 1
    for (unsigned task = tid; task < total; task += 1024u) {
        const unsigned block = (packets == 1u) ? task : ((task * m16) >> 16);
        const unsigned pkt = task - block * packets;
        const unsigned row = pkt * kPacket;
        const unsigned count = (rows - row < kPacket) ? (rows - row) : kPacket;
        const std::size_t source = std::size_t(block) * N + first_row + row;
        if (__builtin_expect(count == kPacket && (source & (kPacket - 1u)) == 0u, 1)) {
            const int4 gs = globalWeight<int4>(g_scales + source);
            const int4 us = globalWeight<int4>(u_scales + source);
            int4 gm{}, um{};
            if constexpr (HasSecondary) {
                gm = globalWeight<int4>(g_mins + source);
                um = globalWeight<int4>(u_mins + source);
            }
            const unsigned dst0 = fastMetaPanelIndex(row, block) >> 2;
            const unsigned dst1 = fastMetaPanelIndex(row + 4u, block) >> 2;
            const auto pack_pair = [] __device__ (int4 s, int4 m) -> std::pair<int4, int4> {
                if constexpr (HasSecondary) {
                    return {
                        make_int4(
                            int((unsigned(s.x) & 0xFFFFu) | (unsigned(m.x) << 16)),
                            int((unsigned(s.x) >> 16) | (unsigned(m.x) & 0xFFFF0000u)),
                            int((unsigned(s.y) & 0xFFFFu) | (unsigned(m.y) << 16)),
                            int((unsigned(s.y) >> 16) | (unsigned(m.y) & 0xFFFF0000u))),
                        make_int4(
                            int((unsigned(s.z) & 0xFFFFu) | (unsigned(m.z) << 16)),
                            int((unsigned(s.z) >> 16) | (unsigned(m.z) & 0xFFFF0000u)),
                            int((unsigned(s.w) & 0xFFFFu) | (unsigned(m.w) << 16)),
                            int((unsigned(s.w) >> 16) | (unsigned(m.w) & 0xFFFF0000u)))};
                } else {
                    (void)m;
                    return {
                        make_int4(
                            int(unsigned(s.x) & 0xFFFFu), int(unsigned(s.x) >> 16),
                            int(unsigned(s.y) & 0xFFFFu), int(unsigned(s.y) >> 16)),
                        make_int4(
                            int(unsigned(s.z) & 0xFFFFu), int(unsigned(s.z) >> 16),
                            int(unsigned(s.w) & 0xFFFFu), int(unsigned(s.w) >> 16))};
                }
            };
            const auto [ga, gb] = pack_pair(gs, gm);
            const auto [ua, ub] = pack_pair(us, um);
            ldsStoreInt4(g_panel4, dst0, ga);
            ldsStoreInt4(g_panel4, dst1, gb);
            ldsStoreInt4(u_panel4, dst0, ua);
            ldsStoreInt4(u_panel4, dst1, ub);
        } else {
#pragma unroll 1
            for (unsigned o = 0u; o < count; ++o) {
                const std::uint32_t gs = globalWeight<std::uint16_t>(g_scales + source + o);
                const std::uint32_t us = globalWeight<std::uint16_t>(u_scales + source + o);
                std::uint32_t gm = 0u, um = 0u;
                if constexpr (HasSecondary) {
                    gm = globalWeight<std::uint16_t>(g_mins + source + o);
                    um = globalWeight<std::uint16_t>(u_mins + source + o);
                }
                const unsigned idx = fastMetaPanelIndex(row + o, block);
                g_panel[idx] = gs | (gm << 16);
                u_panel[idx] = us | (um << 16);
            }
        }
    }
}

/** @brief Preload one word-packed K32 block with representation-aware metadata (per-block & superblock-coded). */
template<std::uint8_t CB, bool PreloadedMeta = false, bool NonTemporal = false>
__device__ __forceinline__ FastBlockOperand<CB> fastPreloadBlockPtr(
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned blk,
    unsigned col,
    unsigned N,
    std::uint32_t panel_scale_pair = 0u)
{
    using Traits = rocm_q8_residual::NativeDecoder::CodebookTraits<CB>;
    constexpr unsigned bytes = static_cast<unsigned>(Traits::payload_bytes);
    const std::size_t lin = std::size_t(blk) * N + col;
    const std::uint8_t* src = payload + lin * bytes;
    FastBlockOperand<CB> op{};
    constexpr unsigned n16 = bytes / 16u;
    constexpr unsigned rem16 = bytes % 16u;
    constexpr unsigned n8 = rem16 / 8u;
    constexpr unsigned rem8 = rem16 % 8u;
    constexpr unsigned n4 = rem8 / 4u;
    constexpr unsigned rem4 = rem8 % 4u;
    unsigned widx = 0u;
    if constexpr (NonTemporal) {
        const auto pay_view = full_hc_native::makeSlcBufferView(payload);
        const std::uint32_t base_off = static_cast<std::uint32_t>(lin * bytes);
        if constexpr (bytes == 12u) {
            const uint3 data = full_hc_native::slcBufLoadUint3(pay_view, base_off);
            op.words[0] = data.x;
            op.words[1] = data.y;
            op.words[2] = data.z;
            widx = 3u;
        } else {
            if constexpr (n16 > 0u) {
#pragma unroll
                for (unsigned v = 0u; v < n16; ++v) {
                    const int4 data = full_hc_native::slcBufLoadInt4(pay_view, base_off + v * 16u);
                    op.words[widx + 0u] = static_cast<std::uint32_t>(data.x);
                    op.words[widx + 1u] = static_cast<std::uint32_t>(data.y);
                    op.words[widx + 2u] = static_cast<std::uint32_t>(data.z);
                    op.words[widx + 3u] = static_cast<std::uint32_t>(data.w);
                    widx += 4u;
                }
            }
            if constexpr (n8 > 0u) {
                const std::uint64_t data = full_hc_native::slcBufLoadU64(pay_view, base_off + n16 * 16u);
                op.words[widx + 0u] = static_cast<std::uint32_t>(data);
                op.words[widx + 1u] = static_cast<std::uint32_t>(data >> 32);
                widx += 2u;
            }
            if constexpr (n4 > 0u) {
                op.words[widx] = full_hc_native::slcBufLoadU32(pay_view, base_off + n16 * 16u + n8 * 8u);
                ++widx;
            }
            if constexpr (rem4 > 0u) {
                std::uint32_t tail = 0u;
#pragma unroll
                for (unsigned b = 0u; b < rem4; ++b)
                    tail |= std::uint32_t(globalWeight<std::uint8_t>(src + n16 * 16u + n8 * 8u + n4 * 4u + b)) << (b * 8u);
                op.words[widx] = tail;
            }
        }
    } else {
        if constexpr (n16 > 0u) {
#pragma unroll
            for (unsigned v = 0u; v < n16; ++v) {
                const int4 data = globalWeight<int4>(src + v * 16u);
                op.words[widx + 0u] = static_cast<std::uint32_t>(data.x);
                op.words[widx + 1u] = static_cast<std::uint32_t>(data.y);
                op.words[widx + 2u] = static_cast<std::uint32_t>(data.z);
                op.words[widx + 3u] = static_cast<std::uint32_t>(data.w);
                widx += 4u;
            }
        }
        if constexpr (n8 > 0u) {
            const uint2 data = globalWeight<uint2>(src + n16 * 16u);
            op.words[widx + 0u] = data.x;
            op.words[widx + 1u] = data.y;
            widx += 2u;
        }
        if constexpr (n4 > 0u) {
            op.words[widx] = globalWeight<std::uint32_t>(src + n16 * 16u + n8 * 8u);
            ++widx;
        }
        if constexpr (rem4 > 0u) {
            std::uint32_t tail = 0u;
#pragma unroll
            for (unsigned b = 0u; b < rem4; ++b)
                tail |= std::uint32_t(globalWeight<std::uint8_t>(src + n16 * 16u + n8 * 8u + n4 * 4u + b)) << (b * 8u);
            op.words[widx] = tail;
        }
    }
    if constexpr (PreloadedMeta) {
        op.scale_pair = panel_scale_pair;
        if constexpr (CB == 10u) {
            if (metadata_layout != 0u) {
                const auto planes = rocm_native_metadata::planesFromLayout(scales, mins, emins, metadata_layout);
                op.extended = rocm_native_metadata::blockMetadata<10u>(planes, blk, col, N).emin;
            } else {
                op.extended = globalWeight<std::uint32_t>(emins + lin);
            }
        }
    } else {
        if constexpr (!::llaminar2::native_quantised_superblock::isSuperblockCoded(CB) &&
                      nativeQuantisedScalePlaneBytes(CB) == 2u) {
            // Direct per-block 16-bit metadata (Q4_0, IQ4_NL, Q5_0, Q8_0, Q2_0, etc.):
            // eliminates runtime metadata_layout branch and keeps .text compact.
            const std::uint32_t primary = globalWeight<std::uint16_t>(scales + lin);
            std::uint32_t secondary = 0u;
            if constexpr (Traits::requires_secondary_metadata)
                secondary = globalWeight<std::uint16_t>(mins + lin);
            op.scale_pair = primary | (secondary << 16);
        } else if (metadata_layout == 0u && nativeQuantisedScalePlaneBytes(CB) == 2u) {
            const std::uint32_t primary = globalWeight<std::uint16_t>(scales + lin);
            std::uint32_t secondary = 0u;
            if constexpr (Traits::requires_secondary_metadata)
                secondary = globalWeight<std::uint16_t>(mins + lin);
            op.scale_pair = primary | (secondary << 16);
            if constexpr (CB == 10u)
                op.extended = globalWeight<std::uint32_t>(emins + lin);
        } else {
            const auto planes = rocm_native_metadata::planesFromLayout(scales, mins, emins, metadata_layout);
            rocm_native_metadata::StagedBlockMetadata meta{};
            if constexpr (::llaminar2::native_quantised_superblock::superblockCodeInPayload(CB)) {
                if (metadata_layout != 0u) {
                    meta = rocm_native_metadata::blockMetadataAs<CB, true>(planes, lin, blk, col, N, op.words);
                } else {
                    meta = rocm_native_metadata::blockMetadata<CB>(planes, blk, col, N);
                }
            } else {
                meta = rocm_native_metadata::blockMetadata<CB>(planes, blk, col, N);
            }
            op.scale_pair = std::uint32_t(meta.primary) | (std::uint32_t(meta.secondary) << 16);
            if constexpr (CB == 10u)
                op.extended = meta.emin;
        }
    }
    return op;
}

/** @brief Fast word-packed decode + 2x ds_read_b128 + 1x ds_read_b64 + sdot4 returning exact block contribution for ALL codebooks. */
template<std::uint8_t CB>
__device__ __forceinline__ float fastBlockContribution(
    rocm_q8_residual::NativeDecoder& decoder,
    const FastBlockOperand<CB>& op,
    LdsPtr<const FastQ8Block48> q8_blk)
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
        const auto* a32_lds = reinterpret_cast<LdsPtr<const std::int32_t>>(q8_blk->codes);
#pragma unroll 1
        for (unsigned g = 0u; g < 4u; ++g) {
            const std::uint32_t w = (g == 0u) ? op.words[0] : (g == 1u) ? op.words[1]
                                  : (g == 2u) ? op.words[2] : op.words[3];
            std::uint32_t lo = 0u, hi = 0u;
            decoder.template nibble_lut_decode_word<CB>(w, lo, hi);
            dot_lo = rocm_integer_contract::signedDot4(a32_lds[g], static_cast<std::int32_t>(lo), dot_lo);
            dot_lo = rocm_integer_contract::signedDot4(a32_lds[g + 4u], static_cast<std::int32_t>(hi), dot_lo);
        }
    } else if constexpr (CB == 9u) {
        const std::uint32_t hbits = op.words[2];
        const auto* a32_lds = reinterpret_cast<LdsPtr<const std::int32_t>>(q8_blk->codes);
#pragma unroll 1
        for (unsigned half = 0u; half < 2u; ++half) {
            const std::uint32_t raw = (half == 0u) ? op.words[0] : op.words[1];
            std::int32_t acc_half = 0;
#pragma unroll 1
            for (unsigned g = 0u; g < 4u; ++g) {
                const std::uint32_t hb4 = (hbits >> ((half * 4u + g) * 4u)) & 0xFu;
                const std::uint32_t packed = ((raw >> (g * 2u)) & 0x03030303u) | decoder.q3k_highbit_pack(hb4);
                acc_half = rocm_integer_contract::signedDot4(
                    a32_lds[half * 4u + g], static_cast<std::int32_t>(decoder.centered_sub_4(packed)), acc_half);
            }
            if (half == 0u) dot_lo = acc_half; else dot_hi = acc_half;
        }
    } else if constexpr (Traits::is_iq3_grid) {
        const auto* a32_lds = reinterpret_cast<LdsPtr<const std::int32_t>>(q8_blk->codes);
        const std::uint64_t idx_bytes =
            static_cast<std::uint64_t>(op.words[0]) |
            (static_cast<std::uint64_t>(op.words[1]) << 32);
        std::uint32_t signs32 = op.words[2];
        std::uint32_t qh_byte = 0u;
        if constexpr (CB == 11u) {
            qh_byte = op.words[2] & 0xFFu;
            signs32 = (op.words[2] >> 8) | (op.words[3] << 24);
        } else {
            signs32 = rocm_native_metadata::restoreSignParityWord<12u>(signs32);
        }
#pragma unroll 1
        for (unsigned g = 0u; g < 8u; ++g) {
            int idx = static_cast<int>((idx_bytes >> (g * 8u)) & 0xFFu);
            if constexpr (CB == 11u) idx |= static_cast<int>((qh_byte >> g) & 1u) << 8;
            const std::uint32_t grid4 = decoder.template iq3_grid_lookup<CB>(idx);
            const std::uint8_t nibble = static_cast<std::uint8_t>((signs32 >> (g * 4u)) & 0x0Fu);
            dot_lo = rocm_integer_contract::signedDot4(
                a32_lds[g], static_cast<std::int32_t>(decoder.iq_apply_signs_4(grid4, nibble)), dot_lo);
        }
    } else if constexpr (Traits::is_iq2_grid) {
        const auto* a32_lds = reinterpret_cast<LdsPtr<const std::int32_t>>(q8_blk->codes);
        std::uint32_t qh_byte = 0u;
        std::uint32_t signs32 = op.words[1];
        if constexpr (CB != 15u) {
            qh_byte = op.words[1] & 0xFFu;
            signs32 = (op.words[1] >> 8) | (op.words[2] << 24);
        }
        signs32 = rocm_native_metadata::restoreSignParityWord<CB>(signs32);
#pragma unroll 1
        for (unsigned l = 0u; l < 4u; ++l) {
            int idx = static_cast<int>((op.words[0] >> (l * 8u)) & 0xFFu);
            if constexpr (CB == 13u) idx |= static_cast<int>((qh_byte >> (2u * l)) & 0x3u) << 8;
            else if constexpr (CB == 14u) idx |= static_cast<int>((qh_byte >> l) & 0x1u) << 8;
            const std::uint64_t grid8 = decoder.template iq2_grid_lookup<CB>(idx);
            const std::uint8_t signs = static_cast<std::uint8_t>((signs32 >> (l * 8u)) & 0xFFu);
            const std::int32_t w0 = static_cast<std::int32_t>(
                decoder.iq_apply_signs_4(static_cast<std::uint32_t>(grid8), static_cast<std::uint8_t>(signs & 0x0Fu)));
            const std::int32_t w1 = static_cast<std::int32_t>(
                decoder.iq_apply_signs_4(static_cast<std::uint32_t>(grid8 >> 32), static_cast<std::uint8_t>(signs >> 4)));
            if constexpr (Traits::is_dual_scale) {
                if (l < 2u) {
                    dot_lo = rocm_integer_contract::signedDot4(a32_lds[l * 2u], w0, dot_lo);
                    dot_lo = rocm_integer_contract::signedDot4(a32_lds[l * 2u + 1u], w1, dot_lo);
                } else {
                    dot_hi = rocm_integer_contract::signedDot4(a32_lds[l * 2u], w0, dot_hi);
                    dot_hi = rocm_integer_contract::signedDot4(a32_lds[l * 2u + 1u], w1, dot_hi);
                }
            } else {
                dot_lo = rocm_integer_contract::signedDot4(a32_lds[l * 2u], w0, dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a32_lds[l * 2u + 1u], w1, dot_lo);
            }
        }
    } else if constexpr (CB == 19u || CB == 5u || CB == 0u || CB == 6u || CB == 7u || CB == 8u ||
                         CB == kNativeQuantisedQ2_0Codebook) {
        const int4 a0 = ldsLoadInt4(a128, 0u);
        const int4 a1 = ldsLoadInt4(a128, 1u);
        const std::int32_t a32[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};

        if constexpr (CB == 19u) {
#pragma unroll
            for (unsigned g = 0u; g < 8u; ++g)
                dot_lo = rocm_integer_contract::signedDot4(a32[g], static_cast<std::int32_t>(op.words[g]), dot_lo);
        } else if constexpr (CB == 5u) {
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
                const std::uint32_t raw = op.words[g];
                dot_lo = rocm_integer_contract::signedDot4(a32[g], static_cast<std::int32_t>(raw & 0x0F0F0F0Fu), dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a32[g + 4u], static_cast<std::int32_t>((raw >> 4) & 0x0F0F0F0Fu), dot_lo);
            }
        } else if constexpr (CB == 0u) {
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
                const std::uint32_t raw = op.words[g];
                const std::uint32_t lo = decoder.__vsub4(raw & 0x0F0F0F0Fu, 0x08080808u);
                const std::uint32_t hi = decoder.__vsub4((raw >> 4) & 0x0F0F0F0Fu, 0x08080808u);
                dot_lo = rocm_integer_contract::signedDot4(a32[g], static_cast<std::int32_t>(lo), dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a32[g + 4u], static_cast<std::int32_t>(hi), dot_lo);
            }
        } else if constexpr (CB == 6u || CB == 7u) {
            const std::uint32_t qh_bits = op.words[4];
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
                const std::uint32_t raw = op.words[g];
                const std::uint32_t hb_lo = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u)) & 0xFu);
                const std::uint32_t hb_hi = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u + 16u)) & 0xFu);
                std::uint32_t lo = (raw & 0x0F0F0F0Fu) | hb_lo;
                std::uint32_t hi = ((raw >> 4) & 0x0F0F0F0Fu) | hb_hi;
                if constexpr (CB == 6u) {
                    lo = decoder.centered_sub_16(lo);
                    hi = decoder.centered_sub_16(hi);
                }
                dot_lo = rocm_integer_contract::signedDot4(a32[g], static_cast<std::int32_t>(lo), dot_lo);
                dot_lo = rocm_integer_contract::signedDot4(a32[g + 4u], static_cast<std::int32_t>(hi), dot_lo);
            }
        } else if constexpr (CB == 8u) {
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
            const std::uint32_t qh0 = op.words[4], qh1 = op.words[5];
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g) {
                const std::uint32_t raw = op.words[g];
                const std::uint32_t lo_u = (raw & 0x0F0F0F0Fu) | unpack_q6k_hi2((qh0 >> (g * 8u)) & 0xFFu);
                const std::uint32_t hi_u = ((raw >> 4) & 0x0F0F0F0Fu) | unpack_q6k_hi2((qh1 >> (g * 8u)) & 0xFFu);
                const std::int32_t lo = static_cast<std::int32_t>((lo_u + 0x60606060u) ^ 0x80808080u);
                const std::int32_t hi = static_cast<std::int32_t>((hi_u + 0x60606060u) ^ 0x80808080u);
                dot_lo = rocm_integer_contract::signedDot4(a32[g], lo, dot_lo);
                dot_hi = rocm_integer_contract::signedDot4(a32[g + 4u], hi, dot_hi);
            }
        } else if constexpr (CB == kNativeQuantisedQ2_0Codebook) {
#pragma unroll 1
            for (unsigned w = 0u; w < 2u; ++w) {
                const std::uint32_t word = op.words[w];
#pragma unroll
                for (unsigned b = 0u; b < 4u; ++b) {
                    const std::uint32_t bv = (word >> (b * 8u)) & 0xFFu;
                    const std::uint32_t u = (bv & 0x03u) | ((bv & 0x0Cu) << 6) | ((bv & 0x30u) << 12) | ((bv & 0xC0u) << 18);
                    const std::int32_t q = static_cast<std::int32_t>((u + 0x7F7F7F7Fu) ^ 0x80808080u);
                    dot_lo = rocm_integer_contract::signedDot4(a32[w * 4u + b], q, dot_lo);
                }
            }
        }
    } else {
        // Decode LUT-based / dual-scale codebooks BEFORE loading a0/a1 from LDS,
        // and consume a0 (g=0..3) before loading a1 (g=4..7) to save 12 VGPRs on gfx906.
        std::int32_t w[8];
        decoder.template decode_groups<CB>(reinterpret_cast<const std::uint8_t*>(op.words), w);
        constexpr std::int32_t ones = 0x01010101;
        {
            const int4 a0 = ldsLoadInt4(a128, 0u);
            const std::int32_t a_lo[4]{a0.x, a0.y, a0.z, a0.w};
#pragma unroll
            for (unsigned g = 0u; g < 4u; ++g)
                dot_lo = rocm_integer_contract::signedDot4(a_lo[g], w[g], dot_lo);
            if constexpr (Traits::is_dual_scale_asym) {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                    sum_a_lo = rocm_integer_contract::signedDot4(a_lo[g], ones, sum_a_lo);
            }
            if constexpr (Traits::is_iq1_m) {
                sg0 = rocm_integer_contract::signedDot4(a_lo[1], ones, rocm_integer_contract::signedDot4(a_lo[0], ones, 0));
                sg1 = rocm_integer_contract::signedDot4(a_lo[3], ones, rocm_integer_contract::signedDot4(a_lo[2], ones, 0));
            }
        }
        {
            const int4 a1 = ldsLoadInt4(a128, 1u);
            const std::int32_t a_hi[4]{a1.x, a1.y, a1.z, a1.w};
            if constexpr (Traits::is_dual_scale) {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                    dot_hi = rocm_integer_contract::signedDot4(a_hi[g], w[g + 4u], dot_hi);
            } else {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                    dot_lo = rocm_integer_contract::signedDot4(a_hi[g], w[g + 4u], dot_lo);
            }
            if constexpr (Traits::is_dual_scale_asym) {
#pragma unroll
                for (unsigned g = 0u; g < 4u; ++g)
                    sum_a_hi = rocm_integer_contract::signedDot4(a_hi[g], ones, sum_a_hi);
                emin_bits = op.extended;
            }
            if constexpr (Traits::is_iq1_m) {
                iq1m_qh = static_cast<std::uint16_t>(op.words[1] & 0xFFFFu);
                sg2 = rocm_integer_contract::signedDot4(a_hi[1], ones, rocm_integer_contract::signedDot4(a_hi[0], ones, 0));
                sg3 = rocm_integer_contract::signedDot4(a_hi[3], ones, rocm_integer_contract::signedDot4(a_hi[2], ones, 0));
            }
        }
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
        op.primary(),
        op.secondary(),
        emin_bits, act_sum, sum_a_lo, sum_a_hi,
        iq1m_qh, sg0, sg1, sg2, sg3);
}

/** @brief Accumulate one decoded block contribution in canonical RN order. */
template<std::uint8_t CB>
__device__ __forceinline__ void fastConsumeBlock(
    rocm_q8_residual::NativeDecoder& decoder,
    const FastBlockOperand<CB>& op,
    LdsPtr<const FastQ8Block48> q8_blk,
    float& acc)
{
    acc = rocm_native_quantised_accumulate_rn(acc, fastBlockContribution<CB>(decoder, op, q8_blk));
}

#include "ROCmFastDecodeCodebooks.hip.inc"

/** @brief Load and compute one exact block contribution at (blk, col) for codebook CB. */
template<std::uint8_t CB>
__device__ __forceinline__ float fastStreamBlockContributionIdx(
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned blk,
    unsigned col,
    unsigned N,
    LdsPtr<const FastQ8Block48> q8_blk)
{
    const auto cur = fastPreloadBlockPtr<CB, false>(
        payload, scales, mins, emins, metadata_layout, blk, col, N, 0u);
    return fastBlockContribution<CB>(decoder, cur, q8_blk);
}

/** @brief Runtime all-codebook single-block contribution dispatcher. */
__device__ __forceinline__ float fastStreamBlockContributionIdxDynamic(
    std::uint8_t cb,
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned blk,
    unsigned col,
    unsigned N,
    LdsPtr<const FastQ8Block48> q8_blk)
{
    switch (cb) {
    case 0u:  return fastStreamBlockContributionIdx<0u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 4u:  return fastStreamBlockContributionIdx<4u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 5u:  return fastStreamBlockContributionIdx<5u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 6u:  return fastStreamBlockContributionIdx<6u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 7u:  return fastStreamBlockContributionIdx<7u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 8u:  return fastStreamBlockContributionIdx<8u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 9u:  return fastStreamBlockContributionIdx<9u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 10u: return fastStreamBlockContributionIdx<10u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 11u: return fastStreamBlockContributionIdx<11u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 12u: return fastStreamBlockContributionIdx<12u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 13u: return fastStreamBlockContributionIdx<13u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 14u: return fastStreamBlockContributionIdx<14u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 15u: return fastStreamBlockContributionIdx<15u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 16u: return fastStreamBlockContributionIdx<16u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 17u: return fastStreamBlockContributionIdx<17u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case 19u: return fastStreamBlockContributionIdx<19u>(decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case kNativeQuantisedIQ4XSSourceScaleCodebook:
        return fastStreamBlockContributionIdx<kNativeQuantisedIQ4XSSourceScaleCodebook>(
            decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case kNativeQuantisedMXFP4Codebook:
        return fastStreamBlockContributionIdx<kNativeQuantisedMXFP4Codebook>(
            decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    case kNativeQuantisedQ2_0Codebook:
        return fastStreamBlockContributionIdx<kNativeQuantisedQ2_0Codebook>(
            decoder, payload, scales, mins, emins, metadata_layout, blk, col, N, q8_blk);
    default:
        __builtin_trap();
        return 0.0f;
    }
}

/** @brief Direct 1-block streaming consumption with representation-aware metadata. */
template<std::uint8_t CB, bool PreloadedMeta = false>
__device__ __forceinline__ void fastStreamBlockPtr(
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned blk,
    unsigned col,
    unsigned N,
    LdsPtr<const FastQ8Block48> q8_blk,
    float& acc,
    std::uint32_t panel_scale_pair = 0u)
{
    const auto cur = fastPreloadBlockPtr<CB, PreloadedMeta>(
        payload, scales, mins, emins, metadata_layout, blk, col, N, panel_scale_pair);
    fastConsumeBlock<CB>(decoder, cur, q8_blk, acc);
}

/** @brief Compact single-matrix partition loop (L1I-resident, zero duplication). */
template<std::uint8_t CB>
__device__ __forceinline__ float fastPartition(
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned n, unsigned N,
    unsigned b_first, unsigned b_last,
    LdsPtr<const FastQ8Block48> q8_lds)
{
    if (b_first >= b_last) return 0.0f;
    float acc = 0.0f;
#pragma unroll 1
    for (unsigned b = b_first; b < b_last; ++b) {
        fastStreamBlockPtr<CB, false>(
            decoder, payload, scales, mins, emins, metadata_layout, b, n, N, q8_lds + b, acc);
    }
    return acc;
}

/**
 * @brief Single-matrix panel partition for split-wave Gate/Up execution (waves 0..7 Gate, waves 8..15 Up).
 *
 * Preserves bit-exact accumulation with fastPairedGateUpPanelPartition while activating all 16 waves
 * when a CTA owns `count <= 32` rows (e.g. 4xROCm TP4 F=160 -> 24..32 rows/CTA).
 */
template<std::uint8_t CB>
__device__ __forceinline__ float fastSingleGateOrUpPanelPartition(
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* pay, const std::uint16_t* sc, const std::uint16_t* mn,
    const std::uint32_t* em, std::uint8_t metadata_layout,
    unsigned n, unsigned N, unsigned local_row,
    unsigned b_first, unsigned b_last,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<const std::uint32_t> panel)
{
    if (b_first >= b_last) return 0.0f;
    unsigned lin = b_first * N + n;
    float acc = 0.0f;

    if constexpr (CB == 5u) {
        (void)sc; (void)mn; (void)em; (void)metadata_layout;
        const auto q4_dot = [] __device__ (int act, std::uint32_t word, unsigned shift, int d) {
            return rocm_integer_contract::signedDot4(act, int((word >> shift) & 0x0F0F0F0Fu), d);
        };
#pragma unroll 1
        for (unsigned b = b_first; b < b_last; ++b) {
            const int4 w = globalWeight<int4>(pay + static_cast<std::size_t>(lin) * 16u);
            const auto* q8_blk = q8_lds + b;
            const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
            const int4 a0 = ldsLoadInt4(a128, 0u);
            const int4 a1 = ldsLoadInt4(a128, 1u);
            const std::uint32_t sp = panel[fastMetaPanelIndex(local_row, b)];
            const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
            int d = 0;
            d = q4_dot(a0.x, static_cast<std::uint32_t>(w.x), 0u, d);
            d = q4_dot(a0.y, static_cast<std::uint32_t>(w.y), 0u, d);
            d = q4_dot(a0.z, static_cast<std::uint32_t>(w.z), 0u, d);
            d = q4_dot(a0.w, static_cast<std::uint32_t>(w.w), 0u, d);
            d = q4_dot(a1.x, static_cast<std::uint32_t>(w.x), 4u, d);
            d = q4_dot(a1.y, static_cast<std::uint32_t>(w.y), 4u, d);
            d = q4_dot(a1.z, static_cast<std::uint32_t>(w.z), 4u, d);
            d = q4_dot(a1.w, static_cast<std::uint32_t>(w.w), 4u, d);
            const float act_scale = __builtin_bit_cast(float, act_meta.x);
            const std::int32_t act_sum = static_cast<std::int32_t>(act_meta.y);
            const float2 m = __half22float2(__builtin_bit_cast(__half2, sp));
            acc = rocm_native_quantised_commit_corrected_single_scale_block(acc, d, m.x, act_sum, m.y, act_scale);
            lin += N;
        }
    } else {
#pragma unroll 1
        for (unsigned b = b_first; b < b_last; ++b) {
            const std::uint32_t sp = panel[fastMetaPanelIndex(local_row, b)];
            fastStreamBlockPtr<CB, true>(
                decoder, pay, sc, mn, em, metadata_layout, b, n, N, q8_lds + b, acc, sp);
        }
    }
    return acc;
}

/**
 * @brief Compact paired Gate+Up loop with preloaded AS3 LDS scale/min panel (1 loop body, L1I-resident).
 */
template<std::uint8_t CB>
__device__ __forceinline__ void fastPairedGateUpPanelPartition(
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* g_pay, const std::uint16_t* g_sc, const std::uint16_t* g_mn,
    const std::uint32_t* g_em, std::uint8_t g_lay,
    const std::uint8_t* u_pay, const std::uint16_t* u_sc, const std::uint16_t* u_mn,
    const std::uint32_t* u_em, std::uint8_t u_lay,
    unsigned n, unsigned N, unsigned local_row,
    unsigned b_first, unsigned b_last,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<const std::uint32_t> g_panel,
    LdsPtr<const std::uint32_t> u_panel,
    float& gg, float& uu)
{
    if (b_first >= b_last) return;
    unsigned lin = b_first * N + n;

    if constexpr (CB == 5u) {
        (void)g_sc; (void)g_mn; (void)g_em; (void)g_lay;
        (void)u_sc; (void)u_mn; (void)u_em; (void)u_lay;
#pragma unroll 1
        for (unsigned b = b_first; b < b_last; ++b) {
            const std::size_t off = static_cast<std::size_t>(lin) * 16u;
            const int4 gw = globalWeight<int4>(g_pay + off);
            const int4 uw = globalWeight<int4>(u_pay + off);
            const auto* q8_blk = q8_lds + b;
            const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
            const int4 a0 = ldsLoadInt4(a128, 0u);
            const int4 a1 = ldsLoadInt4(a128, 1u);
            const unsigned pidx = fastMetaPanelIndex(local_row, b);
            const std::uint32_t g_sp = g_panel[pidx];
            const std::uint32_t u_sp = u_panel[pidx];
            const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
            int gd = 0, ud = 0;
            q4PairedDotStep(a0.x, static_cast<std::uint32_t>(gw.x), static_cast<std::uint32_t>(uw.x), 0u, gd, ud);
            q4PairedDotStep(a0.y, static_cast<std::uint32_t>(gw.y), static_cast<std::uint32_t>(uw.y), 0u, gd, ud);
            q4PairedDotStep(a0.z, static_cast<std::uint32_t>(gw.z), static_cast<std::uint32_t>(uw.z), 0u, gd, ud);
            q4PairedDotStep(a0.w, static_cast<std::uint32_t>(gw.w), static_cast<std::uint32_t>(uw.w), 0u, gd, ud);
            q4PairedDotStep(a1.x, static_cast<std::uint32_t>(gw.x), static_cast<std::uint32_t>(uw.x), 4u, gd, ud);
            q4PairedDotStep(a1.y, static_cast<std::uint32_t>(gw.y), static_cast<std::uint32_t>(uw.y), 4u, gd, ud);
            q4PairedDotStep(a1.z, static_cast<std::uint32_t>(gw.z), static_cast<std::uint32_t>(uw.z), 4u, gd, ud);
            q4PairedDotStep(a1.w, static_cast<std::uint32_t>(gw.w), static_cast<std::uint32_t>(uw.w), 4u, gd, ud);
            const float act_scale = __builtin_bit_cast(float, act_meta.x);
            const std::int32_t act_sum = static_cast<std::int32_t>(act_meta.y);
            const float2 gm = __half22float2(__builtin_bit_cast(__half2, g_sp));
            const float2 um = __half22float2(__builtin_bit_cast(__half2, u_sp));
            gg = rocm_native_quantised_commit_corrected_single_scale_block(gg, gd, gm.x, act_sum, gm.y, act_scale);
            uu = rocm_native_quantised_commit_corrected_single_scale_block(uu, ud, um.x, act_sum, um.y, act_scale);
            lin += N;
        }
    } else {
#pragma unroll 1
        for (unsigned b = b_first; b < b_last; ++b) {
            const unsigned pidx = fastMetaPanelIndex(local_row, b);
            const auto* q8_blk = q8_lds + b;
#pragma unroll 1
            for (unsigned role = 0u; role < 2u; ++role) {
                const std::uint8_t* pay = (role == 0u) ? g_pay : u_pay;
                const std::uint16_t* sc = (role == 0u) ? g_sc : u_sc;
                const std::uint16_t* mn = (role == 0u) ? g_mn : u_mn;
                const std::uint32_t* em = (role == 0u) ? g_em : u_em;
                const std::uint8_t lay = (role == 0u) ? g_lay : u_lay;
                const std::uint32_t sp = (role == 0u) ? g_panel[pidx] : u_panel[pidx];
                float acc = (role == 0u) ? gg : uu;
                fastStreamBlockPtr<CB, true>(
                    decoder, pay, sc, mn, em, lay, b, n, N, q8_blk, acc, sp);
                if (role == 0u) gg = acc; else uu = acc;
            }
        }
    }
}

/**
 * @brief Compact single-loop down row across ascending K32/P partitions (zero code duplication).
 */
template<std::uint8_t CB>
__device__ __forceinline__ float fastDownRow(
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned n, unsigned H, unsigned blocks, unsigned parts, unsigned width,
    LdsPtr<const FastQ8Block48> q8_lds)
{
    const unsigned u_blocks = waveUniform(blocks);
    const unsigned u_parts = waveUniform(parts);
    const unsigned u_width = waveUniform(width);
    float raw = 0.0f;

    float part_acc = 0.0f;
    unsigned in_part = 0u;
    unsigned done_parts = 0u;
#pragma unroll 1
    for (unsigned b = 0u; b < u_blocks; ++b) {
        fastStreamBlockPtr<CB, false>(
            decoder, payload, scales, mins, emins, metadata_layout, b, n, H, q8_lds + b, part_acc);
        ++in_part;
        if (__builtin_expect(in_part == u_width || b + 1u == u_blocks, 1)) {
            const float pval = device_fp32_contract::multiply(part_acc, 1.0f);
            raw = (u_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
            part_acc = 0.0f;
            in_part = 0u;
            ++done_parts;
        }
    }
    if (__builtin_expect(done_parts < u_parts, 0)) {
#pragma unroll 1
        while (done_parts < u_parts) {
            const float z = device_fp32_contract::multiply(0.0f, 1.0f);
            raw = (u_parts == 1u) ? z : rocm_native_quantised_accumulate_rn(raw, z);
            ++done_parts;
        }
    }
    return raw;
}

/** @brief Materialize a 1-pointer NativeDecoder from LDS for codebook CB (zero unused IQ SGPRs!). */
template<std::uint8_t CB>
__device__ __forceinline__ rocm_q8_residual::NativeDecoder fastMakeSingleCodebookDecoder(
    LdsPtr<const FastIQTablesLds> iq_lds)
{
    NativeEmbeddingIQTables t{};
    if constexpr (CB == 11u) t.iq3s = waveUniform(iq_lds->iq3s);
    else if constexpr (CB == 12u) t.iq3xxs = waveUniform(iq_lds->iq3xxs);
    else if constexpr (CB == 13u) t.iq2s = waveUniform(iq_lds->iq2s);
    else if constexpr (CB == 14u) t.iq2xs = waveUniform(iq_lds->iq2xs);
    else if constexpr (CB == 15u) t.iq2xxs = waveUniform(iq_lds->iq2xxs);
    else if constexpr (CB == 16u || CB == 17u) t.iq1s = waveUniform(iq_lds->iq1s);
    return rocm_q8_residual::NativeDecoder(t);
}

/** @brief Runtime all-codebook partition dispatcher for arbitrary mixed GGUF quantization tuples. */
__device__ __forceinline__ float fastPartitionDynamic(
    std::uint8_t cb,
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned n, unsigned N,
    unsigned b_first, unsigned b_last,
    LdsPtr<const FastQ8Block48> q8_lds)
{
    switch (cb) {
    case 0u:  return fastPartition<0u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 4u:  return fastPartition<4u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 5u:  return fastPartition<5u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 6u:  return fastPartition<6u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 7u:  return fastPartition<7u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 8u:  return fastPartition<8u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 9u:  return fastPartition<9u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 10u: return fastPartition<10u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 11u: return fastPartition<11u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 12u: return fastPartition<12u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 13u: return fastPartition<13u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 14u: return fastPartition<14u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 15u: return fastPartition<15u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 16u: return fastPartition<16u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 17u: return fastPartition<17u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case 19u: return fastPartition<19u>(decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case kNativeQuantisedIQ4XSSourceScaleCodebook:
        return fastPartition<kNativeQuantisedIQ4XSSourceScaleCodebook>(
            decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case kNativeQuantisedMXFP4Codebook:
        return fastPartition<kNativeQuantisedMXFP4Codebook>(
            decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    case kNativeQuantisedQ2_0Codebook:
        return fastPartition<kNativeQuantisedQ2_0Codebook>(
            decoder, payload, scales, mins, emins, metadata_layout, n, N, b_first, b_last, q8_lds);
    default:
        __builtin_trap();
        return 0.0f;
    }
}

/** @brief Outlined LDS-backed all-codebook partition dispatcher (1 switch + 1 call per wave, compact ABI, 0 spills). */
static __device__ __noinline__ float fastPartitionDynamicLdsImpl(
    std::uint32_t cb_lay_count,
    std::uint32_t lds_pair,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    unsigned b_first,
    unsigned n,
    unsigned N)
{
    const std::uint8_t cb = static_cast<std::uint8_t>(cb_lay_count & 0xFFu);
    const std::uint8_t lay = static_cast<std::uint8_t>((cb_lay_count >> 8) & 0xFFu);
    const unsigned b_count = cb_lay_count >> 16;
#if defined(__HIP_DEVICE_COMPILE__)
    auto iq_lds = reinterpret_cast<LdsPtr<const FastIQTablesLds>>(static_cast<std::uint32_t>(lds_pair & 0xFFFFu));
    auto q8_base = reinterpret_cast<LdsPtr<const FastQ8Block48>>(static_cast<std::uint32_t>(lds_pair >> 16));
#else
    LdsPtr<const FastIQTablesLds> iq_lds = nullptr;
    LdsPtr<const FastQ8Block48> q8_base = nullptr;
    (void)lds_pair;
#endif
#define LLAMINAR_FAST_PART_LDS_CASE(CODEBOOK)                                                                       \
    case CODEBOOK: {                                                                                                \
        auto dec = fastMakeSingleCodebookDecoder<CODEBOOK>(iq_lds);                                                 \
        return fastPartition<CODEBOOK>(dec, payload, scales, mins, emins, lay, n, N, b_first, b_first + b_count,    \
                                       q8_base);                                                                    \
    }
    switch (cb) {
    LLAMINAR_FAST_PART_LDS_CASE(0u)
    LLAMINAR_FAST_PART_LDS_CASE(4u)
    LLAMINAR_FAST_PART_LDS_CASE(5u)
    LLAMINAR_FAST_PART_LDS_CASE(6u)
    LLAMINAR_FAST_PART_LDS_CASE(7u)
    LLAMINAR_FAST_PART_LDS_CASE(8u)
    LLAMINAR_FAST_PART_LDS_CASE(9u)
    LLAMINAR_FAST_PART_LDS_CASE(10u)
    LLAMINAR_FAST_PART_LDS_CASE(11u)
    LLAMINAR_FAST_PART_LDS_CASE(12u)
    LLAMINAR_FAST_PART_LDS_CASE(13u)
    LLAMINAR_FAST_PART_LDS_CASE(14u)
    LLAMINAR_FAST_PART_LDS_CASE(15u)
    LLAMINAR_FAST_PART_LDS_CASE(16u)
    LLAMINAR_FAST_PART_LDS_CASE(17u)
    LLAMINAR_FAST_PART_LDS_CASE(19u)
    LLAMINAR_FAST_PART_LDS_CASE(kNativeQuantisedIQ4XSSourceScaleCodebook)
    LLAMINAR_FAST_PART_LDS_CASE(kNativeQuantisedMXFP4Codebook)
    LLAMINAR_FAST_PART_LDS_CASE(kNativeQuantisedQ2_0Codebook)
    default:
        __builtin_trap();
        return 0.0f;
    }
#undef LLAMINAR_FAST_PART_LDS_CASE
}

__device__ __forceinline__ float fastPartitionDynamicLds(
    std::uint8_t cb,
    LdsPtr<const FastIQTablesLds> iq_lds,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned n, unsigned N,
    unsigned b_first, unsigned b_last,
    LdsPtr<const FastQ8Block48> q8_lds)
{
    if (b_first >= b_last) return 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t cb_lay_count =
        static_cast<std::uint32_t>(cb) | (static_cast<std::uint32_t>(metadata_layout) << 8) | ((b_last - b_first) << 16);
    const std::uint32_t iq_u32 = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(iq_lds));
    const std::uint32_t q8_u32 = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(q8_lds));
    const std::uint32_t lds_pair = (iq_u32 & 0xFFFFu) | (q8_u32 << 16);
    return fastPartitionDynamicLdsImpl(cb_lay_count, lds_pair, payload, scales, mins, emins, b_first, n, N);
#else
    (void)cb; (void)iq_lds; (void)payload; (void)scales; (void)mins; (void)emins;
    (void)metadata_layout; (void)n; (void)N; (void)q8_lds;
    return 0.0f;
#endif
}

/** @brief Runtime all-codebook down-row dispatcher for arbitrary mixed GGUF quantization tuples. */
__device__ __forceinline__ float fastDownRowDynamic(
    std::uint8_t cb,
    rocm_q8_residual::NativeDecoder& decoder,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned n, unsigned H, unsigned blocks, unsigned parts, unsigned width,
    LdsPtr<const FastQ8Block48> q8_lds)
{
    switch (cb) {
    case 0u:  return fastDownRow<0u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 4u:  return fastDownRow<4u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 5u:  return fastDownRow<5u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 6u:  return fastDownRow<6u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 7u:  return fastDownRow<7u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 8u:  return fastDownRow<8u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 9u:  return fastDownRow<9u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 10u: return fastDownRow<10u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 11u: return fastDownRow<11u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 12u: return fastDownRow<12u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 13u: return fastDownRow<13u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 14u: return fastDownRow<14u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 15u: return fastDownRow<15u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 16u: return fastDownRow<16u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 17u: return fastDownRow<17u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case 19u: return fastDownRow<19u>(decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case kNativeQuantisedIQ4XSSourceScaleCodebook:
        return fastDownRow<kNativeQuantisedIQ4XSSourceScaleCodebook>(
            decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case kNativeQuantisedMXFP4Codebook:
        return fastDownRow<kNativeQuantisedMXFP4Codebook>(
            decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    case kNativeQuantisedQ2_0Codebook:
        return fastDownRow<kNativeQuantisedQ2_0Codebook>(
            decoder, payload, scales, mins, emins, metadata_layout, n, H, blocks, parts, width, q8_lds);
    default:
        __builtin_trap();
        return 0.0f;
    }
}

/** @brief LDS-backed all-codebook down-row dispatcher (per-partition outlined calls, <=1 live VGPR, 0 spills). */
__device__ __forceinline__ float fastDownRowDynamicLds(
    std::uint8_t cb,
    LdsPtr<const FastIQTablesLds> iq_lds,
    const std::uint8_t* payload,
    const std::uint16_t* scales,
    const std::uint16_t* mins,
    const std::uint32_t* emins,
    std::uint8_t metadata_layout,
    unsigned n, unsigned H, unsigned blocks, unsigned parts, unsigned width,
    LdsPtr<const FastQ8Block48> q8_lds)
{
    const unsigned u_blocks = waveUniform(blocks);
    const unsigned u_parts = waveUniform(parts);
    const unsigned u_width = waveUniform(width);
    const std::uint8_t u_cb = waveUniform(cb);
    const std::uint8_t u_lay = waveUniform(metadata_layout);
    const std::uint8_t* u_pay = waveUniform(payload);
    const std::uint16_t* u_sc = waveUniform(scales);
    const std::uint16_t* u_mn = waveUniform(mins);
    const std::uint32_t* u_em = waveUniform(emins);
    const unsigned u_H = waveUniform(H);
    float raw = 0.0f;
#pragma unroll 1
    for (unsigned p = 0u; p < u_parts; ++p) {
        const unsigned bf = waveUniform(p * u_width);
        const unsigned bl = waveUniform((bf < u_blocks) ? min(u_blocks, bf + u_width) : bf);
        const float part_acc = fastPartitionDynamicLds(
            u_cb, iq_lds, u_pay, u_sc, u_mn, u_em, u_lay, n, u_H, bf, bl, q8_lds);
        const float pval = device_fp32_contract::multiply(part_acc, 1.0f);
        raw = (u_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
    }
    return raw;
}

/** @brief Outlined SwiGLU for dynamic-all-codebooks kernels so LLVM does not hoist exp/silu constants into callee-saved VGPRs. */
static __device__ __noinline__ float fastDynamicSwiglu(float g, float u)
{
    return decode_equivalent::swigluValue(g, u);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
/** @brief Single-pass 4-insn DPP 8-lane magnitude max on gfx906 (zero ds_bpermute, bit-exact). */
__device__ __forceinline__ float fastQuietMax32(float4 values)
{
    const auto qabs = [] __device__ (float x) {
        float out;
        asm("v_max_f32_e64 %0, |%1|, |%1|" : "=v"(out) : "v"(x));
        return out;
    };
    const float lane_max = fmaxf(fmaxf(qabs(values.x), qabs(values.z)),
                                 fmaxf(qabs(values.y), qabs(values.w)));
    float r;
    asm volatile("s_nop 1\n"
                 "v_max_f32_dpp %0, %1, %1 row_shl:4 row_mask:0xf bank_mask:0x5\n"
                 "v_max_f32_dpp %0, %1, %1 row_shr:4 row_mask:0xf bank_mask:0xa\n"
                 "s_nop 1\n"
                 "v_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n"
                 "s_nop 1\n"
                 "v_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                 : "=&v"(r) : "v"(lane_max));
    return r;
}
#endif

/** @brief Fast HC-norm Q8 publisher using DPP quietMagnitudeMax32 on gfx906 (bit-exact with normQ8Four). */
__device__ __forceinline__ void fastNormQ8Four(
    float4 value, signed char* output, float* scale_output, unsigned lane)
{
    float maximum;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    maximum = fastQuietMax32(value);
#else
    float a = fabsf(value.x), b = fabsf(value.y), c = fabsf(value.z), d = fabsf(value.w);
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        a = fmaxf(a, __shfl_down(a, offset, 8));
        b = fmaxf(b, __shfl_down(b, offset, 8));
        c = fmaxf(c, __shfl_down(c, offset, 8));
        d = fmaxf(d, __shfl_down(d, offset, 8));
    }
    maximum = __shfl(fmaxf(fmaxf(a, c), fmaxf(b, d)), 0, 8);
#endif
    const float scale = device_q8_activation_contract::publishPositiveFiniteHalfScale(
        device_q8_activation_contract::boundedScale(maximum));
    const float inverse = 1.0f / scale;
    if (lane == 0u) *scale_output = scale;
    const unsigned q0 = unsigned(decode_equivalent::quantizeQ8(value.x, inverse)) & 255u;
    const unsigned q1 = unsigned(decode_equivalent::quantizeQ8(value.y, inverse)) & 255u;
    const unsigned q2 = unsigned(decode_equivalent::quantizeQ8(value.z, inverse)) & 255u;
    const unsigned q3 = unsigned(decode_equivalent::quantizeQ8(value.w, inverse)) & 255u;
    const unsigned packed = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    __builtin_memcpy(output + 4u * lane, &packed, sizeof(packed));
}

/** @brief Preserve canonical five-Newton finite-half reciprocal. */
__device__ __forceinline__ float fastPreparedScaleReciprocal(float scale)
{
    namespace fp = device_fp32_contract;
    const auto bits = fp::bitsFromFloat(scale);
    const int exponent = int((bits >> 23) & 255u) - 127;
    const float normalized = fp::floatFromBits((127u << 23) | (bits & 0x007fffffu));
    const auto inverse = fp::bitsFromFloat(fp::reciprocalOneToTwo(normalized));
    return fp::floatFromBits((unsigned(int((inverse >> 23) & 255u) - exponent) << 23) | (inverse & 0x007fffffu));
}

/** @brief Quantize 4 adjacent FP32 values directly into bank-conflict-free AS3 FastQ8Block48. */
__device__ __forceinline__ void fastQuantizeFourLds(
    float4 value, unsigned quad, LdsPtr<FastQ8Block48> q8_lds)
{
    using namespace moe_wave_contract;
    float maximum;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    maximum = fastQuietMax32(value);
#else
    float a = fabsf(value.x), b = fabsf(value.y), c = fabsf(value.z), d = fabsf(value.w);
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        a = fmaxf(a, quantizerXor32<QuantizerXorPolicy::TargetNative>(a, mask));
        b = fmaxf(b, quantizerXor32<QuantizerXorPolicy::TargetNative>(b, mask));
        c = fmaxf(c, quantizerXor32<QuantizerXorPolicy::TargetNative>(c, mask));
        d = fmaxf(d, quantizerXor32<QuantizerXorPolicy::TargetNative>(d, mask));
    }
    maximum = fmaxf(fmaxf(a, c), fmaxf(b, d));
#endif
    const float scale = device_q8_activation_contract::publishPositiveFiniteHalfScale(
        device_q8_activation_contract::boundedScale(maximum));
    const float inverse = fastPreparedScaleReciprocal(scale);
    const int q0 = device_q8_activation_contract::quantizePreparedInverse(value.x, inverse);
    const int q1 = device_q8_activation_contract::quantizePreparedInverse(value.y, inverse);
    const int q2 = device_q8_activation_contract::quantizePreparedInverse(value.z, inverse);
    const int q3 = device_q8_activation_contract::quantizePreparedInverse(value.w, inverse);
    const unsigned packed = unsigned(std::uint8_t(q0)) | (unsigned(std::uint8_t(q1)) << 8) |
                            (unsigned(std::uint8_t(q2)) << 16) | (unsigned(std::uint8_t(q3)) << 24);
    auto* blk = q8_lds + (quad >> 3);
    reinterpret_cast<LdsPtr<unsigned>>(blk->codes)[quad & 7u] = packed;
    int sum = (q0 + q2) + (q1 + q3);
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1)
        sum += quantizerXor32<QuantizerXorPolicy::TargetNative>(sum, mask);
    if ((threadIdx.x & 7u) == 0u) {
        ldsStoreUint2(reinterpret_cast<LdsPtr<RawUint2>>(&blk->scale),
                      __builtin_bit_cast(std::uint32_t, scale),
                      static_cast<std::uint32_t>(sum));
    }
}

/** @brief 8+4-way load-ahead ascending FP32 fold from pure AS3 LDS (optimal for Per=20 & P=16). */
__device__ __forceinline__ float fastOrderedAppendLds(
    float sum, LdsPtr<const float> values, unsigned stride, unsigned column, unsigned count)
{
    unsigned i = 0u;
#pragma unroll 1
    for (; i + 8u <= count; i += 8u) {
        float a = values[(i + 0u) * stride + column], b = values[(i + 1u) * stride + column];
        float c = values[(i + 2u) * stride + column], d = values[(i + 3u) * stride + column];
        float e = values[(i + 4u) * stride + column], f = values[(i + 5u) * stride + column];
        float g = values[(i + 6u) * stride + column], h = values[(i + 7u) * stride + column];
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+v"(e), "+v"(f), "+v"(g), "+v"(h));
#endif
        sum = device_fp32_contract::add(sum, a);
        sum = device_fp32_contract::add(sum, b);
        sum = device_fp32_contract::add(sum, c);
        sum = device_fp32_contract::add(sum, d);
        sum = device_fp32_contract::add(sum, e);
        sum = device_fp32_contract::add(sum, f);
        sum = device_fp32_contract::add(sum, g);
        sum = device_fp32_contract::add(sum, h);
    }
    if (i + 4u <= count) {
        float a = values[(i + 0u) * stride + column], b = values[(i + 1u) * stride + column];
        float c = values[(i + 2u) * stride + column], d = values[(i + 3u) * stride + column];
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
#endif
        sum = device_fp32_contract::add(sum, a);
        sum = device_fp32_contract::add(sum, b);
        sum = device_fp32_contract::add(sum, c);
        sum = device_fp32_contract::add(sum, d);
        i += 4u;
    }
    if (__builtin_expect(i < count, 0)) {
#pragma unroll 1
        for (; i < count; ++i)
            sum = device_fp32_contract::add(sum, values[i * stride + column]);
    }
    return sum;
}

/** @brief Consume one preloaded HC-Down Q8_0 packet using AS1 128-bit activation loads (zero flat_load). */
__device__ __forceinline__ float fastConsumeHCDownPacket(
    const full_hc_native::Packet& packet, const signed char* input, float scale)
{
    const int4 x0 = globalWeight<int4>(input);
    const int4 x1 = globalWeight<int4>(input + 16u);
    int dot = 0;
    dot = rocm_integer_contract::signedDot4(x0.x, packet.low.x, dot);
    dot = rocm_integer_contract::signedDot4(x0.y, packet.low.y, dot);
    dot = rocm_integer_contract::signedDot4(x0.z, packet.low.z, dot);
    dot = rocm_integer_contract::signedDot4(x0.w, packet.low.w, dot);
    dot = rocm_integer_contract::signedDot4(x1.x, packet.high.x, dot);
    dot = rocm_integer_contract::signedDot4(x1.y, packet.high.y, dot);
    dot = rocm_integer_contract::signedDot4(x1.z, packet.high.z, dot);
    dot = rocm_integer_contract::signedDot4(x1.w, packet.high.w, dot);
    const float ws = __half2float(__ushort_as_half(static_cast<unsigned short>(packet.scale_bits)));
    return device_native_quantised_contract::singleScaleBlock(dot, ws, scale);
}

/** @brief Preloaded Q8_0 HC-Up weight packet (8 code dwords + 1 FP16 scale). */
struct FastHCUpPacket {
    int4 lo, hi;
    std::uint16_t s_bits;
};

/** @brief Issue global loads for one HC-Up Q8_0 block. */
__device__ __forceinline__ FastHCUpPacket fastHCUpLoadPacket(
    const std::uint8_t* up_pay, const std::uint16_t* up_sc, unsigned up_n,
    unsigned column, unsigned block)
{
    const std::size_t linear = std::size_t(block) * up_n + column;
    const std::uint8_t* pay = up_pay + linear * 32u;
    return {globalWeight<int4>(pay), globalWeight<int4>(pay + 16u), globalWeight<std::uint16_t>(up_sc + linear)};
}

/** @brief Consume one preloaded HC-Up Q8_0 packet against AS3 LDS primary/residual codes. */
__device__ __forceinline__ void fastHCUpConsumePacket(
    const FastHCUpPacket& pkt, unsigned block,
    LdsPtr<const RawInt4> p_codes4, LdsPtr<const RawInt4> r_codes4,
    float ps, float rs, float& p_out, float& q_out)
{
    const int4 pa0 = ldsLoadInt4(p_codes4, block * 2u);
    const int4 ra0 = ldsLoadInt4(r_codes4, block * 2u);
    int dp = 0, dq = 0;
    dp = rocm_integer_contract::signedDot4(pa0.x, pkt.lo.x, dp);
    dq = rocm_integer_contract::signedDot4(ra0.x, pkt.lo.x, dq);
    dp = rocm_integer_contract::signedDot4(pa0.y, pkt.lo.y, dp);
    dq = rocm_integer_contract::signedDot4(ra0.y, pkt.lo.y, dq);
    dp = rocm_integer_contract::signedDot4(pa0.z, pkt.lo.z, dp);
    dq = rocm_integer_contract::signedDot4(ra0.z, pkt.lo.z, dq);
    dp = rocm_integer_contract::signedDot4(pa0.w, pkt.lo.w, dp);
    dq = rocm_integer_contract::signedDot4(ra0.w, pkt.lo.w, dq);
    const int4 pa1 = ldsLoadInt4(p_codes4, block * 2u + 1u);
    const int4 ra1 = ldsLoadInt4(r_codes4, block * 2u + 1u);
    dp = rocm_integer_contract::signedDot4(pa1.x, pkt.hi.x, dp);
    dq = rocm_integer_contract::signedDot4(ra1.x, pkt.hi.x, dq);
    dp = rocm_integer_contract::signedDot4(pa1.y, pkt.hi.y, dp);
    dq = rocm_integer_contract::signedDot4(ra1.y, pkt.hi.y, dq);
    dp = rocm_integer_contract::signedDot4(pa1.z, pkt.hi.z, dp);
    dq = rocm_integer_contract::signedDot4(ra1.z, pkt.hi.z, dq);
    dp = rocm_integer_contract::signedDot4(pa1.w, pkt.hi.w, dp);
    dq = rocm_integer_contract::signedDot4(ra1.w, pkt.hi.w, dq);
    const float ws = __half2float(__ushort_as_half(pkt.s_bits));
    p_out = device_native_quantised_contract::singleScaleBlock(dp, ws, ps);
    q_out = device_native_quantised_contract::singleScaleBlock(dq, ws, rs);
}

/** @brief Pure AS3 LDS branch-input adapter (eliminates flat_load inside BranchRMSNorm). */
struct FastLdsBranchInput {
    LdsPtr<const float> cached;
    __device__ __forceinline__ float retained(unsigned ch) const { return cached[ch]; }
    __device__ __forceinline__ float publish(unsigned ch) const { return cached[ch]; }
};

/** @brief Pure AS3 LDS ds_read_b128 norm+Q8 publisher (zero flat_load, zero aligned16 bloat). */
struct FastLdsRegisterNormQ8Output {
    LdsPtr<const RawFloat4> post_lds4;
    LdsPtr<const RawFloat4> gain_lds4;
    signed char* codes;
    float* scales;

    template<class Input, class Output>
    __device__ __forceinline__ void publish(
        const Input& /*input*/, const float* /*branch_gain*/, Output output,
        int hidden, float epsilon, std::uint64_t base, float /*logical_sum*/,
        const float* completed_total, unsigned lane, bool /*member*/) const
    {
        using namespace qwen4exp::branch_norm_native;
        auto* out_g = asGlobal(output);
        auto* codes_g = asGlobal(codes);
        auto* scales_g = asGlobal(scales);
        const float inverse = normalizationInverse(completed_total[0], hidden, epsilon);
        for (unsigned quad = lane; quad < unsigned(hidden / 4); quad += 1024u) {
            const float4 p4 = ldsLoadFloat4(post_lds4, quad);
            const float4 g4 = ldsLoadFloat4(gain_lds4, quad);
            float4 value;
            value.x = normalizedElement(p4.x, inverse, g4.x, full_hc_native::OriginalNormalizedProducts{});
            value.y = normalizedElement(p4.y, inverse, g4.y, full_hc_native::OriginalNormalizedProducts{});
            value.z = normalizedElement(p4.z, inverse, g4.z, full_hc_native::OriginalNormalizedProducts{});
            value.w = normalizedElement(p4.w, inverse, g4.w, full_hc_native::OriginalNormalizedProducts{});
            RawFloat4 out4;
            out4[0] = value.x;
            out4[1] = value.y;
            out4[2] = value.z;
            out4[3] = value.w;
            reinterpret_cast<GlobalPtr<RawFloat4>>(out_g + base)[quad] = out4;
            fastNormQ8Four(value, reinterpret_cast<signed char*>(codes_g + (quad >> 3) * 32u),
                           reinterpret_cast<float*>(scales_g + (quad >> 3)), quad & 7u);
        }
    }
};

/**
 * @brief Compact, L1I-resident HC prefix adapter forwarding directly to the canonical
 *        split-injection + 2-wave-prefetched + ZeroGap-Up fullNativeHCFFNPrefix.
 */
template<class Grid, bool CompactFastPath = false, bool AllowIQ4NLHC = false>
__device__ __forceinline__ void fastHCPrefixPhase(
    const FullNativeHCFFNPrefixArgs& prefix,
    Grid& grid,
    FullNativeHCFFNPrefixScratch& local,
    unsigned char* dynamic_storage,
    unsigned dynamic_bytes)
{
    struct FastPrefixGridAdapter {
        Grid& g;
        unsigned phase = 0u;
        __device__ __forceinline__ void syncEx(bool drain_vm) {
            if (phase == 0u) g.template syncEx<0>(drain_vm);
            else if (phase == 1u) g.template syncEx<1>(drain_vm);
            else g.template syncEx<2>(drain_vm);
            ++phase;
        }
        __device__ __forceinline__ void sync() { syncEx(true); }
    };
    FastPrefixGridAdapter adapter{grid, 0u};
    fullNativeHCFFNPrefix<FastPrefixGridAdapter, true, true, CompactFastPath, AllowIQ4NLHC>(
        prefix, adapter, local, dynamic_storage, dynamic_bytes);
}

/**
 * @brief Canonical K_PART=8 `v_dot2_f32_f16` router dot from LDS-cached FP16 hidden (bit-exact to prefill/verifier).
 *
 * Lanes 0..7 each compute one contiguous `part_pairs = ceil(pair_count / 8)` partition using
 * coalesced 128-bit `uint4` loads and `v_dot2_f32_f16`, followed by exact ascending 8-lane reduction.
 */
__device__ __forceinline__ float fastRouter128(
    LdsPtr<const std::uint32_t> h2_lds,
    const __half2* weights2,
    unsigned pair_count,
    unsigned lane)
{
    const unsigned u_pairs = waveUniform(pair_count);
    const unsigned part_pairs = (u_pairs + 7u) >> 3;
    float acc = 0.0f;
    if (lane < 8u) {
        const unsigned k0 = lane * part_pairs;
        const unsigned k1 = min(k0 + part_pairs, u_pairs);
        const auto* w32 = reinterpret_cast<const std::uint32_t*>(weights2);
        unsigned i = k0;
        if (((reinterpret_cast<std::uintptr_t>(w32 + k0) & 15u) == 0u) && ((k0 & 3u) == 0u)) {
#pragma unroll 1
            for (; i + 3u < k1; i += 4u) {
                const uint4 wv = globalWeight<uint4>(w32 + i);
                const std::uint32_t x0 = h2_lds[i + 0u];
                const std::uint32_t x1 = h2_lds[i + 1u];
                const std::uint32_t x2 = h2_lds[i + 2u];
                const std::uint32_t x3 = h2_lds[i + 3u];
                acc = router_native::router_fp16_fdot2_pair(x0, wv.x, acc);
                acc = router_native::router_fp16_fdot2_pair(x1, wv.y, acc);
                acc = router_native::router_fp16_fdot2_pair(x2, wv.z, acc);
                acc = router_native::router_fp16_fdot2_pair(x3, wv.w, acc);
            }
        }
        for (; i < k1; ++i)
            acc = router_native::router_fp16_fdot2_pair(h2_lds[i], globalWeight<std::uint32_t>(w32 + i), acc);
    }
    return router_native::router_fp16_reduce_kparts8(acc);
}

/** @brief Pipelined canonical 256-lane FP32 shared-input-gate dot in 1 wave64 (2-in-flight float4). */
__device__ __forceinline__ float fastSharedGate256(
    const float* input, const float* weights, unsigned width, unsigned lane)
{
    float first = 0.f, second = 0.f, third = 0.f, fourth = 0.f;
    const auto* a = reinterpret_cast<const float4*>(input);
    const auto* b = reinterpret_cast<const float4*>(weights);
    const unsigned quads = width >> 2;
#pragma unroll 1
    for (unsigned bank = 0u; bank < 4u; ++bank) {
        float sum = 0.f;
        unsigned i = lane + bank * 64u;
        if (i < quads) {
            float4 ac = globalWeight<float4>(a + i);
            float4 bc = globalWeight<float4>(b + i);
#pragma unroll 1
            for (; i + 256u < quads; i += 256u) {
                const float4 an = globalWeight<float4>(a + i + 256u);
                const float4 bn = globalWeight<float4>(b + i + 256u);
                sum += ac.x * bc.x + ac.y * bc.y + ac.z * bc.z + ac.w * bc.w;
                ac = an; bc = bn;
            }
            sum += ac.x * bc.x + ac.y * bc.y + ac.z * bc.z + ac.w * bc.w;
        }
        sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
        const float root = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, sum), 0));
        if (bank == 0u) first = root;
        else if (bank == 1u) second = root;
        else if (bank == 2u) third = root;
        else fourth = root;
    }
    const float seed = (lane == 0u) ? first : (lane == 1u) ? second : (lane == 2u) ? third : (lane == 3u) ? fourth : 0.f;
    return moe_wave_contract::rocm_moe_wave_reduce_sum_f32(seed);
}

/** @brief Aligned cardinal row grain for cohort balancing in routedGateUp. */
__device__ __forceinline__ constexpr unsigned fastRowGrain(unsigned rows, unsigned owners)
{
    const unsigned small = (rows + 7u) / 8u;
    const unsigned large = (rows + 15u) / 16u;
    return (rows % 16u == 0u) && (((large + owners - 1u) / owners) * 16u <= ((small + owners - 1u) / owners) * 8u)
               ? 16u : 8u;
}

/**
 * @brief Dedicated Phase-2 32-column Q8_0 Shared Gate+Up (16 waves = 16 K-partitions, 1024B/wave, 1 barrier).
 *
 * Runs concurrently with TopK+RoutedGateUp on `S/32` CTAs that skip TopK entirely,
 * freeing 100% of CTAs for Router in Phase 1 and hiding Shared HBM2 traffic inside TopK latency!
 */
__device__ __forceinline__ void fastSharedGateUpTile32(
    const NativeLayoutRouterFFNArgs& args,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<float> s_parts,
    unsigned tile)
{
    const unsigned tid = threadIdx.x;
    const unsigned wave = waveUniform(tid >> 6);
    const unsigned lane = lane64();
    const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
    const unsigned S = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(shared_columns)));
    const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
    const unsigned routes = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(top_k)));
    const unsigned blocks = H >> 5;
    const unsigned col_base = tile << 5;
    const unsigned policy_parts = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_gate_policy));
    const std::uint32_t mask = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_gate));
    const unsigned part = wave;
    const unsigned col_in_32 = lane >> 1;   // 0..31 (32 contiguous cols x 2 halves = 1024B/wave!)
    const unsigned half_part = lane & 1u;
    const unsigned col = col_base + col_in_32;
    unsigned parts = 1u;

#pragma unroll 1
    for (unsigned role = 0u; role < 2u; ++role) {
        const FastPhaseProjection s_rec = makeFastProjectionDesc(
            (role == 0u) ? LLAMINAR_FAST_FFN_FIELD(shared_gate) : LLAMINAR_FAST_FFN_FIELD(shared_up),
            policy_parts, mask, H);
        const bool rdy = waveUniform(s_rec.ready);
        if (__builtin_expect(rdy && waveUniform(s_rec.codebook) != 19u, 0))
            __builtin_trap();
        const unsigned r_parts = waveUniform(s_rec.parts);
        const unsigned width = waveUniform(s_rec.partition_blocks);
        if (role == 0u) parts = r_parts;
        if (__builtin_expect(r_parts > 16u, 0)) __builtin_trap();
        const std::uint8_t* pay = waveUniform(s_rec.payload);
        const std::uint16_t* sc = waveUniform(s_rec.scales);
        const unsigned bf = part * width;
        const unsigned bl = (bf < blocks) ? min(blocks, bf + width) : bf;
        const unsigned out_off = role * 16u * 32u;
        float acc = 0.0f;
        if (rdy && part < r_parts && bf < bl) {
            const auto pay_view = full_hc_native::makeSlcBufferView(pay);
            const auto sc_view = full_hc_native::makeSlcBufferView(sc);
            std::uint32_t elem = bf * S + col;
            int4 w_cur = full_hc_native::slcBufLoadInt4(pay_view, elem * 32u + half_part * 16u);
            std::uint16_t s_cur = full_hc_native::slcBufLoadU16(sc_view, elem << 1);
            unsigned b = bf;
#pragma unroll 1
            for (; b + 1u < bl; ++b) {
                const std::uint32_t next_elem = elem + S;
                const int4 w_nxt = full_hc_native::slcBufLoadInt4(pay_view, next_elem * 32u + half_part * 16u);
                const std::uint16_t s_nxt = full_hc_native::slcBufLoadU16(sc_view, next_elem << 1);
                const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_lds[b].codes);
                const int4 aq = ldsLoadInt4(a128, half_part);
                int d = 0;
                d = rocm_integer_contract::signedDot4(aq.x, w_cur.x, d);
                d = rocm_integer_contract::signedDot4(aq.y, w_cur.y, d);
                d = rocm_integer_contract::signedDot4(aq.z, w_cur.z, d);
                d = rocm_integer_contract::signedDot4(aq.w, w_cur.w, d);
                const int full = full_hc_native::prefixPairSumXor1(d);
                if (half_part == 0u) {
                    const float ws = __half2float(__ushort_as_half(s_cur));
                    const float contrib = device_native_quantised_contract::singleScaleBlock(full, ws, q8_lds[b].scale);
                    acc = rocm_native_quantised_accumulate_rn(acc, contrib);
                }
                w_cur = w_nxt; s_cur = s_nxt; elem = next_elem;
            }
            {
                const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_lds[b].codes);
                const int4 aq = ldsLoadInt4(a128, half_part);
                int d = 0;
                d = rocm_integer_contract::signedDot4(aq.x, w_cur.x, d);
                d = rocm_integer_contract::signedDot4(aq.y, w_cur.y, d);
                d = rocm_integer_contract::signedDot4(aq.z, w_cur.z, d);
                d = rocm_integer_contract::signedDot4(aq.w, w_cur.w, d);
                const int full = full_hc_native::prefixPairSumXor1(d);
                if (half_part == 0u) {
                    const float ws = __half2float(__ushort_as_half(s_cur));
                    const float contrib = device_native_quantised_contract::singleScaleBlock(full, ws, q8_lds[b].scale);
                    acc = rocm_native_quantised_accumulate_rn(acc, contrib);
                }
            }
        }
        if (half_part == 0u)
            s_parts[out_off + part * 32u + col_in_32] = acc;
    }
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

    if (tid < 32u) {
        float gf = 0.0f, uf = 0.0f;
        fastFoldGateUpParts(s_parts, parts, parts, tid, gf, uf);
        float* gate_partials_out = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
        asGlobal(gate_partials_out)[std::size_t(routes) * F + col_base + tid] =
            decode_equivalent::swigluValue(gf, uf);
    }
}

/**
 * @brief Compile-time specialized Phase-2 32-column Shared Gate+Up for ANY codebook SharedGateCB.
 *
 * Dispatches Q8_0 (19) to the dedicated 2-half-wave 1024B/wave kernel; for Q6_K (8) and all other
 * codebooks, runs all 16 waves (waves 0..7 = Gate, 8..15 = Up, 2 parts/wave x 32 contiguous cols)
 * using 2-in-flight software-pipelined compile-time decode and optional AS3 LDS IQ-grid staging.
 */
template<std::uint8_t SharedGateCB>
__device__ __forceinline__ void fastSharedGateUpTile32Specialized(
    const NativeLayoutRouterFFNArgs& args,
    FastFFNSuffixScratch& scratch,
    rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<float> s_parts,
    unsigned avail_bytes,
    unsigned tile)
{
    if constexpr (SharedGateCB == 19u) {
        (void)scratch; (void)decoder; (void)avail_bytes;
        fastSharedGateUpTile32(args, q8_lds, s_parts, tile);
        return;
    } else {
        const unsigned tid = threadIdx.x;
        const unsigned wave = waveUniform(tid >> 6);
        const unsigned lane = lane64();
        const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
        const unsigned S = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(shared_columns)));
        const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
        const unsigned routes = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(top_k)));
        const unsigned blocks = H >> 5;
        const unsigned col_base = tile << 5;
        const unsigned policy_parts = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_gate_policy));
        const std::uint32_t mask = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_gate));
        const bool is_up_wave = waveUniform(wave >= 8u);
        const unsigned sub_p = lane >> 5;
        const unsigned col_in_32 = lane & 31u;
        const unsigned part_id = ((wave & 7u) << 1) | sub_p;
        const unsigned col = col_base + col_in_32;

        constexpr unsigned kGridBytes = fastIQGridBytes<SharedGateCB>();
        auto iq_grid_lds = reinterpret_cast<LdsPtr<unsigned char>>(s_parts) + 4096u;
        const bool use_lds_grid = (kGridBytes > 0u) && waveUniform(avail_bytes >= 4096u + kGridBytes);
        if constexpr (kGridBytes > 0u) {
            if (use_lds_grid) {
                fastStageIQGridToLds<SharedGateCB>(decoder, iq_grid_lds, tid);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }

        const FastPhaseProjection rec = makeFastProjectionDesc(
            is_up_wave ? LLAMINAR_FAST_FFN_FIELD(shared_up) : LLAMINAR_FAST_FFN_FIELD(shared_gate),
            policy_parts, mask, H);
        if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != SharedGateCB, 0))
            __builtin_trap();
        const unsigned r_parts = waveUniform(rec.parts);
        const unsigned r_width = waveUniform(rec.partition_blocks);
        float acc = 0.0f;
        if (waveUniform(rec.ready) && part_id < r_parts && col < S) {
            const unsigned bf = part_id * r_width;
            const unsigned bl = (bf < blocks) ? min(blocks, bf + r_width) : bf;
            if constexpr (kGridBytes > 0u) {
                acc = use_lds_grid
                    ? fastCompactPartitionPipelined<SharedGateCB, true>(
                        decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                        waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                        col, S, bf, bl, q8_lds, iq_grid_lds)
                    : fastCompactPartitionColdGlobalGrid<SharedGateCB>(
                        decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                        waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                        col, S, bf, bl, q8_lds);
            } else {
                acc = fastCompactPartitionPipelined<SharedGateCB, false>(
                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                    col, S, bf, bl, q8_lds, nullptr);
            }
        }
        s_parts[((is_up_wave ? 16u : 0u) + part_id) * 32u + col_in_32] = acc;
        if (lane == 0u && (wave == 0u || wave == 8u))
            asLds<unsigned>(scratch.split_gate)[is_up_wave ? 1u : 0u] = r_parts;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < 32u && (col_base + tid) < S) {
            const unsigned g_p = min(16u, asLds<const unsigned>(scratch.split_gate)[0]);
            const unsigned u_p = min(16u, asLds<const unsigned>(scratch.split_gate)[1]);
            float gf = 0.0f, uf = 0.0f;
            fastFoldGateUpParts(s_parts, g_p, u_p, tid, gf, uf);
            asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(routes) * F + col_base + tid] =
                decode_equivalent::swigluValue(gf, uf);
        }
    }
}

/**
 * @brief Dedicated Phase-2 32-column all-19-codebook Shared Gate+Up (waves 0..7 = Gate, 8..15 = Up, all 64 lanes!).
 *
 * Runs concurrently with TopK+RoutedGateUp on `S/32` CTAs for non-Q8_0 shared experts (e.g., Q6_K on
 * UD-IQ4_XS): waves 0..7 compute Gate partitions 0..15 (2 parts/wave x 32 contiguous cols = 64 active lanes)
 * while waves 8..15 compute Up partitions 0..15 simultaneously in one pass with exact 0-ULP order.
 */
__device__ __forceinline__ void fastSharedGateUpTile32Dynamic(
    const NativeLayoutRouterFFNArgs& args,
    FastFFNSuffixScratch& scratch,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<float> s_parts,
    unsigned tile)
{
    const unsigned tid = threadIdx.x;
    const unsigned wave = waveUniform(tid >> 6);
    const unsigned lane = lane64();
    const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
    const unsigned S = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(shared_columns)));
    const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
    const unsigned routes = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(top_k)));
    const unsigned blocks = H >> 5;
    const unsigned col_base = tile << 5;
    const unsigned policy_parts = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_gate_policy));
    const std::uint32_t mask = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_gate));
    const bool is_up_wave = waveUniform(wave >= 8u);
    const unsigned sub_p = lane >> 5;
    const unsigned col_in_32 = lane & 31u;
    const unsigned part_id = ((wave & 7u) << 1) | sub_p;
    const unsigned col = col_base + col_in_32;

    const FastPhaseProjection rec = makeFastProjectionDesc(
        is_up_wave ? LLAMINAR_FAST_FFN_FIELD(shared_up) : LLAMINAR_FAST_FFN_FIELD(shared_gate),
        policy_parts, mask, H);
    const unsigned r_parts = waveUniform(rec.parts);
    const unsigned r_width = waveUniform(rec.partition_blocks);
    float acc = 0.0f;
    if (waveUniform(rec.ready) && part_id < r_parts && col < S) {
        const unsigned bf = part_id * r_width;
        const unsigned bl = (bf < blocks) ? min(blocks, bf + r_width) : bf;
        acc = fastPartitionDynamicLds(
            waveUniform(rec.codebook), asLds<const FastIQTablesLds>(&scratch.iq_tables),
            waveUniform(rec.payload), waveUniform(rec.scales),
            waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
            col, S, bf, bl, q8_lds);
    }
    s_parts[((is_up_wave ? 16u : 0u) + part_id) * 32u + col_in_32] = acc;
    if (lane == 0u && (wave == 0u || wave == 8u))
        asLds<unsigned>(scratch.split_gate)[is_up_wave ? 1u : 0u] = r_parts;
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    if (tid < 32u && (col_base + tid) < S) {
        const unsigned g_p = min(16u, asLds<const unsigned>(scratch.split_gate)[0]);
        const unsigned u_p = min(16u, asLds<const unsigned>(scratch.split_gate)[1]);
        float gf = 0.0f, uf = 0.0f;
        for (unsigned p = 0u; p < g_p; ++p)
            gf = rocm_native_quantised_accumulate_rn(gf, s_parts[p * 32u + tid]);
        for (unsigned p = 0u; p < u_p; ++p)
            uf = rocm_native_quantised_accumulate_rn(uf, s_parts[(16u + p) * 32u + tid]);
        asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(routes) * F + col_base + tid] =
            fastDynamicSwiglu(gf, uf);
    }
}

/**
 * @brief Compact, L1I-resident Router + 2-col parallel Shared Gate/Up + Shared Input Gate.
 */
template<std::uint8_t SharedCB, bool CompactFastPath = false>
__device__ __forceinline__ void fastRouterAndSharedPhase(
    const NativeLayoutRouterFFNArgs& args,
    FastFFNSuffixScratch& scratch,
    rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<FastQ8Block48> q8_lds,
    LdsPtr<std::uint32_t> h2_lds,
    unsigned avail_after_hidden,
    bool defer_shared_to_p2 = false)
{
    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned gdim = gridDim.x;
    const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
    const unsigned S = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(shared_columns)));
    const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
    const unsigned routes = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(top_k)));
    const unsigned experts = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(experts)));

    const float* hidden_ptr = waveUniform(LLAMINAR_FAST_FFN_FIELD(hidden));
    const float4* hidden4 = reinterpret_cast<const float4*>(hidden_ptr);
    const unsigned wave = waveUniform(tid >> 6);
    const unsigned lane = lane64();
    const unsigned blocks = H >> 5;

    const unsigned pair_count = H >> 1;
    const unsigned u_pairs = waveUniform(pair_count);
    const unsigned part_pairs = (u_pairs + 7u) >> 3;
    const unsigned part_q4 = CompactFastPath ? 40u : (part_pairs >> 2);
    const unsigned part_stride = CompactFastPath ? 41u : (part_q4 + 1u);
    const unsigned row_q4 = CompactFastPath ? 320u : (u_pairs >> 2);
    const auto router_rows = NativeLayoutDownGeometry::rows(experts, bid, gdim);
    const unsigned nl = waveUniform(router_rows.end - router_rows.begin);
    const __half2* w_all = reinterpret_cast<const __half2*>(waveUniform(LLAMINAR_FAST_ROUTER_FIELD(router_weights)));
    const auto* w32_all = reinterpret_cast<const std::uint32_t*>(w_all);
    const unsigned h2_bytes_pad = 8u * part_stride * 16u;
    const unsigned router_lds_avail_pad = (avail_after_hidden > h2_bytes_pad) ? (avail_after_hidden - h2_bytes_pad) : 0u;
    const unsigned total_q4 = nl * row_q4;
    const bool router_1b_ok = waveUniform(
        (nl > 0u) && (nl <= 12u) && (part_q4 > 0u) && ((part_pairs & 3u) == 0u) && (part_pairs * 8u == u_pairs) &&
        ((reinterpret_cast<std::uintptr_t>(w32_all) & 15u) == 0u) &&
        (total_q4 <= 3072u) && (router_lds_avail_pad >= nl * 8u * part_stride * 16u));
    if constexpr (CompactFastPath) {
        if (__builtin_expect(!router_1b_ok || (part_pairs >> 2) != 40u || !defer_shared_to_p2 || (H >> 2) > 640u, 0))
            __builtin_trap();
    }
    const bool use_1b_4simd_router = CompactFastPath ? true : router_1b_ok;

    const bool overlap_sh_gate = CompactFastPath ? waveUniform(bid == gdim - 1u)
                                                 : waveUniform((bid == gdim - 1u) && ((H >> 2) <= 640u));
    const bool overlap_bank_dot = use_1b_4simd_router;
    const bool is_part40 = CompactFastPath ? true : waveUniform(part_q4 == 40u);
    FastDiv32 div_pq4{0u, 0u};
    if constexpr (!CompactFastPath) {
        div_pq4 = FastDiv32::make((use_1b_4simd_router && !is_part40) ? part_q4 : 1u);
    }

    // Issue L2-hot hidden4 load FIRST (vmcnt FIFO slot 0), THEN issue <=3 cold HBM2 1024B-burst
    // non-temporal router weight loads (slots 1..3). Because total_q4 = nl * 320 >= 320 is always a
    // multiple of 64 in CompactFastPath, unconditional clamped rw0 & rw1 plus wave-uniform rw2 keep
    // ZERO CFG splits between h_val0 -> rw0 -> rw1 -> fastQuantizeFourLds -> st_rw(0), guaranteeing
    // SIInsertWaitcnts emits vmcnt(2) before fastQuantizeFourLds and vmcnt(1) before st_rw(0)!
    const unsigned h_quads = H >> 2;
    const bool single_hidden_pass = CompactFastPath ? true : waveUniform(h_quads <= 1024u);
    const unsigned wave_base_tid = waveUniform(wave << 6);
    const bool wave_h = waveUniform(wave_base_tid < h_quads);
    const bool wave_rw0 = waveUniform(wave_base_tid < total_q4);
    const bool wave_rw1 = waveUniform(wave_base_tid + 1024u < total_q4);
    const bool wave_rw2 = waveUniform(wave_base_tid + 2048u < total_q4);
    float4 h_val0{};
    if constexpr (CompactFastPath) {
        if (wave_h) {
            const unsigned h_idx = ((h_quads & 63u) == 0u || tid < h_quads) ? tid : 0u;
            h_val0 = globalWeight<float4>(hidden4 + h_idx);
        }
    } else if (single_hidden_pass && tid < h_quads) {
        h_val0 = globalWeight<float4>(hidden4 + tid);
    }

    int4 rw0{}, rw1{}, rw2{};
    if (use_1b_4simd_router) {
        const auto* w_base4 = reinterpret_cast<const int4*>(w32_all + std::size_t(router_rows.begin) * u_pairs);
        if constexpr (CompactFastPath) {
            const unsigned idx0 = wave_rw0 ? tid : 0u;
            const unsigned idx1 = wave_rw1 ? (tid + 1024u) : 0u;
            rw0 = full_hc_native::ntWeightRead<int4>(w_base4 + idx0);
            rw1 = full_hc_native::ntWeightRead<int4>(w_base4 + idx1);
            if (wave_rw2) rw2 = full_hc_native::ntWeightRead<int4>(w_base4 + tid + 2048u);
        } else {
            if (tid < total_q4) rw0 = full_hc_native::ntWeightRead<int4>(w_base4 + tid);
            if (tid + 1024u < total_q4) rw1 = full_hc_native::ntWeightRead<int4>(w_base4 + tid + 1024u);
            if (tid + 2048u < total_q4) rw2 = full_hc_native::ntWeightRead<int4>(w_base4 + tid + 2048u);
        }
    }

    const auto store_h2_quad = [&](unsigned quad, float4 val) {
        fastQuantizeFourLds(val, quad, q8_lds);
        unsigned h2_idx = quad * 2u;
        if (use_1b_4simd_router) {
            const unsigned q4 = quad >> 1;
            unsigned p_idx = 0u, j_idx = 0u;
            if constexpr (CompactFastPath) {
                p_idx = (q4 * 3277u) >> 17; j_idx = q4 - p_idx * 40u;
            } else {
                if (is_part40) { p_idx = (q4 * 3277u) >> 17; j_idx = q4 - p_idx * 40u; }
                else div_pq4.divmod(q4, p_idx, j_idx);
            }
            h2_idx = ((p_idx * part_stride + j_idx) << 2) | ((quad & 1u) << 1);
        }
        ldsStoreHalf2(h2_lds, h2_idx, make_half2(__float2half_rn(val.x), __float2half_rn(val.y)));
        ldsStoreHalf2(h2_lds, h2_idx + 1u, make_half2(__float2half_rn(val.z), __float2half_rn(val.w)));
    };
    if constexpr (CompactFastPath) {
        if (wave_h && ((h_quads & 63u) == 0u || tid < h_quads)) store_h2_quad(tid, h_val0);
    } else {
#pragma unroll 1
        for (unsigned quad = tid; quad < h_quads; quad += 1024u) {
            const float4 val = (single_hidden_pass && quad == tid) ? h_val0 : globalWeight<float4>(hidden4 + quad);
            store_h2_quad(quad, val);
        }
    }
    const auto run_overlap_sh_gate = [&]() {
        const unsigned bank = wave - 11u;
        const auto* a = reinterpret_cast<const float4*>(hidden_ptr);
        const auto* b = reinterpret_cast<const float4*>(waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_input_gate)));
        float sum = 0.0f;
        unsigned i = lane + bank * 64u;
        if (i < h_quads) {
            float4 ac = globalWeight<float4>(a + i);
            float4 bc = globalWeight<float4>(b + i);
#pragma unroll 1
            for (; i + 256u < h_quads; i += 256u) {
                const float4 an = globalWeight<float4>(a + i + 256u);
                const float4 bn = globalWeight<float4>(b + i + 256u);
                sum += ac.x * bc.x + ac.y * bc.y + ac.z * bc.z + ac.w * bc.w;
                ac = an; bc = bn;
            }
            sum += ac.x * bc.x + ac.y * bc.y + ac.z * bc.z + ac.w * bc.w;
        }
        sum = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(sum);
        if (lane == 0u) asLds<float>(scratch.split_gate)[bank] = sum;
    };
    if constexpr (!CompactFastPath) {
        if (!use_1b_4simd_router && overlap_sh_gate && wave >= 11u && wave < 15u) run_overlap_sh_gate();
    }
    if (use_1b_4simd_router) {
        auto lds_w = reinterpret_cast<LdsPtr<RawInt4>>(
            reinterpret_cast<LdsPtr<unsigned char>>(h2_lds) + h2_bytes_pad);
        const auto st_rw_uncond = [&](unsigned idx, int4 wv) {
            unsigned ep = 0u, j = 0u;
            if constexpr (CompactFastPath) {
                ep = (idx * 3277u) >> 17; j = idx - ep * 40u;
            } else {
                if (is_part40) { ep = (idx * 3277u) >> 17; j = idx - ep * 40u; }
                else div_pq4.divmod(idx, ep, j);
            }
            ldsStoreInt4(lds_w, ep * part_stride + j, wv);
        };
        if constexpr (CompactFastPath) {
            if (wave_rw0) st_rw_uncond(tid, rw0);
            if (wave_rw1) st_rw_uncond(tid + 1024u, rw1);
            if (wave_rw2) st_rw_uncond(tid + 2048u, rw2);
        } else {
            if (tid < total_q4) st_rw_uncond(tid, rw0);
            if (tid + 1024u < total_q4) st_rw_uncond(tid + 1024u, rw1);
            if (tid + 2048u < total_q4) st_rw_uncond(tid + 2048u, rw2);
        }
    }
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    if constexpr (!CompactFastPath) {
        if (!use_1b_4simd_router && overlap_sh_gate && wave == 15u) {
            const float seed = (lane < 4u) ? asLds<const float>(scratch.split_gate)[lane] : 0.0f;
            const float value = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(seed);
            if (lane == 0u) asGlobal(LLAMINAR_FAST_FFN_FIELD(down_partials))[0] = value;
        }
    }

    float* router_logits_out = waveUniform(LLAMINAR_FAST_ROUTER_FIELD(router_logits));
    float* gate_partials_out = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));

    // 1-Batch 4-SIMD contiguous 1024B-burst Router (5.0 us/L, 523 GB/s, 0-ULP bit-exact!):
    // Waves 0..3 (1 wave per SIMD) each compute 2..3 experts packed 8 lanes/expert (0 bank conflicts!),
    // with 5-way LDS read-ahead on part_q4==40 hiding ds_read_b128 latency completely, while wave 15
    // overlaps fastAcquireValidatedBank concurrently (0.00 us overhead!).
    {
        if (use_1b_4simd_router) {
            if (wave < 4u) {
                // Balanced 4-wave split: nl=9 -> (3, 2, 2, 2) using all 4 SIMDs instead of (3, 3, 3, 0)!
                const unsigned e_start = (wave * nl) >> 2;
                const unsigned e_end = ((wave + 1u) * nl) >> 2;
                const unsigned cnt = e_end - e_start;
                auto lds_w_ro = reinterpret_cast<LdsPtr<const RawInt4>>(
                    reinterpret_cast<LdsPtr<unsigned char>>(h2_lds) + h2_bytes_pad);
                auto h2_lds4 = reinterpret_cast<LdsPtr<const RawInt4>>(h2_lds);
                float acc = 0.0f;
                if (lane < cnt * 8u) {
                    const unsigned ep = (e_start << 3) + lane;
                    const unsigned wb_i = ep * part_stride;
                    const unsigned hb_i = (lane & 7u) * part_stride;
                    if (CompactFastPath || is_part40) {
#pragma unroll 1
                        for (unsigned j = 0u; j < 40u; j += 5u) {
                            int4 wl[5], xl[5];
#pragma unroll
                            for (unsigned u = 0u; u < 5u; ++u) {
                                wl[u] = ldsLoadInt4(lds_w_ro, wb_i + j + u);
                                xl[u] = ldsLoadInt4(h2_lds4, hb_i + j + u);
                            }
#pragma unroll
                            for (unsigned u = 0u; u < 5u; ++u) {
                                acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl[u].x), static_cast<std::uint32_t>(wl[u].x), acc);
                                acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl[u].y), static_cast<std::uint32_t>(wl[u].y), acc);
                                acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl[u].z), static_cast<std::uint32_t>(wl[u].z), acc);
                                acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl[u].w), static_cast<std::uint32_t>(wl[u].w), acc);
                            }
                        }
                    } else if constexpr (!CompactFastPath) {
#pragma unroll 1
                        for (unsigned j = 0u; j < part_q4; ++j) {
                            const int4 wl = ldsLoadInt4(lds_w_ro, wb_i + j);
                            const int4 xl = ldsLoadInt4(h2_lds4, hb_i + j);
                            acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl.x), static_cast<std::uint32_t>(wl.x), acc);
                            acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl.y), static_cast<std::uint32_t>(wl.y), acc);
                            acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl.z), static_cast<std::uint32_t>(wl.z), acc);
                            acc = router_native::router_fp16_fdot2_pair(static_cast<std::uint32_t>(xl.w), static_cast<std::uint32_t>(wl.w), acc);
                        }
                    }
                }
                const float val = router_native::router_fp16_reduce_kparts8(acc);
                if ((lane & 7u) == 0u && (lane >> 3) < cnt)
                    asGlobal(router_logits_out)[router_rows.begin + e_start + (lane >> 3)] = val;
            } else if (overlap_sh_gate && wave >= 11u && wave < 15u) {
                run_overlap_sh_gate();
            } else if (wave == 15u) {
                {
                    auto* rt = reinterpret_cast<DeviceMoELayerRuntimeView*>(LLAMINAR_FAST_FFN_FIELD(runtime));
                    fastAcquireValidatedBank(
                        asLds<FastValidatedRuntimeBank>(&scratch.bank), rt, experts, routes, true, args.ffn.original, lane);
                }
                if constexpr (!CompactFastPath) {
                    if (bid == gdim - 1u && !overlap_sh_gate) {
                        const float value = fastSharedGate256(
                            hidden_ptr, LLAMINAR_FAST_FFN_FIELD(shared_input_gate), H, lane);
                        if (lane == 0u) asGlobal(LLAMINAR_FAST_FFN_FIELD(down_partials))[0] = value;
                    }
                }
            }
            if (overlap_sh_gate) {
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (wave == 15u) {
                    const float seed = (lane < 4u) ? asLds<const float>(scratch.split_gate)[lane] : 0.0f;
                    const float value = moe_wave_contract::rocm_moe_wave_reduce_sum_f32(seed);
                    if (lane == 0u) asGlobal(LLAMINAR_FAST_FFN_FIELD(down_partials))[0] = value;
                }
            }
        } else if constexpr (!CompactFastPath) {
            const unsigned epw = (nl <= 16u) ? 1u : ((nl <= 32u) ? 2u : ((nl <= 64u) ? 4u : 8u));
            const unsigned router_waves = (nl + epw - 1u) / epw;
            const unsigned scalar = (bid == gdim - 1u && !overlap_sh_gate) ? 1u : 0u;
            const unsigned r_total = router_waves + scalar;
#pragma unroll 1
            for (unsigned task = wave; task < r_total; task += 16u) {
                if (task < router_waves) {
                    const unsigned sub = lane >> 3;
                    const unsigned e_local = task * epw + sub;
                    const unsigned part = lane & 7u;
                    const bool valid_e = (sub < epw) && (e_local < nl);
                    float acc = 0.0f;
                    if (valid_e) {
                        const unsigned expert = router_rows.begin + e_local;
                        const unsigned k0 = part * part_pairs;
                        const unsigned k1 = min(k0 + part_pairs, u_pairs);
                        const std::uint32_t* w32 = w32_all + std::size_t(expert) * u_pairs;
                        unsigned i = k0;
                        if (((reinterpret_cast<std::uintptr_t>(w32 + k0) & 15u) == 0u) && ((k0 & 3u) == 0u)) {
#pragma unroll 1
                            for (; i + 3u < k1; i += 4u) {
                                const uint4 wv = globalWeight<uint4>(w32 + i);
                                const std::uint32_t x0 = h2_lds[i + 0u];
                                const std::uint32_t x1 = h2_lds[i + 1u];
                                const std::uint32_t x2 = h2_lds[i + 2u];
                                const std::uint32_t x3 = h2_lds[i + 3u];
                                acc = router_native::router_fp16_fdot2_pair(x0, wv.x, acc);
                                acc = router_native::router_fp16_fdot2_pair(x1, wv.y, acc);
                                acc = router_native::router_fp16_fdot2_pair(x2, wv.z, acc);
                                acc = router_native::router_fp16_fdot2_pair(x3, wv.w, acc);
                            }
                        }
                        for (; i < k1; ++i)
                            acc = router_native::router_fp16_fdot2_pair(h2_lds[i], globalWeight<std::uint32_t>(w32 + i), acc);
                    }
                    const float val = router_native::router_fp16_reduce_kparts8(acc);
                    if (part == 0u && valid_e) asGlobal(router_logits_out)[router_rows.begin + e_local] = val;
                } else {
                    const float value = fastSharedGate256(
                        hidden_ptr, LLAMINAR_FAST_FFN_FIELD(shared_input_gate), H, lane);
                    if (lane == 0u) asGlobal(LLAMINAR_FAST_FFN_FIELD(down_partials))[0] = value;
                }
            }
        }
    }
    if constexpr (CompactFastPath) {
        return;
    } else {
    if (!overlap_bank_dot && wave == 15u) {
        auto* rt = reinterpret_cast<DeviceMoELayerRuntimeView*>(LLAMINAR_FAST_FFN_FIELD(runtime));
        fastAcquireValidatedBank(
            asLds<FastValidatedRuntimeBank>(&scratch.bank), rt, experts, routes, true, args.ffn.original, lane);
    }
    if (defer_shared_to_p2) return;

    const auto shared_rows = NativeLayoutDownGeometry::rows(S, bid, gdim);
    const unsigned ns = waveUniform(shared_rows.end - shared_rows.begin);
    const unsigned shared_tasks = (ns + 1u) >> 1;
    if constexpr (SharedCB == kFastDynamicCodebook) {
#pragma unroll 1
        for (unsigned stask = wave; stask < shared_tasks; stask += 16u) {
            const unsigned local_first = stask * 2u;
            const bool paired = waveUniform((local_first + 1u) < ns);
            const unsigned u_local_first = waveUniform(local_first);
            const unsigned u_ns = waveUniform(ns);
            const unsigned u_sh_begin = waveUniform(shared_rows.begin);
            const unsigned policy_parts = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_gate_policy));
            const std::uint32_t mask = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_gate));
            float gf = 0.0f, uf = 0.0f;
#pragma unroll 1
            for (unsigned r_idx = 0u; r_idx < 2u; ++r_idx) {
                const FastPhaseProjection rec = makeFastProjectionDesc(
                    (r_idx == 0u) ? LLAMINAR_FAST_FFN_FIELD(shared_gate) : LLAMINAR_FAST_FFN_FIELD(shared_up),
                    policy_parts, mask, H);
                const unsigned parts = waveUniform(rec.parts);
                const unsigned width = waveUniform(rec.partition_blocks);
                const unsigned cur_lane = threadIdx.x & 63u;
                const unsigned cur_col = cur_lane & 1u;
                const unsigned cur_role = (cur_lane >> 1) & 1u;
                const unsigned cur_part = cur_lane >> 2;
                const unsigned local_row = u_local_first + cur_col;
                float partial = 0.0f;
                if (local_row < u_ns && cur_role == r_idx && waveUniform(rec.ready) && cur_part < parts) {
                    const unsigned bf = cur_part * width;
                    const unsigned bl = (bf < blocks) ? min(blocks, bf + width) : bf;
                    partial = fastPartitionDynamicLds(
                        waveUniform(rec.codebook),
                        asLds<const FastIQTablesLds>(&scratch.iq_tables),
                        waveUniform(rec.payload), waveUniform(rec.scales),
                        waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                        u_sh_begin + local_row, S, bf, bl, q8_lds);
                }
                const unsigned lane_after = threadIdx.x & 63u;
                const float folded = __builtin_expect(paired, 1)
                    ? fastFoldFourColumns(partial, parts, lane_after)
                    : fastFoldStrided(partial, parts, r_idx * 2u, 4u);
                if (r_idx == 0u) gf = folded;
                else uf = __builtin_expect(paired, 1) ? moe_wave_contract::rowShiftNativeBits<2>(folded) : folded;
            }
            const unsigned lane_out = threadIdx.x & 63u;
            if (lane_out < 2u && (u_local_first + lane_out) < u_ns) {
                const unsigned col_n = u_sh_begin + u_local_first + lane_out;
                asGlobal(gate_partials_out)[std::size_t(routes) * F + col_n] =
                    fastDynamicSwiglu(gf, uf);
            }
        }
    } else if (shared_tasks > 0u) {
        const unsigned policy_parts = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_gate_policy));
        const std::uint32_t mask = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_gate));
        const FastPhaseProjection s_g_rec = makeFastProjectionDesc(LLAMINAR_FAST_FFN_FIELD(shared_gate), policy_parts, mask, H);
        const FastPhaseProjection s_u_rec = makeFastProjectionDesc(LLAMINAR_FAST_FFN_FIELD(shared_up), policy_parts, mask, H);
        if (__builtin_expect((s_g_rec.ready && waveUniform(s_g_rec.codebook) != SharedCB) ||
                             (s_u_rec.ready && waveUniform(s_u_rec.codebook) != SharedCB), 0))
            __builtin_trap();
        const bool g_ready = waveUniform(s_g_rec.ready);
        const bool u_ready = waveUniform(s_u_rec.ready);
        const unsigned parts = waveUniform(s_g_rec.parts);
        const unsigned width = waveUniform(s_g_rec.partition_blocks);
#pragma unroll 1
        for (unsigned stask = wave; stask < shared_tasks; stask += 16u) {
            const unsigned local_first = stask * 2u;
            const bool paired = waveUniform((local_first + 1u) < ns);
            const unsigned col = lane & 1u;
            const unsigned role = (lane >> 1) & 1u;
            const unsigned part = lane >> 2;
            const unsigned local_row = local_first + col;
            const bool is_up = (role != 0u);
            float partial = 0.0f;
            if (local_row < ns && (is_up ? u_ready : g_ready) && part < parts) {
                const unsigned bf = part * width;
                const unsigned bl = (bf < blocks) ? min(blocks, bf + width) : bf;
                partial = fastPartition<SharedCB>(
                    decoder,
                    is_up ? s_u_rec.payload : s_g_rec.payload,
                    is_up ? s_u_rec.scales : s_g_rec.scales,
                    is_up ? s_u_rec.mins : s_g_rec.mins,
                    is_up ? s_u_rec.emins : s_g_rec.emins,
                    is_up ? s_u_rec.metadata_layout : s_g_rec.metadata_layout,
                    shared_rows.begin + local_row, S, bf, bl, q8_lds);
            }
            float gf, uf;
            if (__builtin_expect(paired, 1)) {
                gf = fastFoldFourColumns(partial, parts, lane);
                uf = moe_wave_contract::rowShiftNativeBits<2>(gf);
            } else {
                gf = fastFoldStrided(partial, parts, 0u, 4u);
                uf = fastFoldStrided(partial, parts, 2u, 4u);
            }
            if (lane < 2u && (local_first + lane) < ns) {
                const unsigned col_n = shared_rows.begin + local_first + lane;
                asGlobal(gate_partials_out)[std::size_t(routes) * F + col_n] =
                    decode_equivalent::swigluValue(gf, uf);
            }
        }
    }
    }
}

/**
 * @brief Zero-barrier-setup 1-tile 4-col x 16-part peeled 2-block-pipelined paired Gate+Up.
 */
template<std::uint8_t GateCB, bool AllowExpanded, bool CompactFastPath = false, std::uint8_t UpCB = GateCB>
__device__ __forceinline__ void fastRoutedGateUpPhase(
    FastFFNSuffixScratch& scratch,
    rocm_q8_residual::NativeDecoder& decoder,
    unsigned cohorts,
    unsigned cohort,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<unsigned char> panel_lds,
    unsigned panel_lds_bytes,
    unsigned explicit_owners = 0u,
    unsigned explicit_rank = 0u,
    bool grid_prestaged = false)
{
    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned gdim = gridDim.x;
    const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
    const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
    const unsigned routes = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(top_k)));
    const unsigned blocks = H >> 5;

    if constexpr (CompactFastPath && GateCB == 5u && UpCB == 5u && !AllowExpanded) {
        if (__builtin_expect(explicit_owners == 0u || cohorts != routes, 0)) __builtin_trap();
        const unsigned first = (explicit_rank * F) / explicit_owners;
        const unsigned last = ((explicit_rank + 1u) * F) / explicit_owners;
        const unsigned count = last - first;
        if (count == 0u) return;
        const unsigned wave = waveUniform(tid >> 6);
        const unsigned lane = lane64();
        auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
        const int expert = waveUniform(asLds<const int>(scratch.selection.selected_ids)[cohort]);
        const unsigned expert_count = waveUniform(bank->expert_count);
        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(cohort) * F + o] = 0.0f;
            return;
        }
        const FastGateUpDescPair pair = makeFastGateUpDescPair<5u, false>(
            waveUniform(bank->experts), waveUniform(bank->local_compute_mask), static_cast<unsigned>(expert),
            waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_gate_policy)),
            waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_gate)), H);
        if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(cohort) * F + o] = 0.0f;
            return;
        }
        if (__builtin_expect(!pair.gate.ready || !pair.up.ready || pair.gate.codebook != 5u || pair.up.codebook != 5u ||
                             pair.gate.parts != 16u || pair.up.parts != 16u || pair.gate.partition_blocks != 5u ||
                             blocks != 80u || count > 32u, 0))
            __builtin_trap();
        const bool is_up_wave = waveUniform(wave >= 8u);
        const unsigned part_id = waveUniform(wave & 7u) * 2u + (lane >> 5);
        const unsigned lc = lane & 31u;
        const std::uint8_t* pay = waveUniform(is_up_wave ? pair.up.payload : pair.gate.payload);
        const std::uint16_t* sc = waveUniform(is_up_wave ? pair.up.scales : pair.gate.scales);
        const std::uint16_t* mn = waveUniform(is_up_wave ? pair.up.mins : pair.gate.mins);
        const std::uint8_t mlay = waveUniform(is_up_wave ? pair.up.metadata_layout : pair.gate.metadata_layout);
        const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(mlay) ==
                                       NativeQuantisedMetadataRepresentation::SuperblockCoded);
        const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(mlay));
        const unsigned bit_shift = waveUniform(nativeQuantisedLayoutCodeBitShift(mlay));
        const unsigned b0 = part_id * 5u;

        float acc = 0.0f;
        if (lc < count) {
            const unsigned col = first + lc;
            const std::size_t e0 = std::size_t(b0) * F + col;
            if (__builtin_expect(coded, 1)) {
                // Zero-clamp slc-only (L1-cached, L2-bypass) 2-in-flight Q4_K pipeline (16 VMEM/SIMD exact cap).
                // Keep coalesced 4B superblock mins non-temporal (glc+slc) so L1 stays strictly dedicated to
                // straddling 12-bit scales/payloads and skip duplicate sb_w1 loads when sb_idx4 == sb_idx0.
                const auto pay_view = full_hc_native::makeSlcBufferView(pay);
                const auto sc_view = full_hc_native::makeSlcBufferView(sc);
                const unsigned sb_idx0 = (b0 + sb_phase) >> 3;
                const unsigned sb_idx4 = (b0 + 4u + sb_phase) >> 3;
                const auto* mn32 = reinterpret_cast<const std::uint32_t*>(mn);
                const std::uint32_t sb_w0 = full_hc_native::ntWeightRead<std::uint32_t>(mn32 + std::size_t(sb_idx0) * F + col);
                const std::uint32_t sb_w1 = (sb_idx4 != sb_idx0)
                    ? full_hc_native::ntWeightRead<std::uint32_t>(mn32 + std::size_t(sb_idx4) * F + col)
                    : sb_w0;
                const auto load_q4_code = [&](unsigned k) -> std::uint32_t {
                    const std::uint32_t bit = bit_shift + (static_cast<std::uint32_t>(e0) + k * F) * 12u;
                    return full_hc_native::slcBufLoadU32(sc_view, bit >> 3);
                };
                int4 w0 = full_hc_native::slcBufLoadInt4(pay_view, (static_cast<std::uint32_t>(e0) + 0u * F) * 16u);
                std::uint32_t c0 = load_q4_code(0u);
                int4 w1 = full_hc_native::slcBufLoadInt4(pay_view, (static_cast<std::uint32_t>(e0) + 1u * F) * 16u);
                std::uint32_t c1 = load_q4_code(1u);

                const auto q4_step_coded = [&](unsigned k, int4 w, std::uint32_t cword) {
                    const auto* q8_blk = q8_lds + (b0 + k);
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    const int4 a0 = ldsLoadInt4(a128, 0u);
                    const int4 a1 = ldsLoadInt4(a128, 1u);
                    const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(a0.x, int(static_cast<std::uint32_t>(w.x) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.y, int(static_cast<std::uint32_t>(w.y) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.z, int(static_cast<std::uint32_t>(w.z) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.w, int(static_cast<std::uint32_t>(w.w) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.x, int((static_cast<std::uint32_t>(w.x) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.y, int((static_cast<std::uint32_t>(w.y) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.z, int((static_cast<std::uint32_t>(w.z) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.w, int((static_cast<std::uint32_t>(w.w) >> 4) & 0x0F0F0F0Fu), d);
                    float sc_f, mn_f;
                    const unsigned bit_off = (bit_shift + (static_cast<unsigned>((e0 + std::size_t(k) * F) & 1u) << 2u)) & 7u;
                    const std::uint32_t code12 = (cword >> bit_off) & 0xFFFu;
                    const std::uint32_t sb_w = (((b0 + k + sb_phase) >> 3) == sb_idx0) ? sb_w0 : sb_w1;
                    decodeCodedQ4K5KToFloat(code12, sb_w, sc_f, mn_f);
                    acc = rocm_native_quantised_commit_corrected_single_scale_block(
                        acc, d, sc_f, static_cast<std::int32_t>(act_meta.y),
                        mn_f, __builtin_bit_cast(float, act_meta.x));
                };
                q4_step_coded(0u, w0, c0);
                w0 = full_hc_native::slcBufLoadInt4(pay_view, (static_cast<std::uint32_t>(e0) + 2u * F) * 16u);
                c0 = load_q4_code(2u);
                q4_step_coded(1u, w1, c1);
                w1 = full_hc_native::slcBufLoadInt4(pay_view, (static_cast<std::uint32_t>(e0) + 3u * F) * 16u);
                c1 = load_q4_code(3u);
                q4_step_coded(2u, w0, c0);
                w0 = full_hc_native::slcBufLoadInt4(pay_view, (static_cast<std::uint32_t>(e0) + 4u * F) * 16u);
                c0 = load_q4_code(4u);
                q4_step_coded(3u, w1, c1);
                q4_step_coded(4u, w0, c0);
            } else {
                // Compact per-block path (legacy/unit layouts) keeps .text small.
#pragma unroll 1
                for (unsigned k = 0u; k < 5u; ++k) {
                    const std::size_t ek = e0 + std::size_t(k) * F;
                    const int4 w = full_hc_native::ntWeightRead<int4>(pay + ek * 16u);
                    const std::uint16_t sv = globalWeight<std::uint16_t>(sc + ek);
                    const std::uint16_t mv = globalWeight<std::uint16_t>(mn + ek);
                    const auto* q8_blk = q8_lds + (b0 + k);
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    const int4 a0 = ldsLoadInt4(a128, 0u);
                    const int4 a1 = ldsLoadInt4(a128, 1u);
                    const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(a0.x, int(static_cast<std::uint32_t>(w.x) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.y, int(static_cast<std::uint32_t>(w.y) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.z, int(static_cast<std::uint32_t>(w.z) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.w, int(static_cast<std::uint32_t>(w.w) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.x, int((static_cast<std::uint32_t>(w.x) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.y, int((static_cast<std::uint32_t>(w.y) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.z, int((static_cast<std::uint32_t>(w.z) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.w, int((static_cast<std::uint32_t>(w.w) >> 4) & 0x0F0F0F0Fu), d);
                    acc = rocm_native_quantised_commit_corrected_single_scale_block(
                        acc, d, __half2float(__ushort_as_half(sv)),
                        static_cast<std::int32_t>(act_meta.y),
                        __half2float(__ushort_as_half(mv)),
                        __builtin_bit_cast(float, act_meta.x));
                }
            }
        }

        auto zb_lds = asLds<float>(panel_lds);
        zb_lds[((is_up_wave ? 16u : 0u) + part_id) * 32u + lc] = acc;
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < count) {
            float gf = 0.0f, uf = 0.0f;
            fastFoldGateUpParts(zb_lds, 16u, 16u, tid, gf, uf);
            asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(cohort) * F + first + tid] =
                decode_equivalent::swigluValue(gf, uf);
        }
        return;
    }

    // Zero-meta-panel 16-wave split-Gate/Up CompactFastPath for ALL specialized codebooks
    // (IQ3_XXS, IQ4_XS, IQ2_S, IQ2_XS, IQ2_XXS, IQ4_NL, Q6_K, Q5_K, Q5_0, Q8_0, Q2_0, etc.,
    // plus mixed GateCB != UpCB pairs like UD-IQ1_S (IQ2_S, IQ2_XXS)).
    if constexpr (CompactFastPath && GateCB != kFastDynamicCodebook &&
                  !(GateCB == 5u && UpCB == 5u) && !AllowExpanded) {
        if (__builtin_expect(explicit_owners == 0u || cohorts != routes, 0)) __builtin_trap();
        const unsigned first = waveUniform((explicit_rank * F) / explicit_owners);
        const unsigned last = waveUniform(((explicit_rank + 1u) * F) / explicit_owners);
        const unsigned count = waveUniform(last - first);
        if (count == 0u) return;
        const unsigned wave = waveUniform(tid >> 6);
        const unsigned lane = lane64();
        auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
        const int expert = waveUniform(asLds<const int>(scratch.selection.selected_ids)[cohort]);
        const unsigned expert_count = waveUniform(bank->expert_count);
        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(cohort) * F + o] = 0.0f;
            return;
        }
        const bool is_up_wave = waveUniform(wave >= 8u);
        const unsigned part_id = ((wave & 7u) << 1) | (lane >> 5);
        const unsigned lc = lane & 31u;
        const DeviceMoEExpertDescriptorView* exp_row = waveUniform(bank->experts) + expert;
        bool is_local_native = false;
        FastPhaseProjection rec{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
        {
            using ScalarWords8 = unsigned __attribute__((ext_vector_type(8)));
            const std::uint64_t row_addr = reinterpret_cast<std::uint64_t>(exp_row);
            const std::uint64_t desc_addr = row_addr + (is_up_wave ? 56ull : 0ull);
            const std::uint32_t u_exp = static_cast<std::uint32_t>(expert);
            const std::uintptr_t raw_mask_addr =
                reinterpret_cast<std::uintptr_t>(waveUniform(bank->local_compute_mask)) + u_exp;
            const std::uint64_t mask_addr = static_cast<std::uint64_t>(raw_mask_addr & ~std::uintptr_t{3});
            ScalarWords8 ptr_w;
            unsigned cb_w = 0u, lay_w = 0u, fmt_w = 0u, mask_w = 0u;
            asm volatile("s_load_dword %4, %7, 0\n\t"
                         "s_load_dword %3, %5, 232\n\t"
                         "s_load_dwordx8 %0, %6, 0\n\t"
                         "s_load_dword %1, %6, 44\n\t"
                         "s_load_dword %2, %6, 48\n\t"
                         "s_waitcnt lgkmcnt(0)"
                         : "=&s"(ptr_w), "=&s"(cb_w), "=&s"(lay_w), "=&s"(fmt_w), "=&s"(mask_w)
                         : "s"(row_addr), "s"(desc_addr), "s"(mask_addr)
                         : "memory");
            const bool is_local = (((mask_w >> ((raw_mask_addr & 3u) * 8u)) & 0xFFu) != 0u);
            const bool is_nat = ((fmt_w & 0xFFFFu) == static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised));
            is_local_native = is_local && is_nat;
            rec.parts = 1u;
            rec.partition_blocks = H >> 5;
            if (__builtin_expect(is_local_native, 1)) {
                const auto* pay = reinterpret_cast<const std::uint8_t*>(
                    std::uint64_t(ptr_w[0]) | (std::uint64_t(ptr_w[1]) << 32));
                const auto* sc = reinterpret_cast<const std::uint16_t*>(
                    std::uint64_t(ptr_w[2]) | (std::uint64_t(ptr_w[3]) << 32));
                if (__builtin_expect(pay != nullptr && sc != nullptr, 1)) {
                    const std::uint8_t cb_id = static_cast<std::uint8_t>(cb_w & 0xFFu);
                    if (__builtin_expect(!residentMoEFFNDecoderAllows(
                            waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_gate)), cb_id), 0))
                        __builtin_trap();
                    const unsigned pol = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_gate_policy));
                    rec.parts = pol;
                    rec.partition_blocks = ((H >> 5) + pol - 1u) / pol;
                    rec.payload = pay;
                    rec.scales = sc;
                    rec.mins = reinterpret_cast<const std::uint16_t*>(
                        std::uint64_t(ptr_w[4]) | (std::uint64_t(ptr_w[5]) << 32));
                    rec.emins = reinterpret_cast<const std::uint32_t*>(
                        std::uint64_t(ptr_w[6]) | (std::uint64_t(ptr_w[7]) << 32));
                    rec.codebook = cb_id;
                    rec.metadata_layout = static_cast<std::uint8_t>(lay_w >> 24);
                    rec.ready = true;
                }
            }
        }
#else
        {
            const bool is_local = waveUniform(globalWeight<std::uint8_t>(waveUniform(bank->local_compute_mask) + expert) != 0u);
            const auto* row_g = asGlobal(exp_row);
            is_local_native = is_local && waveUniform(static_cast<unsigned>(row_g->weight_format) ==
                                                      static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised));
            if (is_local_native) {
                rec = makeFastProjectionDesc(
                    is_up_wave ? &exp_row->up : &exp_row->gate,
                    waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_gate_policy)),
                    waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_gate)), H);
            }
        }
#endif
        if (__builtin_expect(!is_local_native, 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(cohort) * F + o] = 0.0f;
            return;
        }

        constexpr unsigned kGridBytesG = fastIQGridBytes<GateCB>();
        constexpr unsigned kGridBytesU = (GateCB == UpCB) ? 0u : fastIQGridBytes<UpCB>();
        constexpr unsigned kGridBytesTotal = kGridBytesG + kGridBytesU;
        auto iq_grid_lds = panel_lds + 4096u;
        const bool use_lds_grid = (kGridBytesTotal > 0u) &&
            waveUniform(panel_lds_bytes >= 4096u + kGridBytesTotal);
        if constexpr (kGridBytesTotal > 0u) {
            if (use_lds_grid && !grid_prestaged) {
                if constexpr (kGridBytesG > 0u)
                    fastStageIQGridToLds<GateCB>(decoder, iq_grid_lds, tid);
                if constexpr (kGridBytesU > 0u)
                    fastStageIQGridToLds<UpCB>(decoder, iq_grid_lds + kGridBytesG, tid);
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        const unsigned r_parts = waveUniform(rec.parts);
        const unsigned r_width = waveUniform(rec.partition_blocks);
        const std::uint8_t r_cb = waveUniform(rec.codebook);
        auto zb_lds = asLds<float>(panel_lds);
        if (lane == 0u && (wave == 0u || wave == 8u))
            asLds<unsigned>(scratch.split_gate)[is_up_wave ? 1u : 0u] = r_parts;

#pragma unroll 1
        for (unsigned tile_base = 0u; tile_base < count; tile_base = waveUniform(tile_base + 32u)) {
            const unsigned u_tb = waveUniform(tile_base);
            const unsigned tile_cnt = waveUniform(min(32u, count - u_tb));
            float acc = 0.0f;
            if (lc < tile_cnt && waveUniform(rec.ready) && part_id < r_parts) {
                const unsigned bf = part_id * r_width;
                const unsigned bl = (bf < blocks) ? min(blocks, bf + r_width) : bf;
                const unsigned col = first + u_tb + lc;
                if constexpr (GateCB == UpCB) {
                    if (__builtin_expect(r_cb != GateCB, 0)) __builtin_trap();
                    if constexpr (GateCB == 11u || GateCB == 12u || GateCB == 14u || GateCB == 15u) {
                        // CompactEligible guarantees avail_after_hidden >= 10496 >= 4096 + kGridBytesG (<=8192).
                        if (__builtin_expect(!use_lds_grid, 0)) __builtin_trap();
                        acc = fastCompactPartitionPipelined<GateCB, true>(
                            decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                            waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                            col, F, bf, bl, q8_lds, iq_grid_lds);
                    } else if constexpr (kGridBytesG > 0u) {
                        acc = __builtin_expect(use_lds_grid, 1)
                            ? fastCompactPartitionPipelined<GateCB, true>(
                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                col, F, bf, bl, q8_lds, iq_grid_lds)
                            : fastCompactPartitionColdGlobalGrid<GateCB>(
                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                col, F, bf, bl, q8_lds);
                    } else {
                        acc = fastCompactPartitionPipelined<GateCB, false>(
                            decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                            waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                            col, F, bf, bl, q8_lds, nullptr);
                    }
                } else {
                    if (r_cb == GateCB) {
                        if constexpr (kGridBytesG > 0u) {
                            acc = __builtin_expect(use_lds_grid, 1)
                                ? fastCompactPartitionPipelined<GateCB, true>(
                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, F, bf, bl, q8_lds, iq_grid_lds)
                                : fastCompactPartitionColdGlobalGrid<GateCB>(
                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, F, bf, bl, q8_lds);
                        } else {
                            acc = fastCompactPartitionPipelined<GateCB, false>(
                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                col, F, bf, bl, q8_lds, nullptr);
                        }
                    } else if (r_cb == UpCB) {
                        if constexpr (kGridBytesU > 0u) {
                            acc = __builtin_expect(use_lds_grid, 1)
                                ? fastCompactPartitionPipelined<UpCB, true>(
                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, F, bf, bl, q8_lds, iq_grid_lds + kGridBytesG)
                                : fastCompactPartitionColdGlobalGrid<UpCB>(
                                    decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                    col, F, bf, bl, q8_lds);
                        } else {
                            acc = fastCompactPartitionPipelined<UpCB, false>(
                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                col, F, bf, bl, q8_lds, nullptr);
                        }
                    } else {
                        __builtin_trap();
                    }
                }
            }
            zb_lds[((is_up_wave ? 16u : 0u) + part_id) * 32u + lc] = acc;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < tile_cnt) {
                const unsigned g_p = min(16u, asLds<const unsigned>(scratch.split_gate)[0]);
                const unsigned u_p = min(16u, asLds<const unsigned>(scratch.split_gate)[1]);
                float gf = 0.0f, uf = 0.0f;
                fastFoldGateUpParts(zb_lds, g_p, u_p, tid, gf, uf);
                asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(cohort) * F + first + u_tb + tid] =
                    decode_equivalent::swigluValue(gf, uf);
            }
            if (u_tb + 32u < count)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        return;
    }

    if constexpr (CompactFastPath && GateCB == kFastDynamicCodebook) {
        if (__builtin_expect(explicit_owners == 0u || cohorts != routes, 0)) __builtin_trap();
        const unsigned first = (explicit_rank * F) / explicit_owners;
        const unsigned last = ((explicit_rank + 1u) * F) / explicit_owners;
        const unsigned count = last - first;
        if (count == 0u) return;
        const unsigned wave = waveUniform(tid >> 6);
        const unsigned lane = lane64();
        auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
        const int expert = waveUniform(asLds<const int>(scratch.selection.selected_ids)[cohort]);
        const unsigned expert_count = waveUniform(bank->expert_count);
        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(cohort) * F + o] = 0.0f;
            return;
        }
        const bool is_local = waveUniform(globalWeight<std::uint8_t>(waveUniform(bank->local_compute_mask) + expert) != 0u);
        const auto* row_g = asGlobal(waveUniform(bank->experts) + expert);
        if (__builtin_expect(!is_local || waveUniform(static_cast<unsigned>(row_g->weight_format) !=
                                                      static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised)), 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(cohort) * F + o] = 0.0f;
            return;
        }
        const bool is_up_wave = waveUniform(wave >= 8u);
        const unsigned part_id = ((wave & 7u) << 1) | (lane >> 5);
        const unsigned lc = lane & 31u;
        const DeviceMoEExpertDescriptorView* exp_row = waveUniform(bank->experts) + expert;
        const FastPhaseProjection rec = makeFastProjectionDesc(
            is_up_wave ? &exp_row->up : &exp_row->gate,
            waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_gate_policy)),
            waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_gate)), H);
        const unsigned r_parts = waveUniform(rec.parts);
        const unsigned r_width = waveUniform(rec.partition_blocks);
        auto zb_lds = asLds<float>(panel_lds);
        if (lane == 0u && (wave == 0u || wave == 8u))
            asLds<unsigned>(scratch.split_gate)[is_up_wave ? 1u : 0u] = r_parts;

#pragma unroll 1
        for (unsigned tile_base = 0u; tile_base < count; tile_base = waveUniform(tile_base + 32u)) {
            const unsigned u_tb = waveUniform(tile_base);
            const unsigned tile_cnt = waveUniform(min(32u, count - u_tb));
            float acc = 0.0f;
            if (lc < tile_cnt && waveUniform(rec.ready) && part_id < r_parts) {
                const unsigned bf = part_id * r_width;
                const unsigned bl = (bf < blocks) ? min(blocks, bf + r_width) : bf;
                acc = fastPartitionDynamicLds(
                    waveUniform(rec.codebook), asLds<const FastIQTablesLds>(&scratch.iq_tables),
                    waveUniform(rec.payload), waveUniform(rec.scales),
                    waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                    first + u_tb + lc, F, bf, bl, q8_lds);
            }
            zb_lds[((is_up_wave ? 16u : 0u) + part_id) * 32u + lc] = acc;
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            if (tid < tile_cnt) {
                const unsigned g_p = min(16u, asLds<const unsigned>(scratch.split_gate)[0]);
                const unsigned u_p = min(16u, asLds<const unsigned>(scratch.split_gate)[1]);
                float gf = 0.0f, uf = 0.0f;
                for (unsigned p = 0u; p < g_p; ++p)
                    gf = rocm_native_quantised_accumulate_rn(gf, zb_lds[p * 32u + tid]);
                for (unsigned p = 0u; p < u_p; ++p)
                    uf = rocm_native_quantised_accumulate_rn(uf, zb_lds[(16u + p) * 32u + tid]);
                asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(cohort) * F + first + u_tb + tid] =
                    fastDynamicSwiglu(gf, uf);
            }
            if (u_tb + 32u < count)
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        }
        return;
    }

    unsigned owners = explicit_owners;
    unsigned rank = explicit_rank;
    if (explicit_owners == 0u) {
        const unsigned begin = (cohort * gdim) / cohorts;
        const unsigned end = ((cohort + 1u) * gdim) / cohorts;
        const unsigned raw_owners = end - begin;
        const unsigned raw_rank = bid - begin;
        // CTA 0 runs full top_k selection + global PubSlot (~11.7 us); when cohort 0 has >=2 CTAs
        // and F fits in (raw_owners-1)*32 (e.g. 160 <= 5*32 on 60 CUs), let CTA 0 exit RtGU while
        // CTAs 1..owners-1 (which ran extent=1 TopK in ~2.5 us!) cover cohort 0 in 1 lockstep 32-col pass!
        const bool offload_bid0 = (GateCB == 5u && !AllowExpanded) &&
            waveUniform(cohort == 0u && raw_owners >= 2u && F <= (raw_owners - 1u) * 32u &&
                        panel_lds_bytes >= 32u * 32u * sizeof(float));
        if (offload_bid0 && bid == 0u) return;
        owners = offload_bid0 ? (raw_owners - 1u) : raw_owners;
        rank = offload_bid0 ? (raw_rank - 1u) : raw_rank;
    }
    // For balanced <=32 cols/CTA Gate+Up (e.g. 25-32 cols on 4xROCm), partition F evenly across owners.
    const unsigned bal_first = (rank * F) / owners;
    const unsigned bal_last = ((rank + 1u) * F) / owners;
    const bool use_zb_q4_split = (GateCB == 5u && !AllowExpanded) &&
        waveUniform((bal_last - bal_first) > 0u && (bal_last - bal_first) <= 32u &&
                    panel_lds_bytes >= 32u * 32u * sizeof(float));
    const bool use_dyn_split = (GateCB == kFastDynamicCodebook) &&
        waveUniform((bal_last - bal_first) > 0u && (bal_last - bal_first) <= 32u &&
                    panel_lds_bytes >= 32u * 32u * sizeof(float));
    const unsigned grain = fastRowGrain(F, owners);
    const unsigned chunks = (F + grain - 1u) / grain;
    const unsigned first = (use_zb_q4_split || use_dyn_split) ? bal_first : (((rank * chunks) / owners) * grain);
    const unsigned last = (use_zb_q4_split || use_dyn_split) ? bal_last : min(F, (((rank + 1u) * chunks) / owners) * grain);
    if (first >= last) return;

    const unsigned wave = waveUniform(tid >> 6);
    const unsigned lane = lane64();
    const unsigned row_in_wave = lane & 3u;
    const unsigned part = lane >> 2;
    auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
    const DeviceMoEExpertDescriptorView* experts_table = waveUniform(bank->experts);
    const std::uint8_t* local_mask = waveUniform(bank->local_compute_mask);
    const unsigned expert_count = waveUniform(bank->expert_count);
    const unsigned policy_parts = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_gate_policy));
    const std::uint32_t exec_mask = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_gate));

    constexpr bool kDynamicGate = (GateCB == kFastDynamicCodebook);
    const unsigned slab_blocks = kDynamicGate ? 0u : ((blocks + 15u) & ~15u);
    const unsigned slab_stride_words = kDynamicGate ? 0u : (slab_blocks * 64u);
    if constexpr (!kDynamicGate) {
        if (__builtin_expect(panel_lds_bytes < 2u * slab_stride_words * sizeof(std::uint32_t), 0)) __builtin_trap();
    }
    auto g_panel = asLds<std::uint32_t>(panel_lds);
    auto u_panel = g_panel + slab_stride_words;
    auto sel_ids = asLds<const int>(scratch.selection.selected_ids);

#pragma unroll 1
    for (unsigned route = cohort; route < routes; route += cohorts) {
        const int expert = waveUniform(sel_ids[route]);
        if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(route) * F + o] = 0.0f;
            continue;
        }
        if constexpr (kDynamicGate) {
            // Dynamic all-18-codebook path: load one projection descriptor per role so gate and up
            // descriptors never occupy 16 SGPRs simultaneously across the 18-codebook switch.
            const bool is_local = waveUniform(globalWeight<std::uint8_t>(waveUniform(bank->local_compute_mask) + expert) != 0u);
            const auto* row_g = asGlobal(waveUniform(bank->experts) + expert);
            const bool is_native = is_local &&
                waveUniform(static_cast<unsigned>(row_g->weight_format) ==
                            static_cast<unsigned>(DeviceMoEWeightFormat::NativeQuantised));
            if (__builtin_expect(!is_native, 0)) {
                float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
                for (unsigned o = first + tid; o < last; o += 1024u)
                    asGlobal(gp)[std::size_t(route) * F + o] = 0.0f;
                continue;
            }
            // All-64-lane split-wave dynamic Gate (waves 0..7) + Up (waves 8..15) for <=32 cols/CTA:
            // activates all 16 waves concurrently (2 K-partitions/wave x <=32 contiguous cols, 0-ULP exact!).
            if constexpr (CompactFastPath) {
                if (__builtin_expect(!use_dyn_split, 0)) __builtin_trap();
            }
            if (CompactFastPath || use_dyn_split) {
                const unsigned count = last - first;
                const bool is_up_wave = waveUniform(wave >= 8u);
                const unsigned sub_p = lane >> 5;
                const unsigned lc = lane & 31u;
                const unsigned part_id = ((wave & 7u) << 1) | sub_p;
                const DeviceMoEExpertDescriptorView* exp_row = waveUniform(bank->experts) + expert;
                const DeviceNativeQuantisedMatrixDesc* desc = is_up_wave ? &exp_row->up : &exp_row->gate;
                const FastPhaseProjection rec = makeFastProjectionDesc(
                    desc, waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_gate_policy)),
                    waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_gate)), H);
                const unsigned r_parts = waveUniform(rec.parts);
                const unsigned r_width = waveUniform(rec.partition_blocks);
                float acc = 0.0f;
                if (lc < count && waveUniform(rec.ready) && part_id < r_parts) {
                    const unsigned bf = part_id * r_width;
                    const unsigned bl = (bf < blocks) ? min(blocks, bf + r_width) : bf;
                    acc = fastPartitionDynamicLds(
                        waveUniform(rec.codebook),
                        asLds<const FastIQTablesLds>(&scratch.iq_tables),
                        waveUniform(rec.payload), waveUniform(rec.scales),
                        waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                        first + lc, F, bf, bl, q8_lds);
                }
                auto zb_lds = asLds<float>(panel_lds);
                zb_lds[((is_up_wave ? 16u : 0u) + part_id) * 32u + lc] = acc;
                if (lane == 0u && (wave == 0u || wave == 8u))
                    asLds<unsigned>(scratch.split_gate)[is_up_wave ? 1u : 0u] = r_parts;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < count) {
                    const unsigned g_p = min(16u, asLds<const unsigned>(scratch.split_gate)[0]);
                    const unsigned u_p = min(16u, asLds<const unsigned>(scratch.split_gate)[1]);
                    float gf = 0.0f, uf = 0.0f;
                    for (unsigned p = 0u; p < g_p; ++p)
                        gf = rocm_native_quantised_accumulate_rn(gf, zb_lds[p * 32u + tid]);
                    for (unsigned p = 0u; p < u_p; ++p)
                        uf = rocm_native_quantised_accumulate_rn(uf, zb_lds[(16u + p) * 32u + tid]);
                    asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(route) * F + first + tid] =
                        fastDynamicSwiglu(gf, uf);
                }
                if (route + cohorts < routes)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                continue;
            }
            if constexpr (!CompactFastPath) {
            const unsigned u_first = waveUniform(first);
            const unsigned u_last = waveUniform(last);
#pragma unroll 1
            for (unsigned tile = u_first; tile < u_last; tile += 64u) {
                const unsigned count = waveUniform(min(64u, u_last - tile));
                const unsigned wave_row = waveUniform((threadIdx.x >> 6) * 4u);
                if (wave_row < count) {
                    float gg = 0.0f, uu = 0.0f;
#pragma unroll 1
                    for (unsigned role = 0u; role < 2u; ++role) {
                        const DeviceMoEExpertDescriptorView* exp_row = waveUniform(bank->experts) + expert;
                        const DeviceNativeQuantisedMatrixDesc* desc = (role == 0u) ? &exp_row->gate : &exp_row->up;
                        const FastPhaseProjection rec = makeFastProjectionDesc(
                            desc, waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_gate_policy)),
                            waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_gate)), H);
                        const unsigned cur_lane = threadIdx.x & 63u;
                        const unsigned cur_local_row = wave_row + (cur_lane & 3u);
                        const unsigned cur_part = cur_lane >> 2;
                        float partial = 0.0f;
                        if (cur_local_row < count && waveUniform(rec.ready) && cur_part < waveUniform(rec.parts)) {
                            const unsigned width = waveUniform(rec.partition_blocks);
                            const unsigned bf = cur_part * width;
                            const unsigned bl = (bf < blocks) ? min(blocks, bf + width) : bf;
                            partial = fastPartitionDynamicLds(
                                waveUniform(rec.codebook),
                                asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                tile + cur_local_row, F, bf, bl, q8_lds);
                        }
                        const float folded = fastFoldFourColumns(partial, waveUniform(rec.parts), threadIdx.x & 63u);
                        if (role == 0u) gg = folded; else uu = folded;
                    }
                    const unsigned lane_out = threadIdx.x & 63u;
                    if (lane_out < 4u && (wave_row + lane_out) < count) {
                        asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(route) * F + tile + wave_row + lane_out] =
                            fastDynamicSwiglu(gg, uu);
                    }
                }
            }
            }
            continue;
        }
        // Single-flight scalar load of local_mask + format + gate/up descriptors (1 round-trip instead of 4!).
        const FastGateUpDescPair pair = makeFastGateUpDescPair<GateCB, AllowExpanded, UpCB>(
            experts_table, local_mask, static_cast<unsigned>(expert), policy_parts, exec_mask, H);
        if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0)) {
            float* gp = waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials));
            for (unsigned o = first + tid; o < last; o += 1024u)
                asGlobal(gp)[std::size_t(route) * F + o] = 0.0f;
            continue;
        }
        const FastPhaseProjection& g_rec = pair.gate;
        const FastPhaseProjection& u_rec = pair.up;
        const bool g_ready = waveUniform(g_rec.ready);
        const bool u_ready = waveUniform(u_rec.ready);

        const unsigned g_parts = waveUniform(g_rec.parts);
        const unsigned u_parts = waveUniform(u_rec.parts);
        const unsigned g_width = waveUniform(g_rec.partition_blocks);
        const unsigned u_width = waveUniform(u_rec.partition_blocks);
        const std::uint8_t g_cb = waveUniform(g_rec.codebook);
        const std::uint8_t u_cb = waveUniform(u_rec.codebook);

        if constexpr (!AllowExpanded && !kDynamicGate) {
            if constexpr (GateCB == UpCB) {
                if (__builtin_expect(!g_ready || !u_ready || g_cb != GateCB || u_cb != GateCB || g_parts != u_parts || g_width != u_width, 0))
                    __builtin_trap();
            } else {
                const bool g_ok = (g_cb == GateCB || g_cb == UpCB);
                const bool u_ok = (u_cb == GateCB || u_cb == UpCB);
                if (__builtin_expect(!g_ready || !u_ready || !g_ok || !u_ok, 0))
                    __builtin_trap();
            }
        }
        constexpr bool kGateSec = kDynamicGate
            ? true
            : rocm_q8_residual::NativeDecoder::CodebookTraits<kDynamicGate ? 19u : GateCB>::requires_secondary_metadata;
        const bool paired_fast = !kDynamicGate && (GateCB == UpCB) && (!AllowExpanded ||
            waveUniform(g_ready && u_ready && (g_cb == u_cb) && (g_parts == u_parts) && (g_width == u_width)));

        // Zero-branch Q4_1 col<=32 Gate+Up (proven 10.10 us / 507 GB/s, regs<=63, 0 spills):
        // Waves 0..7 = Gate, Waves 8..15 = Up; 2 partitions/wave x <=32 contiguous cols (864B/wave);
        // 2-in-flight loop (1 compact consume_q4 copy -> L1I-friendly!), zero meta-panel preload, 1 workgroupJoin!
        if constexpr (GateCB == 5u && !AllowExpanded && !kDynamicGate) {
            const bool zb_ok = use_zb_q4_split && paired_fast && g_parts == 16u && g_width == 5u && blocks == 80u;
            if constexpr (CompactFastPath) {
                if (__builtin_expect(!zb_ok, 0)) __builtin_trap();
            }
            if (CompactFastPath || zb_ok) {
                const unsigned count = last - first;
                const bool is_up_wave = waveUniform(wave >= 8u);
                const unsigned w_in = waveUniform(wave & 7u);
                const unsigned sub_p = lane >> 5;
                const unsigned lc = lane & 31u;
                const unsigned part_id = w_in * 2u + sub_p;
                const unsigned safe_col = first + ((lc < count) ? lc : (count - 1u));
                const std::uint8_t* pay = waveUniform(is_up_wave ? u_rec.payload : g_rec.payload);
                const std::uint16_t* sc = waveUniform(is_up_wave ? u_rec.scales : g_rec.scales);
                const std::uint16_t* mn = waveUniform(is_up_wave ? u_rec.mins : g_rec.mins);
                const std::uint8_t mlay = waveUniform(is_up_wave ? u_rec.metadata_layout : g_rec.metadata_layout);
                const bool coded = waveUniform(nativeQuantisedLayoutRepresentation(mlay) ==
                                               NativeQuantisedMetadataRepresentation::SuperblockCoded);
                const unsigned sb_phase = waveUniform(nativeQuantisedLayoutPhase(mlay));
                const unsigned bit_shift = waveUniform(nativeQuantisedLayoutCodeBitShift(mlay));
                const unsigned b0 = part_id * 5u;
                const std::size_t e0 = std::size_t(b0) * F + safe_col;
                const unsigned sb_idx0 = (b0 + sb_phase) >> 3;
                const unsigned sb_idx4 = (b0 + 4u + sb_phase) >> 3;
                const std::uint32_t sb_w0 = coded
                    ? globalWeight<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(mn) + std::size_t(sb_idx0) * F + safe_col)
                    : 0u;
                const std::uint32_t sb_w1 = (coded && sb_idx4 != sb_idx0)
                    ? globalWeight<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(mn) + std::size_t(sb_idx4) * F + safe_col)
                    : sb_w0;
                const auto load_q4_code = [&](unsigned k) -> std::uint32_t {
                    const std::size_t ek = e0 + std::size_t(k) * F;
                    if (coded) {
                        const std::size_t bit = std::size_t(bit_shift) + ek * 12u;
                        return globalWeight<std::uint32_t>(reinterpret_cast<const std::uint8_t*>(sc) + (bit >> 3));
                    }
                    const std::uint32_t sv = globalWeight<std::uint16_t>(sc + ek);
                    const std::uint32_t mv = globalWeight<std::uint16_t>(mn + ek);
                    return sv | (mv << 16u);
                };
                float acc = 0.0f;
                const auto q4_step = [&](unsigned k, int4 w, std::uint32_t cword) {
                    const auto* q8_blk = q8_lds + (b0 + k);
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    const int4 a0 = ldsLoadInt4(a128, 0u);
                    const int4 a1 = ldsLoadInt4(a128, 1u);
                    const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
                    int d = 0;
                    d = rocm_integer_contract::signedDot4(a0.x, int(static_cast<std::uint32_t>(w.x) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.y, int(static_cast<std::uint32_t>(w.y) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.z, int(static_cast<std::uint32_t>(w.z) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a0.w, int(static_cast<std::uint32_t>(w.w) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.x, int((static_cast<std::uint32_t>(w.x) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.y, int((static_cast<std::uint32_t>(w.y) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.z, int((static_cast<std::uint32_t>(w.z) >> 4) & 0x0F0F0F0Fu), d);
                    d = rocm_integer_contract::signedDot4(a1.w, int((static_cast<std::uint32_t>(w.w) >> 4) & 0x0F0F0F0Fu), d);
                    const float act_scale = __builtin_bit_cast(float, act_meta.x);
                    const std::int32_t act_sum = static_cast<std::int32_t>(act_meta.y);
                    std::uint16_t sv, mv;
                    if (coded) {
                        const unsigned bit_off = (bit_shift + (static_cast<unsigned>((e0 + std::size_t(k) * F) & 1u) << 2u)) & 7u;
                        const std::uint32_t sb_w = (((b0 + k + sb_phase) >> 3) == sb_idx0) ? sb_w0 : sb_w1;
                        const auto dec = native_quantised_superblock::decodeSuperblockMetadata<5u>((cword >> bit_off) & 0xFFFu, sb_w);
                        sv = dec.primary;
                        mv = dec.secondary;
                    } else {
                        sv = static_cast<std::uint16_t>(cword);
                        mv = static_cast<std::uint16_t>(cword >> 16u);
                    }
                    const float sc_f = __half2float(__ushort_as_half(sv));
                    const float mn_f = __half2float(__ushort_as_half(mv));
                    acc = rocm_native_quantised_commit_corrected_single_scale_block(acc, d, sc_f, act_sum, mn_f, act_scale);
                };
                if constexpr (CompactFastPath) {
                    // 2-in-flight NT (glc+slc) peeled Q4_K Gate+Up: keeps 173 MB/tok out of MI50's
                    // 4 MB L2 cache and stays at 16 VMEM/SIMD exact FIFO cap (zero overflow, -5 VGPRs!).
                    int4 w0 = full_hc_native::ntWeightRead<int4>(pay + (e0 + 0u * F) * 16u);
                    std::uint32_t c0 = load_q4_code(0u);
                    int4 w1 = full_hc_native::ntWeightRead<int4>(pay + (e0 + 1u * F) * 16u);
                    std::uint32_t c1 = load_q4_code(1u);
                    q4_step(0u, w0, c0);
                    w0 = full_hc_native::ntWeightRead<int4>(pay + (e0 + 2u * F) * 16u);
                    c0 = load_q4_code(2u);
                    q4_step(1u, w1, c1);
                    w1 = full_hc_native::ntWeightRead<int4>(pay + (e0 + 3u * F) * 16u);
                    c1 = load_q4_code(3u);
                    q4_step(2u, w0, c0);
                    w0 = full_hc_native::ntWeightRead<int4>(pay + (e0 + 4u * F) * 16u);
                    c0 = load_q4_code(4u);
                    q4_step(3u, w1, c1);
                    q4_step(4u, w0, c0);
                } else {
                    int4 w_cur = globalWeight<int4>(pay + (e0 + 0u * F) * 16u);
                    std::uint32_t c_cur = load_q4_code(0u);
                    int4 w_nxt = globalWeight<int4>(pay + (e0 + 1u * F) * 16u);
                    std::uint32_t c_nxt = load_q4_code(1u);
#pragma unroll 1
                    for (unsigned k = 0u; k < 5u; ++k) {
                        q4_step(k, w_cur, c_cur);
                        w_cur = w_nxt; c_cur = c_nxt;
                        if (k < 3u) {
                            const std::size_t en = e0 + std::size_t(k + 2u) * F;
                            w_nxt = globalWeight<int4>(pay + en * 16u);
                            c_nxt = load_q4_code(k + 2u);
                        }
                    }
                }

                auto zb_lds = asLds<float>(panel_lds);
                zb_lds[(is_up_wave ? 16u : 0u) * 32u + part_id * 32u + lc] = acc;
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                if (tid < count) {
                    float gf = 0.0f, uf = 0.0f;
#pragma unroll
                    for (unsigned p = 0u; p < 16u; ++p) {
                        gf = rocm_native_quantised_accumulate_rn(gf, zb_lds[p * 32u + tid]);
                        uf = rocm_native_quantised_accumulate_rn(uf, zb_lds[(16u + p) * 32u + tid]);
                    }
                    asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(route) * F + first + tid] =
                        decode_equivalent::swigluValue(gf, uf);
                }
                if (route + cohorts < routes)
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                continue;
            }
        }

        if constexpr (!(CompactFastPath && GateCB == 5u && !AllowExpanded && !kDynamicGate)) {
#pragma unroll 1
        for (unsigned tile = first; tile < last; tile += 64u) {
            const unsigned count = min(64u, last - tile);
            if constexpr (!kDynamicGate) {
                if (paired_fast) {
                    fastPublishMetaPanelPair<GateCB>(
                        g_rec.scales, g_rec.mins, g_rec.metadata_layout,
                        u_rec.scales, u_rec.mins, u_rec.metadata_layout,
                        F, tile, count, tid, blocks, g_panel, u_panel);
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
            // Split-wave Gate (waves 0..7) + Up (waves 8..15) activates all 12..16 waves when count <= 32!
            if constexpr (!kDynamicGate && !AllowExpanded && (GateCB == 5u || GateCB == 7u || GateCB == 19u)) {
                if constexpr (CompactFastPath) {
                    if (__builtin_expect(!paired_fast || count > 32u, 0)) __builtin_trap();
                }
                if (CompactFastPath || (paired_fast && count <= 32u)) {
                    const bool is_up_wave = waveUniform(wave >= 8u);
                    const unsigned local_wave = waveUniform(is_up_wave ? (wave - 8u) : wave);
                    const unsigned wave_row = local_wave * 4u;
                    if (wave_row < count) {
                        const unsigned local_row = wave_row + row_in_wave;
                        const unsigned n = tile + local_row;
                        float val = 0.0f;
                        if (local_row < count && part < g_parts) {
                            const unsigned bf = part * g_width;
                            const unsigned bl = (bf < blocks) ? min(blocks, bf + g_width) : bf;
                            const std::uint8_t* pay = waveUniform(is_up_wave ? u_rec.payload : g_rec.payload);
                            const std::uint16_t* sc = waveUniform(is_up_wave ? u_rec.scales : g_rec.scales);
                            const std::uint16_t* mn = waveUniform(is_up_wave ? u_rec.mins : g_rec.mins);
                            const std::uint32_t* em = waveUniform(is_up_wave ? u_rec.emins : g_rec.emins);
                            const std::uint8_t lay = waveUniform(is_up_wave ? u_rec.metadata_layout : g_rec.metadata_layout);
                            auto panel = is_up_wave ? u_panel : g_panel;
                            val = fastSingleGateOrUpPanelPartition<GateCB>(
                                decoder, pay, sc, mn, em, lay, n, F, local_row, bf, bl, q8_lds, panel);
                        }
                        const float folded = fastFoldFourColumns(val, g_parts, lane);
                        if (lane < 4u && (wave_row + lane) < count) {
                            if (is_up_wave)
                                asLds<float>(scratch.split_up)[wave_row + lane] = folded;
                            else
                                asLds<float>(scratch.split_gate)[wave_row + lane] = folded;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < count) {
                        asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(route) * F + tile + tid] =
                            decode_equivalent::swigluValue(
                                asLds<const float>(scratch.split_gate)[tid],
                                asLds<const float>(scratch.split_up)[tid]);
                    }
                    if (tile + 64u < last || route + cohorts < routes)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    continue;
                }
            }
            if constexpr (!(CompactFastPath && !kDynamicGate && !AllowExpanded && (GateCB == 5u || GateCB == 7u || GateCB == 19u))) {
            const unsigned wave_row = wave * 4u;
            if (wave_row < count) {
                const unsigned local_row = wave_row + row_in_wave;
                const unsigned n = tile + local_row;
                float gg = 0.0f, uu = 0.0f;

                if constexpr (kDynamicGate) {
                    if (local_row < count) {
#pragma unroll 1
                        for (unsigned role = 0u; role < 2u; ++role) {
                            const auto& rec = (role == 0u) ? g_rec : u_rec;
                            if (rec.ready && part < rec.parts) {
                                const unsigned bf = part * rec.partition_blocks;
                                const unsigned bl = (bf < blocks) ? min(blocks, bf + rec.partition_blocks) : bf;
                                const float val = fastPartitionDynamicLds(
                                    waveUniform(rec.codebook),
                                    asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                    rec.payload, rec.scales,
                                    rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                if (role == 0u) gg = val; else uu = val;
                            }
                        }
                    }
                } else {
                    if (paired_fast) {
                        if (local_row < count && part < g_parts) {
                            const unsigned bf = part * g_width;
                            const unsigned bl = (bf < blocks) ? min(blocks, bf + g_width) : bf;
                            if (__builtin_expect(g_cb == GateCB, 1)) {
                                fastPairedGateUpPanelPartition<GateCB>(
                                    decoder, g_rec.payload, g_rec.scales, g_rec.mins, g_rec.emins, g_rec.metadata_layout,
                                    u_rec.payload, u_rec.scales, u_rec.mins, u_rec.emins, u_rec.metadata_layout,
                                    n, F, local_row, bf, bl, q8_lds, g_panel, u_panel, gg, uu);
                            } else {
                                __builtin_trap();
                            }
                        }
                    } else if (local_row < count) {
#pragma unroll 1
                        for (unsigned role = 0u; role < 2u; ++role) {
                            const auto& rec = (role == 0u) ? g_rec : u_rec;
                            if (rec.ready && part < rec.parts) {
                                const unsigned bf = part * rec.partition_blocks;
                                const unsigned bl = (bf < blocks) ? min(blocks, bf + rec.partition_blocks) : bf;
                                float val = 0.0f;
                                if (__builtin_expect(rec.codebook == GateCB, 1))
                                    val = fastPartition<GateCB>(
                                        decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                else if constexpr (UpCB != GateCB) {
                                    if (rec.codebook == UpCB)
                                        val = fastPartition<UpCB>(
                                            decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                    else __builtin_trap();
                                } else __builtin_trap();
                                if (role == 0u) gg = val; else uu = val;
                            }
                        }
                    }
                }

#pragma unroll 1
                for (unsigned role = 0u; role < 2u; ++role) {
                    const float folded = fastFoldFourColumns(
                        (role == 0u) ? gg : uu, (role == 0u) ? g_parts : u_parts, lane);
                    if (role == 0u) gg = folded; else uu = folded;
                }
                if (lane < 4u && (wave_row + lane) < count) {
                    asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)))[std::size_t(route) * F + tile + wave_row + lane] =
                        decode_equivalent::swigluValue(gg, uu);
                }
            }
            if (paired_fast && (tile + 64u < last || route + cohorts < routes))
                workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            }
        }
        }
    }
}

/**
 * @brief Scalar-dispatched 1-wave-per-route 64-col coalesced Down (zero EXEC-mask spills).
 *
 * Wave-uniform `is_shared`, `ready`, and `cb` are dispatched OUTSIDE `lane < count` so
 * AMDGPU uses scalar `s_cbranch_scc` instead of spilling nested 64-bit EXEC masks.
 */
template<std::uint8_t DownCB, std::uint8_t SharedCB, bool AllowExpanded, bool CompactFastPath = false>
__device__ __forceinline__ void fastDownPhase(
    FastFFNSuffixScratch& scratch,
    rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<const FastQ8Block48> q8_lds,
    LdsPtr<float> lds_completed,
    unsigned avail_bytes,
    bool descs_preloaded = false)
{
    const unsigned tid = threadIdx.x;
    const unsigned H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
    const unsigned F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
    const unsigned S = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(shared_columns)));
    const unsigned routes = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(top_k)));

    const auto owned = NativeLayoutDownGeometry::rows(H, blockIdx.x, gridDim.x);
    if (owned.begin == owned.end) return;

    const unsigned wave = waveUniform(tid >> 6);
    const unsigned lane = lane64();
    const float shared_gate_val = waveUniform(scratch.shared_gate_value);
    auto route_experts = asLds<const int>(scratch.route_experts);
    auto route_weights = asLds<const float>(scratch.route_weights);
    auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
    const DeviceMoEExpertDescriptorView* experts_table = waveUniform(bank->experts);
    const unsigned expert_count = waveUniform(bank->expert_count);

    // All-16-wave item-distributed zero-spill Down for all 19 dynamic codebooks (UD-IQ4_XS & general mixes):
    // distributes all (routes*f_blocks + s_blocks) block items across ALL 16 waves, then performs exact
    // canonical parallel 1-wave-per-route ordered fold (0-ULP bit-exact!).
    if constexpr (DownCB == kFastDynamicCodebook && SharedCB == kFastDynamicCodebook) {
        const unsigned count_all = owned.end - owned.begin;
        const unsigned f_blocks = F >> 5;
        const unsigned s_blocks = S >> 5;
        const unsigned routed_items = routes * f_blocks;
        const unsigned total_items = routed_items + s_blocks;
        const unsigned descs_bytes = ((routes + 1u) * static_cast<unsigned>(sizeof(FastPhaseProjection)) + 15u) & ~15u;
        const unsigned terms_bytes = total_items * count_all * static_cast<unsigned>(sizeof(float));
        if (waveUniform(count_all > 0u && count_all <= 64u && routes < 16u &&
                        f_blocks > 0u && s_blocks > 0u &&
                        descs_bytes + terms_bytes <= avail_bytes)) {
            auto lds_descs = reinterpret_cast<LdsPtr<FastPhaseProjection>>(lds_completed);
            auto lds_terms = reinterpret_cast<LdsPtr<float>>(
                reinterpret_cast<LdsPtr<unsigned char>>(lds_completed) + descs_bytes);
            if constexpr (!CompactFastPath) {
                if (!descs_preloaded) {
                    if (wave <= routes) {
                        FastPhaseProjection rec{};
                        if (wave == routes) {
                            rec = makeFastProjectionDesc(
                                waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_down)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_down_policy)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_down)), S);
                        } else {
                            const int expert = waveUniform(route_experts[wave]);
                            const DeviceNativeQuantisedMatrixDesc* down_desc =
                                (expert >= 0 && static_cast<unsigned>(expert) < expert_count)
                                    ? &(experts_table + expert)->down : nullptr;
                            rec = makeFastProjectionDesc(
                                down_desc,
                                waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_down_policy)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_down)), F);
                        }
                        if (lane == 0u) ldsStoreProj(lds_descs + wave, rec);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            } else {
                if (__builtin_expect(!descs_preloaded, 0)) __builtin_trap();
            }
            const FastDiv32 div_fb = FastDiv32::make(f_blocks);
            const unsigned col_n = owned.begin + lane;
#pragma unroll 1
            for (unsigned item = wave; item < total_items; item += 16u) {
                const bool is_sh = waveUniform(item >= routed_items);
                unsigned r = routes, b = 0u;
                if (is_sh) b = item - routed_items;
                else div_fb.divmod(item, r, b);
                const bool rdy = waveUniform(lds_descs[r].ready);
                float contrib = 0.0f;
                if (rdy && lane < count_all) {
                    contrib = fastPartitionDynamicLds(
                        waveUniform(lds_descs[r].codebook),
                        asLds<const FastIQTablesLds>(&scratch.iq_tables),
                        waveUniform(lds_descs[r].payload),
                        waveUniform(lds_descs[r].scales),
                        waveUniform(lds_descs[r].mins),
                        waveUniform(lds_descs[r].emins),
                        waveUniform(lds_descs[r].metadata_layout),
                        col_n, H, b, b + 1u, q8_lds + (item - b));
                }
                if (lane < count_all) lds_terms[item * count_all + lane] = contrib;
            }
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            // 1-barrier Wave16 exact ascending route + shared fold (routes < 16 && count_all <= 64 => 16*count_all <= 1024).
            if (tid < 16u * count_all) {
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
                    unsigned b = 0u;
                    for (unsigned p = 0u; p < r_parts; ++p) {
                        float p_acc = 0.0f;
                        const unsigned b_lim = (b < nb) ? min(nb, b + r_width) : b;
                        for (; b < b_lim; ++b)
                            p_acc = rocm_native_quantised_accumulate_rn(p_acc, lds_terms[(base_it + b) * count_all + col]);
                        const float pval = device_fp32_contract::multiply(p_acc, 1.0f);
                        raw = (r_parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
                    }
                    if (is_sh) {
                        const float sh_v = rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                        out_v = device_fp32_contract::multiply(shared_gate_val, sh_v);
                    } else {
                        out_v = rocm_native_quantised_weight_route_rn(route_weights[r], raw);
                    }
                }
                float routed = 0.0f;
                for (unsigned ri = 0u; ri < routes; ++ri)
                    routed = rocm_native_quantised_accumulate_rn(routed, __shfl(out_v, static_cast<int>(ri), 16));
                const float shared = __shfl(out_v, static_cast<int>(routes), 16);
                if (r == 0u)
                    asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)))[owned.begin + col] =
                        device_fp32_contract::add(routed, shared);
            }
            return;
        }
        if constexpr (CompactFastPath) __builtin_trap();
    }

    // All-16-wave 2-in-flight zero-spill Down for Q4_1 / Q5_1 / Q8_0 routed + Q8_0 shared (proven 6.59 us / 455 GB/s,
    // 90.9% adjusted BW, regs<=61, 0 spills): distributes all (routes*f_blocks + s_blocks) block items
    // across ALL 16 waves, then performs 1 workgroupJoin and exact canonical ordered route+shared fold!
    if constexpr ((DownCB == 5u || DownCB == 7u || DownCB == 19u) && SharedCB == 19u && !AllowExpanded) {
        const unsigned count_all = owned.end - owned.begin;
        const unsigned f_blocks = F >> 5;
        const unsigned s_blocks = S >> 5;
        const unsigned routed_items = routes * f_blocks;
        const unsigned total_items = routed_items + s_blocks;
        const unsigned descs_bytes = ((routes + 1u) * static_cast<unsigned>(sizeof(FastPhaseProjection)) + 15u) & ~15u;
        const unsigned terms_bytes = total_items * count_all * static_cast<unsigned>(sizeof(float));
        if (waveUniform(count_all > 0u && count_all <= 64u && routes <= 16u &&
                        f_blocks > 0u && s_blocks > 0u &&
                        descs_bytes + terms_bytes <= avail_bytes)) {
            auto lds_descs = reinterpret_cast<LdsPtr<FastPhaseProjection>>(lds_completed);
            auto lds_terms = reinterpret_cast<LdsPtr<float>>(
                reinterpret_cast<LdsPtr<unsigned char>>(lds_completed) + descs_bytes);
            if constexpr (!CompactFastPath) {
                if (!descs_preloaded) {
                    if (wave <= routes) {
                        FastPhaseProjection rec{};
                        if (wave == routes) {
                            rec = makeFastProjectionDesc(
                                waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_down)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_down_policy)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_down)), S);
                            if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != 19u, 0)) __builtin_trap();
                        } else {
                            const int expert = waveUniform(route_experts[wave]);
                            const DeviceNativeQuantisedMatrixDesc* down_desc =
                                (expert >= 0 && static_cast<unsigned>(expert) < expert_count)
                                    ? &(experts_table + expert)->down : nullptr;
                            rec = makeFastProjectionDesc(
                                down_desc,
                                waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_down_policy)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_down)), F);
                            if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != DownCB, 0)) __builtin_trap();
                        }
                        if (lane == 0u) ldsStoreProj(lds_descs + wave, rec);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            } else {
                if (__builtin_expect(!descs_preloaded, 0)) __builtin_trap();
            }

            if constexpr (CompactFastPath) {
                if (__builtin_expect(routes >= 16u, 0)) __builtin_trap();
                fastDownExpertPerWave<DownCB, SharedCB>(
                    decoder, lds_descs, q8_lds, lds_terms, route_weights,
                    waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)),
                    shared_gate_val, owned.begin, count_all, H,
                    routes, f_blocks, s_blocks, routed_items, tid, wave, lane);
                return;
            } else {
            const unsigned safe_col = owned.begin + ((lane < count_all) ? lane : (count_all - 1u));
            const FastDiv32 div_fb = FastDiv32::make(f_blocks);
            constexpr std::size_t kDownPayBytes = (DownCB == 19u) ? 32u : ((DownCB == 7u) ? 20u : 16u);

            // Process routed Q4_K / Q5_K / Q8_0 items (0..routed_items-1) with 2-in-flight prefetch across all 16 waves!
            const auto load_routed = [&](unsigned item, int4& wv, int4& w1v, std::uint32_t& qhv,
                                         std::uint32_t& m_lo, std::uint32_t& m_hi, std::uint8_t& m_sh,
                                         std::uint8_t& m_coded, bool& rdy) {
                unsigned r, b;
                div_fb.divmod(item, r, b);
                rdy = waveUniform(lds_descs[r].ready);
                if (rdy) {
                    const std::uint8_t* pay = waveUniform(lds_descs[r].payload);
                    const std::uint16_t* sc = waveUniform(lds_descs[r].scales);
                    const std::size_t idx = std::size_t(b) * H + safe_col;
                    wv = globalWeight<int4>(pay + idx * kDownPayBytes);
                    if constexpr (DownCB == 19u) {
                        w1v = globalWeight<int4>(pay + idx * 32u + 16u);
                        qhv = 0u;
                        m_lo = globalWeight<std::uint16_t>(sc + idx);
                        m_hi = 0u; m_sh = 0u; m_coded = 0u;
                    } else {
                        w1v = make_int4(0, 0, 0, 0);
                        if constexpr (DownCB == 7u)
                            qhv = globalWeight<std::uint32_t>(pay + idx * kDownPayBytes + 16u);
                        else
                            qhv = 0u;
                        const std::uint16_t* mn = waveUniform(lds_descs[r].mins);
                        const std::uint8_t mlay = waveUniform(lds_descs[r].metadata_layout);
                        if (waveUniform(nativeQuantisedLayoutRepresentation(mlay) ==
                                        NativeQuantisedMetadataRepresentation::SuperblockCoded)) {
                            const std::size_t sb =
                                std::size_t((b + waveUniform(nativeQuantisedLayoutPhase(mlay))) >> 3) * H + safe_col;
                            m_hi = globalWeight<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(mn) + sb);
                            const std::size_t bit =
                                std::size_t(waveUniform(nativeQuantisedLayoutCodeBitShift(mlay))) + idx * 12u;
                            m_lo = globalWeightUnalignedU32(reinterpret_cast<const std::uint8_t*>(sc) + (bit >> 3));
                            m_sh = static_cast<std::uint8_t>(bit & 7u);
                            m_coded = 1u;
                        } else {
                            m_lo = globalWeight<std::uint16_t>(sc + idx);
                            m_hi = globalWeight<std::uint16_t>(mn + idx);
                            m_sh = 0u;
                            m_coded = 0u;
                        }
                    }
                } else {
                    wv = make_int4(0, 0, 0, 0); w1v = make_int4(0, 0, 0, 0); qhv = 0u;
                    m_lo = 0u; m_hi = 0u; m_sh = 0u; m_coded = 0u;
                }
            };
            const auto consume_routed = [&](unsigned item, int4 w, int4 w1, std::uint32_t qh_bits,
                                            std::uint32_t m_lo, std::uint32_t m_hi, std::uint8_t m_sh,
                                            std::uint8_t m_coded, bool rdy) {
                float contrib = 0.0f;
                if (rdy) {
                    const auto* q8_blk = q8_lds + item;
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    int d = 0;
                    if constexpr (DownCB == 19u) {
                        (void)m_hi; (void)m_sh; (void)m_coded;
                        {
                            const int4 a0 = ldsLoadInt4(a128, 0u);
                            d = rocm_integer_contract::signedDot4(a0.x, w.x, d);
                            d = rocm_integer_contract::signedDot4(a0.y, w.y, d);
                            d = rocm_integer_contract::signedDot4(a0.z, w.z, d);
                            d = rocm_integer_contract::signedDot4(a0.w, w.w, d);
                        }
                        {
                            const int4 a1 = ldsLoadInt4(a128, 1u);
                            d = rocm_integer_contract::signedDot4(a1.x, w1.x, d);
                            d = rocm_integer_contract::signedDot4(a1.y, w1.y, d);
                            d = rocm_integer_contract::signedDot4(a1.z, w1.z, d);
                            d = rocm_integer_contract::signedDot4(a1.w, w1.w, d);
                        }
                        contrib = decoder.template native_quantised_block_contribution_from_reduced_terms_rn<19u>(
                            d, 0, q8_blk->scale, static_cast<std::uint16_t>(m_lo), 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
                    } else {
                        const int4 a0 = ldsLoadInt4(a128, 0u);
                        const int4 a1 = ldsLoadInt4(a128, 1u);
                        const uint2 act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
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
                                const std::uint32_t hb_lo = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u)) & 0xFu);
                                const std::uint32_t hb_hi = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u + 16u)) & 0xFu);
                                d = rocm_integer_contract::signedDot4(aa[g], static_cast<std::int32_t>((rw[g] & 0x0F0F0F0Fu) | hb_lo), d);
                                d = rocm_integer_contract::signedDot4(aa[g + 4u], static_cast<std::int32_t>(((rw[g] >> 4) & 0x0F0F0F0Fu) | hb_hi), d);
                            }
                        }
                        const float act_scale = __builtin_bit_cast(float, act_meta.x);
                        const std::int32_t act_sum = static_cast<std::int32_t>(act_meta.y);
                        float sc_f, mn_f;
                        if (m_coded != 0u) {
                            decodeCodedQ4K5KToFloat((m_lo >> m_sh) & 0xFFFu, m_hi, sc_f, mn_f);
                        } else {
                            sc_f = __half2float(__ushort_as_half(static_cast<std::uint16_t>(m_lo)));
                            mn_f = __half2float(__ushort_as_half(static_cast<std::uint16_t>(m_hi)));
                        }
                        contrib = rocm_native_quantised_commit_corrected_single_scale_block(0.0f, d, sc_f, act_sum, mn_f, act_scale);
                    }
                }
                if (lane < count_all) lds_terms[item * count_all + lane] = contrib;
            };

            const unsigned shared_wave_base = routed_items & 15u;
            const unsigned s_wave = (wave + 16u - shared_wave_base) & 15u;
            const bool sh_rdy = waveUniform(lds_descs[routes].ready);
            const std::uint8_t* sh_pay = waveUniform(lds_descs[routes].payload);
            const std::uint16_t* sh_sc = waveUniform(lds_descs[routes].scales);

            int4 sh_wl0{}, sh_wh0{};
            std::uint16_t sh_sv0 = 0u;
            bool sh_prefetched = false;

            if constexpr (DownCB == 19u) {
                // Q8_0 already issues 2048 B/wave (32 KB/CU across 16 waves) per block; 1-block-per-wave
                // keeps peak VGPRs <= 60 (zero spills on gfx906 & gfx1100 across all GateCB pairs!).
#pragma unroll 1
                for (unsigned it = wave; it < routed_items; it += 16u) {
                    int4 w_cur{}, w1_cur{};
                    std::uint32_t qh_cur = 0u, s_cur = 0u, m_cur = 0u;
                    std::uint8_t sh_cur = 0u, cd_cur = 0u;
                    bool r_cur = false;
                    load_routed(it, w_cur, w1_cur, qh_cur, s_cur, m_cur, sh_cur, cd_cur, r_cur);
                    consume_routed(it, w_cur, w1_cur, qh_cur, s_cur, m_cur, sh_cur, cd_cur, r_cur);
                }
            } else if (wave < routed_items) {
                int4 w_cur{}, w_nxt{}, w1_cur{}, w1_nxt{};
                std::uint32_t qh_cur = 0u, qh_nxt = 0u;
                std::uint32_t s_cur = 0u, m_cur = 0u, s_nxt = 0u, m_nxt = 0u;
                std::uint8_t sh_cur = 0u, cd_cur = 0u, sh_nxt = 0u, cd_nxt = 0u;
                bool r_cur = false, r_nxt = false;
                load_routed(wave, w_cur, w1_cur, qh_cur, s_cur, m_cur, sh_cur, cd_cur, r_cur);
                unsigned it = wave;
                // Peeled unconditional 2-in-flight loop: SIInsertWaitcnts keeps w_nxt/qh_nxt/s_nxt/m_nxt in flight!
#pragma unroll 1
                for (; it + 16u < routed_items; it += 16u) {
                    load_routed(it + 16u, w_nxt, w1_nxt, qh_nxt, s_nxt, m_nxt, sh_nxt, cd_nxt, r_nxt);
                    consume_routed(it, w_cur, w1_cur, qh_cur, s_cur, m_cur, sh_cur, cd_cur, r_cur);
                    w_cur = w_nxt; w1_cur = w1_nxt; qh_cur = qh_nxt;
                    s_cur = s_nxt; m_cur = m_nxt; sh_cur = sh_nxt; cd_cur = cd_nxt; r_cur = r_nxt;
                }
                // Overlap the first Shared Q8_0 block fetch with the final routed block's compute!
                if (s_wave < s_blocks) {
                    sh_prefetched = true;
                    if (sh_rdy) {
                        const std::size_t sidx = std::size_t(s_wave) * H + safe_col;
                        sh_wl0 = globalWeight<int4>(sh_pay + sidx * 32u);
                        sh_wh0 = globalWeight<int4>(sh_pay + sidx * 32u + 16u);
                        sh_sv0 = globalWeight<std::uint16_t>(sh_sc + sidx);
                    }
                }
                consume_routed(it, w_cur, w1_cur, qh_cur, s_cur, m_cur, sh_cur, cd_cur, r_cur);
            }

            // Shared Q8_0 items (routed_items..total_items-1), consuming overlapped first block when prefetched!
#pragma unroll 1
            for (unsigned sb = s_wave; sb < s_blocks; sb += 16u) {
                int4 wl{}, wh{};
                std::uint16_t sv = 0u;
                if (sb == s_wave && sh_prefetched) {
                    wl = sh_wl0; wh = sh_wh0; sv = sh_sv0;
                } else if (sh_rdy) {
                    const std::size_t idx = std::size_t(sb) * H + safe_col;
                    wl = globalWeight<int4>(sh_pay + idx * 32u);
                    wh = globalWeight<int4>(sh_pay + idx * 32u + 16u);
                    sv = globalWeight<std::uint16_t>(sh_sc + idx);
                }
                float contrib = 0.0f;
                if (sh_rdy) {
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
                if (lane < count_all) lds_terms[(routed_items + sb) * count_all + lane] = contrib;
            }
            } // end else (!CompactFastPath)

            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            // 1-barrier Wave16 exact ascending route + shared fold (1-cycle GFX906 DPP row_shl:1).
            if (waveUniform(routes < 16u && 16u * count_all <= 1024u)) {
                fastDownFoldWave16(
                    lds_descs, lds_terms, route_weights,
                    waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)),
                    shared_gate_val, owned.begin, count_all, routes, f_blocks, s_blocks, routed_items, tid);
                return;
            }
            if constexpr (CompactFastPath) __builtin_trap();
            if constexpr (!CompactFastPath) {
            if (tid < count_all) {
                const auto fold_blocks = [&](unsigned base_it, unsigned nb, unsigned parts, unsigned width) -> float {
                    float raw = 0.0f;
                    unsigned b = 0u;
                    for (unsigned p = 0u; p < parts; ++p) {
                        float p_acc = 0.0f;
                        const unsigned b_lim = (b < nb) ? min(nb, b + width) : b;
                        for (; b < b_lim; ++b)
                            p_acc = rocm_native_quantised_accumulate_rn(p_acc, lds_terms[(base_it + b) * count_all + tid]);
                        const float pval = device_fp32_contract::multiply(p_acc, 1.0f);
                        raw = (parts == 1u) ? pval : rocm_native_quantised_accumulate_rn(raw, pval);
                    }
                    return raw;
                };
                float routed = 0.0f;
                for (unsigned r = 0u; r < routes; ++r) {
                    float val = 0.0f;
                    if (lds_descs[r].ready) {
                        const float raw = fold_blocks(r * f_blocks, f_blocks, lds_descs[r].parts, lds_descs[r].partition_blocks);
                        val = rocm_native_quantised_weight_route_rn(route_weights[r], raw);
                    }
                    routed = rocm_native_quantised_accumulate_rn(routed, val);
                }
                float sh_val = 0.0f;
                if (lds_descs[routes].ready) {
                    const float raw = fold_blocks(routed_items, s_blocks, lds_descs[routes].parts, lds_descs[routes].partition_blocks);
                    sh_val = rocm_native_quantised_accumulate_rn(0.0f, rocm_native_quantised_weight_route_rn(1.0f, raw));
                }
                const float shared = device_fp32_contract::multiply(shared_gate_val, sh_val);
                asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)))[owned.begin + tid] =
                    device_fp32_contract::add(routed, shared);
            }
            return;
            }
        }
        if constexpr (CompactFastPath) __builtin_trap();
    }

    // All-16-wave 2-in-flight zero-spill Down for ALL other specialized (DownCB, SharedCB) pairs
    // (Q5_0, IQ4_NL, Q2_0, Q6_K, IQ4_XS, IQ3_XXS, IQ2_S/XS/XXS, Q4_0, Q3_K, Q2_K, IQ3_S, IQ1_S/M, MXFP4):
    // distributes all (routes*f_blocks + s_blocks) block items across ALL 16 waves, overlaps the first
    // Q8_0 shared block when SharedCB == 19u, and folds in canonical ascending Wave16 order (0-ULP exact!).
    if constexpr (DownCB != kFastDynamicCodebook && SharedCB != kFastDynamicCodebook &&
                  !((DownCB == 5u || DownCB == 7u || DownCB == 19u) && SharedCB == 19u) && !AllowExpanded) {
        const unsigned count_all = owned.end - owned.begin;
        const unsigned f_blocks = F >> 5;
        const unsigned s_blocks = S >> 5;
        const unsigned routed_items = routes * f_blocks;
        const unsigned total_items = routed_items + s_blocks;
        const unsigned descs_bytes = ((routes + 1u) * static_cast<unsigned>(sizeof(FastPhaseProjection)) + 15u) & ~15u;
        const unsigned terms_bytes = total_items * count_all * static_cast<unsigned>(sizeof(float));
        if (waveUniform(count_all > 0u && count_all <= 64u && routes < 16u &&
                        f_blocks > 0u && s_blocks > 0u &&
                        descs_bytes + terms_bytes <= avail_bytes)) {
            auto lds_descs = reinterpret_cast<LdsPtr<FastPhaseProjection>>(lds_completed);
            auto lds_terms = reinterpret_cast<LdsPtr<float>>(
                reinterpret_cast<LdsPtr<unsigned char>>(lds_completed) + descs_bytes);
            if constexpr (!CompactFastPath) {
                if (!descs_preloaded) {
                    if (wave <= routes) {
                        FastPhaseProjection rec{};
                        if (wave == routes) {
                            rec = makeFastProjectionDesc(
                                waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_down)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_down_policy)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_down)), S);
                            if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != SharedCB, 0)) __builtin_trap();
                        } else {
                            const int expert = waveUniform(route_experts[wave]);
                            const DeviceNativeQuantisedMatrixDesc* down_desc =
                                (expert >= 0 && static_cast<unsigned>(expert) < expert_count)
                                    ? &(experts_table + expert)->down : nullptr;
                            rec = makeFastProjectionDesc(
                                down_desc,
                                waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_down_policy)),
                                waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_down)), F);
                            if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != DownCB, 0)) __builtin_trap();
                        }
                        if (lane == 0u) ldsStoreProj(lds_descs + wave, rec);
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            } else {
                if (__builtin_expect(!descs_preloaded, 0)) __builtin_trap();
            }

            if constexpr (CompactFastPath) {
                if (__builtin_expect(routes >= 16u, 0)) __builtin_trap();
                fastDownExpertPerWave<DownCB, SharedCB>(
                    decoder, lds_descs, q8_lds, lds_terms, route_weights,
                    waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)),
                    shared_gate_val, owned.begin, count_all, H,
                    routes, f_blocks, s_blocks, routed_items, tid, wave, lane);
                return;
            } else {
            const unsigned safe_col = owned.begin + ((lane < count_all) ? lane : (count_all - 1u));
            const FastDiv32 div_fb = FastDiv32::make(f_blocks);
            const unsigned shared_wave_base = routed_items & 15u;
            const unsigned s_wave = (wave + 16u - shared_wave_base) & 15u;
            const bool sh_rdy = waveUniform(lds_descs[routes].ready);
            const std::uint8_t* sh_pay = waveUniform(lds_descs[routes].payload);
            const std::uint16_t* sh_sc = waveUniform(lds_descs[routes].scales);

            int4 sh_wl0{}, sh_wh0{};
            std::uint16_t sh_sv0 = 0u;
            bool sh_prefetched = false;

            const auto load_routed_op = [&](unsigned item, FastBlockOperand<DownCB>& op, bool& rdy) {
                unsigned r, b;
                div_fb.divmod(item, r, b);
                rdy = waveUniform(lds_descs[r].ready);
                if (rdy) {
                    op = fastPreloadBlockPtr<DownCB, false>(
                        waveUniform(lds_descs[r].payload),
                        waveUniform(lds_descs[r].scales),
                        waveUniform(lds_descs[r].mins),
                        waveUniform(lds_descs[r].emins),
                        waveUniform(lds_descs[r].metadata_layout),
                        b, safe_col, H, 0u);
                } else {
                    op = {};
                }
            };
            const auto consume_routed_op = [&](unsigned item, const FastBlockOperand<DownCB>& op, bool rdy) {
                float contrib = 0.0f;
                if (rdy) {
                    contrib = fastBlockContributionOptimized<DownCB, false>(decoder, op, q8_lds + item, nullptr);
                }
                if (lane < count_all) lds_terms[item * count_all + lane] = contrib;
            };

            if constexpr (DownCB == 19u) {
#pragma unroll 1
                for (unsigned it = wave; it < routed_items; it += 16u) {
                    FastBlockOperand<DownCB> op_cur{};
                    bool r_cur = false;
                    load_routed_op(it, op_cur, r_cur);
                    consume_routed_op(it, op_cur, r_cur);
                }
            } else if (wave < routed_items) {
                FastBlockOperand<DownCB> op_cur{}, op_nxt{};
                bool r_cur = false, r_nxt = false;
                load_routed_op(wave, op_cur, r_cur);
                unsigned it = wave;
#pragma unroll 1
                for (; it + 16u < routed_items; it += 16u) {
                    load_routed_op(it + 16u, op_nxt, r_nxt);
                    consume_routed_op(it, op_cur, r_cur);
                    op_cur = op_nxt; r_cur = r_nxt;
                }
                if constexpr (SharedCB == 19u) {
                    if (s_wave < s_blocks) {
                        sh_prefetched = true;
                        if (sh_rdy) {
                            const std::size_t sidx = std::size_t(s_wave) * H + safe_col;
                            sh_wl0 = globalWeight<int4>(sh_pay + sidx * 32u);
                            sh_wh0 = globalWeight<int4>(sh_pay + sidx * 32u + 16u);
                            sh_sv0 = globalWeight<std::uint16_t>(sh_sc + sidx);
                        }
                    }
                }
                consume_routed_op(it, op_cur, r_cur);
            }

            if constexpr (SharedCB == 19u) {
#pragma unroll 1
                for (unsigned sb = s_wave; sb < s_blocks; sb += 16u) {
                    int4 wl{}, wh{};
                    std::uint16_t sv = 0u;
                    if (sb == s_wave && sh_prefetched) {
                        wl = sh_wl0; wh = sh_wh0; sv = sh_sv0;
                    } else if (sh_rdy) {
                        const std::size_t idx = std::size_t(sb) * H + safe_col;
                        wl = globalWeight<int4>(sh_pay + idx * 32u);
                        wh = globalWeight<int4>(sh_pay + idx * 32u + 16u);
                        sv = globalWeight<std::uint16_t>(sh_sc + idx);
                    }
                    float contrib = 0.0f;
                    if (sh_rdy) {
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
                    if (lane < count_all) lds_terms[(routed_items + sb) * count_all + lane] = contrib;
                }
            } else {
                const std::uint16_t* sh_mn = waveUniform(lds_descs[routes].mins);
                const std::uint32_t* sh_em = waveUniform(lds_descs[routes].emins);
                const std::uint8_t sh_lay = waveUniform(lds_descs[routes].metadata_layout);
#pragma unroll 1
                for (unsigned sb = s_wave; sb < s_blocks; sb += 16u) {
                    float contrib = 0.0f;
                    if (sh_rdy) {
                        const auto sop = fastPreloadBlockPtr<SharedCB, false>(
                            sh_pay, sh_sc, sh_mn, sh_em, sh_lay, sb, safe_col, H, 0u);
                        contrib = fastBlockContributionOptimized<SharedCB, false>(
                            decoder, sop, q8_lds + routed_items + sb, nullptr);
                    }
                    if (lane < count_all) lds_terms[(routed_items + sb) * count_all + lane] = contrib;
                }
            }
            } // end else (!CompactFastPath)

            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
            fastDownFoldWave16(
                lds_descs, lds_terms, route_weights,
                waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)),
                shared_gate_val, owned.begin, count_all, routes, f_blocks, s_blocks, routed_items, tid);
            return;
        }
        if constexpr (CompactFastPath) __builtin_trap();
    }

    if constexpr (!(CompactFastPath &&
                    ((DownCB == kFastDynamicCodebook && SharedCB == kFastDynamicCodebook) ||
                     (DownCB != kFastDynamicCodebook && SharedCB != kFastDynamicCodebook && !AllowExpanded)))) {
#pragma unroll 1
    for (unsigned first = owned.begin; first < owned.end; first += 64u) {
        const unsigned count = waveUniform(min(64u, owned.end - first));
        const unsigned n = first + lane;

#pragma unroll 1
        for (unsigned r = wave; r <= routes; r += 16u) {
            const bool is_shared = waveUniform(r == routes);
            if constexpr (DownCB == kFastDynamicCodebook && SharedCB == kFastDynamicCodebook) {
                FastPhaseProjection rec{};
                unsigned blk_count = 0u;
                LdsPtr<const FastQ8Block48> act_q8 = q8_lds;
                float rw = 1.0f;
                if (is_shared) {
                    rec = makeFastProjectionDesc(
                        waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_down)),
                        waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_down_policy)),
                        waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_down)), S);
                    blk_count = S >> 5;
                    act_q8 = q8_lds + ((std::size_t(routes) * F) >> 5);
                } else {
                    const int expert = waveUniform(route_experts[r]);
                    const DeviceNativeQuantisedMatrixDesc* down_desc =
                        (expert >= 0 && static_cast<unsigned>(expert) < expert_count)
                            ? &(experts_table + expert)->down : nullptr;
                    rec = makeFastProjectionDesc(
                        down_desc,
                        waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_down_policy)),
                        waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_down)), F);
                    blk_count = F >> 5;
                    act_q8 = q8_lds + ((std::size_t(r) * F) >> 5);
                    rw = waveUniform(route_weights[r]);
                }
                if (__builtin_expect(!waveUniform(rec.ready), 0)) {
                    const unsigned cur_lane = threadIdx.x & 63u;
                    if (cur_lane < count)
                        lds_completed[std::size_t(r) * 64u + cur_lane] = 0.0f;
                } else {
                    const unsigned u_first = waveUniform(first);
                    const unsigned cur_lane = threadIdx.x & 63u;
                    if (cur_lane < count) {
                        const float raw = fastDownRowDynamicLds(
                            waveUniform(rec.codebook),
                            asLds<const FastIQTablesLds>(&scratch.iq_tables),
                            waveUniform(rec.payload), waveUniform(rec.scales),
                            waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                            u_first + cur_lane, H, waveUniform(blk_count),
                            waveUniform(rec.parts), waveUniform(rec.partition_blocks), act_q8);
                        const float weighted = rocm_native_quantised_weight_route_rn(waveUniform(rw), raw);
                        lds_completed[std::size_t(r) * 64u + (threadIdx.x & 63u)] =
                            is_shared ? rocm_native_quantised_accumulate_rn(0.f, weighted) : weighted;
                    }
                }
            } else if (is_shared) {
                const FastPhaseProjection rec = makeFastProjectionDesc(
                    waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_down)),
                    waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_down_policy)),
                    waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_down)), S);
                const bool ready = waveUniform(rec.ready);
                const unsigned parts = waveUniform(rec.parts);
                const unsigned width = waveUniform(rec.partition_blocks);
                if (__builtin_expect(!ready, 0)) {
                    if (lane < count)
                        lds_completed[std::size_t(r) * 64u + lane] = 0.0f;
                } else {
                    const std::uint8_t s_cb = waveUniform(rec.codebook);
                    if constexpr (SharedCB != kFastDynamicCodebook) {
                        if (__builtin_expect(s_cb != SharedCB, 0)) __builtin_trap();
                    }
                    const std::uint8_t* pay = waveUniform(rec.payload);
                    const std::uint16_t* sc = waveUniform(rec.scales);
                    const std::uint16_t* mn = waveUniform(rec.mins);
                    const std::uint32_t* em = waveUniform(rec.emins);
                    const std::uint8_t lay = waveUniform(rec.metadata_layout);
                    const unsigned s_blocks = S >> 5;
                    auto s_q8 = q8_lds + ((std::size_t(routes) * F) >> 5);
                    if (lane < count) {
                        const float raw = [&]() {
                            if constexpr (SharedCB == kFastDynamicCodebook)
                                return fastDownRowDynamicLds(
                                    s_cb, asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                    pay, sc, mn, em, lay, n, H, s_blocks, parts, width, s_q8);
                            else
                                return fastDownRow<SharedCB>(decoder, pay, sc, mn, em, lay, n, H, s_blocks, parts, width, s_q8);
                        }();
                        lds_completed[std::size_t(r) * 64u + lane] =
                            rocm_native_quantised_accumulate_rn(0.f, rocm_native_quantised_weight_route_rn(1.f, raw));
                    }
                }
            } else {
                const int expert = waveUniform(route_experts[r]);
                const DeviceNativeQuantisedMatrixDesc* down_desc =
                    (expert >= 0 && static_cast<unsigned>(expert) < expert_count)
                        ? &(experts_table + expert)->down : nullptr;
                const FastPhaseProjection rec = makeFastProjectionDesc(
                    down_desc,
                    waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_down_policy)),
                    waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_down)), F);
                const bool ready = waveUniform(rec.ready);
                const unsigned parts = waveUniform(rec.parts);
                const unsigned width = waveUniform(rec.partition_blocks);
                if (__builtin_expect(!ready, 0)) {
                    if (lane < count)
                        lds_completed[std::size_t(r) * 64u + lane] = 0.0f;
                } else {
                    const std::uint8_t cb = waveUniform(rec.codebook);
                    const std::uint8_t* pay = waveUniform(rec.payload);
                    const std::uint16_t* sc = waveUniform(rec.scales);
                    const std::uint16_t* mn = waveUniform(rec.mins);
                    const std::uint32_t* em = waveUniform(rec.emins);
                    const std::uint8_t lay = waveUniform(rec.metadata_layout);
                    const unsigned f_blocks = F >> 5;
                    auto r_q8 = q8_lds + ((std::size_t(r) * F) >> 5);
                    const float rw = waveUniform(route_weights[r]);
                    if constexpr (DownCB == kFastDynamicCodebook) {
                        if (lane < count) {
                            const float raw = fastDownRowDynamicLds(
                                cb, asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                pay, sc, mn, em, lay, n, H, f_blocks, parts, width, r_q8);
                            lds_completed[std::size_t(r) * 64u + lane] = rocm_native_quantised_weight_route_rn(rw, raw);
                        }
                    } else if (__builtin_expect(cb == DownCB, 1)) {
                        if (lane < count) {
                            const float raw = fastDownRow<DownCB>(
                                decoder, pay, sc, mn, em, lay, n, H, f_blocks, parts, width, r_q8);
                            lds_completed[std::size_t(r) * 64u + lane] = rocm_native_quantised_weight_route_rn(rw, raw);
                        }
                    } else {
                        __builtin_trap();
                    }
                }
            }
        }

        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < count) {
            const unsigned col_n = first + tid;
            float routed = 0.0f;
            for (unsigned r = 0u; r < routes; ++r)
                routed = rocm_native_quantised_accumulate_rn(routed, lds_completed[std::size_t(r) * 64u + tid]);
            const float shared = device_fp32_contract::multiply(
                shared_gate_val, lds_completed[std::size_t(routes) * 64u + tid]);
            asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)))[col_n] = device_fp32_contract::add(routed, shared);
        }
        if (owned.end - first > 64u)
            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    }
    }
}

/** @brief Zero-ds_bpermute 64-lane unsigned max via 4x 1-cycle GFX906 DPP row_shl + 4 readlanes. */
__device__ __forceinline__ unsigned fastWaveMaxU32(unsigned v) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
    asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:8 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v), "v"(v));
    asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:4 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v), "v"(v));
    asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:2 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v), "v"(v));
    asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(v) : "v"(v), "v"(v));
    const unsigned m0 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(v), 0));
    const unsigned m1 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(v), 16));
    const unsigned m2 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(v), 32));
    const unsigned m3 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(v), 48));
    const unsigned m01 = (m0 >= m1) ? m0 : m1;
    const unsigned m23 = (m2 >= m3) ? m2 : m3;
    return (m01 >= m23) ? m01 : m23;
#else
    return __builtin_amdgcn_readfirstlane(router_native::waveMaxU32(v));
#endif
}

/**
 * @brief Exact 0-ULP 2-stage raw-logit TopK for 512 experts (T<=6 per wave DPP + 48-lane in-register DPP merge).
 *
 * Uses 1-cycle GFX906 DPP wave max in Stage 1 (zero ds_bpermute!) and holds 8*6=48 candidates in
 * Wave-0 lanes 0..47 (3 DPP rows, virtually eliminating tail-collision fallbacks), certifying exactness
 * via strict `sel_keys[sel_ext-1] > max(stage_tail[0..7])`. Any NaN/Inf, tail collision, 70.0 range
 * guard, or 1e-5 tie-margin guard returns false for exact softmax fallback.
 */
template<std::uint8_t PreloadGateCB = 0u, std::uint8_t PreloadUpCB = PreloadGateCB>
__device__ __forceinline__ bool fastSelectRawTopK512(
    const float* logits,
    int selection_extent,
    router_native::RouterSelectionShared& selection,
    const rocm_q8_residual::NativeDecoder* preload_dec = nullptr,
    LdsPtr<unsigned char> preload_lds = nullptr)
{
    const unsigned u_tid = threadIdx.x;
    const unsigned u_wave = u_tid >> 6;
    const unsigned u_lane = u_tid & 63u;
    const int sel_ext = selection_extent + 1; // 2..16
    const int per_wave = (sel_ext < 6) ? sel_ext : 6;
#if defined(__HIP_DEVICE_COMPILE__)
    auto* stage_keys = (unsigned __attribute__((opencl_local))*)((unsigned char __attribute__((opencl_local))*)selection.expert_probs);
#else
    auto* stage_keys = reinterpret_cast<unsigned*>(selection.expert_probs);
#endif
    auto* stage_ids = stage_keys + 48u;
    auto* stage_tail = stage_keys + 96u;
    auto* stage_ok = stage_keys + 104u;

    constexpr unsigned kPreG = fastIQGridBytes<PreloadGateCB>();
    constexpr unsigned kPreU = (PreloadGateCB == PreloadUpCB) ? 0u : fastIQGridBytes<PreloadUpCB>();
    FastIQGridPreload512<PreloadGateCB> pre_g{};
    FastIQGridPreload512<PreloadUpCB> pre_u{};
    if constexpr (kPreG + kPreU > 0u) {
        if (preload_lds && u_tid >= 512u) {
            const unsigned t512 = u_tid - 512u;
            if constexpr (kPreG > 0u) pre_g.issue(*preload_dec, t512);
            if constexpr (kPreU > 0u) pre_u.issue(*preload_dec, t512);
        }
    }
    if (u_tid < 512u) {
#if defined(__HIP_DEVICE_COMPILE__)
        const auto* g_logits = reinterpret_cast<const float __attribute__((address_space(1)))*>(
            reinterpret_cast<std::uintptr_t>(logits));
#else
        const float* g_logits = logits;
#endif
        const float v = g_logits[u_tid];
        const unsigned bits = __builtin_bit_cast(unsigned, v);
        const bool is_bad = ((bits & 0x7f800000u) == 0x7f800000u);
        const bool w_ok = (__ballot(is_bad) == 0ull);
        if (u_lane == 0u) stage_ok[u_wave] = w_ok ? 1u : 0u;
        if (__builtin_expect(w_ok, 1)) {
            unsigned key = router_native::orderedRouteKey32(v);
            const unsigned base = u_wave * 6u;
#pragma unroll 1
            for (int s = 0; s < per_wave; ++s) {
                const unsigned best = fastWaveMaxU32(key);
                const std::uint64_t mask = __ballot(key == best);
                const unsigned win_lane = static_cast<unsigned>(__builtin_ctzll(mask));
                if (u_lane == 0u) {
                    stage_keys[base + static_cast<unsigned>(s)] = best;
                    stage_ids[base + static_cast<unsigned>(s)] = (u_wave << 6) | win_lane;
                }
                if (u_lane == win_lane) key = 0u;
            }
            if (u_lane == 0u) {
                for (int s = per_wave; s < 6; ++s) {
                    stage_keys[base + static_cast<unsigned>(s)] = 0u;
                    stage_ids[base + static_cast<unsigned>(s)] = 0u;
                }
            }
            if (sel_ext > 6) {
                const unsigned tail_k = fastWaveMaxU32(key);
                if (u_lane == 0u) stage_tail[u_wave] = tail_k;
            } else if (u_lane == 0u) {
                stage_tail[u_wave] = 0u;
            }
        }
    }
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    if constexpr (kPreG + kPreU > 0u) {
        if (preload_lds && u_tid >= 512u) {
            const unsigned t512 = u_tid - 512u;
            if constexpr (kPreG > 0u) pre_g.store(preload_lds, t512);
            if constexpr (kPreU > 0u) pre_u.store(preload_lds + kPreG, t512);
        }
    }
    if (u_tid < 64u) {
        const bool ok_w = (u_lane < 8u) ? (stage_ok[u_lane] != 0u) : true;
        bool ok = (__ballot(!ok_w) == 0ull);
        if (__builtin_expect(ok, 1)) {
            unsigned cur_key = (u_lane < 48u) ? stage_keys[u_lane] : 0u;
            const unsigned cur_id = (u_lane < 48u) ? stage_ids[u_lane] : 0u;
            unsigned max_tail = 0u;
            if (sel_ext > 6) {
                unsigned tk = (u_lane < 8u) ? stage_tail[u_lane] : 0u;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:4 row_mask:0x1 bank_mask:0xf bound_ctrl:1" : "=v"(tk) : "v"(tk), "v"(tk));
                asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:2 row_mask:0x1 bank_mask:0xf bound_ctrl:1" : "=v"(tk) : "v"(tk), "v"(tk));
                asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:1 row_mask:0x1 bank_mask:0xf bound_ctrl:1" : "=v"(tk) : "v"(tk), "v"(tk));
                max_tail = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(tk), 0));
#else
                max_tail = __builtin_amdgcn_readfirstlane(router_native::waveMaxU32(tk));
#endif
            }
            unsigned my_sel_key = 0u;
            unsigned my_sel_id = 0u;
            unsigned last_key = 0u;
#pragma unroll 1
            for (int slot = 0; slot < sel_ext; ++slot) {
                unsigned m = cur_key;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx906__)
                asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:8 row_mask:0x7 bank_mask:0xf bound_ctrl:1" : "=v"(m) : "v"(m), "v"(m));
                asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:4 row_mask:0x7 bank_mask:0xf bound_ctrl:1" : "=v"(m) : "v"(m), "v"(m));
                asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:2 row_mask:0x7 bank_mask:0xf bound_ctrl:1" : "=v"(m) : "v"(m), "v"(m));
                asm("s_nop 1\n\tv_max_u32_dpp %0, %1, %2 row_shl:1 row_mask:0x7 bank_mask:0xf bound_ctrl:1" : "=v"(m) : "v"(m), "v"(m));
                const unsigned m0 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(m), 0));
                const unsigned m1 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(m), 16));
                const unsigned m2 = static_cast<unsigned>(__builtin_amdgcn_readlane(static_cast<int>(m), 32));
                const unsigned m01 = (m0 >= m1) ? m0 : m1;
                const unsigned best = (m01 >= m2) ? m01 : m2;
#else
                const unsigned best = __builtin_amdgcn_readfirstlane(router_native::waveMaxU32(m));
#endif
                const std::uint64_t eq = __ballot(cur_key == best) & 0xFFFFFFFFFFFFull;
                const unsigned win_lane = static_cast<unsigned>(__builtin_ctzll(eq));
                const unsigned winner = static_cast<unsigned>(
                    __builtin_amdgcn_readlane(static_cast<int>(cur_id), static_cast<int>(win_lane)));
                if (u_lane == static_cast<unsigned>(slot)) {
                    my_sel_key = best;
                    my_sel_id = winner;
                }
                last_key = best;
                if (u_lane == win_lane) cur_key = 0u;
            }
            if (sel_ext > 6 && !(last_key > max_tail)) ok = false;
            if (__builtin_expect(ok, 1)) {
                const float my_val = router_native::orderedRouteKey32ToFloat(my_sel_key);
                const float top0_val = __builtin_bit_cast(float,
                    __builtin_amdgcn_readlane(__builtin_bit_cast(int, my_val), 0));
                const float topk_val = __builtin_bit_cast(float,
                    __builtin_amdgcn_readlane(__builtin_bit_cast(int, my_val), selection_extent - 1));
                const float prev_val = __shfl_up(my_val, 1, 16);
                const float diff = prev_val - my_val;
                const bool bad_diff = (u_lane > 0u && u_lane < static_cast<unsigned>(sel_ext) &&
                                       diff != 0.0f && diff < 1e-5f);
                if (!(top0_val - topk_val < 70.0f) || __ballot(bad_diff) != 0ull)
                    ok = false;
                else if (u_lane < static_cast<unsigned>(selection_extent))
                    selection.selected_ids[u_lane] = static_cast<int>(my_sel_id);
            }
        }
        if (u_lane == 0u) selection.shared_sum[0] = ok ? 1.0f : 0.0f;
    }
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
    return selection.shared_sum[0] != 0.0f;
}

/**
 * @brief Ultra-compact overlapped Phase 3a+3b for CompactFastPath Q4/Q5/Q8 Down + Q8 Shared:
 *   - Waves `0..routes-1` fetch their own Down descriptor AND prefetch cold HBM2 block `b=0`
 *     BEFORE `workgroupJoin`, completely hiding Phase-3a `gate_partials -> d_q8` quantization
 *     with ZERO VGPR growth (`V <= 44`) and ZERO `.text` bloat.
 *   - Waves `routes..15` (`6` waves = `384T` for routes=10) quantize L2-hot `gate_partials4 -> d_q8`
 *     FIRST (zero cold-HBM2 vmcnt(0) stalls!), then prefetch Shared Down `sb = wave - routes`
 *     right before `workgroupJoin`.
 */
template<std::uint8_t DownCB, std::uint8_t SharedDownCB>
__device__ __forceinline__ void fastPhase3PreloadAndDown(
    const NativeLayoutRouterFFNArgs& suffix,
    FastFFNSuffixScratch& scratch,
    rocm_q8_residual::NativeDecoder& decoder,
    LdsPtr<FastQ8Block48> d_q8,
    LdsPtr<float> lds_completed,
    const float4* gate_partials4,
    unsigned p3_H,
    unsigned p3_F,
    unsigned p3_S,
    unsigned routes,
    unsigned values,
    bool defer_shared_to_p2,
    unsigned p2_my_cohort)
{
    (void)suffix;
    static_assert((DownCB == 4u || DownCB == 5u || DownCB == 6u || DownCB == 7u || DownCB == 19u ||
                   DownCB == kNativeQuantisedQ2_0Codebook) &&
                  SharedDownCB == 19u);
    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned gdim = gridDim.x;
    const unsigned wave = waveUniform(tid >> 6);
    const unsigned lane = lane64();

    const auto owned = NativeLayoutDownGeometry::rows(p3_H, bid, gdim);
    const unsigned count_all = owned.end - owned.begin;
    const unsigned safe_col = owned.begin + ((lane < count_all) ? lane : (count_all - 1u));
    const unsigned f_blocks = p3_F >> 5;
    const unsigned s_blocks = p3_S >> 5;
    const unsigned routed_items = routes * f_blocks;
    const unsigned descs_bytes = ((routes + 1u) * static_cast<unsigned>(sizeof(FastPhaseProjection)) + 15u) & ~15u;
    auto lds_descs = reinterpret_cast<LdsPtr<FastPhaseProjection>>(lds_completed);
    auto lds_route = reinterpret_cast<LdsPtr<float>>(
        reinterpret_cast<LdsPtr<unsigned char>>(lds_completed) + descs_bytes);

    // Only block b=0 (or shared sb=sh_w) held live across workgroupJoin -> keeps V <= 44 and 0B spills!
    // Keep 16-bit slcBufLoadU16 results strictly in std::uint16_t (NEVER zext to uint32_t before
    // workgroupJoin or loop backedges, which would emit v_and_b32 0xffff + s_waitcnt vmcnt(0)!).
    int4 w0{}, w0_hi{};
    std::uint32_t qh0 = 0u;
    std::uint32_t meta0_a = 0u, meta0_b = 0u, meta1_b = 0u;
    std::uint16_t meta0_s16 = 0u, meta0_m16 = 0u;

    const unsigned sh_w = wave - routes;
    const unsigned sh_waves = 16u - routes;

    if (wave < routes) {
        const auto* v_rt = reinterpret_cast<const volatile DeviceMoELayerRuntimeView*>(
            waveUniform(LLAMINAR_FAST_FFN_FIELD(runtime)));
        auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
        const DeviceMoEExpertDescriptorView* experts_table = waveUniform(bank->experts);
        const unsigned expert_count = waveUniform(bank->expert_count);
        const unsigned p3_shared_first_bid = gdim - s_blocks;
        const bool use_lds_ids = waveUniform(
            (!defer_shared_to_p2 || bid < p3_shared_first_bid) && (wave <= p2_my_cohort));
        const int expert = use_lds_ids
            ? waveUniform(scratch.selection.selected_ids[wave])
            : waveUniform(v_rt->topk_expert_ids[wave]);
        const float rw = waveUniform(v_rt->topk_weights[wave]);
        const DeviceNativeQuantisedMatrixDesc* desc_ptr =
            (expert >= 0 && static_cast<unsigned>(expert) < expert_count)
                ? &(experts_table + expert)->down : nullptr;
        const FastPhaseProjection rec = makeFastProjectionDesc(
            desc_ptr,
            waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_down_policy)),
            waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_down)), p3_F);
        if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != DownCB, 0))
            __builtin_trap();
        if (lane == 0u) {
            scratch.route_experts[wave] = expert;
            scratch.route_weights[wave] = rw;
            ldsStoreProj(lds_descs + wave, rec);
        }
        if (waveUniform(rec.ready)) {
            const auto pay_v = full_hc_native::makeSlcBufferView(rec.payload);
            const auto sc_v = full_hc_native::makeSlcBufferView(rec.scales);
            const std::uint32_t idx0 = safe_col;
            if constexpr (DownCB == 5u || DownCB == 7u) {
                constexpr std::uint32_t kPayBytes = (DownCB == 7u) ? 20u : 16u;
                const bool is_coded = waveUniform(
                    nativeQuantisedLayoutRepresentation(rec.metadata_layout) ==
                    NativeQuantisedMetadataRepresentation::SuperblockCoded);
                w0 = full_hc_native::slcBufLoadInt4(pay_v, idx0 * kPayBytes);
                if constexpr (DownCB == 7u)
                    qh0 = full_hc_native::slcBufLoadU32(pay_v, idx0 * kPayBytes + 16u);
                if (__builtin_expect(is_coded && f_blocks <= 8u, 1)) {
                    const unsigned phase = waveUniform(nativeQuantisedLayoutPhase(rec.metadata_layout));
                    const unsigned cbs = waveUniform(nativeQuantisedLayoutCodeBitShift(rec.metadata_layout));
                    const unsigned sb0 = phase >> 3;
                    const unsigned sb1 = (f_blocks - 1u + phase) >> 3;
                    meta0_b = full_hc_native::ntWeightRead<std::uint32_t>(
                        reinterpret_cast<const std::uint32_t*>(rec.mins) + std::size_t(sb0) * p3_H + safe_col);
                    meta1_b = waveUniform(sb1 != sb0)
                        ? full_hc_native::ntWeightRead<std::uint32_t>(
                              reinterpret_cast<const std::uint32_t*>(rec.mins) + std::size_t(sb1) * p3_H + safe_col)
                        : meta0_b;
                    meta0_a = full_hc_native::slcBufLoadU32(sc_v, (cbs + idx0 * 12u) >> 3);
                } else {
                    const auto mn_v = full_hc_native::makeSlcBufferView(rec.mins);
                    meta0_s16 = full_hc_native::slcBufLoadU16(sc_v, idx0 << 1);
                    meta0_m16 = full_hc_native::slcBufLoadU16(mn_v, idx0 << 1);
                }
            } else if constexpr (DownCB == 4u || DownCB == 6u || DownCB == kNativeQuantisedQ2_0Codebook) {
                if constexpr (DownCB == kNativeQuantisedQ2_0Codebook) {
                    const std::uint64_t q2 = full_hc_native::slcBufLoadU64(pay_v, idx0 * 8u);
                    w0.x = static_cast<int>(static_cast<std::uint32_t>(q2));
                    w0.y = static_cast<int>(static_cast<std::uint32_t>(q2 >> 32));
                } else {
                    constexpr std::uint32_t kPayBytes = (DownCB == 6u) ? 20u : 16u;
                    w0 = full_hc_native::slcBufLoadInt4(pay_v, idx0 * kPayBytes);
                    if constexpr (DownCB == 6u)
                        qh0 = full_hc_native::slcBufLoadU32(pay_v, idx0 * kPayBytes + 16u);
                }
                meta0_s16 = full_hc_native::slcBufLoadU16(sc_v, idx0 << 1);
            } else {
                w0 = full_hc_native::slcBufLoadInt4(pay_v, idx0 * 32u);
                w0_hi = full_hc_native::slcBufLoadInt4(pay_v, idx0 * 32u + 16u);
                meta0_s16 = full_hc_native::slcBufLoadU16(sc_v, idx0 << 1);
            }
        }
    } else {
        // Waves routes..15: quantize L2-hot gate_partials4 -> d_q8 FIRST (zero cold-HBM2 stall!),
        // then fetch shared_down descriptor and prefetch Shared Down block `sb = sh_w` before barrier!
        const unsigned n_quads = values >> 2;
        const unsigned q_tid = tid - (routes << 6);
        const unsigned q_stride = sh_waves << 6;
        const bool has0 = (q_tid < n_quads);
        const bool has1 = (q_tid + q_stride < n_quads);
        const float4 v0 = has0 ? globalWeight<float4>(gate_partials4 + q_tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v1 = has1 ? globalWeight<float4>(gate_partials4 + q_tid + q_stride) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (has0) fastQuantizeFourLds(v0, q_tid, d_q8);
        if (has1) fastQuantizeFourLds(v1, q_tid + q_stride, d_q8);
        if (__builtin_expect(2u * q_stride < n_quads, 0)) {
#pragma unroll 1
            for (unsigned q = q_tid + 2u * q_stride; q < n_quads; q += q_stride) {
                fastQuantizeFourLds(globalWeight<float4>(gate_partials4 + q), q, d_q8);
            }
        }
        const FastPhaseProjection sh_rec = makeFastProjectionDesc(
            waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_down)),
            waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_down_policy)),
            waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_down)), p3_S);
        if (__builtin_expect(sh_rec.ready && waveUniform(sh_rec.codebook) != 19u, 0))
            __builtin_trap();
        if (wave == routes && lane == 0u)
            ldsStoreProj(lds_descs + routes, sh_rec);
        if (waveUniform(sh_rec.ready) && sh_w < s_blocks) {
            const auto sh_pay_v = full_hc_native::makeSlcBufferView(sh_rec.payload);
            const auto sh_sc_v = full_hc_native::makeSlcBufferView(sh_rec.scales);
            const std::uint32_t sidx = sh_w * p3_H + safe_col;
            w0 = full_hc_native::slcBufLoadInt4(sh_pay_v, sidx * 32u);
            w0_hi = full_hc_native::slcBufLoadInt4(sh_pay_v, sidx * 32u + 16u);
            meta0_s16 = full_hc_native::slcBufLoadU16(sh_sc_v, sidx << 1);
        }
        if (tid == 1023u)
            scratch.shared_gate_value = 1.0f / (1.0f + expf(-globalWeight<float>(LLAMINAR_FAST_FFN_FIELD(down_partials))));
    }

    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

    const auto cons_q8 = [&](int4 wl, int4 wh, std::uint16_t sv, LdsPtr<const FastQ8Block48> q8_blk) -> float {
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
        unsigned sv_u = sv;
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(sv_u));
#endif
        return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<19u>(
            d, 0, q8_blk->scale, static_cast<std::uint16_t>(sv_u), 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
    };

    if (wave < routes) {
        float out_v = 0.0f;
        const bool rdy = waveUniform(lds_descs[wave].ready);
        if (rdy) {
            const auto pay_v = full_hc_native::makeSlcBufferView(waveUniform(lds_descs[wave].payload));
            const auto sc_v = full_hc_native::makeSlcBufferView(waveUniform(lds_descs[wave].scales));
            const std::uint16_t* mn_ptr = waveUniform(lds_descs[wave].mins);
            const std::uint8_t mlay = waveUniform(lds_descs[wave].metadata_layout);
            const unsigned r_parts = waveUniform(lds_descs[wave].parts);
            const unsigned r_width = waveUniform(lds_descs[wave].partition_blocks);
            const float rw = waveUniform(scratch.route_weights[wave]);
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
                constexpr std::uint32_t kPayBytes = (DownCB == 7u) ? 20u : 16u;
                const auto dot_q45 = [&](int4 w, std::uint32_t qh_bits, unsigned b, uint2& act_meta) -> int {
                    const auto* q8_blk = d_q8 + base_q8 + b;
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    const int4 a0 = ldsLoadInt4(a128, 0u);
                    const int4 a1 = ldsLoadInt4(a128, 1u);
                    act_meta = ldsLoadUint2(reinterpret_cast<LdsPtr<const RawUint2>>(&q8_blk->scale));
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
                    return d;
                };
                const bool is_coded = waveUniform(
                    nativeQuantisedLayoutRepresentation(mlay) ==
                    NativeQuantisedMetadataRepresentation::SuperblockCoded);
                if (__builtin_expect(is_coded && f_blocks <= 8u, 1)) {
                    const unsigned phase = waveUniform(nativeQuantisedLayoutPhase(mlay));
                    const unsigned cbs = waveUniform(nativeQuantisedLayoutCodeBitShift(mlay));
                    const unsigned sb0 = phase >> 3;
                    const std::uint32_t mn0 = meta0_b;
                    const std::uint32_t mn1 = meta1_b;
                    const auto load_coded_b = [&](unsigned b, int4& wv, std::uint32_t& qhv, std::uint32_t& m_lo) {
                        const std::uint32_t idx = b * p3_H + safe_col;
                        wv = full_hc_native::slcBufLoadInt4(pay_v, idx * kPayBytes);
                        if constexpr (DownCB == 7u)
                            qhv = full_hc_native::slcBufLoadU32(pay_v, idx * kPayBytes + 16u);
                        m_lo = full_hc_native::slcBufLoadU32(sc_v, (cbs + idx * 12u) >> 3);
                    };
                    const auto cons_coded_b = [&](unsigned b, int4 w, std::uint32_t qh_bits, std::uint32_t m_lo) -> float {
                        uint2 act_meta{};
                        const int d = dot_q45(w, qh_bits, b, act_meta);
                        const std::uint32_t idx = b * p3_H + safe_col;
                        const unsigned m_sh = (cbs + idx * 12u) & 7u;
                        const std::uint32_t m_hi = waveUniform(((b + phase) >> 3) == sb0) ? mn0 : mn1;
                        float sc_f, mn_f;
                        decodeCodedQ4K5KToFloat((m_lo >> m_sh) & 0xFFFu, m_hi, sc_f, mn_f);
                        return rocm_native_quantised_commit_corrected_single_scale_block(
                            0.0f, d, sc_f, static_cast<std::int32_t>(act_meta.y), mn_f, __builtin_bit_cast(float, act_meta.x));
                    };
                    int4 w1{};
                    std::uint32_t qh1 = 0u, s1 = 0u;
                    unsigned b = 0u;
#pragma unroll 1
                    for (; b + 2u < f_blocks; b += 2u) {
                        load_coded_b(b + 1u, w1, qh1, s1);
                        commit_blk(b, cons_coded_b(b, w0, qh0, meta0_a));
                        load_coded_b(b + 2u, w0, qh0, meta0_a);
                        commit_blk(b + 1u, cons_coded_b(b + 1u, w1, qh1, s1));
                    }
                    const bool has1 = (b + 1u < f_blocks);
                    if (has1) load_coded_b(b + 1u, w1, qh1, s1);
                    commit_blk(b, cons_coded_b(b, w0, qh0, meta0_a));
                    if (has1) commit_blk(b + 1u, cons_coded_b(b + 1u, w1, qh1, s1));
                } else {
                    const auto mn_v = full_hc_native::makeSlcBufferView(mn_ptr);
                    const auto load_direct_b = [&](unsigned b, int4& wv, std::uint32_t& qhv,
                                                   std::uint16_t& sv, std::uint16_t& mv) {
                        const std::uint32_t idx = b * p3_H + safe_col;
                        wv = full_hc_native::slcBufLoadInt4(pay_v, idx * kPayBytes);
                        if constexpr (DownCB == 7u)
                            qhv = full_hc_native::slcBufLoadU32(pay_v, idx * kPayBytes + 16u);
                        sv = full_hc_native::slcBufLoadU16(sc_v, idx << 1);
                        mv = full_hc_native::slcBufLoadU16(mn_v, idx << 1);
                    };
                    const auto cons_direct_b = [&](unsigned b, int4 w, std::uint32_t qh_bits,
                                                   std::uint16_t sv, std::uint16_t mv) -> float {
                        uint2 act_meta{};
                        const int d = dot_q45(w, qh_bits, b, act_meta);
                        unsigned sv_u = sv, mv_u = mv;
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(sv_u), "+v"(mv_u));
#endif
                        const float sc_f = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sv_u)));
                        const float mn_f = __half2float(__ushort_as_half(static_cast<std::uint16_t>(mv_u)));
                        return rocm_native_quantised_commit_corrected_single_scale_block(
                            0.0f, d, sc_f, static_cast<std::int32_t>(act_meta.y), mn_f, __builtin_bit_cast(float, act_meta.x));
                    };
                    int4 w1{};
                    std::uint32_t qh1 = 0u;
                    std::uint16_t s1 = 0u, m1 = 0u;
                    unsigned b = 0u;
#pragma unroll 1
                    for (; b + 2u < f_blocks; b += 2u) {
                        load_direct_b(b + 1u, w1, qh1, s1, m1);
                        commit_blk(b, cons_direct_b(b, w0, qh0, meta0_s16, meta0_m16));
                        load_direct_b(b + 2u, w0, qh0, meta0_s16, meta0_m16);
                        commit_blk(b + 1u, cons_direct_b(b + 1u, w1, qh1, s1, m1));
                    }
                    const bool has1 = (b + 1u < f_blocks);
                    if (has1) load_direct_b(b + 1u, w1, qh1, s1, m1);
                    commit_blk(b, cons_direct_b(b, w0, qh0, meta0_s16, meta0_m16));
                    if (has1) commit_blk(b + 1u, cons_direct_b(b + 1u, w1, qh1, s1, m1));
                }
            } else if constexpr (DownCB == 4u || DownCB == 6u || DownCB == kNativeQuantisedQ2_0Codebook) {
                const auto load_sym_b = [&](unsigned b, int4& wv, std::uint32_t& qhv, std::uint16_t& sv) {
                    const std::uint32_t idx = b * p3_H + safe_col;
                    if constexpr (DownCB == kNativeQuantisedQ2_0Codebook) {
                        const std::uint64_t q2 = full_hc_native::slcBufLoadU64(pay_v, idx * 8u);
                        wv.x = static_cast<int>(static_cast<std::uint32_t>(q2));
                        wv.y = static_cast<int>(static_cast<std::uint32_t>(q2 >> 32));
                    } else {
                        constexpr std::uint32_t kPayBytes = (DownCB == 6u) ? 20u : 16u;
                        wv = full_hc_native::slcBufLoadInt4(pay_v, idx * kPayBytes);
                        if constexpr (DownCB == 6u)
                            qhv = full_hc_native::slcBufLoadU32(pay_v, idx * kPayBytes + 16u);
                    }
                    sv = full_hc_native::slcBufLoadU16(sc_v, idx << 1);
                };
                const auto cons_sym_b = [&](unsigned b, int4 w, std::uint32_t qh_bits, std::uint16_t sv) -> float {
                    const auto* q8_blk = d_q8 + base_q8 + b;
                    const auto* a128 = reinterpret_cast<LdsPtr<const RawInt4>>(q8_blk->codes);
                    const int4 a0 = ldsLoadInt4(a128, 0u);
                    const int4 a1 = ldsLoadInt4(a128, 1u);
                    const std::int32_t aa[8]{a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                    int d = 0;
                    if constexpr (DownCB == 4u) {
                        const std::uint32_t rw4[4]{
                            static_cast<std::uint32_t>(w.x), static_cast<std::uint32_t>(w.y),
                            static_cast<std::uint32_t>(w.z), static_cast<std::uint32_t>(w.w)};
#pragma unroll
                        for (unsigned g = 0u; g < 4u; ++g) {
                            std::uint32_t lo = 0u, hi = 0u;
                            fastDecodeNibbleLutWord<4u>(rw4[g], lo, hi);
                            d = rocm_integer_contract::signedDot4(aa[g], static_cast<std::int32_t>(lo), d);
                            d = rocm_integer_contract::signedDot4(aa[g + 4u], static_cast<std::int32_t>(hi), d);
                        }
                    } else if constexpr (DownCB == 6u) {
                        const std::uint32_t rw4[4]{
                            static_cast<std::uint32_t>(w.x), static_cast<std::uint32_t>(w.y),
                            static_cast<std::uint32_t>(w.z), static_cast<std::uint32_t>(w.w)};
#pragma unroll
                        for (unsigned g = 0u; g < 4u; ++g) {
                            const std::uint32_t hb_lo = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u)) & 0xFu);
                            const std::uint32_t hb_hi = fastQ5HighBitsToPackedBytes((qh_bits >> (g * 4u + 16u)) & 0xFu);
                            const std::uint32_t vlo = (rw4[g] & 0x0F0F0F0Fu) | hb_lo;
                            const std::uint32_t vhi = ((rw4[g] >> 4) & 0x0F0F0F0Fu) | hb_hi;
                            d = rocm_integer_contract::signedDot4(
                                aa[g], static_cast<std::int32_t>((vlo + 0x70707070u) ^ 0x80808080u), d);
                            d = rocm_integer_contract::signedDot4(
                                aa[g + 4u], static_cast<std::int32_t>((vhi + 0x70707070u) ^ 0x80808080u), d);
                        }
                    } else {
                        std::int32_t q0, q1, q2, q3, q4, q5, q6, q7;
                        fastDecodeQ2_0Word(static_cast<std::uint32_t>(w.x), q0, q1, q2, q3);
                        d = rocm_integer_contract::signedDot4(aa[0], q0, d);
                        d = rocm_integer_contract::signedDot4(aa[1], q1, d);
                        d = rocm_integer_contract::signedDot4(aa[2], q2, d);
                        d = rocm_integer_contract::signedDot4(aa[3], q3, d);
                        fastDecodeQ2_0Word(static_cast<std::uint32_t>(w.y), q4, q5, q6, q7);
                        d = rocm_integer_contract::signedDot4(aa[4], q4, d);
                        d = rocm_integer_contract::signedDot4(aa[5], q5, d);
                        d = rocm_integer_contract::signedDot4(aa[6], q6, d);
                        d = rocm_integer_contract::signedDot4(aa[7], q7, d);
                    }
                    unsigned sv_u = sv;
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(sv_u));
#endif
                    return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<DownCB>(
                        d, 0, q8_blk->scale, static_cast<std::uint16_t>(sv_u), 0u, 0u, 0, 0, 0, 0u, 0, 0, 0, 0);
                };
                int4 w1{};
                std::uint32_t qh1 = 0u;
                std::uint16_t s1 = 0u;
                unsigned b = 0u;
#pragma unroll 1
                for (; b + 2u < f_blocks; b += 2u) {
                    load_sym_b(b + 1u, w1, qh1, s1);
                    commit_blk(b, cons_sym_b(b, w0, qh0, meta0_s16));
                    load_sym_b(b + 2u, w0, qh0, meta0_s16);
                    commit_blk(b + 1u, cons_sym_b(b + 1u, w1, qh1, s1));
                }
                const bool has1 = (b + 1u < f_blocks);
                if (has1) load_sym_b(b + 1u, w1, qh1, s1);
                commit_blk(b, cons_sym_b(b, w0, qh0, meta0_s16));
                if (has1) commit_blk(b + 1u, cons_sym_b(b + 1u, w1, qh1, s1));
            } else {
                // DownCB == 19u (Q8_0): consume prefetched b=0 immediately, then b=1..f_blocks-1.
                commit_blk(0u, cons_q8(w0, w0_hi, meta0_s16, d_q8 + base_q8));
#pragma unroll 1
                for (unsigned b = 1u; b < f_blocks; ++b) {
                    const std::uint32_t idx = b * p3_H + safe_col;
                    const int4 wl = full_hc_native::slcBufLoadInt4(pay_v, idx * 32u);
                    const int4 wh = full_hc_native::slcBufLoadInt4(pay_v, idx * 32u + 16u);
                    const std::uint16_t sv = full_hc_native::slcBufLoadU16(sc_v, idx << 1);
                    commit_blk(b, cons_q8(wl, wh, sv, d_q8 + base_q8 + b));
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
        const bool sh_rdy = waveUniform(lds_descs[routes].ready);
        if (sh_w < s_blocks) {
            const float contrib = sh_rdy ? cons_q8(w0, w0_hi, meta0_s16, d_q8 + routed_items + sh_w) : 0.0f;
            if (lane < count_all) lds_route[(routes + sh_w) * count_all + lane] = contrib;
        }
        if (sh_w + sh_waves < s_blocks) {
            const auto sh_pay_v = full_hc_native::makeSlcBufferView(waveUniform(lds_descs[routes].payload));
            const auto sh_sc_v = full_hc_native::makeSlcBufferView(waveUniform(lds_descs[routes].scales));
#pragma unroll 1
            for (unsigned sb = sh_w + sh_waves; sb < s_blocks; sb += sh_waves) {
                float contrib = 0.0f;
                if (sh_rdy) {
                    const std::uint32_t sidx = sb * p3_H + safe_col;
                    const int4 wl = full_hc_native::slcBufLoadInt4(sh_pay_v, sidx * 32u);
                    const int4 wh = full_hc_native::slcBufLoadInt4(sh_pay_v, sidx * 32u + 16u);
                    const std::uint16_t sv = full_hc_native::slcBufLoadU16(sh_sc_v, sidx << 1);
                    contrib = cons_q8(wl, wh, sv, d_q8 + routed_items + sb);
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
        const float shared_gate_val = waveUniform(scratch.shared_gate_value);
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
            asGlobal(waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output)))[owned.begin + lane] =
                device_fp32_contract::add(routed, shared);
        }
    }
}

/**
 * @brief Complete sharded L1-I-cache-resident HC + Router + MoE FFN megakernel.
 */
template<std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t SharedCB, bool AllowExpanded = false,
         bool CompactFastPath = false, std::uint8_t SharedDownCB = SharedCB, std::uint8_t UpCB = GateCB>
__global__ __launch_bounds__(1024, 1) void fastFullNativeHCFFNKernel(
    NativeLayoutRouterFFNArgs suffix,
    FullNativeHCFFNPrefixArgs prefix,
    unsigned dynamic_bytes,
    NativeEmbeddingIQTables iq_tables)
{
    __shared__ FastFullNativeHCFFNShared shared;
    extern __shared__ __align__(16) unsigned char dynamic_storage[];

    FastWeightedGridBarrier grid{prefix.barrier_state};
    grid.validateEntry();
    constexpr bool kAllowIQ4NLHC = (GateCB == 4u || DownCB == 4u || SharedCB == 4u ||
        GateCB == kFastDynamicCodebook || DownCB == kFastDynamicCodebook);
    fastHCPrefixPhase<FastWeightedGridBarrier, CompactFastPath, kAllowIQ4NLHC>(
        prefix, grid, shared.hc, dynamic_storage, dynamic_bytes);

    // After Barrier 3, ZERO prefix fields remain live (only `grid` = 2 SGPRs)!
    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned gdim = gridDim.x;
    const unsigned routes = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(top_k)));
    const bool live = waveUniform(suffix.ffn.rows.activeRows() != 0);

    if (__builtin_expect(!live, 0)) goto handle_inactive_row;

    {
        if constexpr (GateCB == kFastDynamicCodebook || DownCB == kFastDynamicCodebook ||
                      SharedCB == kFastDynamicCodebook || SharedDownCB == kFastDynamicCodebook ||
                      UpCB == kFastDynamicCodebook) {
            if (tid == 0u) {
                shared.ffn.iq_tables.iq3s = iq_tables.iq3s;
                shared.ffn.iq_tables.iq3xxs = iq_tables.iq3xxs;
                shared.ffn.iq_tables.iq2s = iq_tables.iq2s;
                shared.ffn.iq_tables.iq2xs = iq_tables.iq2xs;
                shared.ffn.iq_tables.iq2xxs = iq_tables.iq2xxs;
                shared.ffn.iq_tables.iq1s = iq_tables.iq1s;
            }
        }
        rocm_q8_residual::NativeDecoder decoder(
            (GateCB == kFastDynamicCodebook && DownCB == kFastDynamicCodebook &&
             SharedCB == kFastDynamicCodebook && SharedDownCB == kFastDynamicCodebook)
                ? NativeEmbeddingIQTables{}
                : iq_tables);

        // Phase 1: Hidden Q8 (48B bank-conflict-free) + Router (+ deferred Phase-2 Shared when eligible!).
        const unsigned p1_H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
        const unsigned p1_S = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(shared_columns)));
        const unsigned p1_F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
        const unsigned hidden_bytes = (p1_H >> 5) * static_cast<unsigned>(sizeof(FastQ8Block48));
        auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
        auto arena_lds = asLds<unsigned char>(dynamic_storage) + hidden_bytes;
        const unsigned avail_after_hidden = (dynamic_bytes > hidden_bytes) ? (dynamic_bytes - hidden_bytes) : 0u;
        const unsigned shared_tiles32 = p1_S >> 5;
        const bool defer_ok = ((!AllowExpanded && SharedCB != kFastDynamicCodebook && GateCB != kFastDynamicCodebook) ||
            (SharedCB == kFastDynamicCodebook && GateCB == kFastDynamicCodebook)) &&
            waveUniform((p1_S & 31u) == 0u && shared_tiles32 > 0u &&
                        LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_gate_policy) <= 16u &&
                        routes >= 2u && gdim >= 1u + shared_tiles32 + routes * 5u &&
                        p1_F > 0u && p1_F <= 256u &&
                        2u * 16u * 32u * static_cast<unsigned>(sizeof(float)) <= avail_after_hidden);
        if constexpr (CompactFastPath) {
            if (__builtin_expect(!defer_ok, 0)) __builtin_trap();
        }
        const bool defer_shared_to_p2 = CompactFastPath ? true : defer_ok;

        fastRouterAndSharedPhase<SharedCB, CompactFastPath>(
            suffix, shared.ffn, decoder, q8_lds, asLds<std::uint32_t>(arena_lds),
            avail_after_hidden, defer_shared_to_p2);
        if constexpr (CompactFastPath) {
            const unsigned b3_wave = waveUniform(tid >> 6);
            grid.syncEx<3>((b3_wave < 4u) || (bid == gdim - 1u && b3_wave == 15u));
        } else {
            grid.sync<3>(); // Barrier 4: router logits + shared gate + bank ready
        }

        // Phase 2: Packed TopK Selection + Zero-FLAT Publish + Paired Routed Gate/Up (+ concurrent Shared!).
        const unsigned shared_first_bid = gdim - shared_tiles32;
        unsigned p2_my_cohort = 0u;
        if (defer_shared_to_p2 && bid >= shared_first_bid) {
            const unsigned sh_rank = bid - shared_first_bid;
            if constexpr (SharedCB != kFastDynamicCodebook && GateCB != kFastDynamicCodebook && !AllowExpanded) {
                fastSharedGateUpTile32Specialized<SharedCB>(
                    suffix, shared.ffn, decoder, q8_lds, asLds<float>(arena_lds), avail_after_hidden, sh_rank);
            } else if constexpr (SharedCB == kFastDynamicCodebook && GateCB == kFastDynamicCodebook) {
                fastSharedGateUpTile32Dynamic(
                    suffix, shared.ffn, q8_lds, asLds<float>(arena_lds), sh_rank);
            }
        } else {
            unsigned cohorts = min(routes, gdim);
            unsigned cohort = ((bid + 1u) * cohorts - 1u) / gdim;
            unsigned explicit_owners = 0u, explicit_rank = 0u;
            int selection_extent = static_cast<int>(routes);
            bool normalize_here = LLAMINAR_FAST_ROUTER_FIELD(normalize_router_weights);
            if (defer_shared_to_p2) {
                cohorts = routes;
                if (bid == 0u) {
                    cohort = 0u;
                    selection_extent = static_cast<int>(routes);
                } else {
                    const unsigned rt_ctas = shared_first_bid - 1u;
                    const unsigned base_per = rt_ctas / routes;
                    const unsigned extra = rt_ctas % routes;
                    const unsigned small_cohorts = routes - extra;
                    const unsigned split_bid = small_cohorts * base_per;
                    const unsigned rt_bid = bid - 1u;
                    if (rt_bid < split_bid) {
                        cohort = rt_bid / base_per;
                        explicit_owners = base_per;
                        explicit_rank = rt_bid - cohort * base_per;
                    } else {
                        const unsigned rem = rt_bid - split_bid;
                        explicit_owners = base_per + 1u;
                        const unsigned hi_idx = rem / explicit_owners;
                        cohort = small_cohorts + hi_idx;
                        explicit_rank = rem - hi_idx * explicit_owners;
                    }
                    selection_extent = static_cast<int>(cohort + 1u);
                    normalize_here = false;
                }
            } else if constexpr (!CompactFastPath) {
                const bool closed_owned_prefix = (gdim >= routes);
                selection_extent = (closed_owned_prefix && bid != 0u) ? static_cast<int>(cohort + 1u)
                                                                      : static_cast<int>(routes);
                normalize_here = normalize_here && (!closed_owned_prefix || bid == 0u);
            }
            p2_my_cohort = (bid == 0u) ? (routes - 1u) : cohort;

            auto& selection = shared.ffn.selection;
            const int num_experts = LLAMINAR_FAST_FFN_FIELD(experts);
            constexpr unsigned kP2GridG = (CompactFastPath && GateCB != kFastDynamicCodebook && !AllowExpanded)
                ? fastIQGridBytes<GateCB>() : 0u;
            constexpr unsigned kP2GridU = (CompactFastPath && GateCB != kFastDynamicCodebook && !AllowExpanded && GateCB != UpCB)
                ? fastIQGridBytes<UpCB>() : 0u;
            const bool can_fast_raw =
                (!normalize_here && num_experts == 512 && selection_extent >= 1 &&
                 selection_extent <= 15 && selection_extent < router_native::kDeviceMoEMaxTopK);
            const bool prestage_grid = (kP2GridG + kP2GridU > 0u) && can_fast_raw &&
                !(defer_shared_to_p2 && bid == 0u) &&
                waveUniform(avail_after_hidden >= 4096u + kP2GridG + kP2GridU);
            const bool fast_raw_topk_done = can_fast_raw
                ? fastSelectRawTopK512<
                      (kP2GridG > 0u) ? GateCB : 0u,
                      (kP2GridU > 0u) ? UpCB : ((kP2GridG > 0u) ? GateCB : 0u)>(
                      LLAMINAR_FAST_ROUTER_FIELD(router_logits), selection_extent, selection,
                      &decoder, prestage_grid ? (arena_lds + 4096u) : nullptr)
                : false;
            if (!fast_raw_topk_done) {
                router_native::selectProbabilities<false, 256, false, WorkgroupJoinMemory::LDSOnly,
                    router_native::TopKTransferPolicy::RowNativeRoot,
                    router_native::SelectorIntermediateStorage::ThreadPair, true, true, !CompactFastPath, CompactFastPath>(
                    LLAMINAR_FAST_ROUTER_FIELD(router_logits), nullptr, num_experts, selection_extent, normalize_here, selection);
            }

            if (__builtin_expect(bid == 0u && tid < routes, 0)) {
                fastPublishLiveRouteSlot(
                    asLds<const FastValidatedRuntimeBank>(&shared.ffn.bank),
                    static_cast<int>(tid),
                    asLds<const int>(selection.selected_ids),
                    asLds<const float>(selection.selected_weights),
                    static_cast<unsigned>(num_experts),
                    LLAMINAR_FAST_ROUTER_FIELD(router_indices),
                    LLAMINAR_FAST_ROUTER_FIELD(router_weights_output),
                    LLAMINAR_FAST_ROUTER_FIELD(write_router_outputs));
            }

            if (!(defer_shared_to_p2 && bid == 0u)) {
                fastRoutedGateUpPhase<GateCB, AllowExpanded, CompactFastPath, UpCB>(
                    shared.ffn, decoder, cohorts, cohort,
                    q8_lds, arena_lds, avail_after_hidden, explicit_owners, explicit_rank, prestage_grid);
            }
        }
        if constexpr (CompactFastPath && (!AllowExpanded || GateCB == kFastDynamicCodebook)) {
            // Only tid < 32 (CompactFastPath Gate+Up / SharedGateUpTile32) or bid==0 && tid < routes write global memory.
            grid.syncEx<4>(tid < 64u);
        } else {
            grid.sync<4>(); // Barrier 5: routed+shared SwiGLU activations + authoritative runtime topk ids/weights ready
        }

        // Phase 3: Vectorized Activated Q8 Quantize + Overlapped Route & Down Descriptor Fetch + Down.
        const unsigned p3_H = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns)));
        const unsigned p3_F = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(routed_columns)));
        const unsigned p3_S = waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(shared_columns)));
        const unsigned values = routes * p3_F + p3_S;
        auto d_q8 = asLds<FastQ8Block48>(dynamic_storage);
        const unsigned down_q8_bytes = (values >> 5) * static_cast<unsigned>(sizeof(FastQ8Block48));
        auto lds_completed = asLds<float>(dynamic_storage + down_q8_bytes);
        const unsigned avail_after_down_q8 = (dynamic_bytes > down_q8_bytes) ? (dynamic_bytes - down_q8_bytes) : 0u;

        bool descs_preloaded_ok = false;
        if constexpr ((DownCB != kFastDynamicCodebook && SharedDownCB != kFastDynamicCodebook && !AllowExpanded) ||
                      (DownCB == kFastDynamicCodebook && SharedDownCB == kFastDynamicCodebook)) {
            const auto owned = NativeLayoutDownGeometry::rows(p3_H, bid, gdim);
            const unsigned count_all = owned.end - owned.begin;
            const unsigned f_blocks = p3_F >> 5;
            const unsigned s_blocks = p3_S >> 5;
            const unsigned total_items = routes * f_blocks + s_blocks;
            const unsigned descs_bytes = ((routes + 1u) * static_cast<unsigned>(sizeof(FastPhaseProjection)) + 15u) & ~15u;
            const unsigned terms_bytes = total_items * count_all * static_cast<unsigned>(sizeof(float));
            descs_preloaded_ok = waveUniform(
                ((values >> 2) & 7u) == 0u && count_all > 0u && count_all <= 64u && routes < 16u &&
                f_blocks > 0u && s_blocks > 0u && descs_bytes + terms_bytes <= avail_after_down_q8);
        }
        if constexpr (CompactFastPath) {
            if (__builtin_expect(!descs_preloaded_ok || (values >> 2) > 960u, 0)) __builtin_trap();
        }
        const bool descs_preloaded = CompactFastPath ? true : descs_preloaded_ok;

        const float4* gate_partials4 = reinterpret_cast<const float4*>(waveUniform(LLAMINAR_FAST_FFN_FIELD(gate_partials)));
        if constexpr (CompactFastPath && !AllowExpanded &&
                      (DownCB == 4u || DownCB == 5u || DownCB == 6u || DownCB == 7u || DownCB == 19u ||
                       DownCB == kNativeQuantisedQ2_0Codebook) && SharedDownCB == 19u) {
            fastPhase3PreloadAndDown<DownCB, SharedDownCB>(
                suffix, shared.ffn, decoder, d_q8, lds_completed, gate_partials4,
                p3_H, p3_F, p3_S, routes, values, defer_shared_to_p2, p2_my_cohort);
            return;
        }
        if (descs_preloaded) {
            // Waves 0..4 (320 threads = 40 aligned 8-thread Q8 cohorts) dual-prefetch gate_partials quads
            // CONCURRENTLY while ALL 11 waves 5..15 fetch routes 0..9 + shared_down in ONE single parallel pass!
            const unsigned wave = waveUniform(tid >> 6);
            if (wave < 5u) {
                const unsigned n_quads = values >> 2;
                if (CompactFastPath || __builtin_expect(n_quads <= 960u, 1)) {
                    const float4 v0 = (tid < n_quads) ? globalWeight<float4>(gate_partials4 + tid) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const bool has1 = (tid + 320u < n_quads);
                    const float4 v1 = has1 ? globalWeight<float4>(gate_partials4 + tid + 320u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if constexpr (CompactFastPath && GateCB == 5u && UpCB == 5u) {
#pragma unroll 1
                        for (unsigned p = 0u; p < 2u; ++p) {
                            const unsigned q = tid + p * 320u;
                            if (q < n_quads) fastQuantizeFourLds((p == 0u) ? v0 : v1, q, d_q8);
                        }
                    } else {
                        const unsigned passes = waveUniform((n_quads > 640u) ? 3u : 2u);
#pragma unroll 1
                        for (unsigned p = 0u; p < passes; ++p) {
                            const unsigned q = tid + p * 320u;
                            if (q < n_quads) {
                                const float4 val = (p == 0u) ? v0 : ((p == 1u) ? v1 : globalWeight<float4>(gate_partials4 + q));
                                fastQuantizeFourLds(val, q, d_q8);
                            }
                        }
                    }
                } else if constexpr (!CompactFastPath) {
                    for (unsigned quad = tid; quad < n_quads; quad += 320u) {
                        const float4 val = globalWeight<float4>(gate_partials4 + quad);
                        fastQuantizeFourLds(val, quad, d_q8);
                    }
                }
            } else {
                const unsigned lane = lane64();
                const auto* v_rt = reinterpret_cast<const volatile DeviceMoELayerRuntimeView*>(
                    waveUniform(LLAMINAR_FAST_FFN_FIELD(runtime)));
                auto bank = asLds<const FastValidatedRuntimeBank>(&shared.ffn.bank);
                const DeviceMoEExpertDescriptorView* experts_table = waveUniform(bank->experts);
                const unsigned expert_count = waveUniform(bank->expert_count);
                auto lds_descs = reinterpret_cast<LdsPtr<FastPhaseProjection>>(lds_completed);
                for (unsigned r = wave - 5u; r <= routes; r += 11u) {
                    const bool is_sh = (r == routes);
                    const DeviceNativeQuantisedMatrixDesc* desc_ptr = nullptr;
                    unsigned pol_max = 0u, red_dim = 0u;
                    std::uint32_t exec_m = 0u;
                    if (is_sh) {
                        desc_ptr = waveUniform(LLAMINAR_FAST_FFN_FIELD(shared_down));
                        pol_max = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(shared_down_policy));
                        exec_m = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(shared_down));
                        red_dim = p3_S;
                    } else {
                        const unsigned p3_shared_first_bid = gdim - (p3_S >> 5);
                        const bool use_lds_ids = waveUniform(
                            (!defer_shared_to_p2 || bid < p3_shared_first_bid) && (r <= p2_my_cohort));
                        const int expert = use_lds_ids
                            ? waveUniform(shared.ffn.selection.selected_ids[r])
                            : waveUniform(v_rt->topk_expert_ids[r]);
                        const float rw = waveUniform(v_rt->topk_weights[r]);
                        desc_ptr = (expert >= 0 && static_cast<unsigned>(expert) < expert_count)
                            ? &(experts_table + expert)->down : nullptr;
                        pol_max = waveUniform(LLAMINAR_FAST_SUFFIX_POLICY_MAX(routed_down_policy));
                        exec_m = waveUniform(LLAMINAR_FAST_SUFFIX_MASK(routed_down));
                        red_dim = p3_F;
                        if (lane == 0u) {
                            shared.ffn.route_experts[r] = expert;
                            shared.ffn.route_weights[r] = rw;
                        }
                    }
                    const FastPhaseProjection rec = makeFastProjectionDesc(desc_ptr, pol_max, exec_m, red_dim);
                    if (is_sh) {
                        if constexpr (SharedDownCB != kFastDynamicCodebook) {
                            if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != SharedDownCB, 0)) __builtin_trap();
                        }
                    } else {
                        if constexpr (DownCB != kFastDynamicCodebook) {
                            if (__builtin_expect(rec.ready && waveUniform(rec.codebook) != DownCB, 0)) __builtin_trap();
                        }
                    }
                    if (lane == 0u) ldsStoreProj(lds_descs + r, rec);
                }
            }
        } else if constexpr (!CompactFastPath) {
            for (unsigned quad = tid; quad < (values >> 2); quad += 1024u) {
                const float4 val = globalWeight<float4>(gate_partials4 + quad);
                fastQuantizeFourLds(val, quad, d_q8);
            }
            if (tid >= 960u && (tid - 960u) < routes) {
                const unsigned r = tid - 960u;
                const auto* v_rt = reinterpret_cast<const volatile DeviceMoELayerRuntimeView*>(
                    LLAMINAR_FAST_FFN_FIELD(runtime));
                shared.ffn.route_experts[r] = v_rt->topk_expert_ids[r];
                shared.ffn.route_weights[r] = v_rt->topk_weights[r];
            }
        }
        if (tid == 1023u)
            shared.ffn.shared_gate_value = 1.0f / (1.0f + expf(-globalWeight<float>(LLAMINAR_FAST_FFN_FIELD(down_partials))));
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

        fastDownPhase<DownCB, SharedDownCB, AllowExpanded, CompactFastPath>(
            shared.ffn, decoder, d_q8, lds_completed, avail_after_down_q8, descs_preloaded);
        return;
    }

handle_inactive_row:
    if (bid == 0u) {
        if (waveUniform(tid >> 6) == 0u) {
            auto* rt = reinterpret_cast<DeviceMoELayerRuntimeView*>(LLAMINAR_FAST_FFN_FIELD(runtime));
            fastAcquireValidatedBank(
                asLds<FastValidatedRuntimeBank>(&shared.ffn.bank), rt,
                static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(experts)), routes, false, suffix.ffn.original, lane64());
        }
        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
        if (tid < routes) {
            auto* rt = asGlobal(shared.ffn.bank.runtime);
            asGlobal(rt->topk_expert_ids)[tid] = -1;
            asGlobal(rt->topk_weights)[tid] = 0.0f;
            asGlobal(rt->route_participant_ids)[tid] = -1;
            if (LLAMINAR_FAST_ROUTER_FIELD(write_router_outputs)) {
                float* li = LLAMINAR_FAST_ROUTER_FIELD(router_indices);
                float* lw = LLAMINAR_FAST_ROUTER_FIELD(router_weights_output);
                if (li && lw) {
                    asGlobal(li)[tid] = -1.0f;
                    asGlobal(lw)[tid] = 0.0f;
                }
            }
        }
    }
    {
        const auto owned = NativeLayoutDownGeometry::rows(
            waveUniform(static_cast<unsigned>(LLAMINAR_FAST_FFN_FIELD(hidden_columns))), bid, gdim);
        float* out = waveUniform(LLAMINAR_FAST_FFN_FIELD(combined_output));
        for (unsigned c = owned.begin + tid; c < owned.end; c += 1024u)
            asGlobal(out)[c] = 0.0f;
    }
}

/** @brief Helper to extract exact single codebook ID (0..31); ExpandedInt8Min promotion is retired. */
inline bool extractSingleCodebookMask(std::uint32_t mask, std::uint8_t& codebook, bool& has_expanded) noexcept
{
    has_expanded = false;
    if (mask == 0u || (mask & (mask - 1u)) != 0u) return false;
    codebook = static_cast<std::uint8_t>(__builtin_ctz(mask));
    return true;
}

/** @brief Decode (GateCB, DownCB, SharedCB, allow_expanded) from execution masks (symmetric Shared). */
inline bool decodeFastKey(
    const ResidentMoEFFNExecutionMasks& execution,
    std::uint8_t& gate_cb,
    std::uint8_t& down_cb,
    std::uint8_t& shared_cb,
    bool& allow_expanded) noexcept
{
    bool g_exp = false, d_exp = false, sg_exp = false, sd_exp = false;
    std::uint8_t sg_cb = 0u, sd_cb = 0u;
    if (!extractSingleCodebookMask(execution.routed_gate, gate_cb, g_exp) ||
        !extractSingleCodebookMask(execution.routed_down, down_cb, d_exp) ||
        !extractSingleCodebookMask(execution.shared_gate, sg_cb, sg_exp) ||
        !extractSingleCodebookMask(execution.shared_down, sd_cb, sd_exp))
        return false;
    if (sg_exp || sd_exp || sg_cb != sd_cb)
        return false;
    shared_cb = sg_cb;
    allow_expanded = g_exp || d_exp;
    return true;
}

/**
 * @brief Full 5-codebook key supporting split (SharedGateCB != SharedDownCB) and
 *        2-codebook routed Gate/Up unions (e.g., UD-IQ1_S Gate=IQ2_S, Up=IQ2_XXS).
 */
struct FastHCFFNCodebookKey {
    std::uint8_t gate_cb = 0u;
    std::uint8_t up_cb = 0u;          ///< Equal to gate_cb for 1-bit routed_gate, else higher codebook ID.
    std::uint8_t down_cb = 0u;
    std::uint8_t shared_gate_cb = 0u;
    std::uint8_t shared_down_cb = 0u;
};

/** @brief Decode complete 5-codebook key from sealed execution masks. */
inline bool decodeFastKeyFull(
    const ResidentMoEFFNExecutionMasks& execution,
    FastHCFFNCodebookKey& key) noexcept
{
    bool d_exp = false, sg_exp = false, sd_exp = false;
    if (!extractSingleCodebookMask(execution.routed_down, key.down_cb, d_exp) ||
        !extractSingleCodebookMask(execution.shared_gate, key.shared_gate_cb, sg_exp) ||
        !extractSingleCodebookMask(execution.shared_down, key.shared_down_cb, sd_exp))
        return false;
    const std::uint32_t gmask = execution.routed_gate;
    if (gmask == 0u) return false;
    const std::uint8_t lo = static_cast<std::uint8_t>(__builtin_ctz(gmask));
    const std::uint32_t rem = gmask & (gmask - 1u);
    if (rem == 0u) {
        key.gate_cb = lo;
        key.up_cb = lo;
        return true;
    }
    if ((rem & (rem - 1u)) != 0u) return false;
    key.gate_cb = lo;
    key.up_cb = static_cast<std::uint8_t>(__builtin_ctz(rem));
    return true;
}

/** @brief Populate FastPhaseProjection directly from a by-value descriptor (safe for kernargs). */
__device__ __forceinline__ FastPhaseProjection makeFastProjectionDescFromValue(
    const DeviceNativeQuantisedMatrixDesc& d,
    unsigned policy_parts,
    std::uint32_t execution_mask,
    unsigned reduction)
{
    FastPhaseProjection r{};
    r.parts = 1u;
    r.partition_blocks = reduction >> 5;
    const auto* pay = waveUniform(d.payload);
    const auto* sc = waveUniform(static_cast<const std::uint16_t*>(d.scales));
    if (__builtin_expect(!pay || !sc, 0)) return r;
    const std::uint8_t cb = waveUniform(d.codebook_id);
    if (__builtin_expect(!residentMoEFFNDecoderAllows(execution_mask, cb), 0))
        __builtin_trap();
    r.parts = policy_parts;
    r.partition_blocks = ((reduction >> 5) + policy_parts - 1u) / policy_parts;
    r.payload = pay;
    r.scales = sc;
    r.mins = waveUniform(static_cast<const std::uint16_t*>(d.mins));
    r.emins = waveUniform(static_cast<const std::uint32_t*>(d.emins));
    r.codebook = cb;
    r.metadata_layout = waveUniform(d.metadata_layout);
    r.ready = true;
    return r;
}

/** @brief Compact static LDS for fastMappedFFNSuffixKernel (replaces unused TopK scratch). */
struct FastMappedSuffixScratch {
    FastValidatedRuntimeBank bank;
    FastIQTablesLds iq_tables;
    int local_experts[router_native::kDeviceMoEMaxTopK];
    unsigned local_slots[router_native::kDeviceMoEMaxTopK];
    unsigned remote_slots[router_native::kDeviceMoEMaxTopK];
    unsigned local_count;
    unsigned remote_count;
    float split_gate[32];
    float split_up[32];
};
static_assert(sizeof(FastMappedSuffixScratch) <= 3456u);

/**
 * @brief Mapped-overlay FFN Suffix megakernel: compact local routed + shared Gate/Up/SwiGLU + Down.
 *
 * Runs concurrently with outbound mapped dispatch/ticket publication after
 * `fastMappedRoutePrefixKernel` completes. Compacts active local routed slots
 * so 100% of admitted CTAs execute live GPU experts (skipping remote CPU slots),
 * writes raw unweighted local contributions (and exact 0.0f for remote slots)
 * to `route_contributions`, and writes un-gated partial Shared Down to `shared_output`.
 */
template<std::uint8_t GateCB, std::uint8_t DownCB, std::uint8_t SharedCB, bool AllowExpanded = false,
         std::uint8_t SharedDownCB = SharedCB, std::uint8_t UpCB = GateCB>
__global__ __launch_bounds__(1024, 1) void fastMappedFFNSuffixKernel(
    MappedFFNSuffixArgs args,
    unsigned dynamic_bytes,
    NativeEmbeddingIQTables iq_tables)
{
    __shared__ FastMappedSuffixScratch scratch;
    extern __shared__ __align__(16) unsigned char dynamic_storage[];

    FastWeightedGridBarrier grid{args.barrier_state};
    grid.validateEntry();

    const unsigned tid = threadIdx.x;
    const unsigned bid = blockIdx.x;
    const unsigned gdim = gridDim.x;
    const unsigned wave = waveUniform(tid >> 6);
    const unsigned lane = lane64();
    const unsigned H = waveUniform(static_cast<unsigned>(args.hidden_columns));
    const unsigned F = waveUniform(static_cast<unsigned>(args.routed_columns));
    const unsigned S = waveUniform(static_cast<unsigned>(args.shared_columns));
    const unsigned routes = waveUniform(static_cast<unsigned>(args.top_k));
    const unsigned experts = waveUniform(static_cast<unsigned>(args.experts));
    const bool live = waveUniform(args.rows.activeRows() != 0);

    if (__builtin_expect(!live, 0)) {
        const auto owned = NativeLayoutDownGeometry::rows(H, bid, gdim);
        auto* rc_out = asGlobal(waveUniform(args.route_contributions));
        auto* sh_out = asGlobal(waveUniform(args.shared_output));
        for (unsigned r = 0u; r < routes; ++r) {
            for (unsigned c = owned.begin + tid; c < owned.end; c += 1024u)
                rc_out[std::size_t(r) * H + c] = 0.0f;
        }
        for (unsigned c = owned.begin + tid; c < owned.end; c += 1024u)
            sh_out[c] = 0.0f;
        return;
    }

    if constexpr (GateCB == kFastDynamicCodebook || DownCB == kFastDynamicCodebook ||
                  SharedCB == kFastDynamicCodebook || SharedDownCB == kFastDynamicCodebook ||
                  UpCB == kFastDynamicCodebook) {
        if (tid == 0u) {
            scratch.iq_tables.iq3s = iq_tables.iq3s;
            scratch.iq_tables.iq3xxs = iq_tables.iq3xxs;
            scratch.iq_tables.iq2s = iq_tables.iq2s;
            scratch.iq_tables.iq2xs = iq_tables.iq2xs;
            scratch.iq_tables.iq2xxs = iq_tables.iq2xxs;
            scratch.iq_tables.iq1s = iq_tables.iq1s;
        }
    }
    rocm_q8_residual::NativeDecoder decoder(
        (GateCB == kFastDynamicCodebook && DownCB == kFastDynamicCodebook &&
         SharedCB == kFastDynamicCodebook && SharedDownCB == kFastDynamicCodebook)
            ? NativeEmbeddingIQTables{}
            : iq_tables);

    // Phase 0: Quantize mixed hidden into 48B bank-conflict-free AS3 LDS while
    // Wave 15 validates the acquired bank and compacts ONLY live local route slots.
    const unsigned hidden_bytes = (H >> 5) * static_cast<unsigned>(sizeof(FastQ8Block48));
    auto q8_lds = asLds<FastQ8Block48>(dynamic_storage);
    auto panel_lds = asLds<unsigned char>(dynamic_storage) + hidden_bytes;
    const unsigned avail_after_hidden = (dynamic_bytes > hidden_bytes) ? (dynamic_bytes - hidden_bytes) : 0u;

    const float4* hidden4 = reinterpret_cast<const float4*>(waveUniform(args.hidden));
    for (unsigned quad = tid; quad < (H >> 2); quad += 1024u) {
        const float4 val = globalWeight<float4>(hidden4 + quad);
        fastQuantizeFourLds(val, quad, q8_lds);
    }
    if (wave == 15u) {
        auto* rt = reinterpret_cast<DeviceMoELayerRuntimeView*>(waveUniform(args.runtime));
        fastAcquireValidatedBank(
            asLds<FastValidatedRuntimeBank>(&scratch.bank), rt, experts, routes, true, args.original, lane);
        if (lane == 0u) {
            const auto* v_rt = reinterpret_cast<const volatile DeviceMoELayerRuntimeView*>(rt);
            unsigned lc = 0u, rc = 0u;
            for (unsigned r = 0u; r < routes; ++r) {
                const int eid = v_rt->topk_expert_ids[r];
                if (eid >= 0) {
                    scratch.local_experts[lc] = eid;
                    scratch.local_slots[lc] = r;
                    ++lc;
                } else {
                    scratch.remote_slots[rc] = r;
                    ++rc;
                }
            }
            scratch.local_count = lc;
            scratch.remote_count = rc;
        }
    }
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

    const unsigned local_count = waveUniform(scratch.local_count);
    const unsigned blocks = H >> 5;
    float* gate_partials_out = waveUniform(args.gate_partials);

    // Phase 1a: Shared Expert Gate + Up + SwiGLU across all CTAs (writes compact slot local_count*F).
    {
        const auto shared_rows = NativeLayoutDownGeometry::rows(S, bid, gdim);
        const unsigned ns = waveUniform(shared_rows.end - shared_rows.begin);
        const unsigned shared_tasks = (ns + 1u) >> 1;
        if (shared_tasks > 0u) {
            const unsigned policy_parts = waveUniform(args.shared_gate_policy.maximum);
            const std::uint32_t mask = waveUniform(args.execution.shared_gate);
            if constexpr (SharedCB == kFastDynamicCodebook) {
                const unsigned u_sh_begin = waveUniform(shared_rows.begin);
#pragma unroll 1
                for (unsigned task = wave; task < shared_tasks; task += 16u) {
                    const unsigned u_local_first = waveUniform(task * 2u);
                    const bool paired = waveUniform((u_local_first + 1u) < ns);
                    float gf = 0.0f, uf = 0.0f;
#pragma unroll 1
                    for (unsigned r_idx = 0u; r_idx < 2u; ++r_idx) {
                        const FastPhaseProjection rec = makeFastProjectionDescFromValue(
                            (r_idx == 0u) ? args.shared_gate : args.shared_up, policy_parts, mask, H);
                        const unsigned parts = waveUniform(rec.parts);
                        const unsigned width = waveUniform(rec.partition_blocks);
                        const unsigned cur_lane = threadIdx.x & 63u;
                        const unsigned cur_col = cur_lane & 1u;
                        const unsigned cur_role = (cur_lane >> 1) & 1u;
                        const unsigned cur_part = cur_lane >> 2;
                        const unsigned local_row = u_local_first + cur_col;
                        float partial = 0.0f;
                        if (local_row < ns && cur_role == r_idx && waveUniform(rec.ready) && cur_part < parts) {
                            const unsigned bf = cur_part * width;
                            const unsigned bl = (bf < blocks) ? min(blocks, bf + width) : bf;
                            partial = fastPartitionDynamicLds(
                                waveUniform(rec.codebook),
                                asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                u_sh_begin + local_row, S, bf, bl, q8_lds);
                        }
                        const unsigned lane_after = threadIdx.x & 63u;
                        const float folded = __builtin_expect(paired, 1)
                            ? fastFoldFourColumns(partial, parts, lane_after)
                            : fastFoldStrided(partial, parts, r_idx * 2u, 4u);
                        if (r_idx == 0u) gf = folded;
                        else uf = __builtin_expect(paired, 1) ? moe_wave_contract::rowShiftNativeBits<2>(folded) : folded;
                    }
                    const unsigned lane_out = threadIdx.x & 63u;
                    if (lane_out < 2u && (u_local_first + lane_out) < ns) {
                        asGlobal(gate_partials_out)[std::size_t(local_count) * F + u_sh_begin + u_local_first + lane_out] =
                            fastDynamicSwiglu(gf, uf);
                    }
                }
            } else {
            const FastPhaseProjection s_g_rec = makeFastProjectionDescFromValue(args.shared_gate, policy_parts, mask, H);
            const FastPhaseProjection s_u_rec = makeFastProjectionDescFromValue(args.shared_up, policy_parts, mask, H);
            if (__builtin_expect((s_g_rec.ready && waveUniform(s_g_rec.codebook) != SharedCB) ||
                                 (s_u_rec.ready && waveUniform(s_u_rec.codebook) != SharedCB), 0))
                __builtin_trap();
            const bool g_ready = waveUniform(s_g_rec.ready);
            const bool u_ready = waveUniform(s_u_rec.ready);
            const unsigned parts = waveUniform(s_g_rec.parts);
            const unsigned width = waveUniform(s_g_rec.partition_blocks);
#pragma unroll 1
            for (unsigned task = wave; task < shared_tasks; task += 16u) {
                const unsigned local_first = task * 2u;
                const bool paired = waveUniform((local_first + 1u) < ns);
                const unsigned col = lane & 1u;
                const unsigned role = (lane >> 1) & 1u;
                const unsigned part = lane >> 2;
                const unsigned local_row = local_first + col;
                const bool is_up = (role != 0u);
                float partial = 0.0f;
                if (local_row < ns && (is_up ? u_ready : g_ready) && part < parts) {
                    const unsigned bf = part * width;
                    const unsigned bl = (bf < blocks) ? min(blocks, bf + width) : bf;
                    partial = fastPartition<SharedCB>(
                        decoder,
                        is_up ? s_u_rec.payload : s_g_rec.payload,
                        is_up ? s_u_rec.scales : s_g_rec.scales,
                        is_up ? s_u_rec.mins : s_g_rec.mins,
                        is_up ? s_u_rec.emins : s_g_rec.emins,
                        is_up ? s_u_rec.metadata_layout : s_g_rec.metadata_layout,
                        shared_rows.begin + local_row, S, bf, bl, q8_lds);
                }
                float gf, uf;
                if (__builtin_expect(paired, 1)) {
                    gf = fastFoldFourColumns(partial, parts, lane);
                    uf = moe_wave_contract::rowShiftNativeBits<2>(gf);
                } else {
                    gf = fastFoldStrided(partial, parts, 0u, 4u);
                    uf = fastFoldStrided(partial, parts, 2u, 4u);
                }
                if (lane < 2u && (local_first + lane) < ns) {
                    const unsigned col_n = shared_rows.begin + local_first + lane;
                    asGlobal(gate_partials_out)[std::size_t(local_count) * F + col_n] =
                        decode_equivalent::swigluValue(gf, uf);
                }
            }
            }
        }
    }

    // Phase 1b: Compact Local Routed Gate + Up + SwiGLU (ONLY live GPU experts across all CTAs!).
    if (local_count > 0u) {
        const unsigned cohorts = min(local_count, gdim);
        const unsigned cohort = ((bid + 1u) * cohorts - 1u) / gdim;
        const unsigned begin = (cohort * gdim) / cohorts;
        const unsigned end = ((cohort + 1u) * gdim) / cohorts;
        const unsigned owners = end - begin;
        const unsigned rank = bid - begin;
        const unsigned grain = fastRowGrain(F, owners);
        const unsigned chunks = (F + grain - 1u) / grain;
        const unsigned first = ((rank * chunks) / owners) * grain;
        const unsigned last = min(F, (((rank + 1u) * chunks) / owners) * grain);
        if (first < last) {
            const unsigned row_in_wave = lane & 3u;
            const unsigned part = lane >> 2;
            auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
            const DeviceMoEExpertDescriptorView* experts_table = waveUniform(bank->experts);
            const std::uint8_t* local_mask = waveUniform(bank->local_compute_mask);
            const unsigned expert_count = waveUniform(bank->expert_count);
            const unsigned policy_parts = waveUniform(args.routed_gate_policy.maximum);
            const std::uint32_t exec_mask = waveUniform(args.execution.routed_gate);

            const unsigned slab_blocks = (blocks + 15u) & ~15u;
            const unsigned slab_stride_words = slab_blocks * 64u;
            if (__builtin_expect(avail_after_hidden < 2u * slab_stride_words * sizeof(std::uint32_t), 0))
                __builtin_trap();
            auto g_panel = asLds<std::uint32_t>(panel_lds);
            auto u_panel = g_panel + slab_stride_words;
            auto loc_exp = asLds<const int>(scratch.local_experts);

#pragma unroll 1
            for (unsigned k = cohort; k < local_count; k += cohorts) {
                const int expert = waveUniform(loc_exp[k]);
                if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                    __builtin_trap();
                const FastGateUpDescPair pair = makeFastGateUpDescPair<GateCB, AllowExpanded, UpCB>(
                    experts_table, local_mask, static_cast<unsigned>(expert), policy_parts, exec_mask, H);
                if (__builtin_expect(!pair.local_native || (!pair.gate.ready && !pair.up.ready), 0)) {
                    for (unsigned o = first + tid; o < last; o += 1024u)
                        asGlobal(gate_partials_out)[std::size_t(k) * F + o] = 0.0f;
                    continue;
                }
                const FastPhaseProjection& g_rec = pair.gate;
                const FastPhaseProjection& u_rec = pair.up;
                const bool g_ready = waveUniform(g_rec.ready);
                const bool u_ready = waveUniform(u_rec.ready);
                const unsigned g_parts = waveUniform(g_rec.parts);
                const unsigned u_parts = waveUniform(u_rec.parts);
                const unsigned g_width = waveUniform(g_rec.partition_blocks);
                const unsigned u_width = waveUniform(u_rec.partition_blocks);
                const std::uint8_t g_cb = waveUniform(g_rec.codebook);
                const std::uint8_t u_cb = waveUniform(u_rec.codebook);
                constexpr bool kDynamicGate = (GateCB == kFastDynamicCodebook);
                if constexpr (!AllowExpanded && !kDynamicGate) {
                    if constexpr (GateCB == UpCB) {
                        if (__builtin_expect(!g_ready || !u_ready || g_cb != GateCB || u_cb != GateCB ||
                                             g_parts != u_parts || g_width != u_width, 0))
                            __builtin_trap();
                    } else {
                        const bool g_ok = (g_cb == GateCB || g_cb == UpCB);
                        const bool u_ok = (u_cb == GateCB || u_cb == UpCB);
                        if (__builtin_expect(!g_ready || !u_ready || !g_ok || !u_ok, 0))
                            __builtin_trap();
                    }
                }
                constexpr bool kGateSec = kDynamicGate
                    ? true
                    : rocm_q8_residual::NativeDecoder::CodebookTraits<kDynamicGate ? 19u : GateCB>::requires_secondary_metadata;
                const bool paired_fast = !kDynamicGate && (GateCB == UpCB) && (!AllowExpanded ||
                    waveUniform(g_ready && u_ready && (g_cb == u_cb) && (g_parts == u_parts) && (g_width == u_width)));

#pragma unroll 1
                for (unsigned tile = first; tile < last; tile += 64u) {
                    const unsigned count = min(64u, last - tile);
                    if constexpr (!kDynamicGate) {
                        if (paired_fast) {
                            fastPublishMetaPanelPair<GateCB>(
                                g_rec.scales, g_rec.mins, g_rec.metadata_layout,
                                u_rec.scales, u_rec.mins, u_rec.metadata_layout,
                                F, tile, count, tid, blocks, g_panel, u_panel);
                            workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                        }
                    }
                    // Split-wave Gate (waves 0..7) + Up (waves 8..15) activates all 12..16 waves when count <= 32!
            if constexpr (!kDynamicGate && !AllowExpanded && GateCB == 5u) {
                if (paired_fast && count <= 32u) {
                    const bool is_up_wave = waveUniform(wave >= 8u);
                    const unsigned local_wave = waveUniform(is_up_wave ? (wave - 8u) : wave);
                    const unsigned wave_row = local_wave * 4u;
                    if (wave_row < count) {
                        const unsigned local_row = wave_row + row_in_wave;
                        const unsigned n = tile + local_row;
                        float val = 0.0f;
                        if (local_row < count && part < g_parts) {
                            const unsigned bf = part * g_width;
                            const unsigned bl = (bf < blocks) ? min(blocks, bf + g_width) : bf;
                            const std::uint8_t* pay = waveUniform(is_up_wave ? u_rec.payload : g_rec.payload);
                            const std::uint16_t* sc = waveUniform(is_up_wave ? u_rec.scales : g_rec.scales);
                            const std::uint16_t* mn = waveUniform(is_up_wave ? u_rec.mins : g_rec.mins);
                            const std::uint32_t* em = waveUniform(is_up_wave ? u_rec.emins : g_rec.emins);
                            const std::uint8_t lay = waveUniform(is_up_wave ? u_rec.metadata_layout : g_rec.metadata_layout);
                            auto panel = is_up_wave ? u_panel : g_panel;
                            val = fastSingleGateOrUpPanelPartition<GateCB>(
                                decoder, pay, sc, mn, em, lay, n, F, local_row, bf, bl, q8_lds, panel);
                        }
                        const float folded = fastFoldFourColumns(val, g_parts, lane);
                        if (lane < 4u && (wave_row + lane) < count) {
                            if (is_up_wave)
                                asLds<float>(scratch.split_up)[wave_row + lane] = folded;
                            else
                                asLds<float>(scratch.split_gate)[wave_row + lane] = folded;
                        }
                    }
                    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    if (tid < count) {
                        asGlobal(gate_partials_out)[std::size_t(k) * F + tile + tid] =
                            decode_equivalent::swigluValue(
                                asLds<const float>(scratch.split_gate)[tid],
                                asLds<const float>(scratch.split_up)[tid]);
                    }
                    if (tile + 64u < last || k + cohorts < local_count)
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                    continue;
                }
            }
            const unsigned wave_row = wave * 4u;
                    if (wave_row < count) {
                        const unsigned local_row = wave_row + row_in_wave;
                        const unsigned n = tile + local_row;
                        float gg = 0.0f, uu = 0.0f;
                        if constexpr (kDynamicGate) {
                            const unsigned u_tile = waveUniform(tile);
                            const unsigned u_count = waveUniform(count);
                            const unsigned u_wave_row = waveUniform(wave_row);
#pragma unroll 1
                            for (unsigned role = 0u; role < 2u; ++role) {
                                const auto& rec = (role == 0u) ? g_rec : u_rec;
                                const unsigned cur_lane = threadIdx.x & 63u;
                                const unsigned cur_local_row = u_wave_row + (cur_lane & 3u);
                                const unsigned cur_part = cur_lane >> 2;
                                if (cur_local_row < u_count && waveUniform(rec.ready) && cur_part < waveUniform(rec.parts)) {
                                    const unsigned width = waveUniform(rec.partition_blocks);
                                    const unsigned bf = cur_part * width;
                                    const unsigned bl = (bf < blocks) ? min(blocks, bf + width) : bf;
                                    const float val = fastPartitionDynamicLds(
                                        waveUniform(rec.codebook),
                                        asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                        waveUniform(rec.payload), waveUniform(rec.scales),
                                        waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                        u_tile + cur_local_row, F, bf, bl, q8_lds);
                                    if (role == 0u) gg = val; else uu = val;
                                }
                            }
                        } else {
                            if (paired_fast) {
                                if (local_row < count && part < g_parts) {
                                    const unsigned bf = part * g_width;
                                    const unsigned bl = (bf < blocks) ? min(blocks, bf + g_width) : bf;
                                    if (__builtin_expect(g_cb == GateCB, 1)) {
                                        fastPairedGateUpPanelPartition<GateCB>(
                                            decoder, g_rec.payload, g_rec.scales, g_rec.mins, g_rec.emins, g_rec.metadata_layout,
                                            u_rec.payload, u_rec.scales, u_rec.mins, u_rec.emins, u_rec.metadata_layout,
                                            n, F, local_row, bf, bl, q8_lds, g_panel, u_panel, gg, uu);
                                    } else {
                                        __builtin_trap();
                                    }
                                }
                            } else if (local_row < count) {
#pragma unroll 1
                                for (unsigned role = 0u; role < 2u; ++role) {
                                    const auto& rec = (role == 0u) ? g_rec : u_rec;
                                    if (rec.ready && part < rec.parts) {
                                        const unsigned bf = part * rec.partition_blocks;
                                        const unsigned bl = (bf < blocks) ? min(blocks, bf + rec.partition_blocks) : bf;
                                        float val = 0.0f;
                                        if (__builtin_expect(rec.codebook == GateCB, 1))
                                            val = fastPartition<GateCB>(
                                                decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                        else if constexpr (UpCB != GateCB) {
                                            if (rec.codebook == UpCB)
                                                val = fastPartition<UpCB>(
                                                    decoder, rec.payload, rec.scales, rec.mins, rec.emins, rec.metadata_layout, n, F, bf, bl, q8_lds);
                                            else __builtin_trap();
                                        } else __builtin_trap();
                                        if (role == 0u) gg = val; else uu = val;
                                    }
                                }
                            }
                        }
#pragma unroll 1
                        for (unsigned role = 0u; role < 2u; ++role) {
                            const float folded = fastFoldFourColumns(
                                (role == 0u) ? gg : uu, (role == 0u) ? g_parts : u_parts, lane);
                            if (role == 0u) gg = folded; else uu = folded;
                        }
                        if (lane < 4u && (wave_row + lane) < count) {
                            asGlobal(gate_partials_out)[std::size_t(k) * F + tile + wave_row + lane] =
                                kDynamicGate ? fastDynamicSwiglu(gg, uu) : decode_equivalent::swigluValue(gg, uu);
                        }
                    }
                    if (paired_fast && (tile + 64u < last || k + cohorts < local_count))
                        workgroupJoin<WorkgroupJoinMemory::LDSOnly>();
                }
            }
        }
    }

    // Single grid barrier (Phase 4): all compact local routed + shared SwiGLU activations visible!
    grid.sync<4>();

    // Phase 2: Compact Activated Q8 quantization (ONLY local_count*F + S values!).
    const unsigned values = local_count * F + S;
    auto d_q8 = asLds<FastQ8Block48>(dynamic_storage);
    const float4* gate_partials4 = reinterpret_cast<const float4*>(gate_partials_out);
    for (unsigned quad = tid; quad < (values >> 2); quad += 1024u) {
        const float4 val = globalWeight<float4>(gate_partials4 + quad);
        fastQuantizeFourLds(val, quad, d_q8);
    }
    workgroupJoin<WorkgroupJoinMemory::LDSOnly>();

    // Phase 3: Direct coalesced 1-wave-per-slot Down (raw unweighted local routed, exact 0.0f remote,
    // un-gated partial Shared Down — zero trailing LDS fold needed!).
    const auto owned = NativeLayoutDownGeometry::rows(H, bid, gdim);
    if (owned.begin == owned.end) return;

    auto bank = asLds<const FastValidatedRuntimeBank>(&scratch.bank);
    const DeviceMoEExpertDescriptorView* experts_table = waveUniform(bank->experts);
    const unsigned expert_count = waveUniform(bank->expert_count);
    auto loc_exp = asLds<const int>(scratch.local_experts);
    auto loc_slots = asLds<const unsigned>(scratch.local_slots);
    auto rem_slots = asLds<const unsigned>(scratch.remote_slots);
    auto* rc_out = asGlobal(waveUniform(args.route_contributions));
    auto* sh_out = asGlobal(waveUniform(args.shared_output));

#pragma unroll 1
    for (unsigned first = owned.begin; first < owned.end; first += 64u) {
        const unsigned count = waveUniform(min(64u, owned.end - first));
        const unsigned n = first + lane;
#pragma unroll 1
        for (unsigned task = wave; task <= routes; task += 16u) {
            if (task < local_count) {
                const unsigned orig_slot = waveUniform(loc_slots[task]);
                const int expert = waveUniform(loc_exp[task]);
                if (__builtin_expect(expert < 0 || static_cast<unsigned>(expert) >= expert_count, 0))
                    __builtin_trap();
                const FastPhaseProjection rec = makeFastProjectionDesc(
                    &experts_table[static_cast<unsigned>(expert)].down,
                    waveUniform(args.routed_down_policy.maximum),
                    waveUniform(args.execution.routed_down), F);
                const bool ready = waveUniform(rec.ready);
                if (__builtin_expect(!ready, 0)) {
                    if (lane < count) rc_out[std::size_t(orig_slot) * H + n] = 0.0f;
                } else {
                    const std::uint8_t cb = waveUniform(rec.codebook);
                    const unsigned parts = waveUniform(rec.parts);
                    const unsigned width = waveUniform(rec.partition_blocks);
                    auto r_q8 = d_q8 + ((std::size_t(task) * F) >> 5);
                    if constexpr (DownCB == kFastDynamicCodebook) {
                        if (lane < count) {
                            rc_out[std::size_t(orig_slot) * H + n] = fastDownRowDynamicLds(
                                cb, asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                n, H, F >> 5, parts, width, r_q8);
                        }
                    } else if (__builtin_expect(cb == DownCB, 1)) {
                        if (lane < count) {
                            rc_out[std::size_t(orig_slot) * H + n] = fastDownRow<DownCB>(
                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                n, H, F >> 5, parts, width, r_q8);
                        }
                    } else {
                        __builtin_trap();
                    }
                }
            } else if (task == local_count) {
                const FastPhaseProjection rec = makeFastProjectionDescFromValue(
                    args.shared_down,
                    waveUniform(args.shared_down_policy.maximum),
                    waveUniform(args.execution.shared_down), S);
                const bool ready = waveUniform(rec.ready);
                if (__builtin_expect(!ready, 0)) {
                    if (lane < count) sh_out[n] = 0.0f;
                } else {
                    const std::uint8_t s_cb = waveUniform(rec.codebook);
                    if constexpr (SharedDownCB != kFastDynamicCodebook) {
                        if (__builtin_expect(s_cb != SharedDownCB, 0))
                            __builtin_trap();
                    }
                    if (lane < count) {
                        if constexpr (SharedDownCB == kFastDynamicCodebook) {
                            sh_out[n] = fastDownRowDynamicLds(
                                s_cb, asLds<const FastIQTablesLds>(&scratch.iq_tables),
                                waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                n, H, S >> 5, waveUniform(rec.parts), waveUniform(rec.partition_blocks),
                                d_q8 + ((std::size_t(local_count) * F) >> 5));
                        } else {
                            sh_out[n] = fastDownRow<SharedDownCB>(
                                decoder, waveUniform(rec.payload), waveUniform(rec.scales),
                                waveUniform(rec.mins), waveUniform(rec.emins), waveUniform(rec.metadata_layout),
                                n, H, S >> 5, waveUniform(rec.parts), waveUniform(rec.partition_blocks),
                                d_q8 + ((std::size_t(local_count) * F) >> 5));
                        }
                    }
                }
            } else {
                const unsigned remote_slot = waveUniform(rem_slots[task - local_count - 1u]);
                if (lane < count) rc_out[std::size_t(remote_slot) * H + n] = 0.0f;
            }
        }
    }
}

} // namespace llaminar2::rocm::fast_full_hc_ffn
