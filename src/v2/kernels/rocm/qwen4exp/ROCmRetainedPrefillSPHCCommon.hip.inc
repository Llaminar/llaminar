/**
 * @file ROCmRetainedPrefillSPHCCommon.hip.inc
 * @brief Shared layout, LDS union, grid barrier, and 0-ULP device phases for the
 *        persistent cooperative ROCm Sequence-Parallel HyperConnections megakernel.
 *
 * Strictly isolates heavy headers:
 *   - Fast Q8_0 shard (LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL=0) parses zero universal headers.
 *   - Universal shard (LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL=1) parses all-19-codebook + IQ4_NL decoders.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillSPHC.h"
#include "kernels/rocm/ops/ROCmPeerPushRowShardedInline.cuh"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"

#if defined(LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastDense.cuh"
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::retained_prefill_sp_hc
{
namespace detail
{
    const void *getSPHCGenKernelFn(bool qsa_contract, bool short_chunk) noexcept;
    const void *getSPHCIQ4NLKernelFn(bool short_chunk) noexcept;
    const void *getSPHCQ8FloatInjKernelFn(bool qsa_contract, bool short_chunk) noexcept;
    const void *getSPHCFloatKernelFn(bool qsa_contract, bool short_chunk) noexcept;
    const void *getSPHCMixKernelFn(bool qsa_contract, bool short_chunk) noexcept;
} // namespace detail

namespace
{
    constexpr int kThreads = 256;
    constexpr unsigned kMaxBarrierPhases = 16u;
    constexpr std::size_t kBarrierWordsPerPhase = 4u;
    constexpr std::size_t kBarrierBytes = 1024u;

    __host__ __device__ __forceinline__ constexpr std::size_t align64(std::size_t n) noexcept
    {
        return (n + 63u) & ~std::size_t(63u);
    }

    enum ScratchOffIdx : int
    {
        kOffInjPartials = 0,
        kOffNormQ8 = 1,
        kOffNormScales = 2,
        kOffDownPartials = 3,
        kOffDownP = 4,
        kOffDownR = 5,
        kOffDownPs = 6,
        kOffDownRs = 7,
    };

    struct ScratchLayout
    {
        std::size_t inj_partials_off = 0;
        std::size_t norm_q8_off = 0;
        std::size_t norm_scales_off = 0;
        std::size_t down_partials_off = 0;
        std::size_t down_p_off = 0;
        std::size_t down_r_off = 0;
        std::size_t down_ps_off = 0;
        std::size_t down_rs_off = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ std::size_t hcDownSplitKReservedRows(int local_row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(local_row_cap > 0 ? local_row_cap : 1);
        const std::size_t m_le_128 = (M < 128u) ? M : 128u;
        const std::size_t lo = 12u * m_le_128; // QSA global_live <= 128 -> down_sk = 12, local_live <= min(M, 128)
        const std::size_t hi = 6u * M;         // global_live > 128 -> down_sk = 6
        return (hi > lo) ? hi : lo;
    }

    __host__ __device__ __forceinline__ ScratchLayout computeScratchLayout(
        int local_row_cap, int hidden, int low_rank) noexcept
    {
        ScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(local_row_cap > 0 ? local_row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t R = static_cast<std::size_t>(low_rank > 0 ? low_rank : 1);

        std::size_t off = kBarrierBytes;
        L.inj_partials_off = off; off += align64(M * 20u * sizeof(float)); // 16 inj + 4 inv_rms
        L.norm_q8_off = off;      off += align64(M * (4u * H + 64u));
        L.norm_scales_off = off;  off += align64(M * (((4u * H) / 32u) + 2u) * sizeof(float));
        L.down_partials_off = off; off += align64(hcDownSplitKReservedRows(local_row_cap) * R * sizeof(float));
        L.down_p_off = off;       off += align64(M * R);
        L.down_r_off = off;       off += align64(M * R);
        L.down_ps_off = off;      off += align64(M * (R / 32u) * sizeof(float));
        L.down_rs_off = off;      off += align64(M * (R / 32u) * sizeof(float));
        L.total_bytes = align64(off);
        return L;
    }

    /** @brief Phase-exclusive static LDS union strictly <= 21,504 B (3 CTAs/CU on gfx906). */
    union alignas(16) PrefillSPHCShared
    {
        struct
        {
            union
            {
                struct
                {
                    float sums0[kThreads];   // 1,024 B
                    float sums1[kThreads];   // 1,024 B
                    float inj[8][8];         //   256 B
                };
                struct
                {
                    float sums2w[2][2][128]; // 2,048 B
                    float inj2w[2][2][4][8]; //   512 B
                };
            };
        } norm; // 2,560 B
        struct
        {
            alignas(16) int4 sA[2][2][8][9];   // 4,608 B (32 rows x 2 K-blocks)
            alignas(16) int4 sB[2][2][8][17];  // 8,704 B (64 cols x 2 K-blocks)
            alignas(16) float sAs[2][2][32];   //   512 B
            alignas(16) float sBs[2][2][64];   // 1,024 B
        } q8_32x64; // 14,848 B (used by both 32x64 SeqK and QSA ShortChunk 32x64K2)
        struct
        {
            alignas(16) int4 sA[2][4][8][9];   // 9,216 B
            alignas(16) int4 sB[2][4][8][9];   // 9,216 B
            alignas(16) float sAs[2][4][32];   // 1,024 B
            alignas(16) float sBs[2][4][32];   // 1,024 B
        } q8_32k4; // 20,480 B (GDN/HCFFN ShortChunk 32x32K4)
        struct
        {
            alignas(16) int4 sPR[2][8][16];      // 4,096 B
            alignas(8)  int2 sW[2][4][8][16];    // 8,192 B
            alignas(16) float4 sPRS[2][16];      //   512 B
            alignas(4)  uint32_t sWS[2][4][16];  //   512 B
        } hc_up4; // 13,312 B (32x32 4-branch HC_Up + inline ResidualRead)
        llaminar2::rocm::peer_push_row_sharded::PeerPushMode3Shared peer; // 528 B (Phase 0 RS & Phase 4 AG)
#if defined(LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL
        prefill_universal::UniversalGemmShared univ;
#endif
    };
    static_assert(sizeof(PrefillSPHCShared) <= 21504u,
                  "PrefillSPHCShared must fit 42 * 512 B = 21,504 B (3 CTAs/CU on gfx906)");

    __device__ __forceinline__ int freshTid() noexcept
    {
        int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__("" : "+v"(t));
#endif
        return t;
    }

    __device__ __forceinline__ float shflXor32(float v, int delta) noexcept
    {
#if defined(__GFX9__)
        return __shfl_xor(v, delta, 64);
#else
        return __shfl_xor(v, delta, 32);
#endif
    }

    template <int XorMask>
    __device__ __forceinline__ float fastXorF32(float v) noexcept
    {
#if defined(__GFX9__)
        return __uint_as_float(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(__float_as_uint(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    template <int XorMask>
    __device__ __forceinline__ std::int32_t fastXorI32(std::int32_t v) noexcept
    {
#if defined(__GFX9__)
        return static_cast<std::int32_t>(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(static_cast<unsigned>(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    template <typename T>
    __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
    {
        const std::uint64_t raw = reinterpret_cast<std::uintptr_t>(p);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(raw >> 32)));
        return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
    }

    __device__ __forceinline__ uint4 loadSAddrU4(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4 v = *reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off);
        return make_uint4(v[0], v[1], v[2], v[3]);
#else
        return *reinterpret_cast<const uint4 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint32_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off);
#else
        return *reinterpret_cast<const std::uint16_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    /** @brief Stateless compile-time phase grid barrier compatible with all ROCm prefill megakernels. */
    template <unsigned Phase>
    __device__ __forceinline__ void prefillGridSync(void *scratch_base)
    {
#if defined(__HIP_DEVICE_COMPILE__)
        static_assert(Phase < kMaxBarrierPhases);
        static constexpr unsigned kStride = 65536u;
        static constexpr unsigned kMask = kStride - 1u;
        auto *counter = reinterpret_cast<std::uint32_t *>(scratch_base) + kBarrierWordsPerPhase * Phase;
        const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
#if defined(__GFX9__)
        __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
        __asm__ volatile("s_barrier" ::: "memory");
        if (threadIdx.x < 64u)
        {
            unsigned old = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(old) : "s"(counter) : "memory");
            const unsigned before = old & ~kMask;
            while (true)
            {
                unsigned cur = 0u;
                __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                 : "=s"(cur) : "s"(counter) : "memory");
                if ((cur & ~kMask) != before)
                    break;
                __builtin_amdgcn_s_sleep(1);
            }
            __asm__ volatile("buffer_wbinvl1_vol" ::: "memory");
        }
        __asm__ volatile("s_barrier" ::: "memory");
#else
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0u)
        {
            const unsigned inc = (bid0 == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = atomicAdd(counter, inc);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
            {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __threadfence();
#endif
#else
        (void)scratch_base;
#endif
    }

    /** @brief Optional Phase 0: fused Mode-3 PeerPush ReduceScatter OR row-sliced Mapped PeerReceiveCombined -> prev_write_block. */
    __device__ __forceinline__ bool phase0PeerPushReduceScatter(
        const PrefillSPHCInvocation &inv,
        llaminar2::rocm::peer_push_row_sharded::PeerPushMode3Shared &peer_smem,
        int global_live) noexcept
    {
        if (inv.peer_rs_input)
        {
            const std::size_t peer_blocks = llaminar2::rocm::peer_push_row_sharded::rocmFusedPeerPushBlocks(
                inv.peer_push.layout, static_cast<std::size_t>(gridDim.x));
            if (inv.peer_rs_via_fp16)
            {
                (void)llaminar2::rocm::peer_push_row_sharded::rocmPeerPushReduceScatterRowsFP32ViaFP16Inline(
                    inv.peer_push, peer_smem, inv.peer_rs_input,
                    const_cast<float *>(inv.prev_write_block),
                    global_live, static_cast<std::size_t>(inv.hidden), peer_blocks);
            }
            else
            {
                (void)llaminar2::rocm::peer_push_row_sharded::rocmPeerPushReduceScatterRowsFP32Inline(
                    inv.peer_push, peer_smem, inv.peer_rs_input,
                    const_cast<float *>(inv.prev_write_block),
                    global_live, static_cast<std::size_t>(inv.hidden), peer_blocks);
            }
            prefillGridSync<6u>(inv.scratch);
            return (inv.peer_push.abort && *inv.peer_push.abort != 0u);
        }

        if (inv.dense_pub_payload == nullptr)
            return false;

#if defined(__HIP_DEVICE_COMPILE__)
        const auto *ctrl = inv.dense_pub_control;
        auto *self = inv.dense_pub_local_peer;
        std::uint64_t produced_epoch = 0u;
        bool ok = false;
        if (blockIdx.x == 0u && threadIdx.x == 0u && ctrl != nullptr && self != nullptr)
        {
            const std::uint64_t consumed =
                __hip_atomic_load(&self->consumed_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            const std::uint64_t target = consumed + 1u;
            if (consumed != kMoENodeLocalRouteExchangeAbortEpoch &&
                target != kMoENodeLocalRouteExchangeAbortEpoch)
            {
                for (;;)
                {
                    const std::uint64_t prod =
                        __hip_atomic_load(&ctrl->produced_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    const std::uint32_t st =
                        __hip_atomic_load(&ctrl->state, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (prod == kMoENodeLocalRouteExchangeAbortEpoch ||
                        st == static_cast<std::uint32_t>(MoENodeLocalDensePublicationState::Aborted))
                    {
                        break;
                    }
                    if (prod == target)
                    {
                        produced_epoch = prod;
                        ok = true;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1u);
                }
            }
        }
        prefillGridSync<8u>(inv.scratch);

        auto *s_ok = reinterpret_cast<std::uint32_t *>(&peer_smem);
        if (threadIdx.x == 0u)
        {
            const bool ready = (ctrl != nullptr && self != nullptr &&
                                __hip_atomic_load(&ctrl->produced_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) ==
                                    __hip_atomic_load(&self->consumed_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) + 1u);
            *s_ok = ready ? 1u : 0u;
        }
        __syncthreads();
        if (*s_ok != 0u)
        {
            const auto slice = computeQwen4ExpSPRowSlice(global_live, inv.rank, inv.participants);
            const std::uint32_t local_live = static_cast<std::uint32_t>(slice.row_count > 0 ? slice.row_count : 0);
            const std::size_t width = static_cast<std::size_t>(inv.hidden);
            const bool use_fp16 = inv.dense_pub_fp16 && ((width & 7u) == 0u);
            auto *dst_base = const_cast<float *>(inv.prev_write_block);
#pragma unroll 1
            for (std::uint32_t lr = blockIdx.x; lr < local_live; lr += gridDim.x)
            {
                const std::size_t gr = static_cast<std::size_t>(slice.row_start) + lr;
                auto *dst_row = dst_base + static_cast<std::size_t>(lr) * width;
                if (use_fp16)
                {
                    using f32x4_nt = float __attribute__((ext_vector_type(4)));
                    const auto *src_v = reinterpret_cast<const f32x4_nt *>(
                        reinterpret_cast<const __half2 *>(inv.dense_pub_payload) +
                        gr * (width >> 1u));
                    auto *dst_v = reinterpret_cast<float4 *>(dst_row);
                    const std::size_t vecs = width >> 3u;
#pragma unroll 1
                    for (std::size_t v = threadIdx.x; v < vecs; v += blockDim.x)
                    {
                        const f32x4_nt raw = __builtin_nontemporal_load(src_v + v);
                        __half2 h[4];
                        __builtin_memcpy(h, &raw, sizeof(h));
                        const float2 f0 = __half22float2(h[0]);
                        const float2 f1 = __half22float2(h[1]);
                        const float2 f2 = __half22float2(h[2]);
                        const float2 f3 = __half22float2(h[3]);
                        dst_v[v * 2u] = make_float4(f0.x, f0.y, f1.x, f1.y);
                        dst_v[v * 2u + 1u] = make_float4(f2.x, f2.y, f3.x, f3.y);
                    }
                }
                else
                {
                    using f32x4_nt = float __attribute__((ext_vector_type(4)));
                    const auto *src4 = reinterpret_cast<const f32x4_nt *>(inv.dense_pub_payload + gr * width);
                    auto *dst4 = reinterpret_cast<f32x4_nt *>(dst_row);
                    const std::size_t vecs = width >> 2u;
#pragma unroll 1
                    for (std::size_t v = threadIdx.x; v < vecs; v += blockDim.x)
                        dst4[v] = __builtin_nontemporal_load(src4 + v);
                }
            }
        }
        prefillGridSync<9u>(inv.scratch);
        if (blockIdx.x == 0u && threadIdx.x == 0u && ok)
        {
            __threadfence_system();
            __hip_atomic_store(&self->consumed_epoch, produced_epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return (*s_ok == 0u);
#else
        return false;
#endif
    }

    /** @brief Optional Phase 4: grid sync + fused Mode-3 PeerPush AllGather (local_src -> peer_ag_output). */
    __device__ __forceinline__ void phase4PeerPushAllGather(
        const PrefillSPHCInvocation &inv,
        llaminar2::rocm::peer_push_row_sharded::PeerPushMode3Shared &peer_smem,
        const float *local_src,
        int global_live) noexcept
    {
        if (!inv.peer_ag_output)
            return;
        prefillGridSync<7u>(inv.scratch);
        const std::size_t peer_blocks = llaminar2::rocm::peer_push_row_sharded::rocmFusedPeerPushBlocks(
            inv.peer_push.layout, static_cast<std::size_t>(gridDim.x));
        (void)llaminar2::rocm::peer_push_row_sharded::rocmPeerPushAllGatherRowsFP32Inline(
            inv.peer_push, peer_smem,
            reinterpret_cast<const std::uint32_t *>(local_src),
            reinterpret_cast<std::uint32_t *>(inv.peer_ag_output),
            global_live, inv.peer_ag_columns, peer_blocks);
    }

    /** @brief Exhaustively 0-ULP HC read branch update matching GDN/QSA/HCFFN bit-for-bit. */
    __device__ __forceinline__ float appendReadBranch0ULP(float sum, float logit, float normalized) noexcept
    {
        const float d = 1.0f + expf(-logit);
        float gate;
        if (__builtin_expect(d < 4.2535295865117308e37f, 1))
        {
            float r = __builtin_amdgcn_rcpf(d);
            r = fmaf(fmaf(-d, r, 1.0f), r, r);
            gate = fmaf(fmaf(-d, r, 1.0f), r, r);
        }
        else
        {
            gate = 1.0f / d;
        }
        return fmaf(gate, normalized, sum);
    }

    __device__ __forceinline__ float fastCanonicalQ8Scale(float amax) noexcept
    {
        return device_q8_activation_contract::publishPositiveFiniteHalfScale(
            device_q8_activation_contract::boundedScale(amax));
    }

    __device__ __forceinline__ float exactNormalRcp(float scale) noexcept
    {
#if defined(__GFX9__)
        const float r = __builtin_amdgcn_rcpf(scale);
        return fmaf(fmaf(-scale, r, 1.0f), r, r);
#else
        return 1.0f / scale;
#endif
    }

    template <bool QsaContract>
    __device__ __forceinline__ void quantizeFloat4Group8(
        float4 v, std::uint32_t *dst_q8_u32, float *dst_sc, std::size_t vec4_off, std::size_t blk_off) noexcept
    {
        float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        if constexpr (QsaContract)
        {
            const float scale = maximum * (1.0f / 127.0f);
            const float inv = (maximum > 0.0f) ? (127.0f / maximum) : 0.0f;
            const int q0 = max(-127, min(127, static_cast<int>(rintf(v.x * inv))));
            const int q1 = max(-127, min(127, static_cast<int>(rintf(v.y * inv))));
            const int q2 = max(-127, min(127, static_cast<int>(rintf(v.z * inv))));
            const int q3 = max(-127, min(127, static_cast<int>(rintf(v.w * inv))));
            dst_q8_u32[vec4_off] =
                (static_cast<std::uint32_t>(q0 & 0xFF)) |
                (static_cast<std::uint32_t>(q1 & 0xFF) << 8u) |
                (static_cast<std::uint32_t>(q2 & 0xFF) << 16u) |
                (static_cast<std::uint32_t>(q3 & 0xFF) << 24u);
            if ((threadIdx.x & 7u) == 0u)
                dst_sc[blk_off] = scale;
        }
        else
        {
            const float scale = fastCanonicalQ8Scale(maximum);
            const float inv_s = exactNormalRcp(scale);
            if ((freshTid() & 7) == 0)
                dst_sc[blk_off] = scale;
            const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(v.x, inv_s)));
            const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(v.y, inv_s)));
            const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(v.z, inv_s)));
            const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
                rocm::decode_equivalent::quantizeQ8(v.w, inv_s)));
            dst_q8_u32[vec4_off] = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
        }
    }

    template <bool QsaContract>
    __device__ __forceinline__ void quantizeSubgroup32(
        float val, int8_t *dst_q8, float *dst_sc, std::size_t elem_off, std::size_t blk_off) noexcept
    {
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        if constexpr (QsaContract)
        {
            const float scale = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dst_q8[elem_off] = static_cast<int8_t>(max(-127, min(127, static_cast<int>(rintf(val * inv)))));
            if ((threadIdx.x & 31u) == 0u)
                dst_sc[blk_off] = scale;
        }
        else
        {
            const float sc = fastCanonicalQ8Scale(amax);
            const float inv = exactNormalRcp(sc);
            dst_q8[elem_off] = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv));
            if ((threadIdx.x & 31u) == 0u)
                dst_sc[blk_off] = sc;
        }
    }

    __device__ __forceinline__ void quantizeTwoTermSubgroup32QSA(
        float val,
        int8_t *__restrict__ p_q8, float *__restrict__ p_scale,
        int8_t *__restrict__ r_q8, float *__restrict__ r_scale,
        std::size_t elem_off, std::size_t blk_off) noexcept
    {
        const int lane = static_cast<int>(threadIdx.x) & 31;
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float ps = amax * (1.0f / 127.0f);
        const float pinv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qp = max(-127, min(127, static_cast<int>(rintf(val * pinv))));
        {
            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<int8_t>(qp)));
            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
            const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
            const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
            const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
            if ((lane & 3) == 0)
                *reinterpret_cast<std::uint32_t *>(p_q8 + elem_off) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (lane == 0) p_scale[blk_off] = ps;

        const float res = val - static_cast<float>(qp) * ps;
        float ramax = fabsf(res);
        ramax = fmaxf(ramax, fastXorF32<16>(ramax));
        ramax = fmaxf(ramax, fastXorF32<8>(ramax));
        ramax = fmaxf(ramax, fastXorF32<4>(ramax));
        ramax = fmaxf(ramax, fastXorF32<2>(ramax));
        ramax = fmaxf(ramax, fastXorF32<1>(ramax));
        const float rs = ramax * (1.0f / 127.0f);
        const float rinv = (ramax > 0.0f) ? (127.0f / ramax) : 0.0f;
        const int qr = max(-127, min(127, static_cast<int>(rintf(res * rinv))));
        {
            const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<int8_t>(qr)));
            const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
            const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
            const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
            const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
            if ((lane & 3) == 0)
                *reinterpret_cast<std::uint32_t *>(r_q8 + elem_off) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        if (lane == 0) r_scale[blk_off] = rs;
    }

    // =========================================================================
    // Phase 1: Optional HC Write + BranchRMSNorm + SingleQ8(norm) + FP32 Inj
    //   Uses `global_live >= 2` (not `local_live >= 2`) so every rank matches the
    //   exact baseline squareSum reduction tree (0-ULP even when local_live == 1).
    // =========================================================================
    template <bool QsaContract, bool ShortChunk, bool SkipNormStore, bool AllowNormFp32Store = false>
    __device__ __forceinline__ void phase1HCWriteNormQ8Inj(
        const PrefillSPHCInvocation &inv,
        PrefillSPHCShared &smem,
        int local_live,
        int global_live,
        int row_start,
        int8_t *__restrict__ norm_q8,
        float *__restrict__ norm_scales,
        float *__restrict__ inj_partials,
        float *__restrict__ inv_rms_out,
        bool skip_norm_fp32_store,
        unsigned norm_pad_bytes = 0u)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const unsigned lane = static_cast<unsigned>(freshTid());
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const unsigned uH = static_cast<unsigned>(H);
        const unsigned vh = uH >> 2;
        const std::size_t k4 = static_cast<std::size_t>(4u) * uH;
        const std::size_t vh4 = k4 >> 2;
        const std::size_t q8_row_stride = ShortChunk
            ? k4
            : (k4 + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(norm_pad_bytes))));
        const bool do_inj_fp32 = (inv.hc_injection.encoding == WeightEncoding::FP32 && inv.hc_injection_out != nullptr);
        const float *w_inj = do_inj_fp32 ? static_cast<const float *>(inv.hc_injection.floating_weights) : nullptr;
        const bool has_prev = __builtin_amdgcn_readfirstlane(inv.has_previous_write ? 1 : 0) != 0;
        const bool read_glob = __builtin_amdgcn_readfirstlane(inv.read_global_trunk_offset ? 1 : 0) != 0;
        const bool read_glob_blk = __builtin_amdgcn_readfirstlane(inv.read_global_block_offset ? 1 : 0) != 0;
        const float *src_trunk = read_glob
            ? (inv.prev_write_residual + static_cast<std::size_t>(row_start) * k4)
            : (has_prev ? inv.prev_write_residual : inv.trunk_out);
        const float *src_block = (has_prev && read_glob_blk)
            ? (inv.prev_write_block + static_cast<std::size_t>(row_start) * uH)
            : inv.prev_write_block;
        const bool copy_trunk = (!has_prev && read_glob && (src_trunk != inv.trunk_out));
        const int total_tasks = local_live * 4;
        const bool fast_reg = (H <= 3072 && (H % 64) == 0);

#if defined(__GFX9__)
        if constexpr (SkipNormStore && (!QsaContract || !ShortChunk))
        {
            if ((H == 2560 || H == 2048) && global_live >= 2)
            {
                auto run2w = [&]<unsigned KBlocks>() __attribute__((always_inline)) {
                    const unsigned half = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(lane >> 7)));
                    const unsigned l128 = lane & 127u;
                    const int row_pairs = __builtin_amdgcn_readfirstlane((local_live + 1) >> 1);
                    const int pair_tasks = __builtin_amdgcn_readfirstlane(row_pairs * 4);
                    const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                    constexpr bool kUseNtRes = !ShortChunk;

                    int iter = 0;
                    #pragma unroll 1
                    for (int ptask = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x));
                         ptask < pair_tasks;
                         ptask += __builtin_amdgcn_readfirstlane(static_cast<int>(gridDim.x)), ++iter)
                    {
                        const int db = iter & 1;
                        const unsigned branch = static_cast<unsigned>(ptask & 3);
                        const int row = (ptask >> 2) * 2 + static_cast<int>(half);
                        const bool valid = (row < local_live);
                        const int t0 = row * 4 + static_cast<int>(branch);
                        const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                        float4 c[KBlocks];
                        float p_even = 0.0f, p_odd = 0.0f;
                        if (valid)
                        {
                            const auto *res0 = reinterpret_cast<const float4 *>(src_trunk + b0);
                            f32x4 *__restrict__ out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                            if (has_prev)
                            {
                                const float raw_gate = inv.prev_write_gates[t0];
                                const float4 *__restrict__ blk0 = reinterpret_cast<const float4 *>(
                                    src_block + static_cast<std::size_t>(row) * uH);
                                #pragma unroll
                                for (unsigned k = 0u; k < KBlocks; ++k)
                                {
                                    const unsigned idx = k * 128u + l128;
                                    if constexpr (kUseNtRes)
                                    {
                                        const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                        c[k] = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                    }
                                    else
                                    {
                                        c[k] = res0[idx];
                                    }
                                }
                                float4 bv0 = blk0[l128];
                                float4 bv1 = blk0[128u + l128];
                                const float g0 = qwen4exp::branch_norm_native::residualGate(raw_gate);
                                #pragma unroll
                                for (unsigned k = 0u; k < KBlocks; ++k)
                                {
                                    const unsigned idx = k * 128u + l128;
                                    float4 bv_new{};
                                    if constexpr (KBlocks > 2u)
                                    {
                                        if (k + 2u < KBlocks) bv_new = blk0[(k + 2u) * 128u + l128];
                                    }
                                    float4 v0 = c[k];
                                    v0 = make_float4(
                                        qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv0.x),
                                        qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv0.y),
                                        qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv0.z),
                                        qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv0.w));
                                    __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, out0 + idx);
                                    c[k] = v0;
                                    if ((k & 1u) == 0u)
                                    {
                                        p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                        p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                    }
                                    else
                                    {
                                        p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                        p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                    }
                                    bv0 = bv1;
                                    bv1 = bv_new;
                                }
                            }
                            else
                            {
                                #pragma unroll
                                for (unsigned k = 0u; k < KBlocks; ++k)
                                {
                                    const unsigned idx = k * 128u + l128;
                                    float4 v0;
                                    if constexpr (kUseNtRes)
                                    {
                                        const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + idx));
                                        v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                    }
                                    else
                                    {
                                        v0 = res0[idx];
                                    }
                                    if (copy_trunk)
                                        __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, out0 + idx);
                                    c[k] = v0;
                                    if ((k & 1u) == 0u)
                                    {
                                        p_even = fmaf(v0.x, v0.x, p_even); p_even = fmaf(v0.y, v0.y, p_even);
                                        p_even = fmaf(v0.z, v0.z, p_even); p_even = fmaf(v0.w, v0.w, p_even);
                                    }
                                    else
                                    {
                                        p_odd = fmaf(v0.x, v0.x, p_odd); p_odd = fmaf(v0.y, v0.y, p_odd);
                                        p_odd = fmaf(v0.z, v0.z, p_odd); p_odd = fmaf(v0.w, v0.w, p_odd);
                                    }
                                }
                            }
                        }
                        smem.norm.sums2w[db][half][l128] = __fadd_rn(p_even, p_odd);
                        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        if (l128 < 64u && valid)
                        {
                            float sum = __fadd_rn(smem.norm.sums2w[db][half][l128], smem.norm.sums2w[db][half][l128 + 64u]);
                            {
                                const float p32 = __shfl_down(sum, 32, 64);
                                if (l128 < 32u) sum = __fadd_rn(sum, p32);
                            }
                            {
                                const float p16 = fastXorF32<16>(sum);
                                if (l128 < 16u) sum = __fadd_rn(sum, p16);
                            }
                            {
                                const float p8 = fastXorF32<8>(sum);
                                if (l128 < 8u) sum = __fadd_rn(sum, p8);
                            }
                            {
                                const float p4 = fastXorF32<4>(sum);
                                if (l128 < 4u) sum = __fadd_rn(sum, p4);
                            }
                            {
                                const float p2 = fastXorF32<2>(sum);
                                if (l128 < 2u) sum = __fadd_rn(sum, p2);
                            }
                            {
                                const float p1 = fastXorF32<1>(sum);
                                if (l128 < 1u) sum = __fadd_rn(sum, p1);
                            }
                            if (l128 == 0u) smem.norm.sums2w[db][half][0] = sum;
                        }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                        const unsigned elane = static_cast<unsigned>(freshTid());
                        const unsigned ehalf = static_cast<unsigned>(__builtin_amdgcn_readfirstlane(static_cast<int>(elane >> 7)));
                        const unsigned el128 = elane & 127u;
                        const float4 *__restrict__ gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
                        float4 g_cur{};
                        if (valid) g_cur = gain4[el128];
                        const float ir = valid
                            ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums2w[db][ehalf][0], H, inv.hc_eps)
                            : 0.0f;
                        if (valid && el128 == 0u) inv_rms_out[t0] = ir;

                        float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
                        float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
                        if (valid)
                        {
                            const std::size_t q8_b0 = ShortChunk
                                ? b0
                                : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                            std::uint32_t *__restrict__ code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_b0);
                            float *__restrict__ sc0 = norm_scales + (q8_b0 >> 5);
                            float4 *__restrict__ norm_out0 = (AllowNormFp32Store && !skip_norm_fp32_store && inv.hc_normalized_out)
                                ? reinterpret_cast<float4 *>(inv.hc_normalized_out + b0) : nullptr;
                            const float4 *__restrict__ w_b0 = w_inj4 + static_cast<std::size_t>(branch) * vh;
                            #pragma unroll
                            for (unsigned k = 0u; k < KBlocks; ++k)
                            {
                                const unsigned idx = k * 128u + el128;
                                const float4 q0 = c[k];
                                const float4 n0 = make_float4(
                                    qwen4exp::branch_norm_native::normalizedElement(q0.x, ir, g_cur.x),
                                    qwen4exp::branch_norm_native::normalizedElement(q0.y, ir, g_cur.y),
                                    qwen4exp::branch_norm_native::normalizedElement(q0.z, ir, g_cur.z),
                                    qwen4exp::branch_norm_native::normalizedElement(q0.w, ir, g_cur.w));
                                if (k + 1u < KBlocks) g_cur = gain4[(k + 1u) * 128u + el128];
                                if constexpr (AllowNormFp32Store)
                                {
                                    if (norm_out0) norm_out0[idx] = n0;
                                }
                                float4 w0{}, w1{};
                                if (do_inj_fp32)
                                {
                                    w0 = w_b0[idx];
                                    w1 = w_b0[vh4 + idx];
                                }
                                quantizeFloat4Group8<QsaContract>(n0, code0 + k * 128u, sc0 + k * 16u, el128, el128 >> 3);
                                if (do_inj_fp32)
                                {
                                    const float4 w2 = w_b0[2u * vh4 + idx];
                                    const float4 w3 = w_b0[3u * vh4 + idx];
                                    if ((k & 1u) == 0u)
                                    {
                                        ae0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ae0))));
                                        ae1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ae1))));
                                        ae2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ae2))));
                                        ae3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ae3))));
                                    }
                                    else
                                    {
                                        ao0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, ao0))));
                                        ao1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, ao1))));
                                        ao2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, ao2))));
                                        ao3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, ao3))));
                                    }
                                }
                            }
                        }
                        if (do_inj_fp32)
                        {
                            const unsigned sg = l128 >> 5;
                            auto redSg = [&](float v, int j, unsigned sg_off) __attribute__((always_inline)) {
                                v += fastXorF32<16>(v); v += fastXorF32<8>(v);
                                v += fastXorF32<4>(v);  v += fastXorF32<2>(v); v += fastXorF32<1>(v);
                                if ((l128 & 31u) == 0u) smem.norm.inj2w[db][half][j][sg + sg_off] = v;
                            };
                            redSg(ae0, 0, 0u); redSg(ae1, 1, 0u); redSg(ae2, 2, 0u); redSg(ae3, 3, 0u);
                            redSg(ao0, 0, 4u); redSg(ao1, 1, 4u); redSg(ao2, 2, 4u); redSg(ao3, 3, 4u);
                            __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                            if (valid && l128 < 4u)
                            {
                                float t = 0.0f;
                                #pragma unroll
                                for (int s = 0; s < 8; ++s) t += smem.norm.inj2w[db][half][l128][s];
                                inj_partials[static_cast<std::size_t>(t0) * 4u + l128] = t;
                            }
                        }
                    }
                };
                if (H == 2560)
                    run2w.template operator()<5u>();
                else
                    run2w.template operator()<4u>();
                return;
            }
        }
#endif

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task >> 2;
            const unsigned branch = static_cast<unsigned>(task & 3);
            const std::size_t base = static_cast<std::size_t>(task) * uH;
            const float gate = has_prev
                ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task]) : 0.0f;

            if (SkipNormStore || fast_reg)
            {
                const auto *res4 = reinterpret_cast<const float4 *>(src_trunk + base);
                const auto *blk4 = has_prev
                    ? reinterpret_cast<const float4 *>(src_block + static_cast<std::size_t>(row) * uH) : nullptr;
                auto *out4 = reinterpret_cast<float4 *>(inv.trunk_out + base);

                float4 cache[3];
                float partial = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        float4 v = res4[i];
                        if (has_prev)
                        {
                            const float4 bv = blk4[i];
                            v = make_float4(
                                qwen4exp::branch_norm_native::residualValue(v.x, gate, bv.x),
                                qwen4exp::branch_norm_native::residualValue(v.y, gate, bv.y),
                                qwen4exp::branch_norm_native::residualValue(v.z, gate, bv.z),
                                qwen4exp::branch_norm_native::residualValue(v.w, gate, bv.w));
                            __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4 *>(&out4[i]));
                        }
                        else if (copy_trunk)
                        {
                            __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4 *>(&out4[i]));
                        }
                        cache[k] = v;
                        partial = fmaf(v.x, v.x, partial); partial = fmaf(v.y, v.y, partial);
                        partial = fmaf(v.z, v.z, partial); partial = fmaf(v.w, v.w, partial);
                    }
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;

                const auto *gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
                auto *norm4 = inv.hc_normalized_out ? reinterpret_cast<float4 *>(inv.hc_normalized_out + base) : nullptr;
                const std::size_t q8_base = ShortChunk
                    ? base
                    : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                auto *code4 = reinterpret_cast<std::uint32_t *>(norm_q8 + q8_base);
                float *sc_out = norm_scales + (q8_base >> 5);
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                const std::size_t wv_off = static_cast<std::size_t>(branch) * vh;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        const float4 p = cache[k], g = gain4[i];
                        const float4 nv = make_float4(
                            qwen4exp::branch_norm_native::normalizedElement(p.x, inv_rms, g.x),
                            qwen4exp::branch_norm_native::normalizedElement(p.y, inv_rms, g.y),
                            qwen4exp::branch_norm_native::normalizedElement(p.z, inv_rms, g.z),
                            qwen4exp::branch_norm_native::normalizedElement(p.w, inv_rms, g.w));
                        if (!skip_norm_fp32_store && norm4)
                            __builtin_nontemporal_store(f32x4{nv.x, nv.y, nv.z, nv.w}, reinterpret_cast<f32x4 *>(&norm4[i]));
                        quantizeFloat4Group8<QsaContract>(nv, code4, sc_out, i, i >> 3);
                        if (do_inj_fp32)
                        {
                            const float4 w0 = w_inj4[0u * vh4 + wv_off + i];
                            const float4 w1 = w_inj4[1u * vh4 + wv_off + i];
                            const float4 w2 = w_inj4[2u * vh4 + wv_off + i];
                            const float4 w3 = w_inj4[3u * vh4 + wv_off + i];
                            inj0 = fmaf(nv.x, w0.x, fmaf(nv.y, w0.y, fmaf(nv.z, w0.z, fmaf(nv.w, w0.w, inj0))));
                            inj1 = fmaf(nv.x, w1.x, fmaf(nv.y, w1.y, fmaf(nv.z, w1.z, fmaf(nv.w, w1.w, inj1))));
                            inj2 = fmaf(nv.x, w2.x, fmaf(nv.y, w2.y, fmaf(nv.z, w2.z, fmaf(nv.w, w2.w, inj2))));
                            inj3 = fmaf(nv.x, w3.x, fmaf(nv.y, w3.y, fmaf(nv.z, w3.z, fmaf(nv.w, w3.w, inj3))));
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
            else if constexpr (!SkipNormStore)
            {
                const float *blk_row = has_prev ? (src_block + static_cast<std::size_t>(row) * uH) : nullptr;
                float sum_sq = 0.0f;
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    const float v = has_prev
                        ? qwen4exp::branch_norm_native::residualValue(src_trunk[base + c], gate, blk_row[c])
                        : src_trunk[base + c];
                    if (has_prev || copy_trunk) inv.trunk_out[base + c] = v;
                    sum_sq = fmaf(v, v, sum_sq);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sum_sq, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;
                const float *gain_b = inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
                const std::size_t q8_base = ShortChunk
                    ? base
                    : (static_cast<std::size_t>(row) * q8_row_stride + static_cast<std::size_t>(branch) * uH);
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(inv.trunk_out[base + c], inv_rms, gain_b[c]);
                    if (!skip_norm_fp32_store && inv.hc_normalized_out) inv.hc_normalized_out[base + c] = nv;
                    quantizeSubgroup32<QsaContract>(nv, norm_q8, norm_scales, q8_base + c, (q8_base + c) >> 5);
                    if (do_inj_fp32)
                    {
                        const std::size_t ch4 = static_cast<std::size_t>(branch) * uH + c;
                        inj0 = fmaf(nv, w_inj[0u * k4 + ch4], inj0);
                        inj1 = fmaf(nv, w_inj[1u * k4 + ch4], inj1);
                        inj2 = fmaf(nv, w_inj[2u * k4 + ch4], inj2);
                        inj3 = fmaf(nv, w_inj[3u * k4 + ch4], inj3);
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned sg = lane >> 5;
                    auto reduceInj = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((lane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    reduceInj(inj0, 0); reduceInj(inj1, 1); reduceInj(inj2, 2); reduceInj(inj3, 3);
                    __syncthreads();
                    if (lane < 4u)
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[lane][s];
                        inj_partials[static_cast<std::size_t>(task) * 4u + lane] = t;
                    }
                    __syncthreads();
                }
            }
        }
    }

    __device__ __forceinline__ void phase1bReduceInjectFP32(
        const PrefillSPHCInvocation &inv,
        const float *__restrict__ inj_partials,
        int local_live)
    {
        if (inv.hc_injection.encoding != WeightEncoding::FP32 || !inv.hc_injection_out)
            return;
        const int total_elems = local_live * 4;
        const int total_ctas = (total_elems + kThreads - 1) / kThreads;
        const int tid = freshTid();
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int idx = c * kThreads + tid;
            if (idx >= total_elems) continue;
            const int row = idx >> 2;
            const int j = idx & 3;
            const std::size_t rb = static_cast<std::size_t>(row) * 16u + static_cast<std::size_t>(j);
            inv.hc_injection_out[idx] =
                (inj_partials[rb + 0u] + inj_partials[rb + 4u]) +
                (inj_partials[rb + 8u] + inj_partials[rb + 12u]);
        }
    }

    __device__ __forceinline__ std::uint32_t packHalf2SPHC(float a, float b)
    {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const std::uint32_t *>(&h);
    }

    __device__ __forceinline__ float fdot2PairSPHC(std::uint32_t a_h2, std::uint32_t b_h2, float acc)
    {
#if defined(__GFX9__) || defined(__GFX11__) || defined(__GFX12__)
        using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
        Half2Vec av, bv;
        *reinterpret_cast<std::uint32_t *>(&av) = a_h2;
        *reinterpret_cast<std::uint32_t *>(&bv) = b_h2;
        return __builtin_amdgcn_fdot2(av, bv, acc, false);
#else
        const float2 af = __half22float2(*reinterpret_cast<const __half2 *>(&a_h2));
        const float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&b_h2));
        return __fadd_rn(acc, __fadd_rn(__fmul_rn(af.x, bf.x), __fmul_rn(af.y, bf.y)));
#endif
    }

    /**
     * @brief Fast 0-ULP injection completion for specialized 3-CTA/CU SPHC kernels:
     *   - FP32: reduces Phase-1 branch partials (zero extra norm read).
     *   - Q8_0 / IQ4_NL: direct inline signedDot4 over norm_q8 (zero hc_normalized_out write/read,
     *     4-col-fused 1-read for GDN/HCFFN and 32-lane parallel + exact sequential __shfl for QSA!).
     *   - BF16 / FP16: 4-col-fused 1-read over L2-hot hc_normalized_out (GDN/HCFFN) and 1-CTA/row
     *     parallel fdot2Pair (QSA), 100% bit-identical to phase1bInjectGeneral.
     */
    template <bool QsaContract, bool IsIQ4NL = false, bool EnableFloatInj = false>
    __device__ __forceinline__ void phase1bReduceInjectFast(
        const PrefillSPHCInvocation &inv,
        PrefillSPHCShared &smem,
        const float *__restrict__ inj_partials,
        const int8_t *__restrict__ norm_q8,
        const float *__restrict__ norm_scales,
        int local_live,
        int norm_bpr_stride)
    {
        if (!inv.hc_injection_out || inv.hc_injection.encoding == WeightEncoding::Absent)
            return;
        if (inv.hc_injection.encoding == WeightEncoding::FP32)
        {
            phase1bReduceInjectFP32(inv, inj_partials, local_live);
            return;
        }
        const int tid = freshTid();
        const int K4 = __builtin_amdgcn_readfirstlane(inv.hidden * 4);
        const int bpr = K4 >> 5;
        const int stride_b = (norm_bpr_stride > 0) ? norm_bpr_stride : bpr;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_elems = local_live * 4;
        const int total_ctas = (total_elems + 7) / 8;

        if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised)
        {
            const auto *wp = inv.hc_injection.quantised.payload;
            const auto *ws = static_cast<const std::uint16_t *>(inv.hc_injection.quantised.scales);
            if constexpr (QsaContract)
            {
                // QSA exact sequential b=0..bpr-1 order: 32 lanes compute 32 blocks in parallel,
                // then lane 0 sums via __shfl(val, j, 32) in strict ascending b order (0-ULP, 0 LDS!).
                for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
                {
                    const int elem = c * 8 + sg;
                    if (elem >= total_elems) continue;
                    const int row = elem >> 2;
                    const int col = elem & 3;
                    float sum = 0.0f;
                    #pragma unroll 1
                    for (int b0 = 0; b0 < bpr; b0 += 32)
                    {
                        const int b = b0 + lane;
                        float val = 0.0f;
                        if (b < bpr)
                        {
                            const std::size_t alin = static_cast<std::size_t>(row) * stride_b + b;
                            const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                            const std::size_t wlin = static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(col);
                            const int4 *wptr = reinterpret_cast<const int4 *>(wp + wlin * 32u);
                            const int4 a0 = ap[0], a1 = ap[1];
                            const int4 w0 = wptr[0], w1 = wptr[1];
                            std::int32_t dot_lo = rocm_integer_contract::signedDot4(a0.x, w0.x, 0);
                            dot_lo = rocm_integer_contract::signedDot4(a0.y, w0.y, dot_lo);
                            dot_lo = rocm_integer_contract::signedDot4(a0.z, w0.z, dot_lo);
                            dot_lo = rocm_integer_contract::signedDot4(a0.w, w0.w, dot_lo);
                            std::int32_t dot_hi = rocm_integer_contract::signedDot4(a1.x, w1.x, 0);
                            dot_hi = rocm_integer_contract::signedDot4(a1.y, w1.y, dot_hi);
                            dot_hi = rocm_integer_contract::signedDot4(a1.z, w1.z, dot_hi);
                            dot_hi = rocm_integer_contract::signedDot4(a1.w, w1.w, dot_hi);
                            const float wsc = __half2float(__ushort_as_half(ws[wlin]));
                            val = device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, wsc, norm_scales[alin]);
                        }
                        #pragma unroll 4
                        for (int j = 0; j < 32; ++j)
                        {
                            const float v = __shfl(val, j, 32);
                            if (lane == 0 && (b0 + j) < bpr)
                                sum = device_fp32_contract::add(sum, v);
                        }
                    }
                    if (lane == 0) inv.hc_injection_out[elem] = sum;
                }
            }
            else
            {
                // GDN/HCFFN 32-lane strided reduction across 64 CTAs (saturates all 60 MI50 CUs!).
                for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
                {
                    const int elem = c * 8 + sg;
                    if (elem >= total_elems) continue;
                    const int row = elem >> 2;
                    const int col = elem & 3;
                    float sum = 0.0f;
                    #pragma unroll 1
                    for (int b = lane; b < bpr; b += 32)
                    {
                        const std::size_t alin = static_cast<std::size_t>(row) * stride_b + b;
                        const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const float asc = norm_scales[alin];
                        const std::size_t wlin = static_cast<std::size_t>(b) * 4u + static_cast<std::size_t>(col);
                        std::int32_t dot_lo = 0, dot_hi = 0;
#if defined(LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL
                        if constexpr (IsIQ4NL)
                        {
                            const uint4 wp0 = *reinterpret_cast<const uint4 *>(wp + wlin * 16u);
                            const std::uint32_t rw[4] = {wp0.x, wp0.y, wp0.z, wp0.w};
                            std::uint32_t lo[4], hi[4];
                            #pragma unroll
                            for (int g = 0; g < 4; ++g)
                                prefill_fast_dense::decodeIQ4NLWord(rw[g], lo[g], hi[g]);
                            dot_lo = rocm_integer_contract::signedDot4(a0.x, static_cast<std::int32_t>(lo[0]), 0);
                            dot_lo = rocm_integer_contract::signedDot4(a0.y, static_cast<std::int32_t>(lo[1]), dot_lo);
                            dot_lo = rocm_integer_contract::signedDot4(a0.z, static_cast<std::int32_t>(lo[2]), dot_lo);
                            dot_lo = rocm_integer_contract::signedDot4(a0.w, static_cast<std::int32_t>(lo[3]), dot_lo);
                            dot_hi = rocm_integer_contract::signedDot4(a1.x, static_cast<std::int32_t>(hi[0]), 0);
                            dot_hi = rocm_integer_contract::signedDot4(a1.y, static_cast<std::int32_t>(hi[1]), dot_hi);
                            dot_hi = rocm_integer_contract::signedDot4(a1.z, static_cast<std::int32_t>(hi[2]), dot_hi);
                            dot_hi = rocm_integer_contract::signedDot4(a1.w, static_cast<std::int32_t>(hi[3]), dot_hi);
                        }
                        else
#endif
                        {
                            const int4 *wptr = reinterpret_cast<const int4 *>(wp + wlin * 32u);
                            const int4 w0 = wptr[0], w1 = wptr[1];
                            dot_lo = rocm_integer_contract::signedDot4(a0.x, w0.x, 0);
                            dot_lo = rocm_integer_contract::signedDot4(a0.y, w0.y, dot_lo);
                            dot_lo = rocm_integer_contract::signedDot4(a0.z, w0.z, dot_lo);
                            dot_lo = rocm_integer_contract::signedDot4(a0.w, w0.w, dot_lo);
                            dot_hi = rocm_integer_contract::signedDot4(a1.x, w1.x, 0);
                            dot_hi = rocm_integer_contract::signedDot4(a1.y, w1.y, dot_hi);
                            dot_hi = rocm_integer_contract::signedDot4(a1.z, w1.z, dot_hi);
                            dot_hi = rocm_integer_contract::signedDot4(a1.w, w1.w, dot_hi);
                        }
                        const float wsc = __half2float(__ushort_as_half(ws[wlin]));
                        sum = device_fp32_contract::add(
                            sum, device_native_quantised_contract::singleScaleBlock(dot_lo + dot_hi, wsc, asc));
                    }
                    sum += shflXor32(sum, 16); sum += shflXor32(sum, 8);
                    sum += shflXor32(sum, 4);  sum += shflXor32(sum, 2); sum += shflXor32(sum, 1);
                    if (lane == 0) inv.hc_injection_out[elem] = sum;
                }
            }
            return;
        }

        // BF16 / FP16 injection over L2-hot hc_normalized_out:
        if constexpr (!IsIQ4NL && EnableFloatInj)
        {
            const bool is_fp16 = (inv.hc_injection.encoding == WeightEncoding::FP16);
            if constexpr (QsaContract)
            {
                // 32-lane parallel coalesced load + half2 conversion into smem (8,192 B), then lane 0
                // runs stall-free sequential fdot2PairSPHC in exact ascending k order (0-ULP, 64 CTAs!).
                auto bf2ToH2 = [](std::uint32_t pair) __attribute__((always_inline)) -> std::uint32_t {
                    const float lo = __uint_as_float((pair & 0xFFFFu) << 16);
                    const float hi = __uint_as_float(pair & 0xFFFF0000u);
                    return packHalf2SPHC(lo, hi);
                };
                if ((K4 & 31) == 0)
                {
                    auto *sPairs = reinterpret_cast<uint4 (*)[32][2]>(&smem); // 8 * 32 * 32B = 8,192 B!
                    for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
                    {
                        const int elem = c * 8 + sg;
                        if (elem >= total_elems) continue;
                        const int row = elem >> 2;
                        const int col = elem & 3;
                        const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                        const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) +
                            static_cast<std::size_t>(col) * K4;
                        float sum = 0.0f;
                        #pragma unroll 1
                        for (int k0 = 0; k0 < K4; k0 += 256)
                        {
                            const int k = k0 + lane * 8;
                            if (k < K4)
                            {
                                const float4 a0 = *reinterpret_cast<const float4 *>(arow + k);
                                const float4 a1 = *reinterpret_cast<const float4 *>(arow + k + 4);
                                const uint4 w4 = *reinterpret_cast<const uint4 *>(wrow + k);
                                const uint4 xv = make_uint4(
                                    packHalf2SPHC(a0.x, a0.y), packHalf2SPHC(a0.z, a0.w),
                                    packHalf2SPHC(a1.x, a1.y), packHalf2SPHC(a1.z, a1.w));
                                const uint4 yv = is_fp16
                                    ? w4
                                    : make_uint4(bf2ToH2(w4.x), bf2ToH2(w4.y), bf2ToH2(w4.z), bf2ToH2(w4.w));
                                sPairs[sg][lane][0] = xv;
                                sPairs[sg][lane][1] = yv;
                            }
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                            if (lane == 0)
                            {
                                const int lim = min(32, (K4 - k0) >> 3);
                                #pragma unroll 4
                                for (int j = 0; j < lim; ++j)
                                {
                                    const uint4 xv = sPairs[sg][j][0];
                                    const uint4 yv = sPairs[sg][j][1];
                                    sum = fdot2PairSPHC(xv.x, yv.x, sum);
                                    sum = fdot2PairSPHC(xv.y, yv.y, sum);
                                    sum = fdot2PairSPHC(xv.z, yv.z, sum);
                                    sum = fdot2PairSPHC(xv.w, yv.w, sum);
                                }
                            }
                            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        }
                        if (lane == 0) inv.hc_injection_out[elem] = sum;
                    }
                    __syncthreads();
                }
                else
                {
                    if (tid < 4)
                    {
                        const int col = tid;
                        for (int row = static_cast<int>(blockIdx.x); row < local_live; row += static_cast<int>(gridDim.x))
                        {
                            const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                            float sum = 0.0f;
                            if (is_fp16)
                            {
                                const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) +
                                    static_cast<std::size_t>(col) * K4;
                                for (int k = 0; k < K4; ++k)
                                    sum = fmaf(arow[k], __half2float(__ushort_as_half(wrow[k])), sum);
                            }
                            else
                            {
                                const auto *wb = static_cast<const __hip_bfloat16 *>(inv.hc_injection.floating_weights) +
                                    static_cast<std::size_t>(col) * K4;
                                for (int k = 0; k < K4; ++k)
                                    sum = fmaf(arow[k], __bfloat162float(wb[k]), sum);
                            }
                            inv.hc_injection_out[row * 4 + col] = sum;
                        }
                    }
                }
            }
            else
            {
                // 64-CTA sub-warp per (row, col) over L2-hot hc_normalized_out (saturates all 60 MI50 CUs,
                // burst-unrolled 4x -> hides L2 latency, 100% 0-ULP exact to phase1bInjectGeneral<false>!).
                for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
                {
                    const int elem = c * 8 + sg;
                    if (elem >= total_elems) continue;
                    const int row = elem >> 2;
                    const int col = elem & 3;
                    const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                    float sum = 0.0f;
                    if (is_fp16)
                    {
                        const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) +
                            static_cast<std::size_t>(col) * K4;
                        for (int k = lane * 4; k < K4; k += 128)
                        {
                            const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                            const uint2 w = *reinterpret_cast<const uint2 *>(wrow + k);
                            sum = fmaf(av.x, __half2float(__ushort_as_half(static_cast<uint16_t>(w.x & 0xFFFFu))), sum);
                            sum = fmaf(av.y, __half2float(__ushort_as_half(static_cast<uint16_t>(w.x >> 16))), sum);
                            sum = fmaf(av.z, __half2float(__ushort_as_half(static_cast<uint16_t>(w.y & 0xFFFFu))), sum);
                            sum = fmaf(av.w, __half2float(__ushort_as_half(static_cast<uint16_t>(w.y >> 16))), sum);
                        }
                    }
                    else
                    {
                        const auto *wrow = static_cast<const __hip_bfloat16 *>(inv.hc_injection.floating_weights) +
                            static_cast<std::size_t>(col) * K4;
                        int k = lane;
                        #pragma unroll 1
                        for (; k + 96 < K4; k += 128)
                        {
                            const float a0 = arow[k], a1 = arow[k + 32], a2 = arow[k + 64], a3 = arow[k + 96];
                            const __hip_bfloat16 w0 = wrow[k], w1 = wrow[k + 32], w2 = wrow[k + 64], w3 = wrow[k + 96];
                            sum = fmaf(a0, __bfloat162float(w0), sum);
                            sum = fmaf(a1, __bfloat162float(w1), sum);
                            sum = fmaf(a2, __bfloat162float(w2), sum);
                            sum = fmaf(a3, __bfloat162float(w3), sum);
                        }
                        for (; k < K4; k += 32)
                            sum = fmaf(arow[k], __bfloat162float(wrow[k]), sum);
                    }
                    sum += shflXor32(sum, 16); sum += shflXor32(sum, 8);
                    sum += shflXor32(sum, 4);  sum += shflXor32(sum, 2); sum += shflXor32(sum, 1);
                    if (lane == 0) inv.hc_injection_out[elem] = sum;
                }
            }
        }
    }

    // =========================================================================
    // Phase 2a (!ShortChunk): 32x64 Sequential-K BPT=2 Q8_0 / IQ4_NL HC_Down GEMM
    //   Exact sequential K-block FMA order (0-ULP identical to 64x64!) with 2x more
    //   tiles on local_live=128 (120 tiles = 2 CTAs/CU on MI50) & ~54 VGPRs (0B spills).
    // =========================================================================
    template <bool IsIQ4NL = false>
    __device__ __forceinline__ void phaseQ8Down32x64SeqK(
        PrefillSPHCShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int total_m_stride,
        int a_bpr_stride = 0)
    {
        constexpr int BM = 32, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int mnTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mnTiles * SK);
        const auto *ab_s = readfirstlanePtr(A);
        const auto *as_s = readfirstlanePtr(As);
        const auto *wb_s = readfirstlanePtr(W.payload);
        const auto *ws_s = readfirstlanePtr(W.scales);
        const std::uint32_t uBpr = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>((a_bpr_stride > 0) ? a_bpr_stride : bpr));
        const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (tile / mnTiles) : 0);
            const int mn = __builtin_amdgcn_readfirstlane((SK > 1 && mnTiles > 0) ? (tile - sk_id * mnTiles) : tile);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0{}, v1{};
            std::uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < b1);
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    const int gb = blkBase + bp_st;
                    const int gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blkBase + bp_st;
                    const int gn = n0 + idx64;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN + static_cast<std::uint32_t>(gn);
                        if constexpr (IsIQ4NL)
                        {
                            v0 = loadSAddrU4(wb_s, lin * 16u);
                            v1 = make_uint4(0u, 0u, 0u, 0u);
                        }
                        else
                        {
                            const std::uint32_t off = lin * 32u;
                            v0 = loadSAddrU4(wb_s, off);
                            v1 = loadSAddrU4(wb_s, off + 16u);
                        }
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 64)
                {
                    const int bp_st = t & 1;
                    const int idx32 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32x64.sA[buf][bp_st]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32x64.sAs[buf][bp_st][idx32] = __uint_as_float(sc);
                }
                else if (t >= 128)
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    auto *sB32 = reinterpret_cast<int32_t (*)[68]>(smem.q8_32x64.sB[buf][bp_st]);
#if defined(LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL
                    if constexpr (IsIQ4NL)
                    {
                        const std::uint32_t rw[4] = {v0.x, v0.y, v0.z, v0.w};
                        #pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            std::uint32_t lo = 0u, hi = 0u;
                            prefill_fast_dense::decodeIQ4NLWord(rw[g], lo, hi);
                            sB32[g][idx64] = static_cast<int32_t>(lo);
                            sB32[g + 4][idx64] = static_cast<int32_t>(hi);
                        }
                    }
                    else
#endif
                    {
                        sB32[0][idx64] = static_cast<int32_t>(v0.x);
                        sB32[1][idx64] = static_cast<int32_t>(v0.y);
                        sB32[2][idx64] = static_cast<int32_t>(v0.z);
                        sB32[3][idx64] = static_cast<int32_t>(v0.w);
                        sB32[4][idx64] = static_cast<int32_t>(v1.x);
                        sB32[5][idx64] = static_cast<int32_t>(v1.y);
                        sB32[6][idx64] = static_cast<int32_t>(v1.z);
                        sB32[7][idx64] = static_cast<int32_t>(v1.w);
                    }
                    smem.q8_32x64.sBs[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[2][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int mr2 = tc & 15; // 16 x 2 = 32 rows
                const int nc4 = tc >> 4; // 16 x 4 = 64 cols
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (blk + s >= b1) return;
                    const auto *sA2 = reinterpret_cast<const int2 (*)[18]>(smem.q8_32x64.sA[cur][s]);
                    int2 av_cur = sA2[0][mr2];
                    int4 bv_cur = smem.q8_32x64.sB[cur][s][0][nc4];
                    float2 as2{};
                    float4 bs4{};
                    int32_t d[2][4];
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int2 av_nxt{};
                        int4 bv_nxt{};
                        if (g < 7)
                        {
                            av_nxt = sA2[g + 1][mr2];
                            bv_nxt = smem.q8_32x64.sB[cur][s][g + 1][nc4];
                        }
                        else
                        {
                            as2 = reinterpret_cast<const float2 *>(smem.q8_32x64.sAs[cur][s])[mr2];
                            bs4 = reinterpret_cast<const float4 *>(smem.q8_32x64.sBs[cur][s])[nc4];
                        }
                        const int32_t a2[2] = {av_cur.x, av_cur.y};
                        const int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 2; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a2[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a2[i], b4[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[2] = {as2.x, as2.y};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            const int te = freshTid();
            const int mr_out = (te & 15) * 2;
            const int nc_out = (te >> 4) * 4;
            #pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                const int gm = m0 + mr_out + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc_out;
                    float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                    if (nFull || gn + 3 < N)
                        *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) row_dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Phase 2a (ShortChunk GDN/HCFFN): Exact 32x32 K-parallel (BPT=4) Q8_0 GEMM
    // =========================================================================
    __device__ __forceinline__ void phaseQ8Down32x32K4(
        PrefillSPHCShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int total_m_stride)
    {
        constexpr int BM = 32, BN = 32, BPT = 4;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 5);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * SK);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = __builtin_amdgcn_readfirstlane(tile % SK);
            const int mn = __builtin_amdgcn_readfirstlane(tile / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0{}, v1{};
            std::uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 3 < b1);
                if (t < 128)
                {
                    const int bp = t & 3, idx32 = t >> 2;
                    const int gb = blkBase + bp, gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const auto *ab = readfirstlanePtr(A);
                        v0 = loadSAddrU4(ab, lin * 32u);
                        v1 = loadSAddrU4(ab, lin * 32u + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(As), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128, bp = lw >> 5, idx32 = lw & 31;
                    const int gb = blkBase + bp, gn = n0 + idx32;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(N) + static_cast<std::uint32_t>(gn);
                        const auto *wb = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wb, lin * 32u);
                        v1 = loadSAddrU4(wb, lin * 32u + 16u);
                        sc = loadSAddrU16(readfirstlanePtr(W.scales), lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 128)
                {
                    const int bp = t & 3, idx32 = t >> 2;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32k4.sA[buf][bp]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x); sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z); sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x); sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z); sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32k4.sAs[buf][bp][idx32] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128, bp = lw >> 5, idx32 = lw & 31;
                    auto *sB32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32k4.sB[buf][bp]);
                    sB32[0][idx32] = static_cast<int32_t>(v0.x); sB32[1][idx32] = static_cast<int32_t>(v0.y);
                    sB32[2][idx32] = static_cast<int32_t>(v0.z); sB32[3][idx32] = static_cast<int32_t>(v0.w);
                    sB32[4][idx32] = static_cast<int32_t>(v1.x); sB32[5][idx32] = static_cast<int32_t>(v1.y);
                    sB32[6][idx32] = static_cast<int32_t>(v1.z); sB32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32k4.sBs[buf][bp][idx32] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float acc[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int ks = tc >> 6, mr4 = tc & 7, nc4 = (tc >> 3) & 7;
                if (blk + ks < b1)
                {
                    int32_t d[4][4];
                    int4 av_cur = smem.q8_32k4.sA[cur][ks][0][mr4];
                    int4 bv_cur = smem.q8_32k4.sB[cur][ks][0][nc4];
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 av_nxt, bv_nxt;
                        if (kg < 7)
                        {
                            av_nxt = smem.q8_32k4.sA[cur][ks][kg + 1][mr4];
                            bv_nxt = smem.q8_32k4.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            av_nxt = reinterpret_cast<const int4 *>(smem.q8_32k4.sAs[cur][ks])[mr4];
                            bv_nxt = reinterpret_cast<const int4 *>(smem.q8_32k4.sBs[cur][ks])[nc4];
                        }
                        const int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[i], bx[j], 0)
                                    : rocm_integer_contract::signedDot4(ax[i], bx[j], d[i][j]);
                        av_cur = av_nxt; bv_cur = bv_nxt;
                    }
                    const float af[4] = {__int_as_float(av_cur.x), __int_as_float(av_cur.y), __int_as_float(av_cur.z), __int_as_float(av_cur.w)};
                    const float bf[4] = {__int_as_float(bv_cur.x), __int_as_float(bv_cur.y), __int_as_float(bv_cur.z), __int_as_float(bv_cur.w)};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[32][32]>(&smem.q8_32k4);
            const int te = freshTid();
            const int ks_out = te >> 6, mr_out = (te & 7) * 4, nc_out = ((te >> 3) & 7) * 4;
            if (ks_out > 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    *reinterpret_cast<float4 *>(&sRed[ks_out - 1][mr_out + i][nc_out]) =
                        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr_out + i;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[0][mr_out + i][nc_out]);
                        const float4 r2 = *reinterpret_cast<const float4 *>(&sRed[1][mr_out + i][nc_out]);
                        const float4 r3 = *reinterpret_cast<const float4 *>(&sRed[2][mr_out + i][nc_out]);
                        const float o0 = (acc[i][0] + r1.x) + (r2.x + r3.x);
                        const float o1 = (acc[i][1] + r1.y) + (r2.y + r3.y);
                        const float o2 = (acc[i][2] + r1.z) + (r2.z + r3.z);
                        const float o3 = (acc[i][3] + r1.w) + (r2.w + r3.w);
                        const int gn = n0 + nc_out;
                        float *row_dst = C + (static_cast<std::size_t>(sk_id) * total_m_stride + gm) * N;
                        if (nFull || gn + 3 < N)
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                        else
                        {
                            const float ov[4] = {o0, o1, o2, o3};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                if (gn + j < N) row_dst[gn + j] = ov[j];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Phase 2a (ShortChunk QSA): Exact 32x64 K-parallel (BPT=2) Q8_0 GEMM
    // =========================================================================
    __device__ __forceinline__ void phaseQ8Down32x64K2(
        PrefillSPHCShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int total_m_stride)
    {
        constexpr int BM = 32, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) >> 6);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * SK);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = __builtin_amdgcn_readfirstlane(tile % SK);
            const int mn = __builtin_amdgcn_readfirstlane(tile / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0{}, v1{};
            std::uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 1 < b1);
                if (t < 64)
                {
                    const int bp_st = t & 1, idx32 = t >> 1;
                    const int gb = blkBase + bp_st, gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const auto *ab = readfirstlanePtr(A);
                        v0 = loadSAddrU4(ab, lin * 32u);
                        v1 = loadSAddrU4(ab, lin * 32u + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(As), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else if (t >= 128)
                {
                    const int lw = t - 128, bp_st = lw >> 6, idx64 = lw & 63;
                    const int gb = blkBase + bp_st, gn = n0 + idx64;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(N) + static_cast<std::uint32_t>(gn);
                        const auto *wb = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wb, lin * 32u);
                        v1 = loadSAddrU4(wb, lin * 32u + 16u);
                        sc = loadSAddrU16(readfirstlanePtr(W.scales), lin * 2u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 64)
                {
                    const int bp_st = t & 1, idx32 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32x64.sA[buf][bp_st]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x); sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z); sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x); sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z); sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32x64.sAs[buf][bp_st][idx32] = __uint_as_float(sc);
                }
                else if (t >= 128)
                {
                    const int lw = t - 128, bp_st = lw >> 6, idx64 = lw & 63;
                    auto *sB32 = reinterpret_cast<int32_t (*)[68]>(smem.q8_32x64.sB[buf][bp_st]);
                    sB32[0][idx64] = static_cast<int32_t>(v0.x); sB32[1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[2][idx64] = static_cast<int32_t>(v0.z); sB32[3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[4][idx64] = static_cast<int32_t>(v1.x); sB32[5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[6][idx64] = static_cast<int32_t>(v1.z); sB32[7][idx64] = static_cast<int32_t>(v1.w);
                    smem.q8_32x64.sBs[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
                }
            };

            float sum[4][4]{};
            issue(b0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int blk = b0; blk < b1; blk += BPT)
            {
                const bool hasNext = (blk + BPT < b1);
                if (hasNext) issue(blk + BPT);
                const int tc = freshTid();
                const int ks = tc >> 7, mr4 = tc & 7, nc4 = (tc >> 3) & 15;
                if (blk + ks < b1)
                {
                    int32_t dot[4][4];
                    int4 av_cur = smem.q8_32x64.sA[cur][ks][0][mr4];
                    int4 bv_cur = smem.q8_32x64.sB[cur][ks][0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (kg < 7)
                        {
                            av_nxt = smem.q8_32x64.sA[cur][ks][kg + 1][mr4];
                            bv_nxt = smem.q8_32x64.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            as4 = reinterpret_cast<const float4 *>(smem.q8_32x64.sAs[cur][ks])[mr4];
                            bs4 = reinterpret_cast<const float4 *>(smem.q8_32x64.sBs[cur][ks])[nc4];
                        }
                        const int32_t ax[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t bx[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                dot[r][c] = (kg == 0)
                                    ? rocm_integer_contract::signedDot4(ax[r], bx[c], 0)
                                    : rocm_integer_contract::signedDot4(ax[r], bx[c], dot[r][c]);
                        av_cur = av_nxt; bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        #pragma unroll
                        for (int c = 0; c < 4; ++c)
                            sum[r][c] = fmaf(af[r] * bf[c], static_cast<float>(dot[r][c]), sum[r][c]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[64]>(&smem.q8_32x64);
            const int etid = freshTid();
            const int ks_out = etid >> 7, lr = (etid & 7) * 4, lc = ((etid >> 3) & 15) * 4;
            if (ks_out == 1)
            {
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<float4 *>(&sRed[lr + r][lc]) =
                        make_float4(sum[r][0], sum[r][1], sum[r][2], sum[r][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                const int gn = n0 + lc;
                float *plane = C + static_cast<std::size_t>(sk_id) * static_cast<std::size_t>(total_m_stride) * N;
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const int gm = m0 + lr + r;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[lr + r][lc]);
                        const float o0 = sum[r][0] + r1.x, o1 = sum[r][1] + r1.y;
                        const float o2 = sum[r][2] + r1.z, o3 = sum[r][3] + r1.w;
                        float *row_dst = plane + static_cast<std::size_t>(gm) * N;
                        if (nFull || gn + 3 < N)
                            *reinterpret_cast<float4 *>(row_dst + gn) = make_float4(o0, o1, o2, o3);
                        else
                        {
                            const float ov[4] = {o0, o1, o2, o3};
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                                if (gn + c < N) row_dst[gn + c] = ov[c];
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Phase 2b: Split-K Reduce + /4-SiLU + Two-Term Q8 Publication
    // =========================================================================
    template <bool QsaContract>
    __device__ __forceinline__ void phase2bDownReducePublish(
        const PrefillSPHCInvocation &inv,
        const float *__restrict__ down_partials,
        int local_live, int sk,
        int8_t *__restrict__ p_out, float *__restrict__ ps_out,
        int8_t *__restrict__ r_out, float *__restrict__ rs_out)
    {
        const int tid = freshTid();
        const int R = __builtin_amdgcn_readfirstlane(inv.low_rank);
        const int blocks_per_row = R >> 5;
        const int total_blocks = local_live * blocks_per_row;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;
        const std::size_t plane_stride = static_cast<std::size_t>(local_live) * static_cast<std::size_t>(R);

        #pragma unroll 1
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk_idx = c * 8 + sg;
            if (blk_idx >= total_blocks) continue;
            const int row = (__builtin_expect(blocks_per_row == 10, 1))
                ? static_cast<int>(static_cast<std::uint32_t>(blk_idx) / 10u)
                : (blk_idx / blocks_per_row);
            const int b = blk_idx - row * blocks_per_row;
            const int col = b * 32 + lane;
            const std::uint64_t off = static_cast<std::uint64_t>(row) * static_cast<std::uint64_t>(R) + static_cast<std::uint64_t>(col);
            float sum = 0.0f;
            if constexpr (QsaContract)
            {
                if (__builtin_expect(sk == 6, 1))
                {
                    const float p0 = down_partials[off + 0u * plane_stride];
                    const float p1 = down_partials[off + 1u * plane_stride];
                    const float p2 = down_partials[off + 2u * plane_stride];
                    const float p3 = down_partials[off + 3u * plane_stride];
                    const float p4 = down_partials[off + 4u * plane_stride];
                    const float p5 = down_partials[off + 5u * plane_stride];
                    sum = device_fp32_contract::add(
                        device_fp32_contract::add(
                            device_fp32_contract::add(
                                device_fp32_contract::add(
                                    device_fp32_contract::add(p0, p1), p2), p3), p4), p5);
                }
                else
                {
                    for (int s = 0; s < sk; ++s)
                        sum = device_fp32_contract::add(sum, down_partials[off + static_cast<std::size_t>(s) * plane_stride]);
                }
                if (inv.hc_raw_down_out && inv.hc_raw_down_out != inv.hc_activated_down_out)
                    inv.hc_raw_down_out[off] = sum;
                const float x = sum * 0.25f;
                const float act = x / (1.0f + __expf(-x));
                if (inv.hc_activated_down_out)
                    inv.hc_activated_down_out[off] = act;
                quantizeTwoTermSubgroup32QSA(act, p_out, ps_out, r_out, rs_out, off, static_cast<std::size_t>(row) * blocks_per_row + b);
            }
            else
            {
                if (__builtin_expect(sk == 6, 1))
                {
                    const float p0 = down_partials[off + 0u * plane_stride];
                    const float p1 = down_partials[off + 1u * plane_stride];
                    const float p2 = down_partials[off + 2u * plane_stride];
                    const float p3 = down_partials[off + 3u * plane_stride];
                    const float p4 = down_partials[off + 4u * plane_stride];
                    const float p5 = down_partials[off + 5u * plane_stride];
                    sum = ((((p0 + p1) + p2) + p3) + p4) + p5;
                }
                else
                {
                    for (int s = 0; s < sk; ++s)
                        sum += down_partials[off + static_cast<std::size_t>(s) * plane_stride];
                }
                if (inv.hc_raw_down_out && inv.hc_raw_down_out != inv.hc_activated_down_out)
                    inv.hc_raw_down_out[off] = sum;

                const float scaled = sum * 0.25f;
                const float value = scaled * (1.0f / (1.0f + expf(-scaled)));
                if (inv.hc_activated_down_out)
                    inv.hc_activated_down_out[off] = value;
                if (!isfinite(value)) __builtin_trap();

                float maximum = fabsf(value);
                maximum = fmaxf(maximum, fastXorF32<16>(maximum));
                maximum = fmaxf(maximum, fastXorF32<8>(maximum));
                maximum = fmaxf(maximum, fastXorF32<4>(maximum));
                maximum = fmaxf(maximum, fastXorF32<2>(maximum));
                maximum = fmaxf(maximum, fastXorF32<1>(maximum));
                const float stored = hc_down_publication::NativePositiveHalfScalePublication{}(maximum);
                const int primary = hc_down_publication::quantize(value, stored);
                {
                    const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<signed char>(primary)));
                    const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                    const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                    const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                    const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                    if ((lane & 3) == 0)
                        *reinterpret_cast<std::uint32_t *>(p_out + off) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                }
                const float residual = device_fp32_contract::add(
                    value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
                if (!isfinite(residual)) __builtin_trap();
                float residualMaximum = fabsf(residual);
                residualMaximum = fmaxf(residualMaximum, fastXorF32<16>(residualMaximum));
                residualMaximum = fmaxf(residualMaximum, fastXorF32<8>(residualMaximum));
                residualMaximum = fmaxf(residualMaximum, fastXorF32<4>(residualMaximum));
                residualMaximum = fmaxf(residualMaximum, fastXorF32<2>(residualMaximum));
                residualMaximum = fmaxf(residualMaximum, fastXorF32<1>(residualMaximum));
                const float residualScale = hc_down_publication::NativePositiveHalfScalePublication{}(residualMaximum);
                const int res_q = hc_down_publication::quantize(residual, residualScale);
                {
                    const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(static_cast<signed char>(res_q)));
                    const std::uint32_t b0 = static_cast<std::uint32_t>(qi);
                    const std::uint32_t b1 = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                    const std::uint32_t b2 = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                    const std::uint32_t b3 = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                    if ((lane & 3) == 0)
                        *reinterpret_cast<std::uint32_t *>(r_out + off) = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
                }
                if (lane == 0)
                {
                    ps_out[off >> 5] = stored;
                    rs_out[off >> 5] = residualScale;
                }
            }
        }
    }

    // =========================================================================
    // Phase 3: Fused 32x32 4-Branch HC_Up (Two-Term Q8 / IQ4_NL) + ResidualRead -> local_mixed_out
    //   Exact 0-ULP sequential K-block and 0->1->2->3 branch order for ALL M,
    //   320 tiles on local_live=128 (full MI50 occupancy), 13,312 B LDS, 0B spills!
    // =========================================================================
    template <bool IsIQ4NL = false, bool PairBranches = true>
    __device__ __forceinline__ void phase3HCUp4ReadToMixed(
        const PrefillSPHCInvocation &inv,
        PrefillSPHCShared &smem,
        int local_live,
        const int8_t *__restrict__ pBase, const float *__restrict__ pScBase,
        const int8_t *__restrict__ rBase, const float *__restrict__ rScBase,
        const float *__restrict__ inv_rms_buf)
    {
        constexpr int Rows = 32, Cols = 32, Words = 8;
        const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(inv.hidden));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(uH * 4u);
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(inv.low_rank >> 5));
        const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(local_live));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
        const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 5);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
        {
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
            const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
            const bool mFull = (rowBase + Rows <= uLive);

            uint4 d0{}, d1{};
            unsigned sc_raw = 0u;
            auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 64)
                {
                    const int mi = t & 31;
                    const bool isR = (t >= 32);
                    const unsigned gm = rowBase + static_cast<unsigned>(mi);
                    if (mFull || gm < uLive)
                    {
                        const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                        const std::uint32_t aoff = ab * 32u;
                        const auto *ap = isR ? rBase : pBase;
                        d0 = loadSAddrU4(ap, aoff);
                        d1 = loadSAddrU4(ap, aoff + 16u);
                        sc_raw = loadSAddrU32(isR ? rScBase : pScBase, ab * 4u);
                    }
                    else
                    {
                        d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                    }
                }
                else if (t < 192)
                {
                    const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                    const std::uint32_t wb = static_cast<std::uint32_t>(blk) * static_cast<std::uint32_t>(nCols) +
                        (static_cast<std::uint32_t>(br) * static_cast<std::uint32_t>(uH) + static_cast<std::uint32_t>(colBaseH) + static_cast<std::uint32_t>(ni));
                    const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                    if constexpr (IsIQ4NL)
                    {
                        d0 = loadSAddrU4(wp, wb * 16u);
                    }
                    else
                    {
                        const std::uint32_t woff = wb * 32u;
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                    }
                    sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                }
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                const int t = freshTid();
                if (t < 64)
                {
                    const int mi = t & 31;
                    const int isR = (t >= 32) ? 2 : 0;
                    const int dw_idx = ((mi >> 1) << 2) + isR + (mi & 1);
                    auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up4.sPR[buf]);
                    auto *dstS = reinterpret_cast<float *>(smem.hc_up4.sPRS[buf]);
                    dst[0][dw_idx] = static_cast<int32_t>(d0.x); dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                    dst[2][dw_idx] = static_cast<int32_t>(d0.z); dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                    dst[4][dw_idx] = static_cast<int32_t>(d1.x); dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                    dst[6][dw_idx] = static_cast<int32_t>(d1.z); dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                    dstS[dw_idx] = __uint_as_float(sc_raw);
                }
                else if (t < 192)
                {
                    const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                    auto *dst = reinterpret_cast<int32_t (*)[32]>(smem.hc_up4.sW[buf][br]);
                    auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up4.sWS[buf][br]);
#if defined(LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_SPHC_ENABLE_UNIVERSAL
                    if constexpr (IsIQ4NL)
                    {
                        std::int32_t w[8];
                        prefill_fast_dense::unpackDenseBlock<4>(d0, 0u, w);
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) dst[g][ni] = w[g];
                    }
                    else
#endif
                    {
                        dst[0][ni] = static_cast<int32_t>(d0.x); dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z); dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x); dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z); dst[7][ni] = static_cast<int32_t>(d1.w);
                    }
                    dstS[ni] = static_cast<uint16_t>(sc_raw);
                }
            };

            float sum0[2][2]{}, sum1[2][2]{}, sum2[2][2]{}, sum3[2][2]{};
            if (uBpr > 0u)
            {
                issue(0u);
                stage(0);
                __syncthreads();
            }
            int cur = 0;

            #pragma unroll 1
            for (unsigned blk = 0u; blk < uBpr; ++blk)
            {
                if (blk + 1u < uBpr) issue(blk + 1u);
                {
                    const int ctid = freshTid();
                    const int localRow2 = ctid >> 4;
                    const int localCol2 = ctid & 15;
                    const float4 prs4 = smem.hc_up4.sPRS[cur][localRow2];
                    const float pf[2] = {prs4.x, prs4.y};
                    const float rf[2] = {prs4.z, prs4.w};
                    if constexpr (PairBranches)
                    {
                        #pragma unroll 1
                        for (int bp = 0; bp < 4; bp += 2)
                        {
                            int dp0[2][2]{}, dr0[2][2]{};
                            int dp1[2][2]{}, dr1[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 w0 = smem.hc_up4.sW[cur][bp + 0][word][localCol2];
                                const int2 w1 = smem.hc_up4.sW[cur][bp + 1][word][localCol2];
                                const int pa[2] = {prv.x, prv.y};
                                const int ra[2] = {prv.z, prv.w};
                                const int w0a[2] = {w0.x, w0.y};
                                const int w1a[2] = {w1.x, w1.y};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        dp0[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], dp0[r][c]);
                                        dr0[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], dr0[r][c]);
                                        dp1[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], dp1[r][c]);
                                        dr1[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], dr1[r][c]);
                                    }
                            }
                            const float2 wf0 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp + 0][localCol2]));
                            const float2 wf1 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp + 1][localCol2]));
                            const float w0f[2] = {wf0.x, wf0.y};
                            const float w1f[2] = {wf1.x, wf1.y};
                            auto accum = [&](float (&dst)[2][2], const int (&dp)[2][2], const int (&dr)[2][2], const float (&wf)[2]) __attribute__((always_inline)) {
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        if constexpr (IsIQ4NL)
                                            dst[r][c] = device_fp32_contract::add(
                                                device_fp32_contract::add(dst[r][c], device_native_quantised_contract::singleScaleBlock(dp[r][c], wf[c], pf[r])),
                                                device_native_quantised_contract::singleScaleBlock(dr[r][c], wf[c], rf[r]));
                                        else
                                            dst[r][c] = fmaf(wf[c], fmaf(pf[r], static_cast<float>(dp[r][c]), rf[r] * static_cast<float>(dr[r][c])), dst[r][c]);
                                    }
                            };
                            if (bp == 0)
                            {
                                accum(sum0, dp0, dr0, w0f);
                                accum(sum1, dp1, dr1, w1f);
                            }
                            else
                            {
                                accum(sum2, dp0, dr0, w0f);
                                accum(sum3, dp1, dr1, w1f);
                            }
                        }
                    }
                    else
                    {
                        #pragma unroll 1
                        for (int br = 0; br < 4; ++br)
                        {
                            int dp[2][2]{}, dr[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 wv = smem.hc_up4.sW[cur][br][word][localCol2];
                                const int pa[2] = {prv.x, prv.y};
                                const int ra[2] = {prv.z, prv.w};
                                const int wa[2] = {wv.x, wv.y};
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        dp[r][c] = rocm_integer_contract::signedDot4(pa[r], wa[c], dp[r][c]);
                                        dr[r][c] = rocm_integer_contract::signedDot4(ra[r], wa[c], dr[r][c]);
                                    }
                            }
                            const float2 wf2 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][br][localCol2]));
                            const float wf[2] = {wf2.x, wf2.y};
                            auto accum = [&](float (&dst)[2][2]) __attribute__((always_inline)) {
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        if constexpr (IsIQ4NL)
                                            dst[r][c] = device_fp32_contract::add(
                                                device_fp32_contract::add(dst[r][c], device_native_quantised_contract::singleScaleBlock(dp[r][c], wf[c], pf[r])),
                                                device_native_quantised_contract::singleScaleBlock(dr[r][c], wf[c], rf[r]));
                                        else
                                            dst[r][c] = fmaf(wf[c], fmaf(pf[r], static_cast<float>(dp[r][c]), rf[r] * static_cast<float>(dr[r][c])), dst[r][c]);
                                    }
                            };
                            if (br == 0) accum(sum0);
                            else if (br == 1) accum(sum1);
                            else if (br == 2) accum(sum2);
                            else accum(sum3);
                        }
                    }
                }
                if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            // Inline 4-branch ResidualRead -> local_mixed_out (cached stores keep 1.25 MB hot in L2 for AllGather!)
            {
                const int etid = freshTid();
                const int localRow = (etid >> 4) * 2;
                const int localCol = (etid & 15) * 2;
                const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                #pragma unroll
                for (int r = 0; r < 2; ++r)
                {
                    const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                    if (mFull || gr < uLive)
                    {
                        const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u;
                        float2 acc = make_float2(0.0f, 0.0f);
                        auto addBr = [&](unsigned br, float s0, float s1) __attribute__((always_inline)) {
                            const float2 gv = *reinterpret_cast<const float2 *>(inv.hc_norm_gain + static_cast<std::size_t>(br) * uH + gc_h);
                            const float2 tv = *reinterpret_cast<const float2 *>(inv.trunk_out + (bt0 + br) * uH + gc_h);
                            const float ir = inv_rms_buf[bt0 + br];
                            acc.x = appendReadBranch0ULP(acc.x, s0, qwen4exp::branch_norm_native::normalizedElement(tv.x, ir, gv.x));
                            acc.y = appendReadBranch0ULP(acc.y, s1, qwen4exp::branch_norm_native::normalizedElement(tv.y, ir, gv.y));
                        };
                        addBr(0u, sum0[r][0], sum0[r][1]);
                        addBr(1u, sum1[r][0], sum1[r][1]);
                        addBr(2u, sum2[r][0], sum2[r][1]);
                        addBr(3u, sum3[r][0], sum3[r][1]);
                        const float2 mv = make_float2(acc.x * 0.25f, acc.y * 0.25f);
                        *reinterpret_cast<float2 *>(inv.local_mixed_out + static_cast<std::size_t>(gr) * uH + gc_h) = mv;
                    }
                }
            }
            __syncthreads();
        }
    }
} // namespace
} // namespace llaminar2::rocm::retained_prefill_sp_hc
