/**
 * @file ROCmRetainedPrefillHCFFN.hip
 * @brief Persistent cooperative per-layer ROCm Post-Attention HC+Router+Shared+Routed MoE Prefill megakernel.
 *
 * Collapses the entire participant-local post-attention FFN prefill region
 * (optional HC attention residual write, HC FFN branch RMSNorm, HC FFN injection
 * export, HC FFN down /4-SiLU + 2-term Q8, HC FFN up, fused HC FFN residual read
 * + optional FFN RMSNorm + SingleQ8 + A_sum + shared-gate dot/sigmoid, MoE router
 * GEMM + top-k softmax + compact active-expert TM=12 tile directory, lightweight
 * slot-index scatter + shared expert Gate/Up, shared SwiGLU-Q8 + dynamic-claimed
 * routed MoE Gate/Up [Wave64 contiguous 64-col KB=5 zero-gpr_idx + all 18 codebooks],
 * routed SwiGLU-SingleQ8-A_sum + shared expert Down, dynamic-claimed routed MoE
 * Down [KB=5 zero-gpr_idx + all 18 codebooks], and fused deterministic RouteFold
 * + SharedGateAdd) into ONE resident cooperative megakernel launch per layer.
 *
 * Provides spill-free compiled specializations:
 *   - Fast 3-CTA/CU (<=84 VGPRs, <=21.8 KB LDS, 180 CTAs on MI50, 0B spills)
 *     for (Q4_1/Q5_1, Q5_1/Q8_0) and (Q8_0, Q8_0) routed topologies with Q8_0
 *     HC/Shared weights.
 *   - Complete all-19-codebook general entry point (codebooks 0, 4..17, 19, 23, 24, 25)
 *     supporting arbitrary mixed-codebook layers + FP16/BF16/FP32 router & injection
 *     with 0B spills across gfx906 & gfx1100.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFN.h"
#include "kernels/rocm/moe/ROCmMappedOverlayReturnFoldGate.h"
#include "execution/moe/MoEOverlaySharedDispatchSelection.h"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/MoEIntermediateShardRowExecution.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "tensors/NativeQuantisedIQ3SScale.h"
#include "tensors/NativeQuantisedQ6Scale.h"
#include "tensors/NativeQuantisedScalePlane.h"
#include "tensors/NativeQuantisedSuperblockMetadata.h"
#if defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q6K
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastQ6K.cuh"
#endif
#if (defined(LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) && LLAMINAR_PREFILL_HCFFN_ENABLE_Q45K) || \
    (defined(LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC) && LLAMINAR_PREFILL_HCFFN_ENABLE_IQ4NL_HC)
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastDense.cuh"
#endif
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>

extern "C" bool rocmNativeEmbeddingIQTableView(int device_ordinal, llaminar2::NativeEmbeddingIQTables *out);

namespace llaminar2::rocm::retained_prefill_hc_ffn
{
namespace
{
    constexpr int kThreads = 256;
    constexpr int kMoETM = 16;
    constexpr int kMoEDnTM = 24;
    constexpr int kMoEKB = 6; // Fits Fr <= 192 (e.g. Q2_0 TP=4 [128,128,192,192] & uniform Fr=160) in <= 21,504 B LDS!
#ifdef LLAMINAR_PREFILL_HCFFN_ENABLE_UNIVERSAL
    using PrefillDecoder = rocm_q8_residual::NativeDecoder;
#else
    struct PrefillDecoder
    {
        __device__ explicit PrefillDecoder(NativeEmbeddingIQTables) noexcept {}
    };
#endif
#if defined(__GFX9__)
    constexpr int kMoEGUKB = 8;
    constexpr int kMoEWave = 64;
    constexpr int kMoENumWaves = 4;
#else
    constexpr int kMoEGUKB = 4;
    constexpr int kMoEWave = 32;
    constexpr int kMoENumWaves = 8;
#endif
    constexpr unsigned kMaxBarrierPhases = 16u;
    constexpr std::size_t kBarrierWordsPerPhase = 4u;
    constexpr std::size_t kBarrierBytes = 512u;
    constexpr std::size_t kCtrlBytes = 64u;

    constexpr std::size_t align64(std::size_t n) noexcept
    {
        return (n + 63u) & ~std::size_t(63u);
    }

    template <int N, typename Fn, int... Is>
    __device__ __forceinline__ void staticForImpl(Fn &&fn, std::integer_sequence<int, Is...>)
    {
        (fn(std::integral_constant<int, Is>{}), ...);
    }

    /** @brief Compile-time unrolled loop preventing GFX9 s_set_gpr_idx dynamic VGPR stalls. */
    template <int N, typename Fn>
    __device__ __forceinline__ void staticFor(Fn &&fn)
    {
        staticForImpl<N>(std::forward<Fn>(fn), std::make_integer_sequence<int, N>{});
    }

    __host__ __device__ __forceinline__ int selectHCDownSplitK(int live_rows, int k_blocks) noexcept
    {
        (void)live_rows;
        int sk = 6;
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
    }

    __host__ __device__ __forceinline__ int selectRouterSplitK(int live_rows, int k_tiles, bool q8_short = false) noexcept
    {
        // C1 (M=512): rsk=3 (192 tiles) + ssk=3 (144 tiles for Fs=160) = 336 tiles <= 360 (exact 2 waves).
        // C2 (M<=128, q8_short): rsk=2 (96 tiles) + ssk=2 Q8 (60 tiles) / ssk=4 Q6_K (72 tiles) <= 168 <= 180 (1 SINGLE WAVE!).
        int sk = 3;
        if (live_rows <= 128) sk = q8_short ? 2 : 7;
        else if (live_rows <= 256) sk = 5;
        if (sk > k_tiles) sk = (k_tiles > 0) ? k_tiles : 1;
        return sk;
    }

    __host__ __device__ __forceinline__ int selectSharedGateUpSplitK(
        int live_rows, int k_blocks, int n_cols = 160, bool q6k_short = false) noexcept
    {
        int sk = 3;
        if (live_rows <= 128)
        {
            if (q6k_short)
            {
                // 32x64K2 (BN=64): sk=2 gives 36 tiles -> router(96) + shared(36) = 132 <= 180 (1 wave!)
                // while halving phase6aSharedSwiGLUQ8 split-K partial reads vs sk=4!
                const int n_tiles = (n_cols + 63) >> 6;
                sk = (n_tiles <= 6) ? 2 : 1;
            }
            else
            {
                sk = (n_cols <= 320) ? 2 : 1;
            }
        }
        else if (live_rows <= 256)
        {
            sk = 5;
        }
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
    }

    // Canonical split-K compact plane-stride & reserved-row helpers (single source of truth
    // shared by host layout sizing, floating/quantised producers, and reducers).
    // Eliminates the witnessed M=512, m=128 7-split router overrun (3200 > 2560) and guarantees
    // sk * live_rows <= reserved_rows for every row_cap >= 1 and 1 <= live_rows <= row_cap.
    __host__ __device__ __forceinline__ int splitKCompactPlaneStrideRows(int live_rows) noexcept
    {
        return (live_rows > 0) ? live_rows : 1;
    }

    __host__ __device__ __forceinline__ std::size_t hcDownSplitKReservedRows(int row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        return 6u * M; // selectHCDownSplitK <= 6 -> sk * live_rows <= 6 * M
    }

    __host__ __device__ __forceinline__ std::size_t sharedGateUpSplitKReservedRows(int row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t r_le_128 = 2u * ((M < 128u) ? M : 128u); // m <= 128 -> sk <= 2
        const std::size_t r_le_256 = 5u * ((M < 256u) ? M : 256u); // 128 < m <= 256 -> sk <= 5
        const std::size_t r_gt_256 = 3u * M;                        // m > 256 -> sk <= 3
        const std::size_t m0 = (r_le_128 > r_le_256) ? r_le_128 : r_le_256;
        return (r_gt_256 > m0) ? r_gt_256 : m0;
    }

    __host__ __device__ __forceinline__ std::size_t routerSplitKReservedRows(int row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t r_le_128 = 7u * ((M < 128u) ? M : 128u); // m <= 128 -> sk <= 7 (q8_short ? 2 : 7)
        const std::size_t r_le_256 = 5u * ((M < 256u) ? M : 256u); // 128 < m <= 256 -> sk <= 5
        const std::size_t r_gt_256 = 3u * M;                        // m > 256 -> sk <= 3
        const std::size_t m0 = (r_le_128 > r_le_256) ? r_le_128 : r_le_256;
        return (r_gt_256 > m0) ? r_gt_256 : m0;
    }

    template <bool ShortChunk>
    __host__ __device__ __forceinline__ int q8MTiles(int live_rows) noexcept
    {
        if constexpr (ShortChunk)
            return (live_rows + 31) >> 5;
        else
            return (live_rows + 63) >> 6;
    }

    template <bool ShortChunk>
    __host__ __device__ __forceinline__ int q8NTiles(int n_cols) noexcept
    {
        if constexpr (ShortChunk)
            return (n_cols + 31) >> 5;
        else
            return (n_cols + 63) >> 6;
    }

    /** @brief Promote a wave-uniform 64-bit device pointer into SGPRs via split 32-bit readfirstlane. */
    template <typename T>
    __device__ __forceinline__ const T *readfirstlanePtr(const T *p) noexcept
    {
        const std::uint64_t u = reinterpret_cast<std::uintptr_t>(p);
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
        return reinterpret_cast<const T *>((static_cast<std::uint64_t>(hi) << 32) | static_cast<std::uint64_t>(lo));
    }

    /**
     * @brief Explicit addrspace(1) + 32-bit byte-offset global loads enabling GFX9/GFX11
     *        `global_load_* vdst, v_off32, s[base:base+1]` saddr addressing (eliminates
     *        64-bit VGPR pointer arithmetic and prevents flat_load lgkmcnt serialization).
     */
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

    __device__ __forceinline__ uint4 loadSAddrU4NT(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x4 = std::uint32_t __attribute__((ext_vector_type(4)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x4 v = __builtin_nontemporal_load(
            reinterpret_cast<const u32x4 __attribute__((address_space(1))) *>(p + off));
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

    __device__ __forceinline__ std::uint32_t loadSAddrU32NT(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(
            reinterpret_cast<const std::uint32_t __attribute__((address_space(1))) *>(p + off));
#else
        return *reinterpret_cast<const std::uint32_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint32_t loadSAddrU32Unaligned(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32_u = std::uint32_t __attribute__((aligned(1)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const u32_u __attribute__((address_space(1))) *>(p + off);
#else
        std::uint32_t v = 0u;
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16Unaligned(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u16_u = std::uint16_t __attribute__((aligned(1)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return *reinterpret_cast<const u16_u __attribute__((address_space(1))) *>(p + off);
#else
        std::uint16_t v = 0u;
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
#endif
    }

    __device__ __forceinline__ std::uint16_t loadSAddrU16UnalignedNT(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u16_u = std::uint16_t __attribute__((aligned(1)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(
            reinterpret_cast<const u16_u __attribute__((address_space(1))) *>(p + off));
#else
        std::uint16_t v = 0u;
        std::memcpy(&v, static_cast<const std::uint8_t *>(base) + off, sizeof(v));
        return v;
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

    __device__ __forceinline__ std::uint16_t loadSAddrU16NT(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(
            reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(p + off));
#else
        return *reinterpret_cast<const std::uint16_t *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ uint2 loadSAddrU2(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        using u32x2 = std::uint32_t __attribute__((ext_vector_type(2)));
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        const u32x2 v = *reinterpret_cast<const u32x2 __attribute__((address_space(1))) *>(p + off);
        return make_uint2(v[0], v[1]);
#else
        return *reinterpret_cast<const uint2 *>(static_cast<const std::uint8_t *>(base) + off);
#endif
    }

    __device__ __forceinline__ std::uint8_t loadSAddrU8(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return p[off];
#else
        return static_cast<const std::uint8_t *>(base)[off];
#endif
    }

    __device__ __forceinline__ std::uint8_t loadSAddrU8NT(const void *base, std::uint32_t off) noexcept
    {
#ifdef __HIP_DEVICE_COMPILE__
        const auto *p = reinterpret_cast<const std::uint8_t __attribute__((address_space(1))) *>(
            reinterpret_cast<std::uintptr_t>(base));
        return __builtin_nontemporal_load(p + off);
#else
        return static_cast<const std::uint8_t *>(base)[off];
#endif
    }

    /** @brief Overlaid scratch bank layout inside one SerialGraphFamily workspace bank. */
    struct ScratchLayout
    {
        std::size_t barrier_off = 0;
        std::size_t ctrl_off = 0;           ///< int32[4]: next_tile_gu, next_tile_dn, num_tiles, total_active
        std::size_t mixed_q8_off = 0;       ///< int8[M * H]
        std::size_t mixed_scales_off = 0;   ///< float[M * (H/32)]
        std::size_t mixed_sums_off = 0;     ///< int32[M * (H/32)]
        std::size_t shared_gate_sc_off = 0; ///< float[M]

        // Overlay A (Phases 1-3a: HC Prefix)
        std::size_t inj_partials_off = 0;
        std::size_t norm_q8_off = 0;
        std::size_t norm_scales_off = 0;
        std::size_t down_partials_off = 0;
        std::size_t down_p_off = 0;
        std::size_t down_r_off = 0;
        std::size_t down_ps_off = 0;
        std::size_t down_rs_off = 0;

        // Overlay B (Phases 4-9: Router + Shared + Routed MoE)
        std::size_t expert_counts_off = 0;
        std::size_t expert_offsets_off = 0;
        std::size_t write_heads_off = 0;
        std::size_t compact_tiles_off = 0;
        std::size_t grouped_slot_ids_off = 0;
        std::size_t shared_gate_partials_off = 0;
        std::size_t shared_up_partials_off = 0;
        std::size_t shared_act_q8_off = 0;
        std::size_t shared_act_scales_off = 0;
        // Sub-overlay B1 (Phase 4a-4b: Router split-K partials)
        std::size_t router_partials_off = 0;
        // Sub-overlay B2 (Phases 6-8: Routed Gate/Up + SwiGLU-Q8)
        std::size_t routed_gate_out_off = 0;
        std::size_t routed_up_out_off = 0;
        std::size_t routed_act_q8_off = 0;
        std::size_t routed_act_scales_off = 0;
        std::size_t routed_act_sums_off = 0;

        std::size_t total_bytes = 0;
    };

    /**
     * @brief Per-matrix FP32 routed gate/up staging extent inside Sub-overlay B2.
     *
     * GFX9 fuses routed SwiGLU + SingleQ8 directly in Phase 6 (`p6_fused_act == true`),
     * so FP32 `routed_gate_out` / `routed_up_out` (`2 * max_slots * Fr * 4 B` = 26.21 MB
     * at TP=1 C=512) are never written or read on GFX9 and occupy zero bytes. Non-GFX9
     * targets retain the full FP32 staging pair for unfused Phase 7a.
     */
    __device__ __forceinline__ std::size_t routedGateUpScratchBytes(std::size_t max_slots, int fr) noexcept
    {
#if defined(__GFX9__)
        (void)max_slots;
        (void)fr;
        return 0u;
#else
        return align64(max_slots * static_cast<std::size_t>(fr) * sizeof(float));
#endif
    }

    __host__ __device__ __forceinline__ ScratchLayout computeScratchLayout(
        int row_cap, int hidden, int low_rank, int num_experts, int top_k,
        int routed_inter, int shared_inter,
        bool include_routed_fp32_gate_up = true,
        bool floating_routed = false) noexcept
    {
        ScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t R = static_cast<std::size_t>(low_rank > 0 ? low_rank : 1);
        const std::size_t E = static_cast<std::size_t>(num_experts > 0 ? num_experts : 1);
        const std::size_t K = static_cast<std::size_t>(top_k > 0 ? top_k : 1);
        const std::size_t Fr = static_cast<std::size_t>(routed_inter > 0 ? routed_inter : 1);
        const std::size_t Fs = static_cast<std::size_t>(shared_inter > 0 ? shared_inter : 1);
        const std::size_t max_slots = M * K;

        std::size_t off = 0u;
        L.barrier_off = off; off += kBarrierBytes;
        L.ctrl_off = off; off += kCtrlBytes;
        L.mixed_q8_off = off; off += align64(M * H);
        L.mixed_scales_off = off; off += align64(M * (H / 32u) * sizeof(float));
        L.mixed_sums_off = off; off += align64(M * (H / 32u) * sizeof(std::int32_t));
        L.shared_gate_sc_off = off; off += align64(M * (1u + (H / 32u)) * sizeof(float));
        const std::size_t overlay_base = off;

        // Overlay A: HC prefix (inj_partials holds 16 floats/row + 4 inv_rms floats/row = 20 floats/row;
        // +64 B/row pad on norm_q8 / +2 floats/row on norm_scales eliminates 16-way GFX9 L1 set conflicts on 4H=10240)
        std::size_t a = overlay_base;
        L.inj_partials_off = a; a += align64(M * 20u * sizeof(float));
        L.norm_q8_off = a; a += align64(M * (4u * H + 64u));
        L.norm_scales_off = a; a += align64(M * (((4u * H) / 32u) + 2u) * sizeof(float));
        const std::size_t max_hc_sk_rows = hcDownSplitKReservedRows(row_cap);
        L.down_partials_off = a; a += align64(max_hc_sk_rows * R * sizeof(float));
        L.down_p_off = a; a += align64(M * R);
        L.down_r_off = a; a += align64(M * R);
        L.down_ps_off = a; a += align64(M * (R / 32u) * sizeof(float));
        L.down_rs_off = a; a += align64(M * (R / 32u) * sizeof(float));

        // Overlay B: Router + Shared + Routed MoE
        std::size_t b = overlay_base;
        L.expert_counts_off = b; b += align64(E * sizeof(std::int32_t));
        L.expert_offsets_off = b; b += align64((E + 1u) * sizeof(std::int32_t));
        L.write_heads_off = b; b += align64(E * sizeof(std::int32_t));
        L.compact_tiles_off = b; b += align64(2u * (max_slots + E) * sizeof(std::uint32_t));
        L.grouped_slot_ids_off = b; b += align64(max_slots * sizeof(std::int32_t));
        const std::size_t max_sh_sk_rows = sharedGateUpSplitKReservedRows(row_cap);
        L.shared_gate_partials_off = b; b += align64(max_sh_sk_rows * Fs * sizeof(float));
        L.shared_up_partials_off = b; b += align64(max_sh_sk_rows * Fs * sizeof(float));
        L.shared_act_q8_off = b; b += align64(M * Fs);
        L.shared_act_scales_off = b; b += align64(M * (Fs / 32u) * sizeof(float));
        const std::size_t sub_b_base = b;

        // Sub-overlay B1: Router split-K partials (compact plane stride live_rows)
        std::size_t b1 = sub_b_base;
        const std::size_t max_rt_sk_rows = routerSplitKReservedRows(row_cap);
        L.router_partials_off = b1; b1 += align64(max_rt_sk_rows * E * sizeof(float));

        // Sub-overlay B2: Routed Gate/Up + SwiGLU-Q8 (or FP32 SwiGLU for floating routed experts)
        // GFX9 fuses SwiGLU+Q8 in Phase 6 and never writes FP32 gate/up scratch (-26.21 MB @ TP1 C=512).
        std::size_t b2 = sub_b_base;
        L.routed_gate_out_off = b2;
        if (include_routed_fp32_gate_up || floating_routed) b2 += align64(max_slots * Fr * sizeof(float));
        L.routed_up_out_off = b2;
        if (include_routed_fp32_gate_up) b2 += align64(max_slots * Fr * sizeof(float));
        L.routed_act_q8_off = b2; b2 += align64(max_slots * Fr);
        L.routed_act_scales_off = b2; b2 += align64(max_slots * (Fr / 32u) * sizeof(float));
        L.routed_act_sums_off = b2; b2 += align64(max_slots * (Fr / 32u) * sizeof(std::int32_t));

        const std::size_t b_end = (b1 > b2) ? b1 : b2;
        L.total_bytes = align64(a > b_end ? a : b_end);
        return L;
    }

    enum ScratchOffIdx : int
    {
        kOffCtrl = 0,
        kOffMixedQ8 = 1,
        kOffMixedScales = 2,
        kOffMixedSums = 3,
        kOffSharedGateSc = 4,
        kOffInjPartials = 5,
        kOffNormQ8 = 6,
        kOffNormScales = 7,
        kOffDownPartials = 8,
        kOffDownP = 9,
        kOffDownR = 10,
        kOffDownPs = 11,
        kOffDownRs = 12,
        kOffExpertCounts = 13,
        kOffExpertOffsets = 14,
        kOffWriteHeads = 15,
        kOffCompactTiles = 16,
        kOffGroupedSlotIds = 17,
        kOffSharedGatePartials = 18,
        kOffSharedUpPartials = 19,
        kOffSharedActQ8 = 20,
        kOffSharedActScales = 21,
        kOffRouterPartials = 22,
        kOffRoutedGateOut = 23,
    };


    __device__ __forceinline__ float shflXor32(float v, int delta)
    {
        return __shfl_xor(v, delta, 32);
    }
