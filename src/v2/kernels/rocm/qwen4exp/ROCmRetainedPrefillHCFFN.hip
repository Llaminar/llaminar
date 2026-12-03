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
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "backends/rocm/ROCmHardwareMetadata.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"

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
    constexpr int kMoEKB = 5;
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
        // C1 (M=512): rsk=3 (192 tiles) + ssk=3 (144 tiles on TP4 Fs=160) = 336 tiles <= 360 (exact 2 waves, 27 blks/tile!).
        // C2 (M<=128, q8_short): rsk=2 (96 tiles) + ssk=2 (60 tiles) = 156 tiles <= 180 (1 SINGLE WAVE, 2x less P4b reduction!).
        int sk = 3;
        if (live_rows <= 128) sk = q8_short ? 2 : 7;
        else if (live_rows <= 256) sk = 5;
        if (sk > k_tiles) sk = (k_tiles > 0) ? k_tiles : 1;
        return sk;
    }

    __host__ __device__ __forceinline__ int selectSharedGateUpSplitK(int live_rows, int k_blocks) noexcept
    {
        int sk = (live_rows <= 128) ? 2 : ((live_rows <= 256) ? 5 : 3);
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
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

    __host__ __device__ __forceinline__ ScratchLayout computeScratchLayout(
        int row_cap, int hidden, int low_rank, int num_experts, int top_k,
        int routed_inter, int shared_inter) noexcept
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

        // Overlay A: HC prefix (inj_partials holds 16 floats/row + 4 inv_rms floats/row = 20 floats/row)
        std::size_t a = overlay_base;
        L.inj_partials_off = a; a += align64(M * 20u * sizeof(float));
        L.norm_q8_off = a; a += align64(M * 4u * H);
        L.norm_scales_off = a; a += align64(M * ((4u * H) / 32u) * sizeof(float));
        const std::size_t max_hc_sk_rows = (9u * M > 16u * (M < 128u ? M : 128u))
            ? (9u * M) : (16u * (M < 128u ? M : 128u));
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
        const std::size_t max_sh_sk_rows = (5u * M > 14u * (M < 128u ? M : 128u))
            ? (5u * M) : (14u * (M < 128u ? M : 128u));
        L.shared_gate_partials_off = b; b += align64(max_sh_sk_rows * Fs * sizeof(float));
        L.shared_up_partials_off = b; b += align64(max_sh_sk_rows * Fs * sizeof(float));
        L.shared_act_q8_off = b; b += align64(M * Fs);
        L.shared_act_scales_off = b; b += align64(M * (Fs / 32u) * sizeof(float));
        const std::size_t sub_b_base = b;

        // Sub-overlay B1: Router split-K partials
        std::size_t b1 = sub_b_base;
        const std::size_t max_rt_sk_rows = (5u * M > 20u * (M < 128u ? M : 128u))
            ? (5u * M) : (20u * (M < 128u ? M : 128u));
        L.router_partials_off = b1; b1 += align64(max_rt_sk_rows * E * sizeof(float));

        // Sub-overlay B2: Routed Gate/Up + SwiGLU-Q8
        std::size_t b2 = sub_b_base;
        L.routed_gate_out_off = b2; b2 += align64(max_slots * Fr * sizeof(float));
        L.routed_up_out_off = b2; b2 += align64(max_slots * Fr * sizeof(float));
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

    /** @brief Stateless compile-time phase grid barrier (zero live SGPRs/VGPRs across phases). */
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

    /** @brief Phase-exclusive static LDS union strictly <= 21,504 B (42 * 512B = exact 3 CTAs/CU on gfx906). */
    union alignas(16) PrefillHCFFNShared
    {
        struct
        {
            union {
                struct {
                    float sums0[kThreads];         // 1,024 B (parallel Wave0+Wave1 0-ULP reduction!)
                    float sums1[kThreads];         // 1,024 B
                    float inj[8][8];               //   256 B (disjoint from sums -> zero union barrier!)
                };
                struct {
                    float sums2w[2][2][128];       // 2,048 B (double-buffered 2-wave-per-row 0-ULP reduction!)
                    float inj2w[2][2][4][8];       //   512 B (double-buffered 0-ULP 8-subgroup inj reduction!)
                };
            };
        } norm; // 2,304 B (<< 21,504 B; both rows stay in VGPRs -> ZERO sV LDS traffic!)
        struct
        {
            struct {
                alignas(16) int4 b0[8][17];
                alignas(16) int4 pad[4]; // +16 dwords -> zero bank conflicts for bp = t & 1 coalesced A staging!
                alignas(16) int4 b1[8][17];
            } sA[2];
            alignas(16) int4 sB[2][16][17];
            alignas(16) float4 sAs[2][2][20];
            alignas(16) float4 sBs[2][2][16];
        } q8; // 19,584 B (native alignas(16) int4/float4 -> ds_read_b128, zero bank conflicts -> 3 CTAs/CU!)
        struct
        {
            alignas(16) int4 sA[2][4][8][9];   // 9,216 B
            alignas(16) int4 sB[2][4][8][9];   // 9,216 B
            alignas(16) float sAs[2][4][32];   // 1,024 B
            alignas(16) float sBs[2][4][32];   // 1,024 B
        } q8_32; // 20,480 B (32x32 K-parallel BPT=4 tile for M<=128)
        struct
        {
            alignas(16) int4 sPR[2][8][16];    // 4,096 B: {p[2r], p[2r+1], r[2r], r[2r+1]}, 0 bank conflicts!
            alignas(16) int4 sW[2][2][8][16];  // 8,192 B: 2 branches simultaneously, 0 bank conflicts!
            alignas(16) float4 sPRS[2][16];    //   512 B
            alignas(8)  uint2 sWS[2][2][16];   //   512 B: 4 packed FP16 weight scales per uint2
            alignas(16) float4 sMix[2][256];   // 8,192 B: holds partial br0+br1 sum across bp_br=0 -> bp_br=2 (saves 8 VGPRs!)
        } hc_up; // 21,504 B == 42 * 512 B (exact 3 CTAs/CU on gfx906, 0B spills!)
        struct
        {
            alignas(16) int4 sPR[2][8][16];      // 4,096 B
            alignas(8)  int2 sW[2][4][8][16];    // 8,192 B: all 4 branches simultaneously (32 cols)
            alignas(16) float4 sPRS[2][16];      //   512 B
            alignas(4)  uint32_t sWS[2][4][16];  //   512 B: 2 packed FP16 scales per uint32
        } hc_up4; // 13,312 B (ShortChunk 32x32 4-branch: zero sMix, 2x tiles, 10 barriers!)
        struct
        {
            alignas(16) float4 sA[2][16][17];
            alignas(16) float4 sB[2][16][17];
        } router; // 17,408 B (native alignas(16) float4 -> ds_read_b128, double-buffered 64x64 BK=16!)
        struct
        {
            float sm[8];
            float ss[8];
            float sv[2][8];
            int se[2][8];
            float wv[4][kDeviceMoEMaxTopK];
            int wi[4][kDeviceMoEMaxTopK];
            float sw[kDeviceMoEMaxTopK];
            int si[kDeviceMoEMaxTopK];
        } topk; // 832 B
        struct
        {
            int cnt[kDeviceMoEMaxExperts];
            int off[kDeviceMoEMaxExperts + 1];
            int tcnt[kDeviceMoEMaxExperts];
            int toff[kDeviceMoEMaxExperts + 1];
            int wave_tok[8];
            int wave_tile[8];
        } scan; // 8,264 B
        struct
        {
#if defined(__GFX9__)
            struct MoESABlock {
                alignas(16) int4 a[kMoETM][2];
                alignas(16) int4 pad; // 33*16B = 528B = 16B mod 128B -> zero bank conflicts on kb=lane&7 staging!
            };
            MoESABlock sA[kMoENumWaves][kMoEGUKB];
#else
            int4 sA[kMoENumWaves][kMoEGUKB][kMoETM][2];
#endif
            float2 sMeta[kMoENumWaves][kMoEGUKB][kMoETM];
            int sIdx[kMoENumWaves][kMoETM];
        } moe; // 21,248 B on gfx906 (KB=8, bank-conflict-free +16B stride), 20,992 B on gfx1100 <= 21,504 B
        struct
        {
            struct MoEDnSABlock {
                alignas(16) int4 a[kMoEDnTM][2];
                alignas(16) int4 pad; // +16B bank-conflict-free stride for KB=5 staging & reads
            };
            MoEDnSABlock sA[kMoEKB];
            float2 sMeta[kMoEKB][kMoEDnTM];
            int sSlot[kMoEDnTM];
            float sW[kMoEDnTM];
            int ti;
        } moe_dn; // 5,076 B (<< 21,504 B; supports TM=24 on C1 and TM=16 on C2!)
        struct
        {
            int eid[kDeviceMoEMaxTopK];
            float rw[kDeviceMoEMaxTopK];
            uint8_t owned[kDeviceMoEMaxTopK];
        } fold; // 144 B
    };
    static_assert(sizeof(PrefillHCFFNShared) <= 21504u, "PrefillHCFFNShared must fit 42*512B = 21,504B (3 CTAs/CU on gfx906)");
    static_assert(sizeof(PrefillHCFFNShared) >= sizeof(prefill_universal::UniversalGemmShared),
                  "PrefillHCFFNShared must overlay UniversalGemmShared");

    // =========================================================================
    // Helper: Portable 32-lane reductions & exact decode-equivalent Q8 packers
    // =========================================================================
    /** @brief Prevent cross-phase CSE of cheap threadIdx.x bit-extractions across grid barriers. */
    __device__ __forceinline__ int freshTid()
    {
        int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__("" : "+v"(t));
#endif
        return t;
    }

    __device__ __forceinline__ float shflXor32(float v, int delta)
    {
        return __shfl_xor(v, delta, 32);
    }

    /** @brief 1-cycle GFX9 ds_swizzle_b32 XOR lane exchange (replaces 24-cycle ds_bpermute!). */
    template <int XorMask>
    __device__ __forceinline__ float fastXorF32(float v)
    {
#if defined(__GFX9__)
        return __uint_as_float(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(__float_as_uint(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    template <int XorMask>
    __device__ __forceinline__ std::int32_t fastXorI32(std::int32_t v)
    {
#if defined(__GFX9__)
        return static_cast<std::int32_t>(__hip_ds_swizzle_N<(XorMask << 10) | 0x1F>(static_cast<unsigned>(v)));
#else
        return __shfl_xor(v, XorMask, 32);
#endif
    }

    /** @brief Canonical 2-insn hardware half Q8 scale (0-ULP bit-identical to q8Scale on GFX9/11!). */
    /** @brief Exhaustively 0-ULP (0 / 2^32 diffs) HC read branch update skipping v_div_scale on the hot path. */
    __device__ __forceinline__ float appendReadBranch0ULP(float sum, float logit, float normalized)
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

    __device__ __forceinline__ float fastCanonicalQ8Scale(float amax)
    {
        return device_q8_activation_contract::publishPositiveFiniteHalfScale(
            device_q8_activation_contract::boundedScale(amax));
    }

    /** @brief 3-insn 0.5-ULP Newton-Raphson reciprocal for positive normal FP16-range scales [6.1e-5, 65504]. */
    __device__ __forceinline__ float exactNormalRcp(float scale)
    {
#if defined(__GFX9__)
        const float r = __builtin_amdgcn_rcpf(scale);
        return fmaf(fmaf(-scale, r, 1.0f), r, r);
#else
        return 1.0f / scale;
#endif
    }

    __device__ __forceinline__ void quantizeFloat4Group8(
        float4 v, std::uint32_t *dst_q8_u32, float *dst_sc,
        std::size_t vec4_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        if ((threadIdx.x & 7u) == 0u)
            dst_sc[blk_off] = scale;
        const std::uint32_t q0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.x, inv_s)));
        const std::uint32_t q1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.y, inv_s)));
        const std::uint32_t q2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.z, inv_s)));
        const std::uint32_t q3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(
            rocm::decode_equivalent::quantizeQ8(v.w, inv_s)));
        dst_q8_u32[vec4_off] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    __device__ __forceinline__ void quantizeFloat4Group8WithSum(
        float4 v, std::uint32_t *dst_q8_u32, float *dst_sc, std::int32_t *dst_sum,
        std::size_t vec4_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        const std::int8_t iq0 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.x, inv_s));
        const std::int8_t iq1 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.y, inv_s));
        const std::int8_t iq2 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.z, inv_s));
        const std::int8_t iq3 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.w, inv_s));
        std::int32_t s4 = static_cast<std::int32_t>(iq0) + static_cast<std::int32_t>(iq1) +
                          static_cast<std::int32_t>(iq2) + static_cast<std::int32_t>(iq3);
        s4 += fastXorI32<4>(s4);
        s4 += fastXorI32<2>(s4);
        s4 += fastXorI32<1>(s4);
        if ((threadIdx.x & 7u) == 0u)
        {
            dst_sc[blk_off] = scale;
            dst_sum[blk_off] = s4;
        }
        const std::uint32_t q0 = static_cast<std::uint8_t>(iq0);
        const std::uint32_t q1 = static_cast<std::uint8_t>(iq1);
        const std::uint32_t q2 = static_cast<std::uint8_t>(iq2);
        const std::uint32_t q3 = static_cast<std::uint8_t>(iq3);
        dst_q8_u32[vec4_off] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    __device__ __forceinline__ void quantizeFloat2Group16WithSum(
        float2 v, std::uint16_t *dst_q8_u16, float *dst_sc, std::int32_t *dst_sum,
        std::size_t vec2_off, std::size_t blk_off)
    {
        float maximum = fmaxf(fabsf(v.x), fabsf(v.y));
        maximum = fmaxf(maximum, fastXorF32<8>(maximum));
        maximum = fmaxf(maximum, fastXorF32<4>(maximum));
        maximum = fmaxf(maximum, fastXorF32<2>(maximum));
        maximum = fmaxf(maximum, fastXorF32<1>(maximum));
        const float scale = fastCanonicalQ8Scale(maximum);
        const float inv_s = exactNormalRcp(scale);
        const std::int8_t iq0 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.x, inv_s));
        const std::int8_t iq1 = static_cast<std::int8_t>(rocm::decode_equivalent::quantizeQ8(v.y, inv_s));
        std::int32_t s2 = static_cast<std::int32_t>(iq0) + static_cast<std::int32_t>(iq1);
        s2 += fastXorI32<8>(s2);
        s2 += fastXorI32<4>(s2);
        s2 += fastXorI32<2>(s2);
        s2 += fastXorI32<1>(s2);
        if ((threadIdx.x & 15u) == 0u)
        {
            dst_sc[blk_off] = scale;
            dst_sum[blk_off] = s2;
        }
        const std::uint16_t q0 = static_cast<std::uint8_t>(iq0);
        const std::uint16_t q1 = static_cast<std::uint8_t>(iq1);
        dst_q8_u16[vec2_off] = static_cast<std::uint16_t>(q0 | (q1 << 8));
    }

    __device__ __forceinline__ void quantizeSubgroup32(
        float val, int8_t *dst_q8, float *dst_sc, std::int32_t *dst_sum,
        std::size_t elem_off, std::size_t blk_off)
    {
        float amax = fabsf(val);
        amax = fmaxf(amax, fastXorF32<16>(amax));
        amax = fmaxf(amax, fastXorF32<8>(amax));
        amax = fmaxf(amax, fastXorF32<4>(amax));
        amax = fmaxf(amax, fastXorF32<2>(amax));
        amax = fmaxf(amax, fastXorF32<1>(amax));
        const float sc = fastCanonicalQ8Scale(amax);
        const float inv = exactNormalRcp(sc);
        const int8_t q = static_cast<int8_t>(rocm::decode_equivalent::quantizeQ8(val, inv));
        dst_q8[elem_off] = q;
        if (dst_sum)
        {
            std::int32_t s = static_cast<std::int32_t>(q);
            s += fastXorI32<16>(s);
            s += fastXorI32<8>(s);
            s += fastXorI32<4>(s);
            s += fastXorI32<2>(s);
            s += fastXorI32<1>(s);
            if ((threadIdx.x & 31u) == 0u)
                dst_sum[blk_off] = s;
        }
        if ((threadIdx.x & 31u) == 0u)
            dst_sc[blk_off] = sc;
    }

    // =========================================================================
    // Persistent Q8_0 64x64 GEMM (Double-Buffered BPT=2, 19,456 B LDS -> 3 CTAs/CU = 180 CTAs)
    // =========================================================================
    __device__ __forceinline__ void phaseQ8Gemm64x64(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        constexpr int BM = 64, BN = 64, BPT = 2;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
            const int mn = __builtin_amdgcn_readfirstlane(local / SK);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int b0 = __builtin_amdgcn_readfirstlane((bpr * sk_id) / SK);
            const int b1 = __builtin_amdgcn_readfirstlane((bpr * (sk_id + 1)) / SK);
            if (b0 >= b1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            uint4 v0, v1;
            uint32_t sc;
            const auto *ab_s = readfirstlanePtr(A);
            const auto *as_s = readfirstlanePtr(As);
            const auto *wb_s = readfirstlanePtr(W.payload);
            const auto *ws_s = readfirstlanePtr(W.scales);
            const std::uint32_t uBpr_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(bpr));
            const std::uint32_t uN_q8 = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
            auto issue = [&](int blk) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blk + 1 < b1);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    const int gb = blk + bp_st;
                    const int gm = m0 + idx64;
                    if (kFull && mFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(ab_s, off);
                        v1 = loadSAddrU4(ab_s, off + 16u);
                        sc = loadSAddrU32(as_s, lin * 4u);
                    }
                    else if (gb < b1 && gm < M)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * uBpr_q8 + static_cast<std::uint32_t>(gb);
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
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int gb = blk + bp_st;
                    const int gn = n0 + idx64;
                    if (kFull && nFull)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wb_s, off);
                        v1 = loadSAddrU4(wb_s, off + 16u);
                        sc = loadSAddrU16(ws_s, lin * 2u);
                    }
                    else if (gb < b1 && gn < N)
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * uN_q8 + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        v0 = loadSAddrU4(wb_s, off);
                        v1 = loadSAddrU4(wb_s, off + 16u);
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
                auto *sB32 = reinterpret_cast<int32_t (*)[16][68]>(smem.q8.sB);
                auto *sAsF = reinterpret_cast<float (*)[2][80]>(smem.q8.sAs);
                auto *sBsF = reinterpret_cast<float (*)[2][64]>(smem.q8.sBs);
                if (t < 128)
                {
                    const int bp_st = t & 1;
                    const int idx64 = t >> 1;
                    auto *sA32 = reinterpret_cast<int32_t (*)[68]>(bp_st ? smem.q8.sA[buf].b1 : smem.q8.sA[buf].b0);
                    sA32[0][idx64] = static_cast<int32_t>(v0.x);
                    sA32[1][idx64] = static_cast<int32_t>(v0.y);
                    sA32[2][idx64] = static_cast<int32_t>(v0.z);
                    sA32[3][idx64] = static_cast<int32_t>(v0.w);
                    sA32[4][idx64] = static_cast<int32_t>(v1.x);
                    sA32[5][idx64] = static_cast<int32_t>(v1.y);
                    sA32[6][idx64] = static_cast<int32_t>(v1.z);
                    sA32[7][idx64] = static_cast<int32_t>(v1.w);
                    sAsF[buf][bp_st][idx64] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp_st = lw >> 6;
                    const int idx64 = lw & 63;
                    const int kg_st = bp_st * 8;
                    sB32[buf][kg_st + 0][idx64] = static_cast<int32_t>(v0.x);
                    sB32[buf][kg_st + 1][idx64] = static_cast<int32_t>(v0.y);
                    sB32[buf][kg_st + 2][idx64] = static_cast<int32_t>(v0.z);
                    sB32[buf][kg_st + 3][idx64] = static_cast<int32_t>(v0.w);
                    sB32[buf][kg_st + 4][idx64] = static_cast<int32_t>(v1.x);
                    sB32[buf][kg_st + 5][idx64] = static_cast<int32_t>(v1.y);
                    sB32[buf][kg_st + 6][idx64] = static_cast<int32_t>(v1.z);
                    sB32[buf][kg_st + 7][idx64] = static_cast<int32_t>(v1.w);
                    sBsF[buf][bp_st][idx64] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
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
                const int mr4 = tc & 15;
                const int nc4 = tc >> 4;
                auto doSlot = [&](int s) __attribute__((always_inline)) {
                    if (blk + s >= b1) return;
                    int32_t d[4][4];
                    const int4 (*sAsel)[17] = (s == 0) ? smem.q8.sA[cur].b0 : smem.q8.sA[cur].b1;
                    int4 av_cur = sAsel[0][mr4];
                    int4 bv_cur = smem.q8.sB[cur][s * 8 + 0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int g = 0; g < 8; ++g)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (g < 7)
                        {
                            av_nxt = sAsel[g + 1][mr4];
                            bv_nxt = smem.q8.sB[cur][s * 8 + g + 1][nc4];
                        }
                        else
                        {
                            // Overlap scale LDS fetch with the final 16 v_dot4 instructions.
                            as4 = smem.q8.sAs[cur][s][mr4];
                            bs4 = smem.q8.sBs[cur][s][nc4];
                        }
                        const int32_t a4[4] = {av_cur.x, av_cur.y, av_cur.z, av_cur.w};
                        const int32_t b4[4] = {bv_cur.x, bv_cur.y, bv_cur.z, bv_cur.w};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            #pragma unroll
                            for (int j = 0; j < 4; ++j)
                                d[i][j] = (g == 0)
                                    ? rocm_integer_contract::signedDot4(a4[i], b4[j], 0)
                                    : rocm_integer_contract::signedDot4(a4[i], b4[j], d[i][j]);
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                };
                doSlot(0);
                doSlot(1);
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }
            const int te = freshTid();
            const int mr_loc = (te & 15) * 4;
            const int nc_loc = (te >> 4) * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr_loc + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc_loc;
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

    /**
     * @brief Persistent 32x64 K-parallel (BPT=2) Q8_0 GEMM for short chunks (M <= 128).
     *
     * @brief Persistent 32x32 K-parallel (BPT=4) Q8_0 GEMM for short chunks (M <= 128).
     *
     * Four quarter-CTAs accumulate 4 consecutive K-blocks in parallel with full 4x4
     * outer-product intensity and 100% 256-thread load utilization, preserving
     * deterministic fixed arithmetic order `(acc + r1) + (r2 + r3)`.
     */
    __device__ __forceinline__ void phaseQ8Gemm32x32K4(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        constexpr int BM = 32, BN = 32, BPT = 4;
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 5);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < tile_end; tile += static_cast<int>(gridDim.x))
        {
            if (tile < tile_begin) continue;
            const int local = __builtin_amdgcn_readfirstlane(tile - tile_begin);
            const int sk_id = __builtin_amdgcn_readfirstlane(local % SK);
            const int mn = __builtin_amdgcn_readfirstlane(local / SK);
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
            uint32_t sc = 0u;
            auto issue = [&](int blkBase) __attribute__((always_inline)) {
                const int t = freshTid();
                const bool kFull = (blkBase + 3 < b1);
                if (t < 128)
                {
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    const int gb = blkBase + bp;
                    const int gm = m0 + idx32;
                    if ((kFull || gb < b1) && (mFull || gm < M))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(gb);
                        const std::uint32_t off = lin * 32u;
                        const auto *ab = readfirstlanePtr(A);
                        v0 = loadSAddrU4(ab, off);
                        v1 = loadSAddrU4(ab, off + 16u);
                        sc = loadSAddrU32(readfirstlanePtr(As), lin * 4u);
                    }
                    else
                    {
                        v0 = make_uint4(0u, 0u, 0u, 0u); v1 = make_uint4(0u, 0u, 0u, 0u); sc = 0u;
                    }
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    const int gb = blkBase + bp;
                    const int gn = n0 + idx32;
                    if ((kFull || gb < b1) && (nFull || gn < N))
                    {
                        const std::uint32_t lin = static_cast<std::uint32_t>(gb) * static_cast<std::uint32_t>(N) + static_cast<std::uint32_t>(gn);
                        const std::uint32_t off = lin * 32u;
                        const auto *wb = readfirstlanePtr(W.payload);
                        v0 = loadSAddrU4(wb, off);
                        v1 = loadSAddrU4(wb, off + 16u);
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
                    const int bp = t & 3;
                    const int idx32 = t >> 2;
                    auto *sA32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sA[buf][bp]);
                    sA32[0][idx32] = static_cast<int32_t>(v0.x);
                    sA32[1][idx32] = static_cast<int32_t>(v0.y);
                    sA32[2][idx32] = static_cast<int32_t>(v0.z);
                    sA32[3][idx32] = static_cast<int32_t>(v0.w);
                    sA32[4][idx32] = static_cast<int32_t>(v1.x);
                    sA32[5][idx32] = static_cast<int32_t>(v1.y);
                    sA32[6][idx32] = static_cast<int32_t>(v1.z);
                    sA32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sAs[buf][bp][idx32] = __uint_as_float(sc);
                }
                else
                {
                    const int lw = t - 128;
                    const int bp = lw >> 5;
                    const int idx32 = lw & 31;
                    auto *sB32 = reinterpret_cast<int32_t (*)[36]>(smem.q8_32.sB[buf][bp]);
                    sB32[0][idx32] = static_cast<int32_t>(v0.x);
                    sB32[1][idx32] = static_cast<int32_t>(v0.y);
                    sB32[2][idx32] = static_cast<int32_t>(v0.z);
                    sB32[3][idx32] = static_cast<int32_t>(v0.w);
                    sB32[4][idx32] = static_cast<int32_t>(v1.x);
                    sB32[5][idx32] = static_cast<int32_t>(v1.y);
                    sB32[6][idx32] = static_cast<int32_t>(v1.z);
                    sB32[7][idx32] = static_cast<int32_t>(v1.w);
                    smem.q8_32.sBs[buf][bp][idx32] = __half2float(__ushort_as_half(static_cast<uint16_t>(sc)));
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
                const int ks = tc >> 6;
                const int mr4 = tc & 7;
                const int nc4 = (tc >> 3) & 7;
                if (blk + ks < b1)
                {
                    int32_t d[4][4];
                    int4 av_cur = smem.q8_32.sA[cur][ks][0][mr4];
                    int4 bv_cur = smem.q8_32.sB[cur][ks][0][nc4];
                    float4 as4{}, bs4{};
                    #pragma unroll
                    for (int kg = 0; kg < 8; ++kg)
                    {
                        int4 av_nxt{}, bv_nxt{};
                        if (kg < 7)
                        {
                            av_nxt = smem.q8_32.sA[cur][ks][kg + 1][mr4];
                            bv_nxt = smem.q8_32.sB[cur][ks][kg + 1][nc4];
                        }
                        else
                        {
                            as4 = reinterpret_cast<const float4 *>(smem.q8_32.sAs[cur][ks])[mr4];
                            bs4 = reinterpret_cast<const float4 *>(smem.q8_32.sBs[cur][ks])[nc4];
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
                        av_cur = av_nxt;
                        bv_cur = bv_nxt;
                    }
                    const float af[4] = {as4.x, as4.y, as4.z, as4.w};
                    const float bf[4] = {bs4.x, bs4.y, bs4.z, bs4.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i] * bf[j], static_cast<float>(d[i][j]), acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            __syncthreads();
            auto *sRed = reinterpret_cast<float (*)[32][32]>(&smem.q8_32);
            const int te = freshTid();
            const int ks_out = te >> 6;
            const int mr_loc = (te & 7) * 4;
            const int nc_loc = ((te >> 3) & 7) * 4;
            if (ks_out > 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    *reinterpret_cast<float4 *>(&sRed[ks_out - 1][mr_loc + i][nc_loc]) =
                        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
            __syncthreads();
            if (ks_out == 0)
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int gm = m0 + mr_loc + i;
                    if (mFull || gm < M)
                    {
                        const float4 r1 = *reinterpret_cast<const float4 *>(&sRed[0][mr_loc + i][nc_loc]);
                        const float4 r2 = *reinterpret_cast<const float4 *>(&sRed[1][mr_loc + i][nc_loc]);
                        const float4 r3 = *reinterpret_cast<const float4 *>(&sRed[2][mr_loc + i][nc_loc]);
                        const float o0 = (acc[i][0] + r1.x) + (r2.x + r3.x);
                        const float o1 = (acc[i][1] + r1.y) + (r2.y + r3.y);
                        const float o2 = (acc[i][2] + r1.z) + (r2.z + r3.z);
                        const float o3 = (acc[i][3] + r1.w) + (r2.w + r3.w);
                        const int gn = n0 + nc_loc;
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

    template <bool ShortChunk>
    __device__ __forceinline__ void phaseQ8GemmDispatch(
        PrefillHCFFNShared &smem,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK,
        int tile_begin, int tile_end,
        int total_m_stride)
    {
        if constexpr (ShortChunk)
            phaseQ8Gemm32x32K4(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride);
        else
            phaseQ8Gemm64x64(smem, A, As, W, C, M, N, K, SK, tile_begin, tile_end, total_m_stride);
    }

    /** @brief Persistent all-19-codebook LDS-tiled general GEMM (64x64 M>128 / 32x32 M<=128, 0B spills). */
    __device__ __forceinline__ void phaseGeneralGemm(
        PrefillHCFFNShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK, int total_m_stride,
        int tile_begin = 0)
    {
        prefill_universal::phaseUniversalDenseGemm64x64<false>(
            &smem, decoder, A, As, W, C, nullptr, M, N, K, SK, total_m_stride, tile_begin);
    }

    template <bool GeneralCodebooks, bool ShortChunk>
    __device__ __forceinline__ void phaseDenseGemm(
        PrefillHCFFNShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        const int8_t *__restrict__ A,
        const float *__restrict__ As,
        const DeviceNativeQuantisedMatrixDesc &W,
        float *__restrict__ C,
        int M, int N, int K, int SK, int total_m_stride,
        int tile_begin = 0)
    {
        if constexpr (GeneralCodebooks)
        {
            if (W.codebook_id != 19)
            {
                phaseGeneralGemm(smem, decoder, A, As, W, C, M, N, K, SK, total_m_stride, tile_begin);
                return;
            }
        }
        const int totalTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(M) * q8NTiles<ShortChunk>(N) * SK);
        phaseQ8GemmDispatch<ShortChunk>(
            smem, A, As, W, C, M, N, K, SK, tile_begin, tile_begin + totalTiles, total_m_stride);
    }

    // =========================================================================
    // Phase 1: Fused HC_Attn_Write + HC_FFN_BranchRMSNorm + SingleQ8 + Injection
    // =========================================================================
    template <bool ShortChunk, bool SkipNormStore>
    __device__ __forceinline__ void phase1HCWriteNormQ8Inj(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int8_t *__restrict__ norm_q8,
        float *__restrict__ norm_scales,
        float *__restrict__ inj_partials,
        float *__restrict__ inv_rms_out,
        bool skip_norm_fp32_store)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const unsigned lane = static_cast<unsigned>(freshTid());
        const int H = __builtin_amdgcn_readfirstlane(inv.hidden);
        const unsigned uH = static_cast<unsigned>(H);
        const unsigned vh = uH >> 2;
        const std::size_t k4 = static_cast<std::size_t>(4u) * uH;
        const std::size_t vh4 = k4 >> 2;
        const bool do_inj_fp32 = (inv.hc_injection.encoding == WeightEncoding::FP32 && inv.hc_injection_out != nullptr);
        const float *w_inj = do_inj_fp32 ? static_cast<const float *>(inv.hc_injection.floating_weights) : nullptr;
        const int total_tasks = live_rows * 4;
        const bool fast_2row = (H <= 3072 && (H % 64) == 0 && live_rows >= 2);
        const bool fast_reg = (H <= 3072 && (H % 64) == 0);

#if defined(__GFX9__)
        if constexpr (SkipNormStore)
        {
            if (H == 2560 && live_rows >= 2)
            {
                // 2-wave-per-row (128 threads/row x 2 rows/CTA, same branch):
                //   Exact 5 float4s/thread (zero idle lanes vs k=2 half-block waste), hoisted
                //   has_previous_write (zero serialized vmcnt(0) stalls!), PreW w_inj overlap
                //   before quantize, 1-cycle ds_swizzle inj reduction, double-buffered LDS (3 barriers),
                //   0-ULP WaveOwnsBothRoots inv_rms & norm_q8, 0B spills!
                const unsigned half = lane >> 7;
                const unsigned l128 = lane & 127u;
                const int row_pairs = (live_rows + 1) >> 1;
                const int pair_tasks = row_pairs * 4;
                const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
                constexpr bool kUseNtRes = !ShortChunk;
                const bool has_prev = __builtin_amdgcn_readfirstlane(inv.has_previous_write ? 1 : 0) != 0;

                int iter = 0;
                #pragma unroll 1
                for (int ptask = static_cast<int>(blockIdx.x); ptask < pair_tasks; ptask += static_cast<int>(gridDim.x), ++iter)
                {
                    const int db = iter & 1;
                    const unsigned branch = static_cast<unsigned>(ptask & 3);
                    const int row = (ptask >> 2) * 2 + static_cast<int>(half);
                    const bool valid = (row < live_rows);
                    const int t0 = row * 4 + static_cast<int>(branch);
                    const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                    float4 c[5];
                    float p_even = 0.0f, p_odd = 0.0f;
                    if (valid)
                    {
                        const auto *res0 = reinterpret_cast<const float4 *>(
                            (has_prev ? inv.prev_write_residual : inv.trunk_out) + b0);
                        if (has_prev)
                        {
                            const float g0 = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0]);
                            const float4 *__restrict__ blk0 = reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH);
                            f32x4 *__restrict__ out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                            // Burst-issue all 5 res[] loads into c[0..4] (zero extra VGPRs) before any out0 store
                            // to eliminate 5x serialized vmcnt(0) HBM stalls; k=0..4 addresses are pairwise disjoint.
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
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
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
                            {
                                const unsigned idx = k * 128u + l128;
                                const float4 bv = blk0[idx];
                                float4 v0 = c[k];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv.w));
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
                        else
                        {
                            #pragma unroll
                            for (unsigned k = 0u; k < 5u; ++k)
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
                    // Exact 0-ULP WaveOwnsBothRoots: left = p_even(l<64)+p_odd(l<64), right = p_even(l>=64)+p_odd(l>=64).
                    smem.norm.sums2w[db][half][l128] = __fadd_rn(p_even, p_odd);
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    if (l128 < 64u && valid)
                    {
                        float sum = __fadd_rn(smem.norm.sums2w[db][half][l128], smem.norm.sums2w[db][half][l128 + 64u]);
                        #pragma unroll
                        for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                        {
                            const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                            if (l128 < stride) sum = __fadd_rn(sum, partner);
                        }
                        if (l128 == 0u) smem.norm.sums2w[db][half][0] = sum;
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                    const float ir = valid
                        ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums2w[db][half][0], H, inv.hc_eps)
                        : 0.0f;
                    if (valid && l128 == 0u) inv_rms_out[t0] = ir;

                    float ae0 = 0.0f, ae1 = 0.0f, ae2 = 0.0f, ae3 = 0.0f;
                    float ao0 = 0.0f, ao1 = 0.0f, ao2 = 0.0f, ao3 = 0.0f;
                    if (valid)
                    {
                        const float4 *__restrict__ gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
                        std::uint32_t *__restrict__ code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + b0);
                        float *__restrict__ sc0 = norm_scales + (b0 >> 5);
                        const float4 *__restrict__ w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;
                        #pragma unroll
                        for (unsigned k = 0u; k < 5u; ++k)
                        {
                            const unsigned idx = k * 128u + l128;
                            const float4 g = gain4[idx];
                            const float4 q0 = c[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir, g.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir, g.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir, g.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir, g.w));
                            quantizeFloat4Group8(n0, code0 + k * 128u, sc0 + k * 16u, l128, l128 >> 3);
                            if (do_inj_fp32)
                            {
                                const float4 w0 = (w_b + 0u * vh4)[idx];
                                const float4 w1 = (w_b + 1u * vh4)[idx];
                                const float4 w2 = (w_b + 2u * vh4)[idx];
                                const float4 w3 = (w_b + 3u * vh4)[idx];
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
                return;
            }
        }
#endif

        if (fast_2row)
        {
            // 2-row-per-CTA register-cached (c0[3] + c1[3] -> ZERO sV LDS traffic!) + parallel Wave0+Wave1
            // 0-ULP squareSum + CACHED norm_q8 writes (keeps norm_q8 hot in L2 for Phase 2a HC_Down!).
            const int row_pairs = (live_rows + 1) >> 1;
            const int pair_tasks = row_pairs * 4;
            const auto *w_inj4 = reinterpret_cast<const float4 *>(w_inj);
            constexpr bool kUseNtRes = !ShortChunk;
            #pragma unroll 1
            for (int ptask = static_cast<int>(blockIdx.x); ptask < pair_tasks; ptask += static_cast<int>(gridDim.x))
            {
                const unsigned branch = static_cast<unsigned>(ptask & 3);
                const int r0 = (ptask >> 2) * 2;
                const bool has_r1 = (r0 + 1 < live_rows);
                const int t0 = r0 * 4 + static_cast<int>(branch);
                const std::size_t b0 = static_cast<std::size_t>(t0) * uH;

                float4 c0[3], c1[3];
                float p0 = 0.0f, p1 = 0.0f;
                {
                    const float g0 = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0]) : 0.0f;
                    const float g1 = (has_r1 && inv.has_previous_write)
                        ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[t0 + 4]) : 0.0f;
                    const auto *res0 = reinterpret_cast<const float4 *>(
                        (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + b0);
                    const auto *res1 = res0 + vh4;
                    const auto *blk0 = inv.has_previous_write
                        ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(r0) * uH) : nullptr;
                    const auto *blk1 = blk0 ? (blk0 + vh) : nullptr;
                    auto *out0 = reinterpret_cast<f32x4 *>(inv.trunk_out + b0);
                    auto *out1 = out0 + vh4;
                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            float4 v0;
                            if constexpr (kUseNtRes)
                            {
                                const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res0 + koff) + lane);
                                v0 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                            }
                            else
                            {
                                v0 = (res0 + koff)[lane];
                            }
                            if (inv.has_previous_write)
                            {
                                const float4 bv = (blk0 + koff)[lane];
                                v0 = make_float4(
                                    qwen4exp::branch_norm_native::residualValue(v0.x, g0, bv.x),
                                    qwen4exp::branch_norm_native::residualValue(v0.y, g0, bv.y),
                                    qwen4exp::branch_norm_native::residualValue(v0.z, g0, bv.z),
                                    qwen4exp::branch_norm_native::residualValue(v0.w, g0, bv.w));
                                __builtin_nontemporal_store(f32x4{v0.x, v0.y, v0.z, v0.w}, (out0 + koff) + lane);
                            }
                            c0[k] = v0;
                            p0 = fmaf(v0.x, v0.x, p0);
                            p0 = fmaf(v0.y, v0.y, p0);
                            p0 = fmaf(v0.z, v0.z, p0);
                            p0 = fmaf(v0.w, v0.w, p0);

                            if (has_r1)
                            {
                                float4 v1;
                                if constexpr (kUseNtRes)
                                {
                                    const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(res1 + koff) + lane);
                                    v1 = make_float4(rv[0], rv[1], rv[2], rv[3]);
                                }
                                else
                                {
                                    v1 = (res1 + koff)[lane];
                                }
                                if (inv.has_previous_write)
                                {
                                    const float4 bv = (blk1 + koff)[lane];
                                    v1 = make_float4(
                                        qwen4exp::branch_norm_native::residualValue(v1.x, g1, bv.x),
                                        qwen4exp::branch_norm_native::residualValue(v1.y, g1, bv.y),
                                        qwen4exp::branch_norm_native::residualValue(v1.z, g1, bv.z),
                                        qwen4exp::branch_norm_native::residualValue(v1.w, g1, bv.w));
                                    __builtin_nontemporal_store(f32x4{v1.x, v1.y, v1.z, v1.w}, (out1 + koff) + lane);
                                }
                                c1[k] = v1;
                                p1 = fmaf(v1.x, v1.x, p1);
                                p1 = fmaf(v1.y, v1.y, p1);
                                p1 = fmaf(v1.z, v1.z, p1);
                                p1 = fmaf(v1.w, v1.w, p1);
                            }
                        }
                    }
                }
                // Parallel 0-ULP WaveOwnsBothRoots reduction for BOTH rows in 2 LDS-only barriers (zero vmcnt drain!)
                smem.norm.sums0[lane] = p0;
                smem.norm.sums1[lane] = p1;
#if defined(__GFX9__)
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                if (lane < 64u)
                {
                    const float left = __fadd_rn(smem.norm.sums0[lane], smem.norm.sums0[lane + 128u]);
                    const float right = __fadd_rn(smem.norm.sums0[lane + 64u], smem.norm.sums0[lane + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (lane < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (lane == 0u) smem.norm.sums0[0] = sum;
                }
                else if (lane < 128u && has_r1)
                {
                    const unsigned l = lane - 64u;
                    const float left = __fadd_rn(smem.norm.sums1[l], smem.norm.sums1[l + 128u]);
                    const float right = __fadd_rn(smem.norm.sums1[l + 64u], smem.norm.sums1[l + 192u]);
                    float sum = __fadd_rn(left, right);
                    #pragma unroll
                    for (unsigned stride = 32u; stride > 0u; stride >>= 1)
                    {
                        const float partner = __shfl_down(sum, static_cast<int>(stride), 64);
                        if (l < stride) sum = __fadd_rn(sum, partner);
                    }
                    if (l == 0u) smem.norm.sums1[0] = sum;
                }
                __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums0[0], H, inv.hc_eps);
                const float ir1 = has_r1
                    ? qwen4exp::branch_norm_native::normalizationInverse(smem.norm.sums1[0], H, inv.hc_eps)
                    : 0.0f;
#else
                const float sq0 = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    p0, smem.norm.sums0, lane, true);
                const float ir0 = qwen4exp::branch_norm_native::normalizationInverse(sq0, H, inv.hc_eps);
                float ir1 = 0.0f;
                if (has_r1)
                {
                    const float sq1 = qwen4exp::branch_norm_native::squareSum<
                        qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                        p1, smem.norm.sums1, lane, true);
                    ir1 = qwen4exp::branch_norm_native::normalizationInverse(sq1, H, inv.hc_eps);
                }
                __syncthreads();
#endif
                if (lane == 0u)
                {
                    inv_rms_out[t0] = ir0;
                    if (has_r1) inv_rms_out[t0 + 4] = ir1;
                }

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                {
                    const auto *gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
                    auto *code0 = reinterpret_cast<std::uint32_t *>(norm_q8 + b0);
                    auto *code1 = code0 + vh4;
                    float *sc0 = norm_scales + (b0 >> 5);
                    float *sc1 = sc0 + (vh4 >> 3);
                    const auto *w_b = w_inj4 + static_cast<std::size_t>(branch) * vh;

                    #pragma unroll
                    for (unsigned k = 0u; k < 3u; ++k)
                    {
                        const unsigned koff = k * kThreads;
                        if (lane + koff < vh)
                        {
                            const float4 g = (gain4 + koff)[lane];
                            const float4 q0 = c0[k];
                            const float4 n0 = make_float4(
                                qwen4exp::branch_norm_native::normalizedElement(q0.x, ir0, g.x),
                                qwen4exp::branch_norm_native::normalizedElement(q0.y, ir0, g.y),
                                qwen4exp::branch_norm_native::normalizedElement(q0.z, ir0, g.z),
                                qwen4exp::branch_norm_native::normalizedElement(q0.w, ir0, g.w));
                            if constexpr (!SkipNormStore)
                            {
                                if (!skip_norm_fp32_store)
                                    __builtin_nontemporal_store(f32x4{n0.x, n0.y, n0.z, n0.w},
                                        (reinterpret_cast<f32x4 *>(inv.hc_normalized_out + b0) + koff) + lane);
                            }
                            quantizeFloat4Group8(n0, code0 + koff, sc0 + (koff >> 3), lane, lane >> 3);

                            float4 n1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            if (has_r1)
                            {
                                const float4 q1 = c1[k];
                                n1 = make_float4(
                                    qwen4exp::branch_norm_native::normalizedElement(q1.x, ir1, g.x),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.y, ir1, g.y),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.z, ir1, g.z),
                                    qwen4exp::branch_norm_native::normalizedElement(q1.w, ir1, g.w));
                                if constexpr (!SkipNormStore)
                                {
                                    if (!skip_norm_fp32_store)
                                        __builtin_nontemporal_store(f32x4{n1.x, n1.y, n1.z, n1.w},
                                            (reinterpret_cast<f32x4 *>(inv.hc_normalized_out + b0) + vh4 + koff) + lane);
                                }
                                quantizeFloat4Group8(n1, code1 + koff, sc1 + (koff >> 3), lane, lane >> 3);
                            }
                            if (do_inj_fp32)
                            {
                                const auto *wk = w_b + koff;
                                const float4 w0 = (wk + 0u * vh4)[lane];
                                const float4 w1 = (wk + 1u * vh4)[lane];
                                const float4 w2 = (wk + 2u * vh4)[lane];
                                const float4 w3 = (wk + 3u * vh4)[lane];
                                a0 = fmaf(n0.x, w0.x, fmaf(n0.y, w0.y, fmaf(n0.z, w0.z, fmaf(n0.w, w0.w, a0))));
                                a1 = fmaf(n0.x, w1.x, fmaf(n0.y, w1.y, fmaf(n0.z, w1.z, fmaf(n0.w, w1.w, a1))));
                                a2 = fmaf(n0.x, w2.x, fmaf(n0.y, w2.y, fmaf(n0.z, w2.z, fmaf(n0.w, w2.w, a2))));
                                a3 = fmaf(n0.x, w3.x, fmaf(n0.y, w3.y, fmaf(n0.z, w3.z, fmaf(n0.w, w3.w, a3))));
                                if (has_r1)
                                {
                                    d0 = fmaf(n1.x, w0.x, fmaf(n1.y, w0.y, fmaf(n1.z, w0.z, fmaf(n1.w, w0.w, d0))));
                                    d1 = fmaf(n1.x, w1.x, fmaf(n1.y, w1.y, fmaf(n1.z, w1.z, fmaf(n1.w, w1.w, d1))));
                                    d2 = fmaf(n1.x, w2.x, fmaf(n1.y, w2.y, fmaf(n1.z, w2.z, fmaf(n1.w, w2.w, d2))));
                                    d3 = fmaf(n1.x, w3.x, fmaf(n1.y, w3.y, fmaf(n1.z, w3.z, fmaf(n1.w, w3.w, d3))));
                                }
                            }
                        }
                    }
                }
                if (do_inj_fp32)
                {
                    const unsigned elane = static_cast<unsigned>(freshTid());
                    const unsigned sg = elane >> 5;
                    auto redSg = [&](float v, int j) __attribute__((always_inline)) {
                        v += shflXor32(v, 16); v += shflXor32(v, 8);
                        v += shflXor32(v, 4);  v += shflXor32(v, 2); v += shflXor32(v, 1);
                        if ((elane & 31u) == 0u) smem.norm.inj[j][sg] = v;
                    };
                    redSg(a0, 0); redSg(a1, 1); redSg(a2, 2); redSg(a3, 3);
                    if (has_r1) { redSg(d0, 4); redSg(d1, 5); redSg(d2, 6); redSg(d3, 7); }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                    if (elane < (has_r1 ? 8u : 4u))
                    {
                        float t = 0.0f;
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) t += smem.norm.inj[elane][s];
                        const int dst_t = (elane < 4u) ? t0 : (t0 + 4);
                        inj_partials[static_cast<std::size_t>(dst_t) * 4u + (elane & 3u)] = t;
                    }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
                else
                {
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
                    __syncthreads();
#endif
                }
            }
            return;
        }

        #pragma unroll 1
        for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x))
        {
            const int row = task >> 2;
            const unsigned branch = static_cast<unsigned>(task & 3);
            const std::size_t base = static_cast<std::size_t>(task) * uH;
            const float gate = inv.has_previous_write
                ? qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[task])
                : 0.0f;

            if (fast_reg)
            {
                const auto *res4 = reinterpret_cast<const float4 *>(
                    (inv.has_previous_write ? inv.prev_write_residual : inv.trunk_out) + base);
                const auto *blk4 = inv.has_previous_write
                    ? reinterpret_cast<const float4 *>(inv.prev_write_block + static_cast<std::size_t>(row) * uH)
                    : nullptr;
                auto *out4 = reinterpret_cast<float4 *>(inv.trunk_out + base);

                float4 cache[3];
                float partial = 0.0f;
                #pragma unroll
                for (unsigned k = 0u; k < 3u; ++k)
                {
                    const unsigned i = lane + k * kThreads;
                    if (i < vh)
                    {
                        float4 v;
                        if (live_rows > 128)
                        {
                            const f32x4 rv = __builtin_nontemporal_load(reinterpret_cast<const f32x4 *>(&res4[i]));
                            v = make_float4(rv[0], rv[1], rv[2], rv[3]);
                        }
                        else
                        {
                            v = res4[i];
                        }
                        if (inv.has_previous_write)
                        {
                            const float4 bv = blk4[i];
                            v = make_float4(
                                qwen4exp::branch_norm_native::residualValue(v.x, gate, bv.x),
                                qwen4exp::branch_norm_native::residualValue(v.y, gate, bv.y),
                                qwen4exp::branch_norm_native::residualValue(v.z, gate, bv.z),
                                qwen4exp::branch_norm_native::residualValue(v.w, gate, bv.w));
                            __builtin_nontemporal_store(f32x4{v.x, v.y, v.z, v.w}, reinterpret_cast<f32x4 *>(&out4[i]));
                        }
                        cache[k] = v;
                        partial = fmaf(v.x, v.x, partial);
                        partial = fmaf(v.y, v.y, partial);
                        partial = fmaf(v.z, v.z, partial);
                        partial = fmaf(v.w, v.w, partial);
                    }
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum<
                    qwen4exp::branch_norm_native::SquareSumPublication::WaveOwnsBothRoots>(
                    partial, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;

                const auto *gain4 = reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH);
                auto *norm4 = reinterpret_cast<float4 *>(inv.hc_normalized_out + base);
                auto *code4 = reinterpret_cast<std::uint32_t *>(norm_q8 + base);
                float *sc_out = norm_scales + base / 32u;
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
                        if (!skip_norm_fp32_store)
                            __builtin_nontemporal_store(f32x4{nv.x, nv.y, nv.z, nv.w}, reinterpret_cast<f32x4 *>(&norm4[i]));
                        quantizeFloat4Group8(nv, code4, sc_out, i, i >> 3);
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
            else
            {
                const float *blk_row = inv.has_previous_write
                    ? (inv.prev_write_block + static_cast<std::size_t>(row) * uH) : nullptr;
                float sum_sq = 0.0f;
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    float v = inv.has_previous_write
                        ? qwen4exp::branch_norm_native::residualValue(inv.prev_write_residual[base + c], gate, blk_row[c])
                        : inv.trunk_out[base + c];
                    if (inv.has_previous_write) inv.trunk_out[base + c] = v;
                    sum_sq = fmaf(v, v, sum_sq);
                }
                const float total_sq = qwen4exp::branch_norm_native::squareSum(sum_sq, smem.norm.sums0, lane, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total_sq, H, inv.hc_eps);
                if (lane == 0u) inv_rms_out[task] = inv_rms;
                const float *gain_b = inv.hc_norm_gain + static_cast<std::size_t>(branch) * uH;
                float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
                for (unsigned c = lane; c < uH; c += kThreads)
                {
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(inv.trunk_out[base + c], inv_rms, gain_b[c]);
                    if (!skip_norm_fp32_store) inv.hc_normalized_out[base + c] = nv;
                    quantizeSubgroup32(nv, norm_q8, norm_scales, nullptr, base + c, (base + c) >> 5);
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

    template <bool GeneralCodebooks>
    __device__ __forceinline__ void phase1bInjectExport(
        const PrefillHCFFNInvocation &inv,
        rocm_q8_residual::NativeDecoder &decoder,
        const float *__restrict__ inj_partials,
        const int8_t *__restrict__ norm_q8,
        const float *__restrict__ norm_scales,
        int live_rows)
    {
        if (!inv.hc_injection_out || inv.hc_injection.encoding == WeightEncoding::Absent)
            return;
        const int tid = freshTid();
        if (inv.hc_injection.encoding == WeightEncoding::FP32)
        {
            const int total_elems = live_rows * 4;
            const int total_ctas = (total_elems + kThreads - 1) / kThreads;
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
            return;
        }
        // General FP16/BF16/NativeQuantised injection
        const int K4 = inv.hidden * 4;
        const int bpr = K4 >> 5;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_elems = live_rows * 4;
        const int total_ctas = (total_elems + 7) / 8;
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int elem = c * 8 + sg;
            if (elem >= total_elems) continue;
            const int row = elem >> 2;
            const int col = elem & 3;
            float sum = 0.0f;
            if (inv.hc_injection.encoding == WeightEncoding::FP16)
            {
                const uint16_t *wrow = static_cast<const uint16_t *>(inv.hc_injection.floating_weights) + static_cast<std::size_t>(col) * K4;
                const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                for (int k = lane * 4; k < K4; k += 128)
                {
                    const float4 av = *reinterpret_cast<const float4 *>(arow + k);
                    const uint2 w2 = *reinterpret_cast<const uint2 *>(wrow + k);
                    sum = fmaf(av.x, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x & 0xFFFFu))), sum);
                    sum = fmaf(av.y, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.x >> 16))), sum);
                    sum = fmaf(av.z, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y & 0xFFFFu))), sum);
                    sum = fmaf(av.w, __half2float(__ushort_as_half(static_cast<uint16_t>(w2.y >> 16))), sum);
                }
            }
            else if (inv.hc_injection.encoding == WeightEncoding::BF16)
            {
                const __hip_bfloat16 *wrow = static_cast<const __hip_bfloat16 *>(inv.hc_injection.floating_weights) + static_cast<std::size_t>(col) * K4;
                const float *arow = inv.hc_normalized_out + static_cast<std::size_t>(row) * K4;
                for (int k = lane; k < K4; k += 32)
                    sum = fmaf(arow[k], __bfloat162float(wrow[k]), sum);
            }
            else if constexpr (GeneralCodebooks)
            {
                if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised)
                {
                    for (int b = lane; b < bpr; b += 32)
                    {
                        const std::size_t alin = static_cast<std::size_t>(row) * bpr + b;
                        const int4 *ap = reinterpret_cast<const int4 *>(norm_q8 + alin * 32u);
                        const auto blk = prefill_universal::decodeUniversalWeightBlock(
                            decoder, inv.hc_injection.quantised, static_cast<std::uint32_t>(b),
                            static_cast<std::uint32_t>(col), 4u);
                        sum = device_fp32_contract::add(
                            sum, prefill_universal::universalBlockContributionInlineSums(
                                     ap[0], ap[1], norm_scales[alin], blk));
                    }
                }
            }
            sum += shflXor32(sum, 16); sum += shflXor32(sum, 8);
            sum += shflXor32(sum, 4);  sum += shflXor32(sum, 2); sum += shflXor32(sum, 1);
            if (lane == 0) inv.hc_injection_out[elem] = sum;
        }
    }

    // =========================================================================
    // Phase 2b: HC Down Split-K Reduce + /4-SiLU + Two-Term Q8 Publication
    // =========================================================================
    __device__ __forceinline__ void phase2bDownReducePublish(
        const PrefillHCFFNInvocation &inv,
        const float *__restrict__ down_partials,
        int live_rows, int sk,
        int8_t *__restrict__ p_out, float *__restrict__ ps_out,
        int8_t *__restrict__ r_out, float *__restrict__ rs_out)
    {
        const int tid = freshTid();
        const int R = inv.low_rank;
        const int blocks_per_row = R >> 5;
        const int total_blocks = live_rows * blocks_per_row;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;

        struct DownOutView
        {
            float *activated;
            signed char *primary;
            float *primaryScales;
            signed char *residual;
            float *residualScales;
        };
        const DownOutView out_view{
            inv.hc_activated_down_out,
            reinterpret_cast<signed char *>(p_out), ps_out,
            reinterpret_cast<signed char *>(r_out), rs_out
        };

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk_idx = c * 8 + sg;
            if (blk_idx >= total_blocks) continue;
            const int row = blk_idx / blocks_per_row;
            const int b = blk_idx - row * blocks_per_row;
            const int col = b * 32 + lane;
            float sum = 0.0f;
            for (int s = 0; s < sk; ++s)
                sum += down_partials[(static_cast<std::size_t>(s) * live_rows + row) * R + col];
            const std::uint64_t off = static_cast<std::uint64_t>(row) * R + col;
            if (inv.hc_raw_down_out && inv.hc_raw_down_out != inv.hc_activated_down_out)
                inv.hc_raw_down_out[off] = sum;
            hc_down_publication::publish(sum, out_view, off,
                hc_down_publication::NativePositiveHalfScalePublication{});
        }
    }

    __device__ __forceinline__ uint32_t packRouterHalf2(float h0, float h1)
    {
        const __half2 h = make_half2(__float2half_rn(h0), __float2half_rn(h1));
        return *reinterpret_cast<const uint32_t *>(&h);
    }

    // =========================================================================
    // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8 + A_sum + SharedGateDot partials
    //   Eliminates 20.97MB normalized_out write + 41.94MB read_logits_out R+W + P3b phase & barrier!
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk>
    __device__ __forceinline__ bool phase3FusedHCUpReadQ8Sum(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        int live_rows)
    {
        const int H = inv.hidden;
        const int N4 = H * 4;
        const int bpr = inv.low_rank >> 5;
        if constexpr (GeneralCodebooks)
        {
            if (inv.hc_up.quantised.codebook_id != 19 || (H & 63) != 0)
            {
                const auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                const auto *pBase = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[kOffDownP]);
                const auto *pScBase = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffDownPs]);
                const auto *rBase = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[kOffDownR]);
                const auto *rScBase = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffDownRs]);
                prefill_universal::phaseUniversalHCUp32x64(
                    &smem, decoder, pBase, pScBase, rBase, rScBase,
                    inv.hc_up.quantised, inv.hc_read_logits_out, live_rows, N4, bpr);
                return false;
            }
        }

        // ShortChunk fast path: Q8_0 32x32 4-branch (2x tiles = 240 on M=83, 10 barriers vs 20, zero sMix LDS!)
        if constexpr (ShortChunk)
        {
            constexpr int Rows = 32, Cols = 32, Words = 8;
            const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
            const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
            const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
            const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
            const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
            const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 5);
            const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);
            const auto *sb0 = readfirstlanePtr(static_cast<const std::uint8_t *>(inv.scratch));
            const auto *pBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownP]));
            const auto *rBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownR]));
            const auto *pScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownPs]));
            const auto *rScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownRs]));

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
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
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
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, br = lw >> 5, ni = lw & 31;
                        auto *dst = reinterpret_cast<int32_t (*)[32]>(smem.hc_up4.sW[buf][br]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up4.sWS[buf][br]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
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
                        #pragma unroll 1
                        for (int bp = 0; bp < 4; bp += 2)
                        {
                            int d0p[2][2]{}, d0r[2][2]{}, d1p[2][2]{}, d1r[2][2]{};
                            #pragma unroll 4
                            for (int word = 0; word < Words; ++word)
                            {
                                const int4 prv = smem.hc_up4.sPR[cur][word][localRow2];
                                const int2 w0 = smem.hc_up4.sW[cur][bp][word][localCol2];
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
                                        d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], d0p[r][c]);
                                        d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], d0r[r][c]);
                                        d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], d1p[r][c]);
                                        d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], d1r[r][c]);
                                    }
                            }
                            const float2 wf0 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp][localCol2]));
                            const float2 wf1 = __half22float2(__builtin_bit_cast(half2, smem.hc_up4.sWS[cur][bp + 1][localCol2]));
                            const float w0f[2] = {wf0.x, wf0.y};
                            const float w1f[2] = {wf1.x, wf1.y};
                            if (bp == 0)
                            {
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        sum0[r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum0[r][c]);
                                        sum1[r][c] = fmaf(w1f[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum1[r][c]);
                                    }
                            }
                            else
                            {
                                #pragma unroll
                                for (int r = 0; r < 2; ++r)
                                    #pragma unroll
                                    for (int c = 0; c < 2; ++c)
                                    {
                                        sum2[r][c] = fmaf(w0f[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum2[r][c]);
                                        sum3[r][c] = fmaf(w1f[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum3[r][c]);
                                    }
                            }
                        }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline 4-branch ResidualRead + SingleQ8 + A_sum + SharedGateDot partials (zero sMix LDS!)
                {
                    auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                    const auto *inv_rms_buf = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffInjPartials]) +
                        static_cast<std::size_t>(inv.row_capacity) * 16u;
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 2;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    float2 res[2]{};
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
                            res[r] = acc;
                        }
                    }
                    auto *mixed_q8 = reinterpret_cast<int8_t *>(sb + inv.scratch_off[kOffMixedQ8]);
                    auto *mixed_scales = reinterpret_cast<float *>(sb + inv.scratch_off[kOffMixedScales]);
                    auto *mixed_sums = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[kOffMixedSums]);
                    auto *gdot_partials = reinterpret_cast<float *>(sb + inv.scratch_off[kOffSharedGateSc]) +
                        static_cast<std::size_t>(inv.row_capacity);
                    const float2 shg = inv.shared_gate_inp
                        ? *reinterpret_cast<const float2 *>(inv.shared_gate_inp + gc_h)
                        : make_float2(0.0f, 0.0f);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            const float2 mv = make_float2(res[r].x * 0.25f, res[r].y * 0.25f);
                            const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                            if (inv.router_weights.encoding != WeightEncoding::NativeQuantised)
                            {
                                if (inv.hc_mixed_internal_fp16)
                                {
                                    reinterpret_cast<uint32_t *>(inv.hc_mixed_out)[(out_base + gc_h) >> 1] =
                                        packRouterHalf2(mv.x, mv.y);
                                }
                                else
                                {
                                    *reinterpret_cast<float2 *>(inv.hc_mixed_out + out_base + gc_h) = mv;
                                }
                            }
                            quantizeFloat2Group16WithSum(
                                mv,
                                reinterpret_cast<std::uint16_t *>(mixed_q8 + out_base),
                                mixed_scales + (out_base >> 5),
                                mixed_sums + (out_base >> 5),
                                static_cast<std::size_t>(gc_h >> 1),
                                static_cast<std::size_t>(gc_h >> 5));
                            if (inv.shared_gate_inp)
                            {
                                float gd = mv.x * shg.x + mv.y * shg.y;
                                gd += fastXorF32<8>(gd);
                                gd += fastXorF32<4>(gd);
                                gd += fastXorF32<2>(gd);
                                gd += fastXorF32<1>(gd);
                                if ((etid & 15) == 0)
                                    gdot_partials[static_cast<std::size_t>(gr) * colTilesH + (colBaseH >> 5)] = gd;
                            }
                        }
                    }
                }
                __syncthreads();
            }
            return true;
        }

        // Fast Q8_0 32x64 2-branch fused HC_Up + ResidualRead + Q8_0 + A_sum + SharedGateDot (256B trunk bursts, 0B spills, 0-ULP exact!)
        constexpr int Rows = 32, Cols = 64, Words = 8;
        const unsigned uH = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(H));
        const unsigned nCols = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(N4));
        const unsigned uBpr = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(bpr));
        const unsigned uLive = __builtin_amdgcn_readfirstlane(static_cast<unsigned>(live_rows));
        const unsigned rowTiles = __builtin_amdgcn_readfirstlane((uLive + Rows - 1u) >> 5);
        const unsigned colTilesH = __builtin_amdgcn_readfirstlane(uH >> 6);
        const unsigned totalTiles = __builtin_amdgcn_readfirstlane(rowTiles * colTilesH);
        const auto *sb0 = readfirstlanePtr(static_cast<const std::uint8_t *>(inv.scratch));
        const auto *pBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownP]));
        const auto *rBase = reinterpret_cast<const int8_t *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownR]));
        const auto *pScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownPs]));
        const auto *rScBase = reinterpret_cast<const float *>(sb0 + __builtin_amdgcn_readfirstlane(inv.scratch_off[kOffDownRs]));

        #pragma unroll 1
        for (unsigned tile = blockIdx.x; tile < totalTiles; tile += gridDim.x)
        {
            const unsigned rowBase = __builtin_amdgcn_readfirstlane((tile % rowTiles) * Rows);
            const unsigned colBaseH = __builtin_amdgcn_readfirstlane((tile / rowTiles) * Cols);
            const bool mFull = (rowBase + Rows <= uLive);

            #pragma unroll 1
            for (unsigned bp_br = 0u; bp_br < 4u; bp_br += 2u)
            {
                const unsigned cb0 = __builtin_amdgcn_readfirstlane(bp_br * uH + colBaseH);
                const unsigned cb1 = __builtin_amdgcn_readfirstlane((bp_br + 1u) * uH + colBaseH);
                uint4 d0{}, d1{};
                unsigned sc_raw = 0u;
                auto issue = [&](unsigned blk) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        if (t < 32)
                        {
                            const unsigned gm = rowBase + static_cast<unsigned>(t);
                            if (mFull)
                            {
                                const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                                const std::uint32_t aoff = ab * 32u;
                                d0 = loadSAddrU4(readfirstlanePtr(pBase), aoff);
                                d1 = loadSAddrU4(readfirstlanePtr(pBase), aoff + 16u);
                                sc_raw = loadSAddrU32(readfirstlanePtr(pScBase), ab * 4u);
                            }
                            else if (gm < uLive)
                            {
                                const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                                const std::uint32_t aoff = ab * 32u;
                                d0 = loadSAddrU4(readfirstlanePtr(pBase), aoff);
                                d1 = loadSAddrU4(readfirstlanePtr(pBase), aoff + 16u);
                                sc_raw = loadSAddrU32(readfirstlanePtr(pScBase), ab * 4u);
                            }
                            else
                            {
                                d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                            }
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        const std::uint32_t w_blk = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(blk)) * static_cast<std::uint32_t>(nCols);
                        const std::uint32_t wb = w_blk + static_cast<std::uint32_t>((bi ? cb1 : cb0) + static_cast<unsigned>(ni));
                        const std::uint32_t woff = wb * 32u;
                        const auto *wp = readfirstlanePtr(inv.hc_up.quantised.payload);
                        d0 = loadSAddrU4(wp, woff);
                        d1 = loadSAddrU4(wp, woff + 16u);
                        sc_raw = loadSAddrU16(readfirstlanePtr(inv.hc_up.quantised.scales), wb * 2u);
                    }
                    else if (t < 224)
                    {
                        const int mi = t - 192;
                        const unsigned gm = rowBase + static_cast<unsigned>(mi);
                        if (mFull)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t aoff = ab * 32u;
                            d0 = loadSAddrU4(readfirstlanePtr(rBase), aoff);
                            d1 = loadSAddrU4(readfirstlanePtr(rBase), aoff + 16u);
                            sc_raw = loadSAddrU32(readfirstlanePtr(rScBase), ab * 4u);
                        }
                        else if (gm < uLive)
                        {
                            const std::uint32_t ab = static_cast<std::uint32_t>(gm) * static_cast<std::uint32_t>(uBpr) + static_cast<std::uint32_t>(blk);
                            const std::uint32_t aoff = ab * 32u;
                            d0 = loadSAddrU4(readfirstlanePtr(rBase), aoff);
                            d1 = loadSAddrU4(readfirstlanePtr(rBase), aoff + 16u);
                            sc_raw = loadSAddrU32(readfirstlanePtr(rScBase), ab * 4u);
                        }
                        else
                        {
                            d0 = make_uint4(0u, 0u, 0u, 0u); d1 = make_uint4(0u, 0u, 0u, 0u); sc_raw = 0u;
                        }
                    }
                };
                auto stage = [&](int buf) __attribute__((always_inline)) {
                    const int t = freshTid();
                    if (t < 64)
                    {
                        if (t < 32)
                        {
                            const int dw_idx = ((t >> 1) << 2) + (t & 1);
                            auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sPR[buf]);
                            auto *dstS = reinterpret_cast<float *>(smem.hc_up.sPRS[buf]);
                            dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                            dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                            dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                            dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                            dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                            dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                            dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                            dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                            dstS[dw_idx] = __uint_as_float(sc_raw);
                        }
                    }
                    else if (t < 192)
                    {
                        const int lw = t - 64, bi = lw >> 6, ni = lw & 63;
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sW[buf][bi]);
                        auto *dstS = reinterpret_cast<uint16_t *>(smem.hc_up.sWS[buf][bi]);
                        dst[0][ni] = static_cast<int32_t>(d0.x);
                        dst[1][ni] = static_cast<int32_t>(d0.y);
                        dst[2][ni] = static_cast<int32_t>(d0.z);
                        dst[3][ni] = static_cast<int32_t>(d0.w);
                        dst[4][ni] = static_cast<int32_t>(d1.x);
                        dst[5][ni] = static_cast<int32_t>(d1.y);
                        dst[6][ni] = static_cast<int32_t>(d1.z);
                        dst[7][ni] = static_cast<int32_t>(d1.w);
                        dstS[ni] = static_cast<uint16_t>(sc_raw);
                    }
                    else if (t < 224)
                    {
                        const int mi = t - 192;
                        const int dw_idx = ((mi >> 1) << 2) + 2 + (mi & 1);
                        auto *dst = reinterpret_cast<int32_t (*)[64]>(smem.hc_up.sPR[buf]);
                        auto *dstS = reinterpret_cast<float *>(smem.hc_up.sPRS[buf]);
                        dst[0][dw_idx] = static_cast<int32_t>(d0.x);
                        dst[1][dw_idx] = static_cast<int32_t>(d0.y);
                        dst[2][dw_idx] = static_cast<int32_t>(d0.z);
                        dst[3][dw_idx] = static_cast<int32_t>(d0.w);
                        dst[4][dw_idx] = static_cast<int32_t>(d1.x);
                        dst[5][dw_idx] = static_cast<int32_t>(d1.y);
                        dst[6][dw_idx] = static_cast<int32_t>(d1.z);
                        dst[7][dw_idx] = static_cast<int32_t>(d1.w);
                        dstS[dw_idx] = __uint_as_float(sc_raw);
                    }
                };

                float sum0[2][4]{}, sum1[2][4]{};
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
                        const int localCol4 = ctid & 15;
                        int d0p[2][4], d0r[2][4], d1p[2][4], d1r[2][4];
                        {
                            const int4 prv = smem.hc_up.sPR[cur][0][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][0][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][0][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], 0);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], 0);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], 0);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], 0);
                                }
                        }
                        #pragma unroll 1
                        for (int word = 1; word < Words; ++word)
                        {
                            const int4 prv = smem.hc_up.sPR[cur][word][localRow2];
                            const int4 wv0 = smem.hc_up.sW[cur][0][word][localCol4];
                            const int4 wv1 = smem.hc_up.sW[cur][1][word][localCol4];
                            const int pa[2] = {prv.x, prv.y}, ra[2] = {prv.z, prv.w};
                            const int w0a[4] = {wv0.x, wv0.y, wv0.z, wv0.w}, w1a[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d0p[r][c] = rocm_integer_contract::signedDot4(pa[r], w0a[c], d0p[r][c]);
                                    d0r[r][c] = rocm_integer_contract::signedDot4(ra[r], w0a[c], d0r[r][c]);
                                }
                            #pragma unroll
                            for (int r = 0; r < 2; ++r)
                                #pragma unroll
                                for (int c = 0; c < 4; ++c)
                                {
                                    d1p[r][c] = rocm_integer_contract::signedDot4(pa[r], w1a[c], d1p[r][c]);
                                    d1r[r][c] = rocm_integer_contract::signedDot4(ra[r], w1a[c], d1r[r][c]);
                                }
                        }
                        const float4 prs4 = smem.hc_up.sPRS[cur][localRow2];
                        const uint2 ws0u = smem.hc_up.sWS[cur][0][localCol4];
                        const uint2 ws1u = smem.hc_up.sWS[cur][1][localCol4];
                        const float2 ws0a = __half22float2(__builtin_bit_cast(half2, ws0u.x));
                        const float2 ws0b = __half22float2(__builtin_bit_cast(half2, ws0u.y));
                        const float2 ws1a = __half22float2(__builtin_bit_cast(half2, ws1u.x));
                        const float2 ws1b = __half22float2(__builtin_bit_cast(half2, ws1u.y));
                        const float pf[2] = {prs4.x, prs4.y};
                        const float rf[2] = {prs4.z, prs4.w};
                        const float wf0[4] = {ws0a.x, ws0a.y, ws0b.x, ws0b.y};
                        const float wf1[4] = {ws1a.x, ws1a.y, ws1b.x, ws1b.y};
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                            #pragma unroll
                            for (int c = 0; c < 4; ++c)
                            {
                                sum0[r][c] = fmaf(wf0[c], fmaf(pf[r], static_cast<float>(d0p[r][c]), rf[r] * static_cast<float>(d0r[r][c])), sum0[r][c]);
                                sum1[r][c] = fmaf(wf1[c], fmaf(pf[r], static_cast<float>(d1p[r][c]), rf[r] * static_cast<float>(d1r[r][c])), sum1[r][c]);
                            }
                    }
                    if (blk + 1u < uBpr) { cur ^= 1; stage(cur); __syncthreads(); }
                }

                // Inline ResidualRead accumulation for branches `bp_br` then `bp_br + 1` (0-ULP exact order!)
                {
                    using f32x4 = float __attribute__((ext_vector_type(4)));
                    auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                    const auto *inv_rms_buf = reinterpret_cast<const float *>(sb + inv.scratch_off[kOffInjPartials]) +
                        static_cast<std::size_t>(inv.row_capacity) * 16u;
                    const int etid = freshTid();
                    const int localRow = (etid >> 4) * 2;
                    const int localCol = (etid & 15) * 4;
                    const unsigned gc_h = colBaseH + static_cast<unsigned>(localCol);
                    const float4 gv0 = *reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(bp_br) * uH + gc_h);
                    const float4 gv1 = *reinterpret_cast<const float4 *>(inv.hc_norm_gain + static_cast<std::size_t>(bp_br + 1u) * uH + gc_h);
                    float4 res[2]{};
                    #pragma unroll
                    for (int r = 0; r < 2; ++r)
                    {
                        const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                        if (mFull || gr < uLive)
                        {
                            float4 acc = (bp_br == 0u) ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : smem.hc_up.sMix[r][etid];
                            const std::size_t bt0 = static_cast<std::size_t>(gr) * 4u + bp_br;
                            float4 tv0, tv1;
                            if (uLive > 128u)
                            {
                                const f32x4 raw0 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + bt0 * uH + gc_h));
                                const f32x4 raw1 = __builtin_nontemporal_load(
                                    reinterpret_cast<const f32x4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h));
                                tv0 = make_float4(raw0[0], raw0[1], raw0[2], raw0[3]);
                                tv1 = make_float4(raw1[0], raw1[1], raw1[2], raw1[3]);
                            }
                            else
                            {
                                tv0 = *reinterpret_cast<const float4 *>(inv.trunk_out + bt0 * uH + gc_h);
                                tv1 = *reinterpret_cast<const float4 *>(inv.trunk_out + (bt0 + 1u) * uH + gc_h);
                            }
                            const float2 ir01 = *reinterpret_cast<const float2 *>(inv_rms_buf + bt0);
                            acc.x = appendReadBranch0ULP(acc.x, sum0[r][0], qwen4exp::branch_norm_native::normalizedElement(tv0.x, ir01.x, gv0.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum0[r][1], qwen4exp::branch_norm_native::normalizedElement(tv0.y, ir01.x, gv0.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum0[r][2], qwen4exp::branch_norm_native::normalizedElement(tv0.z, ir01.x, gv0.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum0[r][3], qwen4exp::branch_norm_native::normalizedElement(tv0.w, ir01.x, gv0.w));
                            acc.x = appendReadBranch0ULP(acc.x, sum1[r][0], qwen4exp::branch_norm_native::normalizedElement(tv1.x, ir01.y, gv1.x));
                            acc.y = appendReadBranch0ULP(acc.y, sum1[r][1], qwen4exp::branch_norm_native::normalizedElement(tv1.y, ir01.y, gv1.y));
                            acc.z = appendReadBranch0ULP(acc.z, sum1[r][2], qwen4exp::branch_norm_native::normalizedElement(tv1.z, ir01.y, gv1.z));
                            acc.w = appendReadBranch0ULP(acc.w, sum1[r][3], qwen4exp::branch_norm_native::normalizedElement(tv1.w, ir01.y, gv1.w));
                            res[r] = acc;
                        }
                    }
                    if (bp_br == 0u)
                    {
                        smem.hc_up.sMix[0][etid] = res[0];
                        smem.hc_up.sMix[1][etid] = res[1];
                    }
                    else
                    {
                        auto *mixed_q8 = reinterpret_cast<int8_t *>(sb + inv.scratch_off[kOffMixedQ8]);
                        auto *mixed_scales = reinterpret_cast<float *>(sb + inv.scratch_off[kOffMixedScales]);
                        auto *mixed_sums = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[kOffMixedSums]);
                        auto *gdot_partials = reinterpret_cast<float *>(sb + inv.scratch_off[kOffSharedGateSc]) +
                            static_cast<std::size_t>(inv.row_capacity);
                        const float4 shg = inv.shared_gate_inp
                            ? *reinterpret_cast<const float4 *>(inv.shared_gate_inp + gc_h)
                            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        #pragma unroll
                        for (int r = 0; r < 2; ++r)
                        {
                            const unsigned gr = rowBase + static_cast<unsigned>(localRow + r);
                            if (mFull || gr < uLive)
                            {
                                const float4 mv = make_float4(res[r].x * 0.25f, res[r].y * 0.25f, res[r].z * 0.25f, res[r].w * 0.25f);
                                const std::size_t out_base = static_cast<std::size_t>(gr) * uH;
                                if (inv.router_weights.encoding != WeightEncoding::NativeQuantised)
                                {
                                    if (inv.hc_mixed_internal_fp16)
                                    {
                                        // L2-cached packed FP16 (2.62 MB fits MI50 8 MB L2, 0-ULP exact to P4a v_dot2_f32_f16!)
                                        const uint2 pk = make_uint2(
                                            packRouterHalf2(mv.x, mv.y),
                                            packRouterHalf2(mv.z, mv.w));
                                        *reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(inv.hc_mixed_out) + out_base + gc_h) = pk;
                                    }
                                    else if (uLive <= 128u)
                                    {
                                        *reinterpret_cast<float4 *>(inv.hc_mixed_out + out_base + gc_h) = mv;
                                    }
                                    else
                                    {
                                        __builtin_nontemporal_store(
                                            f32x4{mv.x, mv.y, mv.z, mv.w},
                                            reinterpret_cast<f32x4 *>(inv.hc_mixed_out + out_base + gc_h));
                                    }
                                }
                                auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + out_base);
                                float *sc_out = mixed_scales + (out_base >> 5);
                                std::int32_t *sm_out = mixed_sums + (out_base >> 5);
                                quantizeFloat4Group8WithSum(mv, q8_u32, sc_out, sm_out,
                                    static_cast<std::size_t>(gc_h >> 2), static_cast<std::size_t>(gc_h >> 5));
                                if (inv.shared_gate_inp)
                                {
                                    // Explicit deterministic FMA order (matches baseline 0-ULP regardless of register scheduling).
                                    float gd = fmaf(mv.w, shg.w, fmaf(mv.z, shg.z, fmaf(mv.y, shg.y, mv.x * shg.x)));
                                    gd += fastXorF32<8>(gd);
                                    gd += fastXorF32<4>(gd);
                                    gd += fastXorF32<2>(gd);
                                    gd += fastXorF32<1>(gd);
                                    if ((etid & 15) == 0)
                                        gdot_partials[static_cast<std::size_t>(gr) * colTilesH + (colBaseH >> 6)] = gd;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        return true;
    }

    // =========================================================================
    // Phase 3b: Fused HC_FFN_ResidualRead + SingleQ8(mixed) + A_sum(mixed)
    //           + SharedGateDot(mixed . shared_gate_inp) -> sigmoid
    //           + Zero expert_counts & ctrl[0..3] (zero extra barrier!)
    // =========================================================================
    __device__ __forceinline__ void phase3bResidualReadQ8SumSharedGate(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int8_t *__restrict__ mixed_q8,
        float *__restrict__ mixed_scales,
        std::int32_t *__restrict__ mixed_sums,
        float *__restrict__ shared_gate_sc,
        std::int32_t *__restrict__ expert_counts,
        std::int32_t *__restrict__ ctrl)
    {
        const int tid = freshTid();
        // Zero expert_counts and dynamic tile counters on CTA 0 (free!)
        if (blockIdx.x == 0u)
        {
            for (int e = tid; e < inv.num_experts; e += kThreads)
                expert_counts[e] = 0;
            if (tid < 6)
                ctrl[tid] = 0;
        }

        const int H = inv.hidden;
        const int vh = H >> 2;
        const auto *gate4 = reinterpret_cast<const float4 *>(inv.shared_gate_inp);

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < live_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t base4 = static_cast<std::size_t>(row) * 4u * H;
            const auto *n_base = reinterpret_cast<const float4 *>(inv.hc_normalized_out + base4);
            const auto *l_base = reinterpret_cast<const float4 *>(inv.hc_read_logits_out + base4);
            const std::size_t out_base = static_cast<std::size_t>(row) * H;
            auto *out4 = reinterpret_cast<float4 *>(inv.hc_mixed_out + out_base);
            auto *q8_u32 = reinterpret_cast<std::uint32_t *>(mixed_q8 + out_base);
            float *sc_out = mixed_scales + (out_base >> 5);
            std::int32_t *sum_out = mixed_sums + (out_base >> 5);

            float gdot = 0.0f;
            const int n_iters = (vh + kThreads - 1) / kThreads;
            #pragma unroll 1
            for (int it = 0; it < n_iters; ++it)
            {
                const int i = it * kThreads + tid;
                if (i < vh)
                {
                    float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    #pragma unroll
                    for (int br = 0; br < 4; ++br)
                    {
                        const float4 a = n_base[i + br * vh];
                        const float4 b = l_base[i + br * vh];
                        m.x = appendReadBranch0ULP(m.x, b.x, a.x);
                        m.y = appendReadBranch0ULP(m.y, b.y, a.y);
                        m.z = appendReadBranch0ULP(m.z, b.z, a.z);
                        m.w = appendReadBranch0ULP(m.w, b.w, a.w);
                    }
                    m = make_float4(m.x * 0.25f, m.y * 0.25f, m.z * 0.25f, m.w * 0.25f);
                    if (inv.hc_mixed_internal_fp16)
                    {
                        const uint2 pk = make_uint2(packRouterHalf2(m.x, m.y), packRouterHalf2(m.z, m.w));
                        reinterpret_cast<uint2 *>(reinterpret_cast<uint16_t *>(inv.hc_mixed_out) + out_base)[i] = pk;
                    }
                    else
                    {
                        out4[i] = m;
                    }
                    quantizeFloat4Group8WithSum(m, q8_u32, sc_out, sum_out, static_cast<std::size_t>(i), static_cast<std::size_t>(i >> 3));
                    if (gate4)
                    {
                        const float4 gv = gate4[i];
                        gdot += m.x * gv.x + m.y * gv.y + m.z * gv.z + m.w * gv.w;
                    }
                }
            }
            if (gate4)
            {
                gdot += shflXor32(gdot, 16);
                gdot += shflXor32(gdot, 8);
                gdot += shflXor32(gdot, 4);
                gdot += shflXor32(gdot, 2);
                gdot += shflXor32(gdot, 1);
                const int sg = tid >> 5;
                if ((tid & 31) == 0) smem.norm.sums0[sg] = gdot;
                __syncthreads();
                if (tid == 0)
                {
                    float tot = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) tot += smem.norm.sums0[s];
                    shared_gate_sc[row] = tot;
                }
                __syncthreads();
            }
        }
    }

    __device__ __forceinline__ float fdot2RouterPair(uint32_t a_h2, uint32_t b_h2, float acc)
    {
#if defined(__GFX9__) || defined(__GFX11__) || defined(__GFX12__)
        using Half2Vec = _Float16 __attribute__((ext_vector_type(2)));
        Half2Vec av, bv;
        *reinterpret_cast<uint32_t *>(&av) = a_h2;
        *reinterpret_cast<uint32_t *>(&bv) = b_h2;
        return __builtin_amdgcn_fdot2(av, bv, acc, false);
#else
        const float2 af = __half22float2(*reinterpret_cast<const __half2 *>(&a_h2));
        const float2 bf = __half22float2(*reinterpret_cast<const __half2 *>(&b_h2));
        return __fadd_rn(acc, __fadd_rn(__fmul_rn(af.x, bf.x), __fmul_rn(af.y, bf.y)));
#endif
    }

    // =========================================================================
    // Phase 4a (FP16 Fast Path): Double-Buffered 64x64 BK=32 v_dot2_f32_f16 Router GEMM
    //   2x FLOP/cycle (26.8 TFLOP/s on MI50), 2x K/barrier, 17,408 B LDS, 0-ULP bit-exact!
    // =========================================================================
    __device__ __forceinline__ void phase4aRouterGemmFP16Dot2(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        float *__restrict__ router_partials)
    {
        constexpr int BM = 64, BN = 64, BK_PAIRS = 16; // 32 FP16 elems per K tile
        const int tid = freshTid();
        const int M = live_rows;
        const int N = inv.num_experts;
        const int K = inv.hidden;
        const int kTiles = K / (BK_PAIRS * 2);
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = __builtin_amdgcn_readfirstlane((N + BN - 1) / BN);
        const int totalTiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * router_sk);
        const int mr = (tid & 15) * 4;
        const int nc = (tid >> 4) * 4;
        const int row64 = tid >> 2;
        const int kp4 = (tid & 3) * 4; // 4 half2 pairs = 8 floats per thread
        const uint16_t *w_f16 = static_cast<const uint16_t *>(inv.router_weights.floating_weights);
        const bool x_f16 = __builtin_amdgcn_readfirstlane(static_cast<int>(inv.hc_mixed_internal_fp16)) != 0;
        const uint16_t *x_f16_ptr = reinterpret_cast<const uint16_t *>(inv.hc_mixed_out);
        auto *sh_x = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.router.sA);
        auto *sh_w = reinterpret_cast<uint32_t (*)[BK_PAIRS][68]>(smem.router.sB);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = __builtin_amdgcn_readfirstlane(tile % router_sk);
            const int mn = __builtin_amdgcn_readfirstlane(tile / router_sk);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / router_sk);
            const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / router_sk);
            if (kt0 >= kt1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            float4 a0{}, a1{};
            uint4 w4{};
            auto issue = [&](int kt) __attribute__((always_inline)) {
                const int k_elem = kt * (BK_PAIRS * 2) + kp4 * 2;
                const int gm = m0 + row64;
                const int gn = n0 + row64;
                if (mFull || gm < M)
                {
                    if (x_f16)
                    {
                        // Single L2-cached 16B load (8 FP16 = 4 half2 pairs), 0 pack ops, 0-ULP exact!
                        const uint4 x4 = *reinterpret_cast<const uint4 *>(x_f16_ptr + static_cast<std::size_t>(gm) * K + k_elem);
                        a0 = make_float4(__uint_as_float(x4.x), __uint_as_float(x4.y), __uint_as_float(x4.z), __uint_as_float(x4.w));
                    }
                    else
                    {
                        const float4 *ap = reinterpret_cast<const float4 *>(inv.hc_mixed_out + static_cast<std::size_t>(gm) * K + k_elem);
                        a0 = ap[0]; a1 = ap[1];
                    }
                }
                else
                {
                    a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                if (nFull || gn < N)
                    w4 = *reinterpret_cast<const uint4 *>(w_f16 + static_cast<std::size_t>(gn) * K + k_elem);
                else
                    w4 = make_uint4(0u, 0u, 0u, 0u);
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                if (x_f16)
                {
                    sh_x[buf][kp4 + 0][row64] = __float_as_uint(a0.x);
                    sh_x[buf][kp4 + 1][row64] = __float_as_uint(a0.y);
                    sh_x[buf][kp4 + 2][row64] = __float_as_uint(a0.z);
                    sh_x[buf][kp4 + 3][row64] = __float_as_uint(a0.w);
                }
                else
                {
                    sh_x[buf][kp4 + 0][row64] = packRouterHalf2(a0.x, a0.y);
                    sh_x[buf][kp4 + 1][row64] = packRouterHalf2(a0.z, a0.w);
                    sh_x[buf][kp4 + 2][row64] = packRouterHalf2(a1.x, a1.y);
                    sh_x[buf][kp4 + 3][row64] = packRouterHalf2(a1.z, a1.w);
                }
                sh_w[buf][kp4 + 0][row64] = w4.x;
                sh_w[buf][kp4 + 1][row64] = w4.y;
                sh_w[buf][kp4 + 2][row64] = w4.z;
                sh_w[buf][kp4 + 3][row64] = w4.w;
            };

            float acc[4][4]{};
            issue(kt0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kt = kt0; kt < kt1; ++kt)
            {
                const bool hasNext = (kt + 1 < kt1);
                if (hasNext) issue(kt + 1);
                #pragma unroll 2
                for (int kk = 0; kk < BK_PAIRS; ++kk)
                {
                    const float4 xfv = smem.router.sA[cur][kk][mr >> 2];
                    const float4 wfv = smem.router.sB[cur][kk][nc >> 2];
                    const uint32_t xa[4] = {__float_as_uint(xfv.x), __float_as_uint(xfv.y), __float_as_uint(xfv.z), __float_as_uint(xfv.w)};
                    const uint32_t wb[4] = {__float_as_uint(wfv.x), __float_as_uint(wfv.y), __float_as_uint(wfv.z), __float_as_uint(wfv.w)};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fdot2RouterPair(xa[i], wb[j], acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc;
                    float *dst = router_partials + (static_cast<std::size_t>(sk_id) * inv.row_capacity + gm) * N;
                    if (nFull || gn + 3 < N)
                        *reinterpret_cast<float4 *>(dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }

    // =========================================================================
    // Phase 4a: Double-Buffered 64x64 BK=16 Split-K Router GEMM (FP32 / BF16)
    // =========================================================================
    template <WeightEncoding Enc>
    __device__ __forceinline__ void phase4aRouterGemmTyped(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        float *__restrict__ router_partials)
    {
        constexpr int BM = 64, BN = 64, BK = 16;
        const int tid = freshTid();
        const int M = live_rows;
        const int N = inv.num_experts;
        const int K = inv.hidden;
        const int kTiles = K / BK;
        const int mTiles = __builtin_amdgcn_readfirstlane((M + BM - 1) >> 6);
        const int nTiles = (N + BN - 1) / BN;
        const int totalTiles = mTiles * nTiles * router_sk;
        const int mr = (tid & 15) * 4;
        const int nc = (tid >> 4) * 4;
        const int row64 = tid >> 2;
        const int k4 = (tid & 3) * 4;
        const float *w_f32 = static_cast<const float *>(inv.router_weights.floating_weights);
        const uint16_t *w_f16 = static_cast<const uint16_t *>(inv.router_weights.floating_weights);
        const __hip_bfloat16 *w_bf16 = static_cast<const __hip_bfloat16 *>(inv.router_weights.floating_weights);

        #pragma unroll 1
        for (int tile = static_cast<int>(blockIdx.x); tile < totalTiles; tile += static_cast<int>(gridDim.x))
        {
            const int sk_id = __builtin_amdgcn_readfirstlane(tile % router_sk);
            const int mn = __builtin_amdgcn_readfirstlane(tile / router_sk);
            const int mt = __builtin_amdgcn_readfirstlane(mn % mTiles);
            const int nt = __builtin_amdgcn_readfirstlane(mn / mTiles);
            const int m0 = __builtin_amdgcn_readfirstlane(mt * BM);
            const int n0 = __builtin_amdgcn_readfirstlane(nt * BN);
            const int kt0 = __builtin_amdgcn_readfirstlane((kTiles * sk_id) / router_sk);
            const int kt1 = __builtin_amdgcn_readfirstlane((kTiles * (sk_id + 1)) / router_sk);
            if (kt0 >= kt1) continue;
            const bool mFull = (m0 + BM <= M);
            const bool nFull = (n0 + BN <= N);

            float4 a_reg{}, b_reg{};
            auto issue = [&](int kt) __attribute__((always_inline)) {
                const int kbase = kt * BK + k4;
                const int gm = m0 + row64;
                const int gn = n0 + row64;
                if (mFull || gm < M)
                    a_reg = *reinterpret_cast<const float4 *>(inv.hc_mixed_out + static_cast<std::size_t>(gm) * K + kbase);
                else
                    a_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (nFull || gn < N)
                {
                    const std::size_t woff = static_cast<std::size_t>(gn) * K + kbase;
                    if constexpr (Enc == WeightEncoding::FP32)
                        b_reg = *reinterpret_cast<const float4 *>(w_f32 + woff);
                    else if (inv.router_weights.encoding == WeightEncoding::FP16)
                    {
                        const uint2 u = *reinterpret_cast<const uint2 *>(w_f16 + woff);
                        b_reg = make_float4(
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.x & 0xFFFFu))),
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.x >> 16))),
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.y & 0xFFFFu))),
                            __half2float(__ushort_as_half(static_cast<uint16_t>(u.y >> 16))));
                    }
                    else
                    {
                        b_reg = make_float4(
                            __bfloat162float(w_bf16[woff + 0]), __bfloat162float(w_bf16[woff + 1]),
                            __bfloat162float(w_bf16[woff + 2]), __bfloat162float(w_bf16[woff + 3]));
                    }
                }
                else
                    b_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            };
            auto stage = [&](int buf) __attribute__((always_inline)) {
                auto *sAf = reinterpret_cast<float (*)[16][68]>(smem.router.sA);
                auto *sBf = reinterpret_cast<float (*)[16][68]>(smem.router.sB);
                sAf[buf][k4 + 0][row64] = a_reg.x;
                sAf[buf][k4 + 1][row64] = a_reg.y;
                sAf[buf][k4 + 2][row64] = a_reg.z;
                sAf[buf][k4 + 3][row64] = a_reg.w;
                sBf[buf][k4 + 0][row64] = b_reg.x;
                sBf[buf][k4 + 1][row64] = b_reg.y;
                sBf[buf][k4 + 2][row64] = b_reg.z;
                sBf[buf][k4 + 3][row64] = b_reg.w;
            };

            float acc[4][4]{};
            issue(kt0);
            stage(0);
            __syncthreads();
            int cur = 0;

            #pragma unroll 1
            for (int kt = kt0; kt < kt1; ++kt)
            {
                const bool hasNext = (kt + 1 < kt1);
                if (hasNext) issue(kt + 1);
                const int mr4 = mr >> 2;
                const int nc4 = nc >> 2;
                #pragma unroll 2
                for (int kk = 0; kk < BK; ++kk)
                {
                    const float4 av = smem.router.sA[cur][kk][mr4];
                    const float4 bv = smem.router.sB[cur][kk][nc4];
                    const float af[4] = {av.x, av.y, av.z, av.w};
                    const float bf[4] = {bv.x, bv.y, bv.z, bv.w};
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                }
                if (hasNext) { cur ^= 1; stage(cur); __syncthreads(); }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                const int gm = m0 + mr + i;
                if (mFull || gm < M)
                {
                    const int gn = n0 + nc;
                    float *dst = router_partials + (static_cast<std::size_t>(sk_id) * inv.row_capacity + gm) * N;
                    if (nFull || gn + 3 < N)
                        *reinterpret_cast<float4 *>(dst + gn) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                    else
                    {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j)
                            if (gn + j < N) dst[gn + j] = acc[i][j];
                    }
                }
            }
            __syncthreads();
        }
    }

    __device__ __forceinline__ void phase4aRouterGemm(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        float *__restrict__ router_partials)
    {
        if (inv.router_weights.encoding == WeightEncoding::FP16)
            phase4aRouterGemmFP16Dot2(inv, smem, live_rows, router_sk, router_partials);
        else if (inv.router_weights.encoding == WeightEncoding::FP32)
            phase4aRouterGemmTyped<WeightEncoding::FP32>(inv, smem, live_rows, router_sk, router_partials);
        else
            phase4aRouterGemmTyped<WeightEncoding::BF16>(inv, smem, live_rows, router_sk, router_partials);
    }

    // =========================================================================
    // Phase 4b: Fused Router Split-K Reduce + Exact Softmax + Top-K + Local Count
    //           + Deterministic SharedGateDot Partial Reduction (1 Wave64/row on GFX9!)
    // =========================================================================
    template <bool ShortChunk>
    __device__ __forceinline__ void phase4bRouterTopKCount(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        int router_sk,
        const float *__restrict__ router_partials,
        const uint8_t *__restrict__ local_mask,
        std::int32_t *__restrict__ expert_counts,
        float *__restrict__ shared_gate_sc,
        const float *__restrict__ gdot_partials,
        bool reduce_gdot_partials)
    {
        const int tid = freshTid();
        const int E = __builtin_amdgcn_readfirstlane(inv.num_experts);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const int colTilesH = __builtin_amdgcn_readfirstlane(ShortChunk ? (inv.hidden >> 5) : (inv.hidden >> 6));
        const std::size_t sk_stride = static_cast<std::size_t>(inv.row_capacity) * E;

#if defined(__GFX9__)
        if (E <= 512 && top_k <= 64)
        {
            // 1 Wave64 per row (4 waves/CTA = 720 concurrent rows on MI50 -> all 512 rows in 1 single wave, ZERO __syncthreads()!)
            const int w = tid >> 6;
            const int l = tid & 63;
            const int wave_id = static_cast<int>(blockIdx.x) * 4 + w;
            const int total_waves = static_cast<int>(gridDim.x) * 4;
            const int n_chunks = (E + 63) >> 6; // <= 8

            #pragma unroll 1
            for (int row = wave_id; row < inv.row_capacity; row += total_waves)
            {
                if (row >= live_rows)
                {
                    if (l < top_k)
                    {
                        const std::size_t o = static_cast<std::size_t>(row) * top_k + l;
                        inv.routing_indices_out[o] = -1.0f;
                        inv.routing_weights_out[o] = 0.0f;
                    }
                    continue;
                }
                if (reduce_gdot_partials && inv.shared_gate_inp && l == 0)
                {
                    // Vectorized float4 left-to-right sum over colTilesH (10 or 20 float4 loads for H=2560).
                    const float *gp = gdot_partials + static_cast<std::size_t>(row) * colTilesH;
                    float tot = 0.0f;
                    if ((colTilesH & 3) == 0)
                    {
                        const auto *gp4 = reinterpret_cast<const float4 *>(gp);
                        const int n4 = colTilesH >> 2;
                        #pragma unroll 4
                        for (int ct4 = 0; ct4 < n4; ++ct4)
                        {
                            const float4 v = gp4[ct4];
                            tot = (((tot + v.x) + v.y) + v.z) + v.w;
                        }
                    }
                    else
                    {
                        for (int ct = 0; ct < colTilesH; ++ct) tot += gp[ct];
                    }
                    shared_gate_sc[row] = tot;
                }

                float s[8];
                float my_bv = -FLT_MAX;
                int my_be = 0x7fffffff;
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                {
                    const int e = c * 64 + l;
                    if (c < n_chunks && e < E)
                    {
                        const std::size_t idx = static_cast<std::size_t>(row) * E + e;
                        float acc = router_partials[idx];
                        for (int p = 1; p < router_sk; ++p)
                            acc = __fadd_rn(acc, router_partials[static_cast<std::size_t>(p) * sk_stride + idx]);
                        s[c] = acc;
                        if (acc > my_bv) { my_bv = acc; my_be = e; }
                    }
                    else
                    {
                        s[c] = -FLT_MAX;
                    }
                }

                float lm = my_bv;
                #pragma unroll
                for (int o = 32; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor(lm, o, 64));

                float ls = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                {
                    const int e = c * 64 + l;
                    if (c < n_chunks && e < E)
                    {
                        const float ev = expf(s[c] - lm);
                        s[c] = ev;
                        ls += ev;
                    }
                    else
                    {
                        s[c] = -1.0f;
                    }
                }
                #pragma unroll
                for (int o = 32; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 64);
                const float inv_s = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
                my_bv = -1.0f;
                my_be = 0x7fffffff;
                #pragma unroll
                for (int c = 0; c < 8; ++c)
                {
                    const int e = c * 64 + l;
                    if (c < n_chunks && e < E)
                    {
                        s[c] *= inv_s;
                        if (s[c] > my_bv) { my_bv = s[c]; my_be = e; }
                    }
                }

                float my_w = 0.0f;
                int my_e = -1;
                #pragma unroll 1
                for (int k = 0; k < top_k; ++k)
                {
                    float bv = my_bv;
                    int be = my_be;
                    #pragma unroll
                    for (int o = 32; o > 0; o >>= 1)
                    {
                        const float ov = __shfl_xor(bv, o, 64);
                        const int oe = __shfl_xor(be, o, 64);
                        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                    }
                    if (l == k) { my_w = bv; my_e = be; }
                    if ((be & 63) == l)
                    {
                        const int win_c = be >> 6;
                        my_bv = -1.0f;
                        my_be = 0x7fffffff;
                        #pragma unroll
                        for (int c = 0; c < 8; ++c)
                        {
                            if (c == win_c) s[c] = -1.0f;
                            if (s[c] > my_bv) { my_bv = s[c]; my_be = c * 64 + l; }
                        }
                    }
                }
                float ts = (l < top_k) ? my_w : 0.0f;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ts += __shfl_xor(ts, o, 64);
                const float ti = (inv.norm_topk_prob && ts > 0.0f) ? (1.0f / ts) : 1.0f;
                if (l < top_k)
                {
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + l;
                    inv.routing_indices_out[o] = static_cast<float>(my_e);
                    inv.routing_weights_out[o] = my_w * ti;
                    const bool is_local = (!local_mask || local_mask[my_e] != 0u);
                    if (is_local)
                        atomicAdd(&expert_counts[my_e], 1);
                    else if (inv.record_prefill_demand && inv.runtime_layer)
                        atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[my_e]), 1ull);
                }
            }
            return;
        }
#endif
        const int lane = tid & 31;
        const int sg = tid >> 5; // 0..7

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < inv.row_capacity; row += static_cast<int>(gridDim.x))
        {
            if (row >= live_rows)
            {
                for (int k = tid; k < top_k; k += kThreads)
                {
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + k;
                    inv.routing_indices_out[o] = -1.0f;
                    inv.routing_weights_out[o] = 0.0f;
                }
                continue;
            }
            if (reduce_gdot_partials && inv.shared_gate_inp && tid == 0)
            {
                const float *gp = gdot_partials + static_cast<std::size_t>(row) * colTilesH;
                float tot = 0.0f;
                for (int ct = 0; ct < colTilesH; ++ct) tot += gp[ct];
                shared_gate_sc[row] = tot;
            }
            const bool has0 = (tid < E);
            const bool has1 = (tid + 256 < E);
            float s0 = -FLT_MAX, s1 = -FLT_MAX;
            if (has0)
            {
                const std::size_t i0 = static_cast<std::size_t>(row) * E + tid;
                s0 = router_partials[i0];
                for (int p = 1; p < router_sk; ++p)
                    s0 = __fadd_rn(s0, router_partials[static_cast<std::size_t>(p) * sk_stride + i0]);
            }
            if (has1)
            {
                const std::size_t i1 = static_cast<std::size_t>(row) * E + (tid + 256);
                s1 = router_partials[i1];
                for (int p = 1; p < router_sk; ++p)
                    s1 = __fadd_rn(s1, router_partials[static_cast<std::size_t>(p) * sk_stride + i1]);
            }

#if defined(__GFX9__)
            const int w = tid >> 6;
            const int l = tid & 63;
            float lm = fmaxf(s0, s1);
            #pragma unroll
            for (int o = 32; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor(lm, o, 64));
            if (l == 0) smem.topk.sm[w] = lm;
            __syncthreads();
            const float gmax = fmaxf(fmaxf(smem.topk.sm[0], smem.topk.sm[1]), fmaxf(smem.topk.sm[2], smem.topk.sm[3]));

            float v0 = has0 ? expf(s0 - gmax) : 0.0f;
            float v1 = has1 ? expf(s1 - gmax) : 0.0f;
            float ls = v0 + v1;
            #pragma unroll
            for (int o = 32; o > 0; o >>= 1) ls += __shfl_xor(ls, o, 64);
            if (l == 0) smem.topk.ss[w] = ls;
            __syncthreads();
            const float gsum = (smem.topk.ss[0] + smem.topk.ss[1]) + (smem.topk.ss[2] + smem.topk.ss[3]);
            const float inv_s = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            v0 = has0 ? (v0 * inv_s) : -1.0f;
            v1 = has1 ? (v1 * inv_s) : -1.0f;

            // Each of 4 waves extracts its local top_k with ZERO __syncthreads()!
            #pragma unroll 1
            for (int k = 0; k < top_k; ++k)
            {
                float bv = (v0 >= v1) ? v0 : v1;
                int be = (v0 >= v1) ? tid : (256 + tid);
                #pragma unroll
                for (int o = 32; o > 0; o >>= 1)
                {
                    const float ov = __shfl_xor(bv, o, 64);
                    const int oe = __shfl_xor(be, o, 64);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                if (l == 0) { smem.topk.wv[w][k] = bv; smem.topk.wi[w][k] = be; }
                if (be == tid) v0 = -1.0f;
                else if (be == 256 + tid) v1 = -1.0f;
            }
            __syncthreads();

            // Wave 0 merges 4*top_k (<=64) wave winners in 1 wave64 pass (ZERO barriers!)
            if (w == 0)
            {
                const int total_cand = 4 * top_k;
                float cv = (l < total_cand) ? smem.topk.wv[l / top_k][l % top_k] : -1.0f;
                int ce = (l < total_cand) ? smem.topk.wi[l / top_k][l % top_k] : 0x7fffffff;
                float my_w = 0.0f;
                int my_e = -1;
                #pragma unroll 1
                for (int k = 0; k < top_k; ++k)
                {
                    float bv = cv;
                    int be = ce;
                    #pragma unroll
                    for (int o = 32; o > 0; o >>= 1)
                    {
                        const float ov = __shfl_xor(bv, o, 64);
                        const int oe = __shfl_xor(be, o, 64);
                        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                    }
                    if (l == k) { my_w = bv; my_e = be; }
                    if (ce == be) { cv = -1.0f; ce = 0x7fffffff; }
                }
                float ts = (l < top_k) ? my_w : 0.0f;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) ts += __shfl_xor(ts, o, 64);
                const float ti = (inv.norm_topk_prob && ts > 0.0f) ? (1.0f / ts) : 1.0f;
                if (l < top_k)
                {
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + l;
                    inv.routing_indices_out[o] = static_cast<float>(my_e);
                    inv.routing_weights_out[o] = my_w * ti;
                    const bool is_local = (!local_mask || local_mask[my_e] != 0u);
                    if (is_local)
                        atomicAdd(&expert_counts[my_e], 1);
                    else if (inv.record_prefill_demand && inv.runtime_layer)
                        atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[my_e]), 1ull);
                }
            }
            __syncthreads();
#else
            float lm = fmaxf(s0, s1);
            lm = fmaxf(lm, shflXor32(lm, 16)); lm = fmaxf(lm, shflXor32(lm, 8));
            lm = fmaxf(lm, shflXor32(lm, 4));  lm = fmaxf(lm, shflXor32(lm, 2)); lm = fmaxf(lm, shflXor32(lm, 1));
            if (lane == 0) smem.topk.sm[sg] = lm;
            __syncthreads();
            if (tid < 8)
            {
                float t = smem.topk.sm[tid];
                t = fmaxf(t, __shfl_xor(t, 4, 8));
                t = fmaxf(t, __shfl_xor(t, 2, 8));
                t = fmaxf(t, __shfl_xor(t, 1, 8));
                smem.topk.sm[0] = t;
            }
            __syncthreads();
            const float gmax = smem.topk.sm[0];

            float v0 = has0 ? expf(s0 - gmax) : 0.0f;
            float v1 = has1 ? expf(s1 - gmax) : 0.0f;
            float ls = v0 + v1;
            ls += shflXor32(ls, 16); ls += shflXor32(ls, 8);
            ls += shflXor32(ls, 4);  ls += shflXor32(ls, 2); ls += shflXor32(ls, 1);
            if (lane == 0) smem.topk.ss[sg] = ls;
            __syncthreads();
            if (tid < 8)
            {
                float t = smem.topk.ss[tid];
                t += __shfl_xor(t, 4, 8);
                t += __shfl_xor(t, 2, 8);
                t += __shfl_xor(t, 1, 8);
                smem.topk.ss[0] = t;
            }
            __syncthreads();
            const float inv_s = (smem.topk.ss[0] > 0.0f) ? (1.0f / smem.topk.ss[0]) : 0.0f;
            v0 = has0 ? (v0 * inv_s) : -1.0f;
            v1 = has1 ? (v1 * inv_s) : -1.0f;

            #pragma unroll 1
            for (int k = 0; k < top_k; ++k)
            {
                const int pb = k & 1;
                float bv = (v0 >= v1) ? v0 : v1;
                int be = (v0 >= v1) ? tid : (256 + tid);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1)
                {
                    const float ov = __shfl_xor(bv, o, 32);
                    const int oe = __shfl_xor(be, o, 32);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                if (lane == 0) { smem.topk.sv[pb][sg] = bv; smem.topk.se[pb][sg] = be; }
                __syncthreads();
                float gv = smem.topk.sv[pb][0];
                int ge = smem.topk.se[pb][0];
                #pragma unroll
                for (int j = 1; j < 8; ++j)
                {
                    if (smem.topk.sv[pb][j] > gv || (smem.topk.sv[pb][j] == gv && smem.topk.se[pb][j] < ge))
                    { gv = smem.topk.sv[pb][j]; ge = smem.topk.se[pb][j]; }
                }
                if (tid == 0) { smem.topk.sw[k] = gv; smem.topk.si[k] = ge; }
                if (ge == tid) v0 = -1.0f;
                else if (ge == 256 + tid) v1 = -1.0f;
            }
            __syncthreads();
            if (tid == 0)
            {
                float ti = 1.0f;
                if (inv.norm_topk_prob)
                {
                    float ts = 0.0f;
                    for (int k = 0; k < top_k; ++k) ts += smem.topk.sw[k];
                    if (ts > 0.0f) ti = 1.0f / ts;
                }
                for (int k = 0; k < top_k; ++k)
                {
                    const int eid = smem.topk.si[k];
                    const std::size_t o = static_cast<std::size_t>(row) * top_k + k;
                    inv.routing_indices_out[o] = static_cast<float>(eid);
                    inv.routing_weights_out[o] = smem.topk.sw[k] * ti;
                    const bool is_local = (!local_mask || local_mask[eid] != 0u);
                    if (is_local)
                        atomicAdd(&expert_counts[eid], 1);
                    else if (inv.record_prefill_demand && inv.runtime_layer)
                        atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[eid]), 1ull);
                }
            }
            __syncthreads();
#endif
        }
    }

    // =========================================================================
    // Phase 4c: Single-CTA Prefix Sum + 4-Bucket Heavy-First Active-Expert
    //           Tile Directories (TM=16 for Gate/Up -> ctrl[2], TM=24 for Down -> ctrl[4])
    // =========================================================================
    __device__ __forceinline__ void phase4cBuildCompactDirectory(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        const std::int32_t *__restrict__ expert_counts,
        std::int32_t *__restrict__ expert_offsets,
        std::int32_t *__restrict__ write_heads,
        std::uint32_t *__restrict__ compact_tiles,
        std::int32_t *__restrict__ ctrl)
    {
        if (blockIdx.x != 0u) return;
        const int tid = freshTid();
        const int E = inv.num_experts;
        const int e0 = tid * 2;
        const int e1 = e0 + 1;
        const int c0 = (e0 < E) ? expert_counts[e0] : 0;
        const int c1 = (e1 < E) ? expert_counts[e1] : 0;

        const int sg = tid >> 5;
        const int ln = tid & 31;
        auto scanPair = [&](int &a, int &b) __attribute__((always_inline)) {
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1)
            {
                const int na = __shfl_up(a, off, 32);
                const int nb = __shfl_up(b, off, 32);
                if (ln >= off) { a += na; b += nb; }
            }
            if (ln == 31) { smem.scan.wave_tok[sg] = a; smem.scan.wave_tile[sg] = b; }
            __syncthreads();
            if (tid < 8)
            {
                int wa = smem.scan.wave_tok[tid];
                int wb = smem.scan.wave_tile[tid];
                #pragma unroll
                for (int off = 1; off < 8; off <<= 1)
                {
                    const int na = __shfl_up(wa, off, 8);
                    const int nb = __shfl_up(wb, off, 8);
                    if (tid >= off) { wa += na; wb += nb; }
                }
                smem.scan.wave_tok[tid] = wa;
                smem.scan.wave_tile[tid] = wb;
            }
            __syncthreads();
        };

        // Pass 0: Exact ascending-eid token prefix sum for expert_offsets, write_heads, and demand telemetry.
        int p_tok = c0 + c1;
        int dummy_zero = 0;
        scanPair(p_tok, dummy_zero);
        const int base_tok = (sg > 0) ? smem.scan.wave_tok[sg - 1] : 0;
        const int off0 = base_tok + p_tok - (c0 + c1);
        const int off1 = off0 + c0;
        if (e0 < E)
        {
            expert_offsets[e0] = off0;
            write_heads[e0] = off0;
            if (c0 > 0 && inv.record_prefill_demand && inv.runtime_layer)
            {
                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[e0]), static_cast<unsigned long long>(c0));
                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[e0]), static_cast<unsigned long long>(c0));
            }
        }
        if (e1 < E)
        {
            expert_offsets[e1] = off1;
            write_heads[e1] = off1;
            if (c1 > 0 && inv.record_prefill_demand && inv.runtime_layer)
            {
                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_histogram[e1]), static_cast<unsigned long long>(c1));
                atomicAdd(reinterpret_cast<unsigned long long *>(&inv.runtime_layer->prefill_local_histogram[e1]), static_cast<unsigned long long>(c1));
            }
        }
        if (tid == 255)
        {
            const int tot_tok = smem.scan.wave_tok[7];
            expert_offsets[E] = tot_tok;
            ctrl[3] = tot_tok;
        }
        __syncthreads();

        // Passes 1..8: 8-bucket heavy-first expert-grouped tile emission (keeps multi-tile experts adjacent
        // for L2 reuse while separating 1/2/3-4/5-7/8-11/12-15/16-31/32+ row tiles to eliminate tail stragglers).
        // Emits both TM=16 (for Gate/Up -> compact_tiles, ctrl[2]) and TM=24 (for Down -> compact_tiles_dn, ctrl[4]).
        const std::size_t tile_stride = static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.top_k) +
                                        static_cast<std::size_t>(E);
        std::uint32_t *compact_tiles_dn = compact_tiles + tile_stride;
        auto bucketOf = [](int c) __attribute__((always_inline)) -> int {
            if (c >= 32) return 0;
            if (c >= 16) return 1;
            if (c >= 12) return 2;
            if (c >= 8)  return 3;
            if (c >= 5)  return 4;
            if (c >= 3)  return 5;
            if (c == 2)  return 6;
            if (c == 1)  return 7;
            return -1;
        };
        const int b0_id = (e0 < E) ? bucketOf(c0) : -1;
        const int b1_id = (e1 < E) ? bucketOf(c1) : -1;
        int cur_base16 = 0;
        int cur_base24 = 0;
        #pragma unroll 1
        for (int b = 0; b < 8; ++b)
        {
            const int t16_0 = (b0_id == b) ? ((c0 + kMoETM - 1) / kMoETM) : 0;
            const int t16_1 = (b1_id == b) ? ((c1 + kMoETM - 1) / kMoETM) : 0;
            const int t24_0 = (b0_id == b) ? ((c0 + kMoEDnTM - 1) / kMoEDnTM) : 0;
            const int t24_1 = (b1_id == b) ? ((c1 + kMoEDnTM - 1) / kMoEDnTM) : 0;
            int p16 = t16_0 + t16_1;
            int p24 = t24_0 + t24_1;
            scanPair(p16, p24);
            const int s16 = cur_base16 + ((sg > 0) ? smem.scan.wave_tok[sg - 1] : 0) + p16 - (t16_0 + t16_1);
            const int s24 = cur_base24 + ((sg > 0) ? smem.scan.wave_tile[sg - 1] : 0) + p24 - (t24_0 + t24_1);
            if (t16_0 > 0)
            {
                for (int t = 0; t < t16_0; ++t)
                    compact_tiles[s16 + t] = static_cast<std::uint32_t>(e0) | (static_cast<std::uint32_t>(t * kMoETM) << 16u);
                for (int t = 0; t < t24_0; ++t)
                    compact_tiles_dn[s24 + t] = static_cast<std::uint32_t>(e0) | (static_cast<std::uint32_t>(t * kMoEDnTM) << 16u);
            }
            if (t16_1 > 0)
            {
                for (int t = 0; t < t16_1; ++t)
                    compact_tiles[s16 + t16_0 + t] = static_cast<std::uint32_t>(e1) | (static_cast<std::uint32_t>(t * kMoETM) << 16u);
                for (int t = 0; t < t24_1; ++t)
                    compact_tiles_dn[s24 + t24_0 + t] = static_cast<std::uint32_t>(e1) | (static_cast<std::uint32_t>(t * kMoEDnTM) << 16u);
            }
            cur_base16 += smem.scan.wave_tok[7];
            cur_base24 += smem.scan.wave_tile[7];
            __syncthreads();
        }
        if (tid == 255)
        {
            ctrl[2] = cur_base16;
            ctrl[4] = cur_base24;
        }
        __syncthreads();
    }

    // =========================================================================
    // Phase 5a: Lightweight Slot-Index Scatter (only 20 KB, zero A_q8 copy!)
    // =========================================================================
    __device__ __forceinline__ void phase5aScatterSlotIds(
        const PrefillHCFFNInvocation &inv,
        int live_rows,
        const uint8_t *__restrict__ local_mask)
    {
        const int total_slots = live_rows * inv.top_k;
        const int total_ctas = (total_slots + kThreads - 1) / kThreads;
        const int tid = freshTid();
        #pragma unroll 1
        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int slot = c * kThreads + tid;
            if (slot < total_slots)
            {
                const int eid = static_cast<int>(inv.routing_indices_out[slot]);
                if (eid >= 0 && eid < inv.num_experts && (!local_mask || local_mask[eid] != 0u))
                {
                    auto *sbase = static_cast<std::uint8_t *>(inv.scratch);
                    auto *write_heads = reinterpret_cast<std::int32_t *>(sbase + inv.scratch_off[15]);
                    auto *grouped_slot_ids = reinterpret_cast<std::int32_t *>(sbase + inv.scratch_off[17]);
                    const int pos = atomicAdd(&write_heads[eid], 1);
                    grouped_slot_ids[pos] = slot;
                }
            }
        }
    }

    // =========================================================================
    // Phase 6a: Shared Expert Split-K Reduce + SwiGLU + SingleQ8
    // =========================================================================
    __device__ __forceinline__ void phase6aSharedSwiGLUQ8(
        const PrefillHCFFNInvocation &inv,
        const float *__restrict__ gate_partials,
        const float *__restrict__ up_partials,
        int live_rows, int sh_sk,
        int8_t *__restrict__ act_q8,
        float *__restrict__ act_scales)
    {
        const int tid = freshTid();
        const int Fs = inv.shared_intermediate;
        const int bpr = Fs >> 5;
        const int total_blocks = live_rows * bpr;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;
        // Offset CTA start past P4b active CTAs so P4b and P6a execute concurrently on disjoint CTAs!
        const int gdim = static_cast<int>(gridDim.x);
        const int cta_off = ((inv.row_capacity + 3) >> 2) % gdim;
        const int c0 = (static_cast<int>(blockIdx.x) + gdim - cta_off) % gdim;

        for (int c = c0; c < total_ctas; c += gdim)
        {
            const int blk = c * 8 + sg;
            if (blk >= total_blocks) continue;
            const int row = blk / bpr;
            const int b = blk - row * bpr;
            const int col = b * 32 + lane;
            float g = 0.0f, u = 0.0f;
            for (int s = 0; s < sh_sk; ++s)
            {
                const std::size_t off = (static_cast<std::size_t>(s) * inv.row_capacity + row) * Fs + col;
                g += gate_partials[off];
                u += up_partials[off];
            }
            const float silu_g = g / (1.0f + __expf(-g));
            const float val = silu_g * u;
            const std::size_t eoff = static_cast<std::size_t>(row) * Fs + col;
            quantizeSubgroup32(val, act_q8, act_scales, nullptr, eoff, static_cast<std::size_t>(row) * bpr + b);
        }
    }

    // =========================================================================
    // Helper: Fast NT-Streamed Routed MoE Weight Block Fetch & Dot (Q4_1 / Q5_1 / Q8_0)
    // =========================================================================
    template <int CB>
    struct FastWeightBlock
    {
        uint4 p0{};
        uint4 p1{};
        uint32_t qh = 0u;
        uint32_t sc_mn = 0u; ///< Packed (primary | (secondary << 16)) to stay in 1 VGPR.
    };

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
                const std::uint32_t code = (loadGlobalU32Unaligned(
                    static_cast<const std::uint8_t *>(desc.scales) + (bit >> 3)) >> (bit & 7u)) & 0xFFFu;
                const std::size_t sb =
                    static_cast<std::size_t>((blk + ::llaminar2::nativeQuantisedLayoutPhase(desc.metadata_layout)) >> 3) *
                    static_cast<std::size_t>(n) + col;
                const auto m = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(
                    code, loadGlobalU32(static_cast<const std::uint32_t *>(desc.mins) + sb));
                raw.sc_mn = static_cast<std::uint32_t>(m.primary) |
                            (static_cast<std::uint32_t>(m.secondary) << 16u);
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
    }

    template <int CB>
    __device__ __forceinline__ void unpackFastWeightBlock(
        const FastWeightBlock<CB> &raw, int32_t w[8], float &wf_sc, float &wf_mn)
    {
        wf_sc = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn & 0xFFFFu)));
        if constexpr (CB == 5 || CB == 7)
            wf_mn = __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw.sc_mn >> 16u)));
        if constexpr (CB == 5)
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
        else if constexpr (CB == 7)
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
                w[g] = static_cast<int32_t>(lo | ((m_lo & 0x01010101u) << 4));
                w[g + 4] = static_cast<int32_t>(hi | ((m_hi & 0x01010101u) << 4));
#else
                w[g] = static_cast<int32_t>(lo | ((h_lo * 0x02040810u) & 0x10101010u));
                w[g + 4] = static_cast<int32_t>(hi | ((h_hi * 0x02040810u) & 0x10101010u));
#endif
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

    template <int CB, bool NT = false, bool UniformLayout = true>
    __device__ __forceinline__ void fetchFastWeightBlockPtrsU32(
        const uint8_t *payload,
        const uint16_t *scales,
        const uint16_t *mins,
        std::uint8_t metadata_layout,
        std::uint32_t lin,
        std::uint32_t blk,
        std::uint32_t uN,
        FastWeightBlock<CB> &raw)
    {
        if constexpr (CB == 5 || CB == 7)
        {
            if constexpr (CB == 5)
            {
                const std::uint32_t off_p = lin * 16u;
                raw.p0 = NT ? loadSAddrU4NT(payload, off_p) : loadSAddrU4(payload, off_p);
            }
            else
            {
                const std::uint32_t off_p = lin * 20u;
                raw.p0 = loadSAddrU4(payload, off_p);
                raw.qh = loadSAddrU32(payload, off_p + 16u);
            }
            const std::uint8_t layout = UniformLayout
                ? static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(metadata_layout))
                : metadata_layout;
            if (::llaminar2::nativeQuantisedLayoutRepresentation(layout) ==
                ::llaminar2::NativeQuantisedMetadataRepresentation::SuperblockCoded)
            {
                const std::uint32_t bit =
                    ::llaminar2::nativeQuantisedLayoutCodeBitShift(layout) + lin * 12u;
                const std::uint32_t code = (loadSAddrU32Unaligned(scales, bit >> 3) >> (bit & 7u)) & 0xFFFu;
                const std::uint32_t ublk = __builtin_amdgcn_readfirstlane(blk);
                const std::uint32_t sb_blk = (ublk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3;
                const std::uint32_t sb = (sb_blk - ublk) * uN + lin;
                const auto m = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(
                    code, loadSAddrU32(mins, sb * 4u));
                raw.sc_mn = static_cast<std::uint32_t>(m.primary) |
                            (static_cast<std::uint32_t>(m.secondary) << 16u);
            }
            else
            {
                const std::uint32_t off_s = lin * 2u;
                const std::uint16_t sc = loadSAddrU16(scales, off_s);
                const std::uint16_t mn = loadSAddrU16(mins, off_s);
                raw.sc_mn = static_cast<std::uint32_t>(sc) | (static_cast<std::uint32_t>(mn) << 16u);
            }
        }
        else if constexpr (CB == 19)
        {
            (void)mins; (void)metadata_layout; (void)blk; (void)uN;
            const std::uint32_t off_p = lin * 32u;
            raw.p0 = loadSAddrU4(payload, off_p);
            raw.p1 = loadSAddrU4(payload, off_p + 16u);
            raw.sc_mn = static_cast<std::uint32_t>(loadSAddrU16(scales, lin * 2u));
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
                const std::size_t bit =
                    static_cast<std::size_t>(::llaminar2::nativeQuantisedLayoutCodeBitShift(layout)) +
                    lin * 12u;
                const std::uint32_t code = (loadGlobalU32Unaligned(
                    reinterpret_cast<const std::uint8_t *>(scales) + (bit >> 3)) >> (bit & 7u)) & 0xFFFu;
                const std::size_t sb =
                    static_cast<std::size_t>((blk + ::llaminar2::nativeQuantisedLayoutPhase(layout)) >> 3) *
                    static_cast<std::size_t>(uN) + col;
                const auto m = ::llaminar2::native_quantised_superblock::decodeSuperblockMetadata<CB>(
                    code, loadGlobalU32(reinterpret_cast<const std::uint32_t *>(mins) + sb));
                raw.sc_mn = static_cast<std::uint32_t>(m.primary) |
                            (static_cast<std::uint32_t>(m.secondary) << 16u);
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
    }

    // =========================================================================
    // Phase 6b: Persistent Wave-Contiguous TM=16 KB=8/4 LDS Routed Gate+Up
    //   - On GFX9 fast path: Half-Wave Fused Gate(0..31) + Up(32..63) + inline
    //     SwiGLU + Q8_0 + A_sum (deletes 13.1MB/layer HBM traffic + Phase 7a + 1 barrier!)
    //   - Burst sA staging (1 vmcnt instead of 3) + 2-row interleaved v_dot4!
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk, int GateUpCB>
    __device__ __forceinline__ bool phase6bRoutedGateUp(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles)
    {
#if defined(__GFX9__)
        constexpr bool kFusedHalfWave = true;
        // Two-loop DualGU+HalfWave tail wins on large prefill chunks (ShortChunk == false, ~600 tiles, avg 10 rows/tile).
        // On ShortChunk (row_capacity <= 128, sparse 1-3 rows/tile), HalfWave gives 2.5x finer dynamic wave work-stealing
        // and keeps the ShortChunk binary compact (~84 KB, 68 VGPRs).
        constexpr bool kUseTwoLoopDualGU = (!GeneralCodebooks && !ShortChunk && GateUpCB == 5);
#else
        constexpr bool kFusedHalfWave = false;
        constexpr bool kUseTwoLoopDualGU = false;
#endif
        if (num_tiles <= 0) return kFusedHalfWave;
        const int N = __builtin_amdgcn_readfirstlane(inv.routed_intermediate);
        const int K = __builtin_amdgcn_readfirstlane(inv.hidden);
        const int bpr = __builtin_amdgcn_readfirstlane(K >> 5);
        const int top_k = __builtin_amdgcn_readfirstlane(inv.top_k);
        const auto *sb_const = static_cast<const std::uint8_t *>(inv.scratch);

        if constexpr (kUseTwoLoopDualGU)
        {
#if defined(__GFX9__)
            // Unified single-queue zero-spill Hybrid DualGU + HalfWave tail:
            //   All chunks (n_dual 64-col DualGU + optional 32-col HalfWave tail) share one
            //   heavy-first work queue so sibling waves claim (ti, ch=0/1/2) concurrently on
            //   hot L1/L2 mq8 rows, with 1-cycle ds_swizzle Q8 byte packing (0B spills).
            const int n_dual = __builtin_amdgcn_readfirstlane(N >> 6);
            const int has_tail = __builtin_amdgcn_readfirstlane(((N & 63) != 0) ? 1 : 0);
            const int n_chunks = __builtin_amdgcn_readfirstlane(n_dual + has_tail);
            const int bpr_n = __builtin_amdgcn_readfirstlane(N >> 5);
            const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
            const std::size_t gu_bytes = align64(max_slots * N * sizeof(float));
            const std::size_t q8_bytes = align64(max_slots * N);
            const std::size_t sc_bytes = align64(max_slots * bpr_n * sizeof(float));
            auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
            auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
            auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
            auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);

            const int total_work = __builtin_amdgcn_readfirstlane(num_tiles * n_chunks);
            #pragma unroll 1
            while (true)
            {
                const int tid = freshTid();
                const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
                const int lane = tid & 63;
                int wi = 0;
                if (lane == 0)
                {
                    auto *nt = reinterpret_cast<std::int32_t *>(static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
                    wi = atomicAdd(nt, 1);
                }
                wi = __builtin_amdgcn_readfirstlane(wi);
                if (wi >= total_work) break;

                const int ch = __builtin_amdgcn_readfirstlane(wi % n_chunks);
                const int ti = __builtin_amdgcn_readfirstlane(wi / n_chunks);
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
                    smem.moe.sIdx[wave][lane] = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane] / top_k;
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

                    FastWeightBlock<GateUpCB> gcur{}, ucur{};
                    std::uint32_t lin = static_cast<std::uint32_t>(col);
                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    if (bpr > 0)
                    {
                        fetchFastWeightBlockPtrsU32<GateUpCB, true>(wgp, wgs, wgm, wg_lay, lin, 0u, uN, gcur);
                        fetchFastWeightBlockPtrsU32<GateUpCB, true>(wup, wus, wum, wu_lay, lin, 0u, uN, ucur);
                    }

                    #pragma unroll 1
                    for (int b0 = 0; b0 < bpr; b0 += 8)
                    {
                        const int kb_len = __builtin_amdgcn_readfirstlane(min(8, bpr - b0));
                        {
                            const int slane = freshTid() & 63;
                            const auto *mq8 = reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]);
                            const auto *msc = reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]);
                            const auto *msm = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[3]);
                            const int total_m = rows * kb_len;
                            int4 p0_0{}, p1_0{}, p0_1{}, p1_1{};
                            float sc0 = 0.0f, sc1 = 0.0f;
                            std::int32_t sm0 = 0, sm1 = 0;
                            int kb0 = 0, r0i = 0, kb1 = 0, r1i = 0;
                            const bool v0 = (slane < total_m);
                            const bool v1 = (slane + 64 < total_m);
                            if (v0)
                            {
                                kb0 = (kb_len == 8) ? (slane & 7) : (slane % kb_len);
                                r0i = (kb_len == 8) ? (slane >> 3) : (slane / kb_len);
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb0);
                                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                                p0_0 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_0 = make_int4(u1.x, u1.y, u1.z, u1.w);
                                sc0 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                                sm0 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                            }
                            if (v1)
                            {
                                const int i1 = slane + 64;
                                kb1 = (kb_len == 8) ? (i1 & 7) : (i1 % kb_len);
                                r1i = (kb_len == 8) ? (i1 >> 3) : (i1 / kb_len);
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r1i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb1);
                                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                                p0_1 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                                sc1 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                                sm1 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                            }
                            if (v0)
                            {
                                smem.moe.sA[wave][kb0].a[r0i][0] = p0_0;
                                smem.moe.sA[wave][kb0].a[r0i][1] = p1_0;
                                smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                            }
                            if (v1)
                            {
                                smem.moe.sA[wave][kb1].a[r1i][0] = p0_1;
                                smem.moe.sA[wave][kb1].a[r1i][1] = p1_1;
                                smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
                            }
                        }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const int b = b0 + kb;
                            int32_t wg[8], wu[8];
                            float g_sc = 0.0f, g_mn = 0.0f, u_sc = 0.0f, u_mn = 0.0f;
                            unpackFastWeightBlock<GateUpCB>(gcur, wg, g_sc, g_mn);
                            unpackFastWeightBlock<GateUpCB>(ucur, wu, u_sc, u_mn);
                            const bool has_next_b = (b + 1 < bpr);
                            lin += has_next_b ? uN : 0u;
                            const std::uint32_t next_b = static_cast<std::uint32_t>(has_next_b ? (b + 1) : b);
                            fetchFastWeightBlockPtrsU32<GateUpCB, true>(wgp, wgs, wgm, wg_lay, lin, next_b, uN, gcur);
                            fetchFastWeightBlockPtrsU32<GateUpCB, true>(wup, wus, wum, wu_lay, lin, next_b, uN, ucur);
                            staticFor<kMoETM>([&](auto R) {
                                constexpr int r = R.value;
                                if (r < rows)
                                {
                                    const int4 a0 = smem.moe.sA[wave][kb].a[r][0];
                                    const int4 a1 = smem.moe.sA[wave][kb].a[r][1];
                                    const float2 mt = smem.moe.sMeta[wave][kb][r];
                                    int32_t dg = rocm_integer_contract::signedDot4(a0.x, wg[0], 0);
                                    int32_t du = rocm_integer_contract::signedDot4(a0.x, wu[0], 0);
                                    dg = rocm_integer_contract::signedDot4(a0.y, wg[1], dg);
                                    du = rocm_integer_contract::signedDot4(a0.y, wu[1], du);
                                    dg = rocm_integer_contract::signedDot4(a0.z, wg[2], dg);
                                    du = rocm_integer_contract::signedDot4(a0.z, wu[2], du);
                                    dg = rocm_integer_contract::signedDot4(a0.w, wg[3], dg);
                                    du = rocm_integer_contract::signedDot4(a0.w, wu[3], du);
                                    dg = rocm_integer_contract::signedDot4(a1.x, wg[4], dg);
                                    du = rocm_integer_contract::signedDot4(a1.x, wu[4], du);
                                    dg = rocm_integer_contract::signedDot4(a1.y, wg[5], dg);
                                    du = rocm_integer_contract::signedDot4(a1.y, wu[5], du);
                                    dg = rocm_integer_contract::signedDot4(a1.z, wg[6], dg);
                                    du = rocm_integer_contract::signedDot4(a1.z, wu[6], du);
                                    dg = rocm_integer_contract::signedDot4(a1.w, wg[7], dg);
                                    du = rocm_integer_contract::signedDot4(a1.w, wu[7], du);
                                    accG[r] = fmaf(mt.x, fmaf(g_sc, static_cast<float>(dg), g_mn * mt.y), accG[r]);
                                    accU[r] = fmaf(mt.x, fmaf(u_sc, static_cast<float>(du), u_mn * mt.y), accU[r]);
                                }
                            });
                        }
                    }

                    // Rolled 2x8 SwiGLU + Q8_0 + A_sum epilogue via sA[wave] with 1-cycle ds_swizzle pack.
                    auto *sGU = reinterpret_cast<float (*)[8][64]>(smem.moe.sA[wave]);
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int nc = ch * 2 + half;
                    const int ecol = nc * 32 + l32;
                    #pragma unroll 1
                    for (int grp = 0; grp < 2; ++grp)
                    {
                        const int rbase = grp * 8;
                        if (rbase >= rows) break;
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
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
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                        const int glim = min(8, rows - rbase);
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
                    const DeviceNativeQuantisedMatrixDesc &sel_desc = is_up ? udesc : gdesc;
                    if (sel_desc.codebook_id != GateUpCB) __builtin_trap();
                    const uint8_t *wp = sel_desc.payload;
                    const uint16_t *ws = static_cast<const uint16_t *>(sel_desc.scales);
                    const uint16_t *wm = static_cast<const uint16_t *>(sel_desc.mins);
                    const std::uint8_t w_lay = sel_desc.metadata_layout;

                    float acc[kMoETM];
                    staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                    FastWeightBlock<GateUpCB> wcur{};
                    std::uint32_t lin = static_cast<std::uint32_t>(col);
                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    if (bpr > 0)
                        fetchFastWeightBlockPtrsU32<GateUpCB, true>(wp, ws, wm, w_lay, lin, 0u, uN, wcur);

                    #pragma unroll 1
                    for (int b0 = 0; b0 < bpr; b0 += 8)
                    {
                        const int kb_len = __builtin_amdgcn_readfirstlane(min(8, bpr - b0));
                        {
                            const int slane = freshTid() & 63;
                            const auto *mq8 = reinterpret_cast<const int8_t *>(sb_const + inv.scratch_off[1]);
                            const auto *msc = reinterpret_cast<const float *>(sb_const + inv.scratch_off[2]);
                            const auto *msm = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[3]);
                            const int total_m = rows * kb_len;
                            int4 p0_0{}, p1_0{}, p0_1{}, p1_1{};
                            float sc0 = 0.0f, sc1 = 0.0f;
                            std::int32_t sm0 = 0, sm1 = 0;
                            int kb0 = 0, r0i = 0, kb1 = 0, r1i = 0;
                            const bool v0 = (slane < total_m);
                            const bool v1 = (slane + 64 < total_m);
                            if (v0)
                            {
                                kb0 = (kb_len == 8) ? (slane & 7) : (slane % kb_len);
                                r0i = (kb_len == 8) ? (slane >> 3) : (slane / kb_len);
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb0);
                                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                                p0_0 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_0 = make_int4(u1.x, u1.y, u1.z, u1.w);
                                sc0 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                                sm0 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                            }
                            if (v1)
                            {
                                const int i1 = slane + 64;
                                kb1 = (kb_len == 8) ? (i1 & 7) : (i1 % kb_len);
                                r1i = (kb_len == 8) ? (i1 >> 3) : (i1 / kb_len);
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r1i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb1);
                                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                                p0_1 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                                sc1 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                                sm1 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                            }
                            if (v0)
                            {
                                smem.moe.sA[wave][kb0].a[r0i][0] = p0_0;
                                smem.moe.sA[wave][kb0].a[r0i][1] = p1_0;
                                smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                            }
                            if (v1)
                            {
                                smem.moe.sA[wave][kb1].a[r1i][0] = p0_1;
                                smem.moe.sA[wave][kb1].a[r1i][1] = p1_1;
                                smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
                            }
                        }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const int b = b0 + kb;
                            int32_t w[8];
                            float wf_sc = 0.0f, wf_mn = 0.0f;
                            unpackFastWeightBlock<GateUpCB>(wcur, w, wf_sc, wf_mn);
                            const bool has_next_b = (b + 1 < bpr);
                            lin += has_next_b ? uN : 0u;
                            const std::uint32_t next_b = static_cast<std::uint32_t>(has_next_b ? (b + 1) : b);
                            fetchFastWeightBlockPtrsU32<GateUpCB, true>(wp, ws, wm, w_lay, lin, next_b, uN, wcur);

                            staticFor<kMoETM / 2>([&](auto P) {
                                constexpr int r0 = P.value * 2;
                                if (rows > r0)
                                {
                                    const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                    const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                    const float2 m0 = smem.moe.sMeta[wave][kb][r0];
                                    const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                    const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                    const float2 m1 = smem.moe.sMeta[wave][kb][r0 + 1];
                                    int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                    int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                    d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                    acc[r0] = fmaf(m0.x, fmaf(wf_sc, static_cast<float>(d0), wf_mn * m0.y), acc[r0]);
                                    acc[r0 + 1] = fmaf(m1.x, fmaf(wf_sc, static_cast<float>(d1), wf_mn * m1.y), acc[r0 + 1]);
                                }
                            });
                        }
                    }

                    auto *sEx = reinterpret_cast<float (*)[16][32]>(smem.moe.sA[wave]);
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int ecol = n_dual * 64 + l32;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                    });
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    #pragma unroll 1
                    for (int r = half; r < rows; r += 2)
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
                        const std::size_t slot = static_cast<std::size_t>(off + frow + r);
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
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                }
            }
            return true;
#endif
        }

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

            const int nc = __builtin_amdgcn_readfirstlane(wi % n_chunks);
            const int ti = __builtin_amdgcn_readfirstlane(wi / n_chunks);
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
                    smem.moe.sIdx[wave][lane] = reinterpret_cast<const std::int32_t *>(sb_const + inv.scratch_off[17])[off + frow + lane] / top_k;
            }
#if defined(__GFX9__)
            __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
            __syncwarp();
#endif

            const DeviceNativeQuantisedMatrixDesc gdesc = bank_experts ? bank_experts[eid].gate : inv.direct_gate_descs[eid];
            const DeviceNativeQuantisedMatrixDesc udesc = bank_experts ? bank_experts[eid].up : inv.direct_up_descs[eid];

            if constexpr (!GeneralCodebooks)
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

                FastWeightBlock<GateUpCB> wcur{};
                FastWeightBlock<GateUpCB> wnxt{};
                std::uint32_t lin = static_cast<std::uint32_t>(col);
                const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                if (owns && bpr > 0)
                    fetchFastWeightBlockPtrsU32<GateUpCB, true, false>(wp, ws, wm, w_lay, lin, 0u, uN, wcur);
                if constexpr (kFusedHalfWave)
                {
                    if (owns && bpr > 1)
                        fetchFastWeightBlockPtrsU32<GateUpCB, true, false>(wp, ws, wm, w_lay, lin + uN, 1u, uN, wnxt);
                }

                if constexpr (kMoEGUKB == 8 && kMoEWave == 64)
                {
#if defined(__GFX9__)
                    // GFX9 Coalesced KB=8 burst staging (8 contiguous K-blocks per scattered token = 256B burst)
                    // with +16B padded sA stride (zero LDS bank conflicts), NT weight loads, and pre-dot sMeta loads.
                    #pragma unroll 1
                    for (int b0 = 0; b0 < bpr; b0 += 8)
                    {
                        const int kb_len = __builtin_amdgcn_readfirstlane(min(8, bpr - b0));
                        {
                            const int slane = freshTid() & 63;
                            const auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                            const auto *mq8 = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[1]);
                            const auto *msc = reinterpret_cast<const float *>(sb + inv.scratch_off[2]);
                            const auto *msm = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[3]);
                            const int total_m = rows * kb_len;
                            int4 p0_0{}, p1_0{}, p0_1{}, p1_1{};
                            float sc0 = 0.0f, sc1 = 0.0f;
                            std::int32_t sm0 = 0, sm1 = 0;
                            int kb0 = 0, r0i = 0, kb1 = 0, r1i = 0;
                            const bool v0 = (slane < total_m);
                            const bool v1 = (slane + 64 < total_m);
                            if (v0)
                            {
                                kb0 = (kb_len == 8) ? (slane & 7) : (slane % kb_len);
                                r0i = (kb_len == 8) ? (slane >> 3) : (slane / kb_len);
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb0);
                                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                                p0_0 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_0 = make_int4(u1.x, u1.y, u1.z, u1.w);
                                sc0 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                                sm0 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                            }
                            if (v1)
                            {
                                const int i1 = slane + 64;
                                kb1 = (kb_len == 8) ? (i1 & 7) : (i1 % kb_len);
                                r1i = (kb_len == 8) ? (i1 >> 3) : (i1 / kb_len);
                                const std::uint32_t alin = static_cast<std::uint32_t>(smem.moe.sIdx[wave][r1i]) * static_cast<std::uint32_t>(bpr) + static_cast<std::uint32_t>(b0 + kb1);
                                const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                                const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                                p0_1 = make_int4(u0.x, u0.y, u0.z, u0.w); p1_1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                                sc1 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                                sm1 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                            }
                            if (v0)
                            {
                                smem.moe.sA[wave][kb0].a[r0i][0] = p0_0;
                                smem.moe.sA[wave][kb0].a[r0i][1] = p1_0;
                                smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                            }
                            if (v1)
                            {
                                smem.moe.sA[wave][kb1].a[r1i][0] = p0_1;
                                smem.moe.sA[wave][kb1].a[r1i][1] = p1_1;
                                smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
                            }
                        }
                        __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const int b = b0 + kb;
                            int32_t w[8];
                            float wf_sc = 0.0f, wf_mn = 0.0f;
                            unpackFastWeightBlock<GateUpCB>(wcur, w, wf_sc, wf_mn);
                            lin += uN;
                            if constexpr (kFusedHalfWave)
                            {
                                wcur = wnxt;
                                if (owns && b + 2 < bpr)
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, false>(wp, ws, wm, w_lay, lin + uN, static_cast<std::uint32_t>(b + 2), uN, wnxt);
                            }
                            else
                            {
                                if (owns && b + 1 < bpr)
                                    fetchFastWeightBlockPtrsU32<GateUpCB, true, false>(wp, ws, wm, w_lay, lin, static_cast<std::uint32_t>(b + 1), uN, wcur);
                            }

                            staticFor<kMoETM / 2>([&](auto P) {
                                constexpr int r0 = P.value * 2;
                                if (rows > r0)
                                {
                                    const int4 a00 = smem.moe.sA[wave][kb].a[r0][0];
                                    const int4 a01 = smem.moe.sA[wave][kb].a[r0][1];
                                    const float2 m0 = smem.moe.sMeta[wave][kb][r0];
                                    const int4 a10 = smem.moe.sA[wave][kb].a[r0 + 1][0];
                                    const int4 a11 = smem.moe.sA[wave][kb].a[r0 + 1][1];
                                    const float2 m1 = smem.moe.sMeta[wave][kb][r0 + 1];
                                    int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                    int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                    d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                    if constexpr (GateUpCB == 19)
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
                            });
                        }
                    }
#endif
                }
                else
                {
#if !defined(__GFX9__)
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
                            unpackFastWeightBlock<GateUpCB>(wcur, w, wf_sc, wf_mn);
                            lin += N;
                            if (owns && b + 1 < bpr)
                                fetchFastWeightBlockPtrs<GateUpCB>(wp, ws, wm, w_lay, static_cast<std::size_t>(lin), static_cast<std::uint32_t>(b + 1), static_cast<std::uint32_t>(col), uN, wcur);

                            staticFor<kMoETM / 2>([&](auto P) {
                                constexpr int r0 = P.value * 2;
                                if (rows > r0)
                                {
                                    const int4 a00 = smem.moe.sA[wave][kb][r0][0];
                                    const int4 a01 = smem.moe.sA[wave][kb][r0][1];
                                    const float2 m0 = smem.moe.sMeta[wave][kb][r0];
                                    const int4 a10 = smem.moe.sA[wave][kb][r0 + 1][0];
                                    const int4 a11 = smem.moe.sA[wave][kb][r0 + 1][1];
                                    const float2 m1 = smem.moe.sMeta[wave][kb][r0 + 1];
                                    int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                    int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                    d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                    if constexpr (GateUpCB == 19)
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
                            });
                        }
                    }
#endif
                }

                if constexpr (kFusedHalfWave)
                {
                    // Wave-local 64-lane dual-half LDS exchange:
                    //   smem.moe.sA[wave] = 4,096 B == float sEx[2][16][32] (Gate in [0], Up in [1])!
                    //   All 64 lanes stay active: lanes 0..31 quantize even rows, lanes 32..63 odd rows
                    //   -> 2x faster SwiGLU+Q8+A_sum and ~5,000 fewer I-cache instructions!
                    auto *sEx = reinterpret_cast<float (*)[16][32]>(smem.moe.sA[wave]);
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int ecol = nc * 32 + l32;
                    const int bpr_n = N >> 5;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                    });
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                    const std::size_t gu_bytes = align64(max_slots * N * sizeof(float));
                    const std::size_t q8_bytes = align64(max_slots * N);
                    const std::size_t sc_bytes = align64(max_slots * (N >> 5) * sizeof(float));
                    auto *b2 = static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                    auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                    auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                    auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);

                    #pragma unroll 1
                    for (int r = half; r < rows; r += 2)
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
                        const std::size_t slot = static_cast<std::size_t>(off + frow + r);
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
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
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
            else
            {
                // Universal all-19-codebook LDS-staged Gate+Up (16x weight & decode reuse,
                // hoisted kind, burst KB=8 GFX9 staging, 2-row interleaved branchless v_dot4,
                // plus fused HalfWave SwiGLU+Q8_0+A_sum on GFX9 eliminating 13.1MB/layer HBM!).
                const bool is_up = kFusedHalfWave ? (lane >= 32) : ((nc * kMoEWave + lane) >= N);
                const int col = kFusedHalfWave
                    ? (nc * 32 + (lane & 31))
                    : (is_up ? (nc * kMoEWave + lane - N) : (nc * kMoEWave + lane));
                const bool owns = kFusedHalfWave ? true : ((nc * kMoEWave + lane) < 2 * N);
                const DeviceNativeQuantisedMatrixDesc desc = is_up ? udesc : gdesc;
                const std::uint32_t gkind = __builtin_amdgcn_readfirstlane(
                    prefill_universal::codebookContributionKind(gdesc.codebook_id));
                const std::uint32_t ukind = __builtin_amdgcn_readfirstlane(
                    prefill_universal::codebookContributionKind(udesc.codebook_id));
                const std::uint32_t kind = is_up ? ukind : gkind;
                const bool need_sum = (gkind == prefill_universal::kKindSingleAsym ||
                                       ukind == prefill_universal::kKindSingleAsym);

                auto *sb = static_cast<std::uint8_t *>(inv.scratch);
                const auto *mq8 = reinterpret_cast<const int8_t *>(sb + inv.scratch_off[1]);
                const auto *msc = reinterpret_cast<const float *>(sb + inv.scratch_off[2]);
                const auto *msm = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[3]);

                float acc[kMoETM];
                staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                #pragma unroll 1
                for (int b0 = 0; b0 < bpr; b0 += kMoEGUKB)
                {
                    const int kb_len = __builtin_amdgcn_readfirstlane(min(kMoEGUKB, bpr - b0));
                    const int total_m = rows * kb_len;
#if defined(__GFX9__)
                    {
                        const int slane = freshTid() & 63;
                        int4 p0_0{}, p1_0{}, p0_1{}, p1_1{};
                        float sc0 = 0.0f, sc1 = 0.0f;
                        std::int32_t sm0 = 0, sm1 = 0;
                        int kb0 = 0, r0i = 0, kb1 = 0, r1i = 0;
                        const bool v0 = (slane < total_m);
                        const bool v1 = (slane + 64 < total_m);
                        if (v0)
                        {
                            kb0 = (kb_len == 8) ? (slane & 7) : (slane % kb_len);
                            r0i = (kb_len == 8) ? (slane >> 3) : (slane / kb_len);
                            const std::uint32_t alin =
                                static_cast<std::uint32_t>(smem.moe.sIdx[wave][r0i]) * static_cast<std::uint32_t>(bpr) +
                                static_cast<std::uint32_t>(b0 + kb0);
                            const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                            const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                            p0_0 = make_int4(u0.x, u0.y, u0.z, u0.w);
                            p1_0 = make_int4(u1.x, u1.y, u1.z, u1.w);
                            sc0 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                            if (need_sum)
                                sm0 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                        }
                        if (v1)
                        {
                            const int i1 = slane + 64;
                            kb1 = (kb_len == 8) ? (i1 & 7) : (i1 % kb_len);
                            r1i = (kb_len == 8) ? (i1 >> 3) : (i1 / kb_len);
                            const std::uint32_t alin =
                                static_cast<std::uint32_t>(smem.moe.sIdx[wave][r1i]) * static_cast<std::uint32_t>(bpr) +
                                static_cast<std::uint32_t>(b0 + kb1);
                            const uint4 u0 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u);
                            const uint4 u1 = loadSAddrU4(readfirstlanePtr(mq8), alin * 32u + 16u);
                            p0_1 = make_int4(u0.x, u0.y, u0.z, u0.w);
                            p1_1 = make_int4(u1.x, u1.y, u1.z, u1.w);
                            sc1 = __uint_as_float(loadSAddrU32(readfirstlanePtr(msc), alin * 4u));
                            if (need_sum)
                                sm1 = static_cast<std::int32_t>(loadSAddrU32(readfirstlanePtr(msm), alin * 4u));
                        }
                        if (v0)
                        {
                            smem.moe.sA[wave][kb0].a[r0i][0] = p0_0;
                            smem.moe.sA[wave][kb0].a[r0i][1] = p1_0;
                            smem.moe.sMeta[wave][kb0][r0i] = make_float2(sc0, static_cast<float>(sm0));
                        }
                        if (v1)
                        {
                            smem.moe.sA[wave][kb1].a[r1i][0] = p0_1;
                            smem.moe.sA[wave][kb1].a[r1i][1] = p1_1;
                            smem.moe.sMeta[wave][kb1][r1i] = make_float2(sc1, static_cast<float>(sm1));
                        }
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                    for (int idx = lane; idx < total_m; idx += kMoEWave)
                    {
                        const int kb = (kb_len == kMoEGUKB) ? (idx & (kMoEGUKB - 1)) : (idx % kb_len);
                        const int r_i = (kb_len == kMoEGUKB) ? (idx / kMoEGUKB) : (idx / kb_len);
                        const std::size_t alin =
                            static_cast<std::size_t>(smem.moe.sIdx[wave][r_i]) * static_cast<std::size_t>(bpr) +
                            static_cast<std::size_t>(b0 + kb);
                        const int4 *ap = reinterpret_cast<const int4 *>(mq8 + alin * 32u);
                        smem.moe.sA[wave][kb][r_i][0] = ap[0];
                        smem.moe.sA[wave][kb][r_i][1] = ap[1];
                        smem.moe.sMeta[wave][kb][r_i] = make_float2(
                            msc[alin], need_sum ? static_cast<float>(msm[alin]) : 0.0f);
                    }
                    __syncwarp();
#endif

                    if (owns && kb_len > 0)
                    {
                        #pragma unroll 1
                        for (int kb = 0; kb < kb_len; ++kb)
                        {
                            const prefill_universal::UniversalDecodedBlock blk =
                                prefill_universal::decodeUniversalWeightBlock<true, false>(
                                    decoder, desc, static_cast<std::uint32_t>(b0 + kb),
                                    static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                            prefill_universal::universalAccumulateRows<kMoETM>(
                                acc, rows, blk, kind,
                                [&](int r) __attribute__((always_inline)) -> int4 {
#if defined(__GFX9__)
                                    return smem.moe.sA[wave][kb].a[r][0];
#else
                                    return smem.moe.sA[wave][kb][r][0];
#endif
                                },
                                [&](int r) __attribute__((always_inline)) -> int4 {
#if defined(__GFX9__)
                                    return smem.moe.sA[wave][kb].a[r][1];
#else
                                    return smem.moe.sA[wave][kb][r][1];
#endif
                                },
                                [&](int r) __attribute__((always_inline)) -> float2 {
                                    return smem.moe.sMeta[wave][kb][r];
                                });
                        }
                    }
#if defined(__GFX9__)
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
                    __syncwarp();
#endif
                }

                if constexpr (kFusedHalfWave)
                {
#if defined(__GFX9__)
                    auto *sEx = reinterpret_cast<float (*)[16][32]>(smem.moe.sA[wave]);
                    const int el = freshTid() & 63;
                    const int half = el >> 5;
                    const int l32 = el & 31;
                    const int ecol = nc * 32 + l32;
                    const int bpr_n = N >> 5;
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
                    staticFor<kMoETM>([&](auto R) {
                        if (R.value < rows) sEx[half][R.value][l32] = acc[R.value];
                    });
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

                    const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * top_k;
                    const std::size_t gu_bytes = align64(max_slots * N * sizeof(float));
                    const std::size_t q8_bytes = align64(max_slots * N);
                    const std::size_t sc_bytes = align64(max_slots * (N >> 5) * sizeof(float));
                    auto *b2 = sb + inv.scratch_off[23];
                    auto *act_q8 = reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes);
                    auto *act_sc = reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes);
                    auto *act_sm = reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);

                    #pragma unroll 1
                    for (int r = half; r < rows; r += 2)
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
                        const std::size_t slot = static_cast<std::size_t>(off + frow + r);
                        const std::int32_t qi = static_cast<std::int32_t>(static_cast<std::uint8_t>(q));
                        const std::uint32_t b0v = static_cast<std::uint32_t>(qi);
                        const std::uint32_t b1v = static_cast<std::uint32_t>(fastXorI32<1>(qi));
                        const std::uint32_t b2v = static_cast<std::uint32_t>(fastXorI32<2>(qi));
                        const std::uint32_t b3v = static_cast<std::uint32_t>(fastXorI32<3>(qi));
                        if ((l32 & 3) == 0)
                            *reinterpret_cast<std::uint32_t *>(act_q8 + slot * N + ecol) =
                                b0v | (b1v << 8) | (b2v << 16) | (b3v << 24);
                        if (l32 == 0)
                        {
                            const std::size_t blk_i = slot * bpr_n + nc;
                            act_sc[blk_i] = sc;
                            act_sm[blk_i] = s;
                        }
                    }
                    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
                }
                else if (owns)
                {
                    __asm__ volatile("" ::: "memory");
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

    // =========================================================================
    // Phase 7a: Routed SwiGLU + SingleQ8 + A_sum over ONLY exact total_active_tokens
    // =========================================================================
    __device__ __forceinline__ void phase7aRoutedSwiGLUQ8Sum(
        const PrefillHCFFNInvocation &inv,
        int total_active_tokens,
        const float *__restrict__ gate_out,
        const float *__restrict__ up_out,
        int8_t *__restrict__ act_q8,
        float *__restrict__ act_scales,
        std::int32_t *__restrict__ act_sums)
    {
        if (total_active_tokens <= 0) return;
        const int tid = freshTid();
        const int Fr = inv.routed_intermediate;
        const int bpr = Fr >> 5;
        const int total_blocks = total_active_tokens * bpr;
        const int sg = tid >> 5;
        const int lane = tid & 31;
        const int total_ctas = (total_blocks + 7) / 8;

        for (int c = static_cast<int>(blockIdx.x); c < total_ctas; c += static_cast<int>(gridDim.x))
        {
            const int blk = c * 8 + sg;
            if (blk >= total_blocks) continue;
            const int tok = blk / bpr;
            const int b = blk - tok * bpr;
            const int col = b * 32 + lane;
            const std::size_t off = static_cast<std::size_t>(tok) * Fr + col;
            const float g = gate_out[off];
            const float u = up_out[off];
            const float val = (g / (1.0f + __expf(-g))) * u;
            quantizeSubgroup32(val, act_q8, act_scales, act_sums, off, static_cast<std::size_t>(tok) * bpr + b);
        }
    }

    // =========================================================================
    // Phase 8: 1-CTA-per-Tile 1280-Col Streaming KB=5 TM=24(C1)/16(C2) Routed MoE Down
    //   Cuts act_q8 re-staging from 5x/10x -> 2x and eliminates extra multi-tile weight reads!
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk, int DownCB>
    __device__ __forceinline__ void phase8RoutedDown(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        rocm_q8_residual::NativeDecoder &decoder,
        const DeviceMoEExpertDescriptor *__restrict__ bank_experts,
        int num_tiles_16,
        int num_tiles_24)
    {
        const int N = inv.hidden;
        const int K = inv.routed_intermediate;
        const int bpr = K >> 5;
        const bool use_tm24 = (!GeneralCodebooks && !ShortChunk && bpr == kMoEKB);
        const int num_tiles = use_tm24 ? num_tiles_24 : num_tiles_16;
        if (num_tiles <= 0) return;
        const std::size_t tile_stride = static_cast<std::size_t>(inv.row_capacity) * static_cast<std::size_t>(inv.top_k) +
                                        static_cast<std::size_t>(inv.num_experts);
        // 1280 cols/work-item (5x256): cuts act_q8 staging from 5x(C1)/10x(C2) -> 2x while preserving full grid balance!
        const int kDownChunkCols = kThreads * 5;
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

            constexpr int kFastTM = (!GeneralCodebooks && !ShortChunk) ? kMoEDnTM : kMoETM;
            const int cur_tm = use_tm24 ? kFastTM : kMoETM;
            int eid, frow, off, rows;
            {
                auto *sb = static_cast<const std::uint8_t *>(inv.scratch);
                const auto *tiles_ptr = reinterpret_cast<const std::uint32_t *>(sb + inv.scratch_off[16]) +
                                        (use_tm24 ? tile_stride : 0u);
                const std::uint32_t pt = __builtin_amdgcn_readfirstlane(tiles_ptr[ti]);
                eid = static_cast<int>(pt & 0xFFFFu);
                frow = static_cast<int>(pt >> 16u);
                const int cnt = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[13])[eid]);
                off = __builtin_amdgcn_readfirstlane(
                    reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[14])[eid]);
                rows = __builtin_amdgcn_readfirstlane(min(cur_tm, cnt - frow));
                if (tid0 < rows)
                {
                    const int orig_slot = reinterpret_cast<const std::int32_t *>(sb + inv.scratch_off[17])[off + frow + tid0];
                    smem.moe_dn.sSlot[tid0] = orig_slot;
                    if (!inv.route_partials_internal_fp16)
                        smem.moe_dn.sW[tid0] = inv.routing_weights_out[orig_slot];
                }
            }
            const DeviceNativeQuantisedMatrixDesc desc = bank_experts ? bank_experts[eid].down : inv.direct_down_descs[eid];

            if constexpr (!GeneralCodebooks)
            {
                if (desc.codebook_id != DownCB) __builtin_trap();
                if (bpr == kMoEKB)
                {
                    // Hoist col_init kb=0 weight HBM fetch BEFORE sA staging so it overlaps with sA loads + __syncthreads()!
                    const uint8_t *wp = readfirstlanePtr(desc.payload);
                    const uint16_t *ws = readfirstlanePtr(static_cast<const uint16_t *>(desc.scales));
                    const uint16_t *wm = readfirstlanePtr(static_cast<const uint16_t *>(desc.mins));
                    const std::uint8_t w_lay = static_cast<std::uint8_t>(__builtin_amdgcn_readfirstlane(desc.metadata_layout));
                    const std::uint32_t uN = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(N));
                    FastWeightBlock<DownCB> wcur{};
                    {
                        const int col_init = col_start + freshTid();
                        if (col_init < col_end)
                            fetchFastWeightBlockPtrsU32<DownCB, true>(wp, ws, wm, w_lay, static_cast<std::uint32_t>(col_init), 0u, uN, wcur);
                    }
                    // Exact K=160 (bpr=5=KB): single burst-staged pass for ALL 5 K-blocks (1 vmcnt instead of 3!)
                    const int total_m = rows * kMoEKB;
                    if (tid0 < total_m)
                    {
                        const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                        const std::size_t gu_bytes = align64(max_slots * K * sizeof(float));
                        const std::size_t q8_bytes = align64(max_slots * K);
                        const std::size_t sc_bytes = align64(max_slots * (K >> 5) * sizeof(float));
                        const auto *b2 = static_cast<const std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                        const auto *act_q8 = reinterpret_cast<const int8_t *>(b2 + 2u * gu_bytes);
                        const auto *act_scales = reinterpret_cast<const float *>(b2 + 2u * gu_bytes + q8_bytes);
                        const auto *act_sums = reinterpret_cast<const std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                        const int kb = tid0 % kMoEKB;
                        const int r = tid0 / kMoEKB;
                        const std::size_t alin = static_cast<std::size_t>(off + frow + r) * kMoEKB + kb;
                        const int4 *ap = reinterpret_cast<const int4 *>(act_q8 + alin * 32u);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const float sc = act_scales[alin];
                        const std::int32_t sm = act_sums[alin];
                        smem.moe_dn.sA[kb].a[r][0] = a0;
                        smem.moe_dn.sA[kb].a[r][1] = a1;
                        smem.moe_dn.sMeta[kb][r] = make_float2(sc, static_cast<float>(sm));
                    }
                    __syncthreads();

                    // Stream 256 contiguous output columns per step with cross-col0 NT prefetch & 2-row interleaved v_dot4!
                    #pragma unroll 1
                    for (int col0 = col_start; col0 < col_end; col0 += kThreads)
                    {
                        const int col = col0 + freshTid();
                        const bool owns = (col < col_end);
                        float acc[kFastTM];
                        staticFor<kFastTM>([&](auto R) { acc[R.value] = 0.0f; });

                        #pragma unroll 1
                        for (int kb = 0; kb < kMoEKB; ++kb)
                        {
                            // Materialize w[0..7] + wf_sc before issuing the next-kb prefetch into a distinct wnext
                            // so LLVM SIInsertWaitcnts waits on wcur before issuing wnext instead of draining wnext inside v_dot4.
                            int32_t w[8];
                            float wf_sc = 0.0f, wf_mn = 0.0f;
                            unpackFastWeightBlock<DownCB>(wcur, w, wf_sc, wf_mn);
#if defined(__HIP_DEVICE_COMPILE__)
                            __asm__ volatile("" : "+v"(w[0]), "+v"(w[1]), "+v"(w[2]), "+v"(w[3]),
                                                  "+v"(w[4]), "+v"(w[5]), "+v"(w[6]), "+v"(w[7]),
                                                  "+v"(wf_sc));
#endif
                            FastWeightBlock<DownCB> wnext;
                            const bool has_nk = (kb + 1 < kMoEKB);
                            const bool pf_uniform = has_nk ? (col0 + kThreads <= col_end) : (col0 + 2 * kThreads <= col_end);
                            if (pf_uniform || (has_nk ? owns : (col + kThreads < col_end)))
                            {
                                const std::uint32_t pf_blk = has_nk ? static_cast<std::uint32_t>(kb + 1) : 0u;
                                const std::uint32_t pf_col = has_nk ? static_cast<std::uint32_t>(col) : static_cast<std::uint32_t>(col + kThreads);
                                const std::uint32_t pf_lin = pf_blk * uN + pf_col;
                                fetchFastWeightBlockPtrsU32<DownCB, true>(wp, ws, wm, w_lay, pf_lin, pf_blk, uN, wnext);
                            }

                            staticFor<kFastTM / 2>([&](auto P) {
                                constexpr int r0 = P.value * 2;
                                if (rows > r0)
                                {
                                    const int4 a00 = smem.moe_dn.sA[kb].a[r0][0];
                                    const int4 a01 = smem.moe_dn.sA[kb].a[r0][1];
                                    const float2 m0 = smem.moe_dn.sMeta[kb][r0];
                                    const int4 a10 = smem.moe_dn.sA[kb].a[r0 + 1][0];
                                    const int4 a11 = smem.moe_dn.sA[kb].a[r0 + 1][1];
                                    const float2 m1 = smem.moe_dn.sMeta[kb][r0 + 1];
                                    int32_t d0 = rocm_integer_contract::signedDot4(a00.x, w[0], 0);
                                    int32_t d1 = rocm_integer_contract::signedDot4(a10.x, w[0], 0);
                                    d0 = rocm_integer_contract::signedDot4(a00.y, w[1], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.y, w[1], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.z, w[2], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.z, w[2], d1);
                                    d0 = rocm_integer_contract::signedDot4(a00.w, w[3], d0);
                                    d1 = rocm_integer_contract::signedDot4(a10.w, w[3], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.x, w[4], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.x, w[4], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.y, w[5], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.y, w[5], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.z, w[6], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.z, w[6], d1);
                                    d0 = rocm_integer_contract::signedDot4(a01.w, w[7], d0);
                                    d1 = rocm_integer_contract::signedDot4(a11.w, w[7], d1);
                                    if constexpr (DownCB == 19)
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
                            });
                            wcur = wnext;
                        }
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
                    __syncthreads();
                }
                else
                {
                    // Arbitrary K (non-160 TP topologies!)
                    const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                    const std::size_t gu_bytes = align64(max_slots * K * sizeof(float));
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
                                unpackFastWeightBlock<DownCB>(wcur, w, wf_sc, wf_mn);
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
                                        d = rocm_integer_contract::signedDot4(a1.x, w[4], d);
                                        d = rocm_integer_contract::signedDot4(a1.y, w[5], d);
                                        d = rocm_integer_contract::signedDot4(a1.z, w[6], d);
                                        d = rocm_integer_contract::signedDot4(a1.w, w[7], d);
                                        const float2 mt = smem.moe_dn.sMeta[kb][r];
                                        if constexpr (DownCB == 19)
                                            acc[r] = fmaf(mt.x * wf_sc, static_cast<float>(d), acc[r]);
                                        else
                                            acc[r] = fmaf(mt.x, fmaf(wf_sc, static_cast<float>(d), wf_mn * mt.y), acc[r]);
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
            else
            {
                // Universal all-19-codebook LDS-staged Routed Down (TM=24 on C1 / TM=16 on C2,
                // hoisted kind, NT cross-col0/kb software-pipelined UniversalRawBlock fetch,
                // 2-row interleaved branchless v_dot4, single-pass LDS staging across all 1,280 cols!).
                const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
                const std::size_t gu_bytes = align64(max_slots * K * sizeof(float));
                const std::size_t q8_bytes = align64(max_slots * K);
                const std::size_t sc_bytes = align64(max_slots * (K >> 5) * sizeof(float));
                const auto *b2 = static_cast<const std::uint8_t *>(inv.scratch) + inv.scratch_off[23];
                const auto *act_q8 = reinterpret_cast<const int8_t *>(b2 + 2u * gu_bytes);
                const auto *act_scales = reinterpret_cast<const float *>(b2 + 2u * gu_bytes + q8_bytes);
                const auto *act_sums = reinterpret_cast<const std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes);
                const std::uint32_t kind = __builtin_amdgcn_readfirstlane(
                    prefill_universal::codebookContributionKind(desc.codebook_id));
                const bool need_sum = (kind == prefill_universal::kKindSingleAsym);
                const bool preload_all = (bpr <= kMoEKB);

                if (preload_all)
                {
                    const int total_m = rows * bpr;
                    for (int idx = tid0; idx < total_m; idx += kThreads)
                    {
                        const int kb = idx % bpr;
                        const int r = idx / bpr;
                        const std::size_t alin = static_cast<std::size_t>(off + frow + r) * bpr + kb;
                        const int4 *ap = reinterpret_cast<const int4 *>(act_q8 + alin * 32u);
                        const int4 a0 = ap[0], a1 = ap[1];
                        const float sc = act_scales[alin];
                        const float sm = need_sum ? static_cast<float>(act_sums[alin]) : 0.0f;
                        smem.moe_dn.sA[kb].a[r][0] = a0;
                        smem.moe_dn.sA[kb].a[r][1] = a1;
                        smem.moe_dn.sMeta[kb][r] = make_float2(sc, sm);
                    }
                }
                __syncthreads();

                #pragma unroll 1
                for (int col0 = col_start; col0 < col_end; col0 += kThreads)
                {
                    const int tid = freshTid();
                    const int col = col0 + tid;
                    const bool owns = (col < col_end);
                    float acc[kMoETM];
                    staticFor<kMoETM>([&](auto R) { acc[R.value] = 0.0f; });

                    if (preload_all)
                    {
                        if (owns && bpr > 0)
                        {
                            #pragma unroll 1
                            for (int kb = 0; kb < bpr; ++kb)
                            {
                                const prefill_universal::UniversalDecodedBlock blk =
                                    prefill_universal::decodeUniversalWeightBlock<true>(
                                        decoder, desc, static_cast<std::uint32_t>(kb),
                                        static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                                prefill_universal::universalAccumulateRows<kMoETM>(
                                    acc, rows, blk, kind,
                                    [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][0]; },
                                    [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][1]; },
                                    [&](int r) __attribute__((always_inline)) -> float2 { return smem.moe_dn.sMeta[kb][r]; });
                            }
                        }
                    }
                    else
                    {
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
                                const int4 a0 = ap[0], a1 = ap[1];
                                const float sc = act_scales[alin];
                                const float sm = need_sum ? static_cast<float>(act_sums[alin]) : 0.0f;
                                smem.moe_dn.sA[kb].a[r][0] = a0;
                                smem.moe_dn.sA[kb].a[r][1] = a1;
                                smem.moe_dn.sMeta[kb][r] = make_float2(sc, sm);
                            }
                            __syncthreads();
                            if (owns)
                            {
                                #pragma unroll 1
                                for (int kb = 0; kb < kb_len; ++kb)
                                {
                                    const prefill_universal::UniversalDecodedBlock blk =
                                        prefill_universal::decodeUniversalWeightBlock(
                                            decoder, desc, static_cast<std::uint32_t>(b0 + kb),
                                            static_cast<std::uint32_t>(col), static_cast<std::uint32_t>(N));
                                    prefill_universal::universalAccumulateRows<kMoETM>(
                                        acc, rows, blk, kind,
                                        [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][0]; },
                                        [&](int r) __attribute__((always_inline)) -> int4 { return smem.moe_dn.sA[kb].a[r][1]; },
                                        [&](int r) __attribute__((always_inline)) -> float2 { return smem.moe_dn.sMeta[kb][r]; });
                                }
                            }
                            __syncthreads();
                        }
                    }

                    if (owns)
                    {
                        // Prevent LLVM from hoisting sSlot/sW LDS loads across the kb loop (0B spills on gfx906 & gfx1100!).
                        __asm__ volatile("" ::: "memory");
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
                                    __builtin_nontemporal_store(bits, &rp_h[static_cast<std::size_t>(orig_slot) * N + col]);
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
                                    const float val = device_fp32_contract::multiply(acc[R.value], rw);
                                    __builtin_nontemporal_store(val, &inv.route_partials[static_cast<std::size_t>(orig_slot) * N + col]);
                                }
                            });
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // =========================================================================
    // Phase 9: Deterministic 1-CTA-per-Row RouteFold (0..top_k-1) + SharedGateAdd
    //   2-way prefetched non-temporal loads preserving exact 0..top_k-1 add order!
    // =========================================================================
    __device__ __forceinline__ void phase9FoldAndSharedGateAdd(
        const PrefillHCFFNInvocation &inv,
        PrefillHCFFNShared &smem,
        int live_rows,
        const uint8_t *__restrict__ local_mask,
        const float *__restrict__ shared_gate_sc)
    {
        using f32x4 = float __attribute__((ext_vector_type(4)));
        const int tid = freshTid();
        const int H = inv.hidden;
        const int vh = H >> 2;
        const int top_k = inv.top_k;
        const int total_rows = inv.row_capacity;
        const f32x4 zero_v{0.0f, 0.0f, 0.0f, 0.0f};
        const auto *rp4 = reinterpret_cast<const f32x4 *>(inv.route_partials);
        const std::size_t vh_sz = static_cast<std::size_t>(vh);

        // Fast Wave64 10-wide burst NT fold when every (row, k) slot is locally owned (all_local):
        // 64 float4s = 256 floats/chunk -> zero wasted threads on H=2560 (10 chunks/row), 760 GB/s on MI50!
        const auto *ctrl_p9 = reinterpret_cast<const std::int32_t *>(
            static_cast<const std::uint8_t *>(inv.scratch) + inv.scratch_off[0]);
        const bool all_local = (!local_mask) || (__builtin_amdgcn_readfirstlane(ctrl_p9[3]) == live_rows * top_k);
        if (top_k == 10 && all_local && (vh & 63) == 0)
        {
            const int chunks_per_row = vh >> 6;
            const int live_tasks = live_rows * chunks_per_row;
            const int total_tasks = total_rows * chunks_per_row;
            const int wave = tid >> 6;
            const int lane = tid & 63;
            auto *sh4_all = reinterpret_cast<f32x4 *>(inv.shared_output);
            auto *rt4_all = inv.routed_out ? reinterpret_cast<f32x4 *>(inv.routed_out) : nullptr;
            auto *cb4_all = reinterpret_cast<f32x4 *>(inv.combined_out);

            #pragma unroll 1
            for (int task = static_cast<int>(blockIdx.x) * 4 + wave; task < total_tasks; task += static_cast<int>(gridDim.x) * 4)
            {
                const int row = task / chunks_per_row;
                const int ch = task - row * chunks_per_row;
                const std::size_t i = static_cast<std::size_t>(ch * 64 + lane);
                const std::size_t row_off4 = static_cast<std::size_t>(row) * vh_sz + i;
                if (task >= live_tasks)
                {
                    if (rt4_all)
                    {
                        __builtin_nontemporal_store(zero_v, &sh4_all[row_off4]);
                        __builtin_nontemporal_store(zero_v, &rt4_all[row_off4]);
                    }
                    __builtin_nontemporal_store(zero_v, &cb4_all[row_off4]);
                    continue;
                }
                const float gate = 1.0f / (1.0f + __expf(-shared_gate_sc[row]));
                const std::size_t sb = static_cast<std::size_t>(row) * 10u;
                auto add4 = [](f32x4 a, f32x4 b) __attribute__((always_inline)) -> f32x4 {
                    return f32x4{
                        device_fp32_contract::add(a[0], b[0]),
                        device_fp32_contract::add(a[1], b[1]),
                        device_fp32_contract::add(a[2], b[2]),
                        device_fp32_contract::add(a[3], b[3])};
                };
                f32x4 rsum;
                f32x4 sv;
                if (inv.route_partials_internal_fp16)
                {
                    // Unweighted FP16 route_partials (50% less HBM reads + wave-uniform SGPR rw0..rw9 + exact 0..9 FP32 fold!)
                    const auto *rp_h4 = reinterpret_cast<const std::uint64_t *>(inv.route_partials);
                    const float *rw_row = inv.routing_weights_out + sb;
                    auto readfirstlaneF32 = [](float v) __attribute__((always_inline)) -> float {
                        return __uint_as_float(static_cast<std::uint32_t>(
                            __builtin_amdgcn_readfirstlane(static_cast<int>(__float_as_uint(v)))));
                    };
                    const float rw0 = readfirstlaneF32(rw_row[0]);
                    const float rw1 = readfirstlaneF32(rw_row[1]);
                    const float rw2 = readfirstlaneF32(rw_row[2]);
                    const float rw3 = readfirstlaneF32(rw_row[3]);
                    const float rw4 = readfirstlaneF32(rw_row[4]);
                    const float rw5 = readfirstlaneF32(rw_row[5]);
                    const float rw6 = readfirstlaneF32(rw_row[6]);
                    const float rw7 = readfirstlaneF32(rw_row[7]);
                    const float rw8 = readfirstlaneF32(rw_row[8]);
                    const float rw9 = readfirstlaneF32(rw_row[9]);
                    const std::uint64_t h0 = __builtin_nontemporal_load(&rp_h4[(sb + 0u) * vh_sz + i]);
                    const std::uint64_t h1 = __builtin_nontemporal_load(&rp_h4[(sb + 1u) * vh_sz + i]);
                    const std::uint64_t h2 = __builtin_nontemporal_load(&rp_h4[(sb + 2u) * vh_sz + i]);
                    const std::uint64_t h3 = __builtin_nontemporal_load(&rp_h4[(sb + 3u) * vh_sz + i]);
                    const std::uint64_t h4 = __builtin_nontemporal_load(&rp_h4[(sb + 4u) * vh_sz + i]);
                    const std::uint64_t h5 = __builtin_nontemporal_load(&rp_h4[(sb + 5u) * vh_sz + i]);
                    const std::uint64_t h6 = __builtin_nontemporal_load(&rp_h4[(sb + 6u) * vh_sz + i]);
                    const std::uint64_t h7 = __builtin_nontemporal_load(&rp_h4[(sb + 7u) * vh_sz + i]);
                    const std::uint64_t h8 = __builtin_nontemporal_load(&rp_h4[(sb + 8u) * vh_sz + i]);
                    const std::uint64_t h9 = __builtin_nontemporal_load(&rp_h4[(sb + 9u) * vh_sz + i]);
                    sv = __builtin_nontemporal_load(&sh4_all[row_off4]);
                    auto unpackMul4 = [](std::uint64_t h, float w) __attribute__((always_inline)) -> f32x4 {
                        const std::uint32_t lo_u = static_cast<std::uint32_t>(h);
                        const std::uint32_t hi_u = static_cast<std::uint32_t>(h >> 32);
                        __half2 hlo, hhi;
                        std::memcpy(&hlo, &lo_u, sizeof(hlo));
                        std::memcpy(&hhi, &hi_u, sizeof(hhi));
                        const float2 flo = __half22float2(hlo);
                        const float2 fhi = __half22float2(hhi);
                        return f32x4{
                            device_fp32_contract::multiply(flo.x, w),
                            device_fp32_contract::multiply(flo.y, w),
                            device_fp32_contract::multiply(fhi.x, w),
                            device_fp32_contract::multiply(fhi.y, w)};
                    };
                    rsum = unpackMul4(h0, rw0);
                    rsum = add4(rsum, unpackMul4(h1, rw1));
                    rsum = add4(rsum, unpackMul4(h2, rw2));
                    rsum = add4(rsum, unpackMul4(h3, rw3));
                    rsum = add4(rsum, unpackMul4(h4, rw4));
                    rsum = add4(rsum, unpackMul4(h5, rw5));
                    rsum = add4(rsum, unpackMul4(h6, rw6));
                    rsum = add4(rsum, unpackMul4(h7, rw7));
                    rsum = add4(rsum, unpackMul4(h8, rw8));
                    rsum = add4(rsum, unpackMul4(h9, rw9));
                }
                else if (live_rows > 128)
                {
                    // C1 (M=512): Burst-issue all 10 route_partials + shared_output NT loads before deterministic 0..9 add chain (0-ULP!).
                    const f32x4 v0 = __builtin_nontemporal_load(&rp4[(sb + 0u) * vh_sz + i]);
                    const f32x4 v1 = __builtin_nontemporal_load(&rp4[(sb + 1u) * vh_sz + i]);
                    const f32x4 v2 = __builtin_nontemporal_load(&rp4[(sb + 2u) * vh_sz + i]);
                    const f32x4 v3 = __builtin_nontemporal_load(&rp4[(sb + 3u) * vh_sz + i]);
                    const f32x4 v4 = __builtin_nontemporal_load(&rp4[(sb + 4u) * vh_sz + i]);
                    const f32x4 v5 = __builtin_nontemporal_load(&rp4[(sb + 5u) * vh_sz + i]);
                    const f32x4 v6 = __builtin_nontemporal_load(&rp4[(sb + 6u) * vh_sz + i]);
                    const f32x4 v7 = __builtin_nontemporal_load(&rp4[(sb + 7u) * vh_sz + i]);
                    const f32x4 v8 = __builtin_nontemporal_load(&rp4[(sb + 8u) * vh_sz + i]);
                    const f32x4 v9 = __builtin_nontemporal_load(&rp4[(sb + 9u) * vh_sz + i]);
                    sv = __builtin_nontemporal_load(&sh4_all[row_off4]);
                    rsum = add4(add4(add4(add4(add4(add4(add4(add4(add4(v0, v1), v2), v3), v4), v5), v6), v7), v8), v9);
                }
                else
                {
                    {
                        const f32x4 v0 = __builtin_nontemporal_load(&rp4[(sb + 0u) * vh_sz + i]);
                        const f32x4 v1 = __builtin_nontemporal_load(&rp4[(sb + 1u) * vh_sz + i]);
                        const f32x4 v2 = __builtin_nontemporal_load(&rp4[(sb + 2u) * vh_sz + i]);
                        const f32x4 v3 = __builtin_nontemporal_load(&rp4[(sb + 3u) * vh_sz + i]);
                        const f32x4 v4 = __builtin_nontemporal_load(&rp4[(sb + 4u) * vh_sz + i]);
                        rsum = add4(add4(add4(add4(v0, v1), v2), v3), v4);
                    }
                    {
                        const f32x4 v5 = __builtin_nontemporal_load(&rp4[(sb + 5u) * vh_sz + i]);
                        const f32x4 v6 = __builtin_nontemporal_load(&rp4[(sb + 6u) * vh_sz + i]);
                        const f32x4 v7 = __builtin_nontemporal_load(&rp4[(sb + 7u) * vh_sz + i]);
                        const f32x4 v8 = __builtin_nontemporal_load(&rp4[(sb + 8u) * vh_sz + i]);
                        const f32x4 v9 = __builtin_nontemporal_load(&rp4[(sb + 9u) * vh_sz + i]);
                        rsum = add4(add4(add4(add4(add4(rsum, v5), v6), v7), v8), v9);
                    }
                    sv = __builtin_nontemporal_load(&sh4_all[row_off4]);
                }
                if (rt4_all) __builtin_nontemporal_store(rsum, &rt4_all[row_off4]);
                const f32x4 gated{
                    device_fp32_contract::multiply(gate, sv[0]),
                    device_fp32_contract::multiply(gate, sv[1]),
                    device_fp32_contract::multiply(gate, sv[2]),
                    device_fp32_contract::multiply(gate, sv[3])};
                if (rt4_all) __builtin_nontemporal_store(gated, &sh4_all[row_off4]);
                __builtin_nontemporal_store(add4(rsum, gated), &cb4_all[row_off4]);
            }
            return;
        }

        #pragma unroll 1
        for (int row = static_cast<int>(blockIdx.x); row < total_rows; row += static_cast<int>(gridDim.x))
        {
            const std::size_t row_off = static_cast<std::size_t>(row) * H;
            auto *sh4 = reinterpret_cast<f32x4 *>(inv.shared_output + row_off);
            auto *rt4 = inv.routed_out ? reinterpret_cast<f32x4 *>(inv.routed_out + row_off) : nullptr;
            auto *cb4 = reinterpret_cast<f32x4 *>(inv.combined_out + row_off);

            if (row >= live_rows)
            {
                for (int i = tid; i < vh; i += kThreads)
                {
                    if (rt4)
                    {
                        __builtin_nontemporal_store(zero_v, &sh4[i]);
                        __builtin_nontemporal_store(zero_v, &rt4[i]);
                    }
                    __builtin_nontemporal_store(zero_v, &cb4[i]);
                }
                continue;
            }

            if (tid < top_k)
            {
                const int eid = static_cast<int>(inv.routing_indices_out[static_cast<std::size_t>(row) * top_k + tid]);
                smem.fold.eid[tid] = eid;
                smem.fold.rw[tid] = inv.routing_weights_out[static_cast<std::size_t>(row) * top_k + tid];
                smem.fold.owned[tid] = (eid >= 0 && eid < inv.num_experts && (!local_mask || local_mask[eid] != 0u)) ? 1u : 0u;
            }
            __syncthreads();

            const float gate = 1.0f / (1.0f + __expf(-shared_gate_sc[row]));
            const std::size_t slot_base = static_cast<std::size_t>(row) * top_k;
            const auto *rp_h4 = reinterpret_cast<const std::uint64_t *>(inv.route_partials);
            auto unpackMul4Gen = [](std::uint64_t h, float w) __attribute__((always_inline)) -> f32x4 {
                const std::uint32_t lo_u = static_cast<std::uint32_t>(h);
                const std::uint32_t hi_u = static_cast<std::uint32_t>(h >> 32);
                __half2 hlo, hhi;
                std::memcpy(&hlo, &lo_u, sizeof(hlo));
                std::memcpy(&hhi, &hi_u, sizeof(hhi));
                const float2 flo = __half22float2(hlo);
                const float2 fhi = __half22float2(hhi);
                return f32x4{
                    device_fp32_contract::multiply(flo.x, w),
                    device_fp32_contract::multiply(flo.y, w),
                    device_fp32_contract::multiply(fhi.x, w),
                    device_fp32_contract::multiply(fhi.y, w)};
            };

            #pragma unroll 1
            for (int i = tid; i < vh; i += kThreads)
            {
                f32x4 rsum = zero_v;
                if (inv.route_partials_internal_fp16)
                {
                    #pragma unroll 1
                    for (int k = 0; k < top_k; ++k)
                    {
                        if (smem.fold.owned[k] != 0u)
                        {
                            const std::uint64_t h = __builtin_nontemporal_load(&rp_h4[(slot_base + static_cast<std::size_t>(k)) * vh_sz + static_cast<std::size_t>(i)]);
                            const f32x4 v = unpackMul4Gen(h, smem.fold.rw[k]);
                            rsum[0] = device_fp32_contract::add(rsum[0], v[0]);
                            rsum[1] = device_fp32_contract::add(rsum[1], v[1]);
                            rsum[2] = device_fp32_contract::add(rsum[2], v[2]);
                            rsum[3] = device_fp32_contract::add(rsum[3], v[3]);
                        }
                    }
                }
                else
                {
                    int k = 0;
                    #pragma unroll 1
                    for (; k + 1 < top_k; k += 2)
                    {
                        const bool o0 = (smem.fold.owned[k] != 0u);
                        const bool o1 = (smem.fold.owned[k + 1] != 0u);
                        const f32x4 v0 = o0 ? __builtin_nontemporal_load(&rp4[(slot_base + static_cast<std::size_t>(k)) * vh_sz + static_cast<std::size_t>(i)]) : zero_v;
                        const f32x4 v1 = o1 ? __builtin_nontemporal_load(&rp4[(slot_base + static_cast<std::size_t>(k + 1)) * vh_sz + static_cast<std::size_t>(i)]) : zero_v;
                        if (o0)
                        {
                            rsum[0] = device_fp32_contract::add(rsum[0], v0[0]);
                            rsum[1] = device_fp32_contract::add(rsum[1], v0[1]);
                            rsum[2] = device_fp32_contract::add(rsum[2], v0[2]);
                            rsum[3] = device_fp32_contract::add(rsum[3], v0[3]);
                        }
                        if (o1)
                        {
                            rsum[0] = device_fp32_contract::add(rsum[0], v1[0]);
                            rsum[1] = device_fp32_contract::add(rsum[1], v1[1]);
                            rsum[2] = device_fp32_contract::add(rsum[2], v1[2]);
                            rsum[3] = device_fp32_contract::add(rsum[3], v1[3]);
                        }
                    }
                    if (k < top_k && smem.fold.owned[k] != 0u)
                    {
                        const f32x4 v0 = __builtin_nontemporal_load(&rp4[(slot_base + static_cast<std::size_t>(k)) * vh_sz + static_cast<std::size_t>(i)]);
                        rsum[0] = device_fp32_contract::add(rsum[0], v0[0]);
                        rsum[1] = device_fp32_contract::add(rsum[1], v0[1]);
                        rsum[2] = device_fp32_contract::add(rsum[2], v0[2]);
                        rsum[3] = device_fp32_contract::add(rsum[3], v0[3]);
                    }
                }
                if (rt4) __builtin_nontemporal_store(rsum, &rt4[i]);
                const f32x4 sv = sh4[i];
                const f32x4 gated{
                    device_fp32_contract::multiply(gate, sv[0]),
                    device_fp32_contract::multiply(gate, sv[1]),
                    device_fp32_contract::multiply(gate, sv[2]),
                    device_fp32_contract::multiply(gate, sv[3])};
                if (rt4) __builtin_nontemporal_store(gated, &sh4[i]);
                rsum[0] = device_fp32_contract::add(rsum[0], gated[0]);
                rsum[1] = device_fp32_contract::add(rsum[1], gated[1]);
                rsum[2] = device_fp32_contract::add(rsum[2], gated[2]);
                rsum[3] = device_fp32_contract::add(rsum[3], gated[3]);
                __builtin_nontemporal_store(rsum, &cb4[i]);
            }
            __syncthreads();
        }
    }

    /** @brief Resolve the active placement bank from DeviceMoELayerRuntime (static or overlay epoch ticket). */
    __device__ __forceinline__ const DeviceMoEPlacementBank *resolveRuntimePlacementBank(
        const DeviceMoELayerRuntime *runtime) noexcept
    {
        if (!runtime) return nullptr;
        if (!runtime->overlay_epoch_ticket)
        {
            const std::uint32_t b = runtime->active_bank;
            return (b <= 1u) ? &runtime->banks[b] : nullptr;
        }
        const std::uint64_t selector = runtime->overlay_epoch_ticket->selector;
        const std::uint32_t bank = static_cast<std::uint32_t>(selector & 1u);
        if (runtime->current_batch_llep_transient_bank_active != 0u)
        {
            const std::uint32_t tb = runtime->active_bank;
            return (tb <= 1u) ? &runtime->banks[tb] : nullptr;
        }
        const DeviceMoEPlacementBank *durable = runtime->overlay_placement_banks
            ? runtime->overlay_placement_banks : runtime->banks;
        return &durable[bank];
    }

    // =========================================================================
    // Main Persistent Cooperative Megakernel Entry Point
    // =========================================================================
    template <bool GeneralCodebooks, bool ShortChunk, int GateUpCB, int DownCB>
#if defined(__GFX9__)
    __global__ __launch_bounds__(kThreads, GeneralCodebooks ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, GeneralCodebooks ? 1 : 2)
#endif
    void rocmRetainedPrefillHCFFNKernel(PrefillHCFFNInvocation inv)
    {
        __shared__ PrefillHCFFNShared smem;
        const int raw_live = inv.live_rows ? __builtin_amdgcn_readfirstlane(*inv.live_rows) : inv.row_capacity;
        const int live_rows = __builtin_amdgcn_readfirstlane(max(0, min(inv.row_capacity, raw_live)));
        if (live_rows <= 0)
            return;

        auto sp = [&](int idx) __attribute__((always_inline)) -> std::uint8_t * {
            return static_cast<std::uint8_t *>(inv.scratch) + inv.scratch_off[idx];
        };

        // Phase 1: HC Write + BranchRMSNorm + SingleQ8 + FP32 Injection Partials
        auto *inj_partials = reinterpret_cast<float *>(sp(kOffInjPartials));
        auto *inv_rms_buf = inj_partials + static_cast<std::size_t>(inv.row_capacity) * 16u;
        auto *shared_gate_sc = reinterpret_cast<float *>(sp(kOffSharedGateSc));
        auto *gdot_partials = shared_gate_sc + static_cast<std::size_t>(inv.row_capacity);
        const bool use_fused_p3 = (!GeneralCodebooks || inv.hc_up.quantised.codebook_id == 19) && ((inv.hidden & 63) == 0);
        const bool need_norm_fp32 = !use_fused_p3 ||
            (GeneralCodebooks && inv.hc_injection.encoding != WeightEncoding::Absent &&
             inv.hc_injection.encoding != WeightEncoding::FP32 && inv.hc_injection_out != nullptr);
        phase1HCWriteNormQ8Inj<ShortChunk, !GeneralCodebooks>(
            inv, smem, live_rows,
            reinterpret_cast<int8_t *>(sp(kOffNormQ8)),
            reinterpret_cast<float *>(sp(kOffNormScales)),
            inj_partials, inv_rms_buf, !need_norm_fp32);
        prefillGridSync<0u>(inv.scratch);

        // Phase 1b (zero extra barrier) + Phase 2a: HC Down Split-K GEMM
        {
            rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
            auto *norm_q8 = reinterpret_cast<int8_t *>(sp(kOffNormQ8));
            auto *norm_scales = reinterpret_cast<float *>(sp(kOffNormScales));
            phase1bInjectExport<GeneralCodebooks>(
                inv, decoder, inj_partials, norm_q8, norm_scales, live_rows);
            const int down_sk = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
            phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                smem, decoder, norm_q8, norm_scales, inv.hc_down.quantised,
                reinterpret_cast<float *>(sp(kOffDownPartials)),
                live_rows, inv.low_rank, inv.hidden * 4, down_sk, live_rows);
        }
        prefillGridSync<1u>(inv.scratch);

        // Phase 2b: HC Down Reduce + /4-SiLU + Two-Term Q8 Publication
        {
            const int down_sk = selectHCDownSplitK(live_rows, (inv.hidden * 4) >> 5);
            phase2bDownReducePublish(
                inv,
                reinterpret_cast<const float *>(sp(kOffDownPartials)),
                live_rows, down_sk,
                reinterpret_cast<int8_t *>(sp(kOffDownP)),
                reinterpret_cast<float *>(sp(kOffDownPs)),
                reinterpret_cast<int8_t *>(sp(kOffDownR)),
                reinterpret_cast<float *>(sp(kOffDownRs)));
        }
        prefillGridSync<2u>(inv.scratch);

        // Phase 3: Fused HC Up (Two-Term Q8) + ResidualRead + SingleQ8 + A_sum + SharedGateDot partials
        bool p3_fused = false;
        {
            rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
            p3_fused = phase3FusedHCUpReadQ8Sum<GeneralCodebooks, ShortChunk>(inv, smem, decoder, live_rows);
        }
        prefillGridSync<3u>(inv.scratch);

        if (!p3_fused)
        {
            phase3bResidualReadQ8SumSharedGate(
                inv, smem, live_rows,
                reinterpret_cast<int8_t *>(sp(kOffMixedQ8)),
                reinterpret_cast<float *>(sp(kOffMixedScales)),
                reinterpret_cast<std::int32_t *>(sp(kOffMixedSums)),
                shared_gate_sc,
                reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
            prefillGridSync<4u>(inv.scratch);
        }
        else if (blockIdx.x == 0u)
        {
            // Zero Overlay-B expert_counts & ctrl[0..3] after Overlay-A Phase 3 finishes (before Phase 4b sync!)
            const int ztid = freshTid();
            auto *ec = reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts));
            auto *ct = reinterpret_cast<std::int32_t *>(sp(kOffCtrl));
            for (int e = ztid; e < inv.num_experts; e += kThreads)
                ec[e] = 0;
            if (ztid < 6)
                ct[ztid] = 0;
        }

        // Phase 4a: Barrier-Free Packed Router + Shared Gate + Shared Up GEMMs
        //   On C1 (M=512): 192 Router + 160 Shared(G+U) = 352 tiles -> 98% packed 2 waves (eliminates 3rd wave!)
        //   On C2 (M=83):  112 Router +  48 Shared(G+U) = 160 tiles -> 1 SINGLE WAVE!
        {
            const bool rt_is_q8 = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
            const int rt_k_tiles = (rt_is_q8 || inv.router_weights.encoding == WeightEncoding::FP16)
                ? (inv.hidden / 32) : (inv.hidden / 16);
            const int router_sk = selectRouterSplitK(live_rows, rt_k_tiles, rt_is_q8 && ShortChunk);
            int router_tiles = 0;
            if (rt_is_q8)
            {
                if constexpr (GeneralCodebooks)
                {
                    if (inv.router_weights.quantised.codebook_id != 19)
                    {
                        router_tiles = __builtin_amdgcn_readfirstlane(
                            prefill_universal::universalDenseTileCount(live_rows, inv.num_experts, router_sk));
                        rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
                        phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                            smem, decoder,
                            reinterpret_cast<const int8_t *>(sp(kOffMixedQ8)),
                            reinterpret_cast<const float *>(sp(kOffMixedScales)),
                            inv.router_weights.quantised,
                            reinterpret_cast<float *>(sp(kOffRouterPartials)),
                            live_rows, inv.num_experts, inv.hidden, router_sk, inv.row_capacity, 0);
                    }
                    else
                    {
                        const int mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                        const int nTiles = __builtin_amdgcn_readfirstlane(q8NTiles<ShortChunk>(inv.num_experts));
                        router_tiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * router_sk);
                        phaseQ8GemmDispatch<ShortChunk>(
                            smem,
                            reinterpret_cast<const int8_t *>(sp(kOffMixedQ8)),
                            reinterpret_cast<const float *>(sp(kOffMixedScales)),
                            inv.router_weights.quantised,
                            reinterpret_cast<float *>(sp(kOffRouterPartials)),
                            live_rows, inv.num_experts, inv.hidden, router_sk, 0, router_tiles, inv.row_capacity);
                    }
                }
                else
                {
                    const int mTiles = __builtin_amdgcn_readfirstlane(q8MTiles<ShortChunk>(live_rows));
                    const int nTiles = __builtin_amdgcn_readfirstlane(q8NTiles<ShortChunk>(inv.num_experts));
                    router_tiles = __builtin_amdgcn_readfirstlane(mTiles * nTiles * router_sk);
                    phaseQ8GemmDispatch<ShortChunk>(
                        smem,
                        reinterpret_cast<const int8_t *>(sp(kOffMixedQ8)),
                        reinterpret_cast<const float *>(sp(kOffMixedScales)),
                        inv.router_weights.quantised,
                        reinterpret_cast<float *>(sp(kOffRouterPartials)),
                        live_rows, inv.num_experts, inv.hidden, router_sk, 0, router_tiles, inv.row_capacity);
                }
            }
            else
            {
                router_tiles = __builtin_amdgcn_readfirstlane(
                    ((live_rows + 63) >> 6) * ((inv.num_experts + 63) >> 6) * router_sk);
                phase4aRouterGemm(
                    inv, smem, live_rows, router_sk,
                    reinterpret_cast<float *>(sp(kOffRouterPartials)));
            }

            const int sh_sk = selectSharedGateUpSplitK(live_rows, inv.hidden >> 5);
            if constexpr (!GeneralCodebooks)
            {
                const int per_proj_tiles = __builtin_amdgcn_readfirstlane(
                    q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.shared_intermediate) * sh_sk);
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass)
                {
                    auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
                    auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
                    const auto &w = (pass == 0) ? inv.shared_gate.quantised : inv.shared_up.quantised;
                    float *out_p = reinterpret_cast<float *>(sp(pass == 0 ? kOffSharedGatePartials : kOffSharedUpPartials));
                    const int tb = router_tiles + pass * per_proj_tiles;
                    const int te = tb + per_proj_tiles;
                    phaseQ8GemmDispatch<ShortChunk>(smem, mixed_q8, mixed_scales, w, out_p,
                        live_rows, inv.shared_intermediate, inv.hidden, sh_sk, tb, te, inv.row_capacity);
                }
            }
            else
            {
                rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
                auto *mixed_q8 = reinterpret_cast<const int8_t *>(sp(kOffMixedQ8));
                auto *mixed_scales = reinterpret_cast<const float *>(sp(kOffMixedScales));
                const int gate_tiles = __builtin_amdgcn_readfirstlane(
                    (inv.shared_gate.quantised.codebook_id == 19)
                        ? (q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.shared_intermediate) * sh_sk)
                        : prefill_universal::universalDenseTileCount(live_rows, inv.shared_intermediate, sh_sk));
                phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                    smem, decoder, mixed_q8, mixed_scales, inv.shared_gate.quantised,
                    reinterpret_cast<float *>(sp(kOffSharedGatePartials)),
                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, inv.row_capacity, router_tiles);
                phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                    smem, decoder, mixed_q8, mixed_scales, inv.shared_up.quantised,
                    reinterpret_cast<float *>(sp(kOffSharedUpPartials)),
                    live_rows, inv.shared_intermediate, inv.hidden, sh_sk, inv.row_capacity,
                    router_tiles + gate_tiles);
            }
        }
        prefillGridSync<5u>(inv.scratch);

        // Phase 4b: Fused Router Top-K + SharedGateDot Reduce + Shared SwiGLU-Q8 (zero extra barrier!)
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            const bool rt_is_q8 = (inv.router_weights.encoding == WeightEncoding::NativeQuantised);
            const int rt_k_tiles = (rt_is_q8 || inv.router_weights.encoding == WeightEncoding::FP16)
                ? (inv.hidden / 32) : (inv.hidden / 16);
            const int router_sk = selectRouterSplitK(live_rows, rt_k_tiles, rt_is_q8 && ShortChunk);
            phase4bRouterTopKCount<ShortChunk>(
                inv, smem, live_rows, router_sk,
                reinterpret_cast<const float *>(sp(kOffRouterPartials)),
                local_mask,
                reinterpret_cast<std::int32_t *>(sp(kOffExpertCounts)),
                shared_gate_sc, gdot_partials, p3_fused);

            const int sh_sk = selectSharedGateUpSplitK(live_rows, inv.hidden >> 5);
            phase6aSharedSwiGLUQ8(
                inv,
                reinterpret_cast<const float *>(sp(kOffSharedGatePartials)),
                reinterpret_cast<const float *>(sp(kOffSharedUpPartials)),
                live_rows, sh_sk,
                reinterpret_cast<int8_t *>(sp(kOffSharedActQ8)),
                reinterpret_cast<float *>(sp(kOffSharedActScales)));
        }
        prefillGridSync<6u>(inv.scratch);

        // Phase 4c + Shared Down in parallel: CTA 0 builds compact directory while CTAs 1..179 compute Shared Down!
        //   Shifting Shared Down tile_begin=1 gives CTA 0 one fewer tile so phase4c is 100% hidden behind Shared Down!
        phase4cBuildCompactDirectory(
            inv, smem,
            reinterpret_cast<const std::int32_t *>(sp(kOffExpertCounts)),
            reinterpret_cast<std::int32_t *>(sp(kOffExpertOffsets)),
            reinterpret_cast<std::int32_t *>(sp(kOffWriteHeads)),
            reinterpret_cast<std::uint32_t *>(sp(kOffCompactTiles)),
            reinterpret_cast<std::int32_t *>(sp(kOffCtrl)));
        {
            if constexpr (!GeneralCodebooks)
            {
                const int sh_dn_tiles = __builtin_amdgcn_readfirstlane(
                    q8MTiles<ShortChunk>(live_rows) * q8NTiles<ShortChunk>(inv.hidden));
                phaseQ8GemmDispatch<ShortChunk>(
                    smem,
                    reinterpret_cast<const int8_t *>(sp(kOffSharedActQ8)),
                    reinterpret_cast<const float *>(sp(kOffSharedActScales)),
                    inv.shared_down.quantised,
                    inv.shared_output, live_rows, inv.hidden, inv.shared_intermediate,
                    1, 1, 1 + sh_dn_tiles, inv.row_capacity);
            }
            else
            {
                rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
                phaseDenseGemm<GeneralCodebooks, ShortChunk>(
                    smem, decoder,
                    reinterpret_cast<const int8_t *>(sp(kOffSharedActQ8)),
                    reinterpret_cast<const float *>(sp(kOffSharedActScales)),
                    inv.shared_down.quantised,
                    inv.shared_output, live_rows, inv.hidden, inv.shared_intermediate, 1, inv.row_capacity, 1);
            }
        }
        prefillGridSync<7u>(inv.scratch);

        // Phase 5: Lightweight Slot-Index Scatter (only 20 KB!)
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            phase5aScatterSlotIds(inv, live_rows, local_mask);
        }
        prefillGridSync<8u>(inv.scratch);

        // Phase 6: Dynamic-Claimed Wave-Contiguous Routed Gate+Up (fused SwiGLU+Q8 on GFX9!)
        bool p6_fused_act = false;
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const DeviceMoEExpertDescriptor *bank_experts = bank ? bank->experts : nullptr;
            const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
            rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
            p6_fused_act = phase6bRoutedGateUp<GeneralCodebooks, ShortChunk, GateUpCB>(
                inv, smem, decoder, bank_experts, ctrl[2]);
        }
        prefillGridSync<9u>(inv.scratch);

        // Phase 7a: Unfused Routed SwiGLU+Q8 (only when p6_fused_act == false; skipped on GFX9 fast path!)
        if (!p6_fused_act)
        {
            const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
            const std::size_t max_slots = static_cast<std::size_t>(inv.row_capacity) * inv.top_k;
            const std::size_t gu_bytes = align64(max_slots * inv.routed_intermediate * sizeof(float));
            const std::size_t q8_bytes = align64(max_slots * inv.routed_intermediate);
            const std::size_t sc_bytes = align64(max_slots * (inv.routed_intermediate >> 5) * sizeof(float));
            auto *b2 = sp(kOffRoutedGateOut);
            phase7aRoutedSwiGLUQ8Sum(
                inv, ctrl[3],
                reinterpret_cast<const float *>(b2),
                reinterpret_cast<const float *>(b2 + gu_bytes),
                reinterpret_cast<int8_t *>(b2 + 2u * gu_bytes),
                reinterpret_cast<float *>(b2 + 2u * gu_bytes + q8_bytes),
                reinterpret_cast<std::int32_t *>(b2 + 2u * gu_bytes + q8_bytes + sc_bytes));
            prefillGridSync<10u>(inv.scratch);
        }

        // Phase 8: Dynamic-Claimed Wave-Contiguous Routed Down -> route_partials
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const DeviceMoEExpertDescriptor *bank_experts = bank ? bank->experts : nullptr;
            const auto *ctrl = reinterpret_cast<const std::int32_t *>(sp(kOffCtrl));
            rocm_q8_residual::NativeDecoder decoder(inv.iq_tables);
            phase8RoutedDown<GeneralCodebooks, ShortChunk, DownCB>(
                inv, smem, decoder, bank_experts, ctrl[2], ctrl[4]);
        }
        prefillGridSync<11u>(inv.scratch);

        // Phase 9: Deterministic RouteFold (0..top_k-1) + SharedGateAdd -> routed_out & combined_out
        {
            const DeviceMoEPlacementBank *bank = resolveRuntimePlacementBank(inv.runtime_layer);
            const uint8_t *local_mask = bank ? bank->local_compute_mask : nullptr;
            phase9FoldAndSharedGateAdd(
                inv, smem, live_rows, local_mask,
                reinterpret_cast<const float *>(sp(kOffSharedGateSc)));
        }
    }

    bool isSupportedQuantisedCodebook(int cb) noexcept
    {
        return cb == 0 || (cb >= 4 && cb <= 17) || cb == 19 ||
               cb == kNativeQuantisedIQ4XSSourceScaleCodebook ||
               cb == kNativeQuantisedMXFP4Codebook ||
               cb == kNativeQuantisedQ2_0Codebook;
    }

    bool isQuantisedOperandValid(const MatrixOperand &op, int n, int k) noexcept
    {
        return op.encoding == WeightEncoding::NativeQuantised &&
               op.n == n && op.k == k &&
               op.quantised.valid() && op.quantised.n == n && op.quantised.k == k &&
               isSupportedQuantisedCodebook(op.quantised.codebook_id);
    }

    bool isFloatingOrQuantisedValid(const MatrixOperand &op, int n, int k, bool allow_absent) noexcept
    {
        if (op.encoding == WeightEncoding::Absent) return allow_absent;
        if (op.n != n || op.k != k) return false;
        if (op.encoding == WeightEncoding::NativeQuantised)
            return isQuantisedOperandValid(op, n, k);
        return op.floating_weights != nullptr &&
               (op.encoding == WeightEncoding::FP16 ||
                op.encoding == WeightEncoding::BF16 ||
                op.encoding == WeightEncoding::FP32);
    }
} // namespace

std::size_t retainedROCmPrefillHCFFNScratchBytes(
    int row_capacity,
    int hidden,
    int low_rank,
    int num_experts,
    int top_k,
    int routed_intermediate,
    int shared_intermediate) noexcept
{
    return computeScratchLayout(
        row_capacity, hidden, low_rank, num_experts,
        top_k, routed_intermediate, shared_intermediate).total_bytes;
}

hipError_t prepareROCmRetainedPrefillHCFFN(
    const PrefillHCFFNInvocation &invocation,
    int device,
    PrefillHCFFNAdmission &admission)
{
    admission = {};
    if (device < 0 ||
        invocation.row_capacity <= 0 ||
        invocation.hidden <= 0 || (invocation.hidden % 64) != 0 ||
        invocation.low_rank <= 0 || (invocation.low_rank % 32) != 0 ||
        invocation.num_experts <= 0 || invocation.num_experts > kDeviceMoEMaxExperts ||
        invocation.top_k <= 0 || invocation.top_k > kDeviceMoEMaxTopK ||
        invocation.routed_intermediate <= 0 || (invocation.routed_intermediate % 32) != 0 ||
        invocation.shared_intermediate <= 0 || (invocation.shared_intermediate % 32) != 0)
        return hipErrorInvalidValue;

    if (!invocation.trunk_out || !invocation.hc_norm_gain || !invocation.hc_normalized_out ||
        !invocation.hc_activated_down_out || !invocation.hc_read_logits_out ||
        !invocation.hc_mixed_out || !invocation.routing_indices_out ||
        !invocation.routing_weights_out || !invocation.shared_gate_inp ||
        !invocation.shared_output || !invocation.route_partials || !invocation.combined_out ||
        !invocation.scratch)
        return hipErrorInvalidValue;

    if (invocation.has_previous_write &&
        (!invocation.prev_write_residual || !invocation.prev_write_block || !invocation.prev_write_gates))
        return hipErrorInvalidValue;

    if (!invocation.runtime_layer &&
        (!invocation.direct_gate_descs || !invocation.direct_up_descs || !invocation.direct_down_descs))
        return hipErrorInvalidValue;

    // 32-bit saddr byte offsets require each single activation/weight matrix span <= UINT32_MAX.
    const auto fitsU32 = [](std::size_t a, std::size_t b) noexcept {
        return a <= (static_cast<std::size_t>(0xFFFFFFFFu) / (b ? b : 1u));
    };
    const std::size_t uH = static_cast<std::size_t>(invocation.hidden);
    const std::size_t uR = static_cast<std::size_t>(invocation.low_rank);
    const std::size_t uM = static_cast<std::size_t>(invocation.row_capacity);
    const std::size_t uFr = static_cast<std::size_t>(invocation.routed_intermediate);
    const std::size_t uFs = static_cast<std::size_t>(invocation.shared_intermediate);
    if (!fitsU32(uM, 4u * uH) || !fitsU32(4u * uH, uR) ||
        !fitsU32(uH, uFr) || !fitsU32(uH, uFs))
        return hipErrorInvalidValue;

    const int H = invocation.hidden;
    const int R = invocation.low_rank;
    if (!isQuantisedOperandValid(invocation.hc_down, R, 4 * H) ||
        !isQuantisedOperandValid(invocation.hc_up, 4 * H, R) ||
        !isQuantisedOperandValid(invocation.shared_gate, invocation.shared_intermediate, H) ||
        !isQuantisedOperandValid(invocation.shared_up, invocation.shared_intermediate, H) ||
        !isQuantisedOperandValid(invocation.shared_down, H, invocation.shared_intermediate) ||
        !isFloatingOrQuantisedValid(invocation.hc_injection, 4, 4 * H, true))
        return hipErrorInvalidValue;

    if (invocation.router_weights.encoding == WeightEncoding::NativeQuantised)
    {
        if (!isQuantisedOperandValid(invocation.router_weights, invocation.num_experts, H))
            return hipErrorInvalidValue;
    }
    else
    {
        if (invocation.router_weights.encoding != WeightEncoding::FP32 &&
            invocation.router_weights.encoding != WeightEncoding::FP16 &&
            invocation.router_weights.encoding != WeightEncoding::BF16)
            return hipErrorInvalidValue;
        if (invocation.hc_mixed_internal_fp16 &&
            (invocation.router_weights.encoding != WeightEncoding::FP16 || (H & 31) != 0))
            return hipErrorInvalidValue;
        if (!invocation.router_weights.floating_weights ||
            invocation.router_weights.n != invocation.num_experts ||
            invocation.router_weights.k != H)
            return hipErrorInvalidValue;
    }

    if (invocation.route_partials_internal_fp16 && (H & 3) != 0)
        return hipErrorInvalidValue;

    const ScratchLayout L = computeScratchLayout(
        invocation.row_capacity, H, R, invocation.num_experts,
        invocation.top_k, invocation.routed_intermediate, invocation.shared_intermediate);
    if (invocation.scratch_bytes < L.total_bytes || L.total_bytes > 0xFFFFFFFFu)
        return hipErrorInvalidValue;

    PrefillHCFFNInvocation sealed = invocation;
    sealed.scratch_off[kOffCtrl] = static_cast<std::uint32_t>(L.ctrl_off);
    sealed.scratch_off[kOffMixedQ8] = static_cast<std::uint32_t>(L.mixed_q8_off);
    sealed.scratch_off[kOffMixedScales] = static_cast<std::uint32_t>(L.mixed_scales_off);
    sealed.scratch_off[kOffMixedSums] = static_cast<std::uint32_t>(L.mixed_sums_off);
    sealed.scratch_off[kOffSharedGateSc] = static_cast<std::uint32_t>(L.shared_gate_sc_off);
    sealed.scratch_off[kOffInjPartials] = static_cast<std::uint32_t>(L.inj_partials_off);
    sealed.scratch_off[kOffNormQ8] = static_cast<std::uint32_t>(L.norm_q8_off);
    sealed.scratch_off[kOffNormScales] = static_cast<std::uint32_t>(L.norm_scales_off);
    sealed.scratch_off[kOffDownPartials] = static_cast<std::uint32_t>(L.down_partials_off);
    sealed.scratch_off[kOffDownP] = static_cast<std::uint32_t>(L.down_p_off);
    sealed.scratch_off[kOffDownR] = static_cast<std::uint32_t>(L.down_r_off);
    sealed.scratch_off[kOffDownPs] = static_cast<std::uint32_t>(L.down_ps_off);
    sealed.scratch_off[kOffDownRs] = static_cast<std::uint32_t>(L.down_rs_off);
    sealed.scratch_off[kOffExpertCounts] = static_cast<std::uint32_t>(L.expert_counts_off);
    sealed.scratch_off[kOffExpertOffsets] = static_cast<std::uint32_t>(L.expert_offsets_off);
    sealed.scratch_off[kOffWriteHeads] = static_cast<std::uint32_t>(L.write_heads_off);
    sealed.scratch_off[kOffCompactTiles] = static_cast<std::uint32_t>(L.compact_tiles_off);
    sealed.scratch_off[kOffGroupedSlotIds] = static_cast<std::uint32_t>(L.grouped_slot_ids_off);
    sealed.scratch_off[kOffSharedGatePartials] = static_cast<std::uint32_t>(L.shared_gate_partials_off);
    sealed.scratch_off[kOffSharedUpPartials] = static_cast<std::uint32_t>(L.shared_up_partials_off);
    sealed.scratch_off[kOffSharedActQ8] = static_cast<std::uint32_t>(L.shared_act_q8_off);
    sealed.scratch_off[kOffSharedActScales] = static_cast<std::uint32_t>(L.shared_act_scales_off);
    sealed.scratch_off[kOffRouterPartials] = static_cast<std::uint32_t>(L.router_partials_off);
    sealed.scratch_off[kOffRoutedGateOut] = static_cast<std::uint32_t>(L.routed_gate_out_off);
    if (!rocmNativeEmbeddingIQTableView(device, &sealed.iq_tables))
        return hipErrorInvalidValue;

    const bool dense_all_q8 =
        sealed.hc_down.quantised.codebook_id == 19 &&
        sealed.hc_up.quantised.codebook_id == 19 &&
        sealed.shared_gate.quantised.codebook_id == 19 &&
        sealed.shared_up.quantised.codebook_id == 19 &&
        sealed.shared_down.quantised.codebook_id == 19 &&
        sealed.hc_injection.encoding != WeightEncoding::NativeQuantised &&
        (sealed.router_weights.encoding != WeightEncoding::NativeQuantised ||
         sealed.router_weights.quantised.codebook_id == 19);

    const bool short_chunk = (sealed.row_capacity <= 128);
    const std::uint64_t gu_mask = sealed.routed_gate_up_codebook_mask;
    const std::uint64_t dn_mask = sealed.routed_down_codebook_mask;
    const void *fn = nullptr;
    bool general = true;
    if (dense_all_q8)
    {
        if (gu_mask == (1ull << 5) && dn_mask == (1ull << 7))
        {
            fn = short_chunk
                ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 5, 7>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 5, 7>);
            general = false;
        }
        else if (gu_mask == (1ull << 5) && dn_mask == (1ull << 19))
        {
            fn = short_chunk
                ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 5, 19>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 5, 19>);
            general = false;
        }
        else if (gu_mask == (1ull << 7) && dn_mask == (1ull << 7))
        {
            fn = short_chunk
                ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 7, 7>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 7, 7>);
            general = false;
        }
        else if (gu_mask == (1ull << 7) && dn_mask == (1ull << 19))
        {
            fn = short_chunk
                ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 7, 19>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 7, 19>);
            general = false;
        }
        else if (gu_mask == (1ull << 19) && dn_mask == (1ull << 19))
        {
            fn = short_chunk
                ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, true, 19, 19>)
                : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<false, false, 19, 19>);
            general = false;
        }
    }
    if (!fn)
    {
        fn = short_chunk
            ? reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<true, true, 0, 0>)
            : reinterpret_cast<const void *>(rocmRetainedPrefillHCFFNKernel<true, false, 0, 0>);
        general = true;
    }

    int prev_dev = -1;
    (void)hipGetDevice(&prev_dev);
    if (prev_dev != device)
    {
        const hipError_t st = hipSetDevice(device);
        if (st != hipSuccess) return st;
    }

    int active_blocks_per_cu = 0;
    hipError_t st = hipOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_cu, fn, kThreads, 0);
    if (st == hipSuccess)
    {
        const int cu_count = llaminar2::rocmHardwareMetadata().at(device).compute_units;
        if (active_blocks_per_cu > 0 && cu_count > 0)
        {
            const int max_grid = active_blocks_per_cu * cu_count;
            admission.invocation = sealed;
            admission.function = fn;
            admission.device = device;
            admission.grid = static_cast<unsigned>(max_grid);
            admission.general_codebooks = general;
        }
        else if (st == hipSuccess)
        {
            st = hipErrorInvalidConfiguration;
        }
    }

    if (prev_dev >= 0 && prev_dev != device)
        (void)hipSetDevice(prev_dev);
    return st;
}

hipError_t launchROCmRetainedPrefillHCFFN(
    const PrefillHCFFNAdmission &admission,
    hipStream_t stream) noexcept
{
    if (!admission.function || admission.grid == 0u ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    PrefillHCFFNInvocation arg = admission.invocation;
    void *args[1] = {&arg};
    return hipLaunchKernel(admission.function, dim3(admission.grid), dim3(kThreads), args, 0, stream);
}

namespace
{
    /** @brief Quantize FP32 [E, K] router gate into block-major Q8_0 [K/32, E] (8 K32 blocks per CTA). */
    __global__ __launch_bounds__(256, 4)
    void rocmQuantizeRouterGateTransposedQ8Kernel(
        const float *__restrict__ src_fp32,
        std::int8_t *__restrict__ dst_q8,
        std::uint16_t *__restrict__ dst_scales_f16,
        int num_experts,
        int hidden)
    {
        const int bpr = hidden >> 5;
        const int sg = static_cast<int>(threadIdx.x) >> 5;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int blk_idx = static_cast<int>(blockIdx.x) * 8 + sg;
        if (blk_idx >= num_experts * bpr) return;
        const int e = blk_idx / bpr;
        const int b = blk_idx - e * bpr;
        const float v = src_fp32[static_cast<std::size_t>(e) * hidden + b * 32 + lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, shflXor32(amax, 16));
        amax = fmaxf(amax, shflXor32(amax, 8));
        amax = fmaxf(amax, shflXor32(amax, 4));
        amax = fmaxf(amax, shflXor32(amax, 2));
        amax = fmaxf(amax, shflXor32(amax, 1));
        const __half hscale = __float2half(amax * (1.0f / 127.0f));
        const float scale = __half2float(hscale);
        const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        const int qi = max(-127, min(127, static_cast<int>(rintf(v * inv))));
        const std::size_t dst_blk = static_cast<std::size_t>(b) * num_experts + e;
        dst_q8[dst_blk * 32u + lane] = static_cast<std::int8_t>(qi);
        if (lane == 0)
            dst_scales_f16[dst_blk] = __half_as_ushort(hscale);
    }
} // namespace

hipError_t launchROCmQuantizeRouterGateTransposedQ8(
    const float *src_fp32,
    std::int8_t *dst_q8,
    std::uint16_t *dst_scales_f16,
    int num_experts,
    int hidden,
    hipStream_t stream) noexcept
{
    if (!src_fp32 || !dst_q8 || !dst_scales_f16 ||
        num_experts <= 0 || hidden <= 0 || (hidden % 32) != 0 ||
        reinterpret_cast<std::uintptr_t>(stream) <= 2u)
        return hipErrorInvalidValue;
    const int total_blocks = num_experts * (hidden >> 5);
    const unsigned grid = static_cast<unsigned>((total_blocks + 7) / 8);
    void *args[5] = {
        const_cast<float **>(&src_fp32),
        &dst_q8,
        &dst_scales_f16,
        &num_experts,
        &hidden
    };
    return hipLaunchKernel(
        reinterpret_cast<const void *>(rocmQuantizeRouterGateTransposedQ8Kernel),
        dim3(grid), dim3(256), args, 0, stream);
}

} // namespace llaminar2::rocm::retained_prefill_hc_ffn
