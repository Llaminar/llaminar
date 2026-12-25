/**
 * @file ROCmRetainedPrefillGDNLayout.hip.inc
 * @brief Shared scratch layout, LDS union, grid barrier, and shard dispatch declarations
 *        for ROCm persistent prefill GDN megakernels.
 *
 * Strictly isolates heavy headers:
 *   - Fast Q8_0 shard (ENABLE_Q6K=0, ENABLE_UNIVERSAL=0) parses neither FastQ6K nor UniversalCodebook.
 *   - Fast Q6_K shard (ENABLE_Q6K=1, ENABLE_UNIVERSAL=0) parses FastQ6K only.
 *   - Universal shard (ENABLE_Q6K=1, ENABLE_UNIVERSAL=1) parses all-19-codebook decoders.
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillGDN.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastQ6K.cuh"
#endif

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q45K) && LLAMINAR_PREFILL_GDN_ENABLE_Q45K
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastDense.cuh"
#endif

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::retained_prefill_gdn
{
namespace detail
{
    enum class GDNKernelMode : int
    {
        Q8Only = 0,
        Q6Fast = 1,
        General = 2,
        Q6_Q6 = 3,
        Q8_Q6 = 4,
        Q5_Q8 = 5,
        Q5_Q5 = 6,
        Q6_Q5 = 7,
        Q4_Q8 = 8,
        Q4_Q4 = 9,
        Q5Q6_Q8 = 10,
        Q5Q6_Q5 = 11,
        Q8Q6_Q8 = 12,
    };

    const void *getGDNKernelFnQ8(bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnQ6(bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnQ6Out(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnQ5(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnQ65(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnQ4(PrefillGDNCodebookMode mode, bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnMix(bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnFloat(bool short_chunk, bool skip_hc) noexcept;
    const void *getGDNKernelFnGen(bool short_chunk, bool skip_hc) noexcept;
} // namespace detail

namespace
{
    constexpr int kThreads = 256;
    constexpr int kWyChunk = 64;
    constexpr int kWyGMetaStride = 132;
    constexpr int kSerialThreshold = 192;
    constexpr unsigned kMaxBarrierPhases = 16u;
    constexpr std::size_t kBarrierWordsPerPhase = 4u;
    // Preserve [0..511] exclusively for persistent generation barriers across all serial-overlaid
    // megakernels (GDN, QSA, PLE, HCFFN); place dynamic work-queue counters in [512..767] (4 x 64B)
    // and pad header to 1024 B (2 x 512 B) to preserve mod-512 B HBM2 channel alignment.
    constexpr std::size_t kDynQueueWordBase = 128u;
    constexpr std::size_t kBarrierBytes = 1024u;

    constexpr std::size_t align64(std::size_t n) noexcept
    {
        return (n + 63u) & ~std::size_t(63u);
    }

    /** @brief Compute dynamic Split-K factor for HC_Down based on live row count. */
    __host__ __device__ __forceinline__ int selectHCDownSplitK(int live_rows, int k_blocks) noexcept
    {
        (void)live_rows;
        int sk = 6;
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
    }

    /** @brief Compute dynamic Split-K factor for ssm_out based on live row count. */
    __host__ __device__ __forceinline__ int selectOutProjSplitK(int live_rows, int k_blocks) noexcept
    {
        (void)live_rows;
        (void)k_blocks;
        return 1;
    }

    __host__ __device__ __forceinline__ int splitKCompactPlaneStrideRows(int live_rows) noexcept
    {
        return (live_rows > 0) ? live_rows : 1;
    }

    __host__ __device__ __forceinline__ std::size_t hcDownSplitKReservedRows(int row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        return 6u * M; // selectHCDownSplitK <= 6 with compact plane stride live_rows
    }

    __host__ __device__ __forceinline__ std::size_t outProjSplitKReservedRows(int row_cap) noexcept
    {
        (void)row_cap;
        // selectOutProjSplitK always returns 1 (direct write to inv.attn_proj_out):
        // reclaim the dead 2.62 MB/GPU (10.49 MB at TP4) ssm_out split-K partial bank!
        return 0u;
    }

    /** @brief Number of M tiles for compile-time Q8 GEMM specialization (32x32_K4 for ShortChunk, 64x64 otherwise). */
    template <bool ShortChunk>
    __host__ __device__ __forceinline__ int q8MTiles(int live_rows) noexcept
    {
        if constexpr (ShortChunk)
            return (live_rows + 31) >> 5;
        else
            return (live_rows + 63) >> 6;
    }

    /** @brief Number of N tiles for compile-time Q8 GEMM specialization (32 for ShortChunk, 64 otherwise). */
    template <bool ShortChunk>
    __host__ __device__ __forceinline__ int q8NTiles(int n_cols) noexcept
    {
        if constexpr (ShortChunk)
            return (n_cols + 31) >> 5;
        else
            return (n_cols + 63) >> 6;
    }

    enum ScratchOffIdx : int
    {
        kOffMixedQ8 = 0,
        kOffMixedScales = 1,
        kOffInjPartials = 2,
        kOffNormQ8 = 3,
        kOffNormScales = 4,
        kOffDownPartials = 5,
        kOffDownP = 6,
        kOffDownR = 7,
        kOffDownPs = 8,
        kOffDownRs = 9,
        kOffQNorm = 10,
        kOffKNorm = 11,
        kOffGdnOutQ8 = 12,
        kOffGdnOutScales = 13,
        kOffOutPartials = 14,
        kOffWyW = 15,
        kOffWyU = 16,
        kOffWyQkt = 17,
        kOffWyTmp = 18,
        kOffWyG = 19,
    };

    /** @brief Overlaid scratch buffer layout inside one serial-graph-family workspace bank. */
    struct ScratchLayout
    {
        std::size_t barrier_off = 0;
        std::size_t mixed_q8_off = 0;
        std::size_t mixed_scales_off = 0;
        // Overlay A (Phases 1-3: HC prefix)
        std::size_t inj_partials_off = 0;
        std::size_t norm_q8_off = 0;
        std::size_t norm_scales_off = 0;
        std::size_t down_partials_off = 0;
        std::size_t down_p_off = 0;
        std::size_t down_r_off = 0;
        std::size_t down_ps_off = 0;
        std::size_t down_rs_off = 0;
        std::size_t overlay_a_end = 0;
        // Overlay B (Phases 5-7: GDN conv/rec/out; zero S_hist — fused carry-readout keeps S resident in LDS)
        std::size_t q_norm_off = 0;
        std::size_t k_norm_off = 0;
        std::size_t gdn_out_q8_off = 0;
        std::size_t gdn_out_scales_off = 0;
        std::size_t out_partials_off = 0;
        std::size_t wy_w_off = 0;
        std::size_t wy_u_off = 0;
        std::size_t wy_qkt_off = 0;
        std::size_t wy_tmp_off = 0;
        std::size_t wy_g_off = 0;
        std::size_t overlay_b_end = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ ScratchLayout computeScratchLayout(
        int row_cap, int hidden, int low_rank, int n_k_heads, int n_v_heads) noexcept
    {
        ScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t R = static_cast<std::size_t>(low_rank > 0 ? low_rank : 1);
        const std::size_t nk = static_cast<std::size_t>(n_k_heads > 0 ? n_k_heads : 1);
        const std::size_t nv = static_cast<std::size_t>(n_v_heads > 0 ? n_v_heads : 1);
        const std::size_t nc = (M + static_cast<std::size_t>(kWyChunk) - 1u) / static_cast<std::size_t>(kWyChunk);
        const std::size_t ch_total = nc * nv;

        std::size_t off = 0u;
        L.barrier_off = off; off += kBarrierBytes;
        L.mixed_q8_off = off; off += align64(M * (H + 64u));
        L.mixed_scales_off = off; off += align64(M * ((H / 32u) + 2u) * sizeof(float));
        const std::size_t overlay_base = off;

        // Overlay A: HC prefix (inj_partials holds 16 floats/row + 4 inv_rms floats/row = 20 floats/row;
        // +64 B/row pad on norm_q8 / +2 floats/row on norm_scales eliminates 16-way GFX9 L1 set conflicts on 4H=10240)
        std::size_t a = overlay_base;
        L.inj_partials_off = a; a += align64(M * 20u * sizeof(float));
        L.norm_q8_off = a; a += align64(M * (4u * H + 64u));
        L.norm_scales_off = a; a += align64(M * (((4u * H) / 32u) + 2u) * sizeof(float));
        const std::size_t max_sk_rows = hcDownSplitKReservedRows(row_cap);
        L.down_partials_off = a; a += align64(max_sk_rows * R * sizeof(float));
        L.down_p_off = a; a += align64(M * R);
        L.down_r_off = a; a += align64(M * R);
        L.down_ps_off = a; a += align64(M * (R / 32u) * sizeof(float));
        L.down_rs_off = a; a += align64(M * (R / 32u) * sizeof(float));
        L.overlay_a_end = a;

        // Overlay B: GDN Conv + Recurrence + OutProj
        std::size_t b = overlay_base;
        L.q_norm_off = b; b += align64(M * nk * 128u * sizeof(float));
        L.k_norm_off = b; b += align64(M * nk * 128u * sizeof(float));
        L.gdn_out_q8_off = b; b += align64(M * nv * 128u);
        L.gdn_out_scales_off = b; b += align64(M * nv * 4u * sizeof(float));
        L.out_partials_off = b; b += align64(outProjSplitKReservedRows(row_cap) * H * sizeof(float));
        L.wy_w_off = b; b += align64(ch_total * 64u * 128u * sizeof(float));
        L.wy_u_off = b; b += align64(ch_total * 64u * 128u * sizeof(float));
        L.wy_qkt_off = b; b += align64(ch_total * 64u * 64u * sizeof(float));
        // Zero-S_hist WY temporary scratch: holds Phase 6a0 K@K^T + Q@K^T Gram blocks (2 * nc * nk * 64x64);
        // L_inv stays 100% resident in LDS across fused phase6a1WYInvAndMat (zero L_inv/Beta global traffic!).
        const std::size_t wy_tmp_floats = 2u * nc * nk * 64u * 64u;
        L.wy_tmp_off = b; b += align64(wy_tmp_floats * sizeof(float));
        L.wy_g_off = b; b += align64(ch_total * static_cast<std::size_t>(kWyGMetaStride) * sizeof(float));
        L.overlay_b_end = b;

        L.total_bytes = align64(a > b ? a : b);
        return L;
    }

    /** @brief Stateless compile-time phase grid barrier (zero live SGPRs/VGPRs across phases!). */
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

    /**
     * @brief Reset an integer-only dynamic tile work-queue counter in the scratch header.
     *
     * Must be invoked before the `prefillGridSync` preceding the consuming GEMM phase so every
     * CTA observes `init_val` (typically `gridDim.x`, because each CTA executes static tile
     * `blockIdx.x` first). Uses integer scalar atomics strictly for work assignment — each
     * tile owns disjoint output coordinates and runs in fixed K-order (0 differing FP32 bits).
     */
    template <unsigned Slot>
    __device__ __forceinline__ void resetDynTileCounter(void *scratch_base, unsigned init_val) noexcept
    {
        static_assert(Slot < 4u, "Max 4 dedicated 64B dynamic tile queue slots in GDN header");
#if defined(__HIP_DEVICE_COMPILE__)
        if (__builtin_amdgcn_readfirstlane(blockIdx.x) == 0u)
        {
            auto *ctr = reinterpret_cast<std::uint32_t *>(scratch_base) + kDynQueueWordBase + Slot * 16u;
#if defined(__GFX9__)
            if (threadIdx.x < 64u)
            {
                unsigned v = __builtin_amdgcn_readfirstlane(init_val);
                __asm__ volatile("s_atomic_swap %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                 : "+s"(v) : "s"(ctr) : "memory");
            }
#else
            if (threadIdx.x == 0u)
                atomicExch(ctr, init_val);
#endif
        }
#else
        (void)scratch_base;
        (void)init_val;
#endif
    }

    /**
     * @brief Claim the next sequential dynamic tile index for the calling CTA.
     *
     * Brackets LDS broadcast word reuse (`smem_u32`) with two `__syncthreads()`, so callers
     * need no extra trailing `__syncthreads()` between dynamic tiles and `smem` is barrier-clean
     * on loop exit.
     */
    __device__ __forceinline__ int fetchNextDynTile(void *scratch_base, unsigned slot, void *smem_u32) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        auto *st = reinterpret_cast<std::uint32_t *>(smem_u32);
        __syncthreads();
#if defined(__GFX9__)
        if (threadIdx.x < 64u)
        {
            auto *ctr = reinterpret_cast<std::uint32_t *>(scratch_base) + kDynQueueWordBase + slot * 16u;
            unsigned inc = 1u;
            __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                             : "+s"(inc) : "s"(ctr) : "memory");
            if (threadIdx.x == 0u)
                *st = inc;
        }
#else
        if (threadIdx.x == 0u)
        {
            auto *ctr = reinterpret_cast<std::uint32_t *>(scratch_base) + kDynQueueWordBase + slot * 16u;
            *st = atomicAdd(ctr, 1u);
        }
#endif
        __syncthreads();
        const int next = __builtin_amdgcn_readfirstlane(static_cast<int>(*st));
        __syncthreads();
        return next;
#else
        (void)scratch_base;
        (void)slot;
        (void)smem_u32;
        return 0;
#endif
    }

    /** @brief Phase-exclusive static LDS union strictly <= 21,760 B (3 CTAs/CU on MI50). */
    union alignas(16) PrefillGDNShared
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
        } q8; // 19,840 B (native alignas(16) int4/float4 -> ds_read_b128, zero bank conflicts!)
        struct
        {
            alignas(16) int4 sA[2][4][8][9];   // 9,216 B
            alignas(16) int4 sB[2][4][8][9];   // 9,216 B
            alignas(16) float sAs[2][4][32];   // 1,024 B
            alignas(16) float sBs[2][4][32];   // 1,024 B
        } q8_32; // 20,480 B (32x32 K-parallel BPT=4 tile for M<=128; epilogue overlays sRed[3][32][32] = 12,288 B!)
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
            float sL[64][65];
            union
            {
                struct
                {
                    float sKt[8][64];
                    float sQt[8][64];
                };
                alignas(16) float4 sB[16][16]; // 4,096 B: 16x64 B-tile for fused in-LDS L_inv @ (K, V)
            };
            float sG[64];
            float sBeta[64];
            float sExpG[64];
        } wy_prep; // 21,504 B = 42 * 512 B (exact 3 CTAs/CU on gfx906!)
        struct
        {
            alignas(16) float sQ[2][16][36]; // 4,608 B (32x32 FP32 BK=16 joint 1-wave KKT+QKT Gram tile)
            alignas(16) float sK[2][16][36]; // 4,608 B
            alignas(16) float sB[2][16][36]; // 4,608 B -> 13,824 B <= 21,504 B!
        } wy_gram32;
        struct
        {
            alignas(16) float4 sS[128][4];             //  8,192 B (resident S_c[k][v], BV=16 — never overlaid by sU!)
            alignas(16) float4 sU[64][4];              //  4,096 B (resident U_corr[64][16]; M_c & K_dec broadcast via quad-DPP!)
            float sDec[64];                            //    256 B (resident exp(g_end - g_j) for zero-LDS Phase B!)
        } wy_state; // 12,544 B <= 21,504 B (zero-S_hist 0-ULP Quad-DPP BV=16 fused carry + readout, 3 CTAs/CU on gfx906!)
        struct
        {
#if defined(__GFX9__)
            alignas(16) float4 q_tile[2][8][32]; // 8,192 B
            alignas(16) float4 k_tile[2][8][32]; // 8,192 B
            union
            {
                alignas(16) float4 v_tile4[2][8][4]; // 1,024 B (coalesced float4 V loads)
                alignas(16) float  v_tile[2][8][16]; // 1,024 B
            };
            union
            {
                alignas(16) float4 o_tile4[2][8][4]; // 1,024 B (double-buffered coalesced float4 O writeback -> 1 barrier/TILE_T!)
                alignas(16) float  o_tile[2][8][16]; // 1,024 B
            };
#else
            alignas(16) float4 q_tile[16][32];
            alignas(16) float4 k_tile[16][32];
            float v_tile[16][16];
#endif
            float g_dec[kSerialThreshold];
            float g_bet[kSerialThreshold];
        } serial; // 19,968 B <= 21,504 B (double-buffered 16-lane pure-DPP tiles + float4 V/O on GFX9!)
        struct
        {
            int32_t sA[16][68];
            float sAs[2][64];
            float sAsum[2][64];
            int32_t sB[16][68];
            float sBs0[2][64];
            float sBs1[2][64];
        } gen; // 10,752 B
    };
    static_assert(sizeof(PrefillGDNShared) <= 21504u, "PrefillGDNShared must fit 42*512B = 21,504B (3 CTAs/CU on gfx906)");

#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q6K) && LLAMINAR_PREFILL_GDN_ENABLE_Q6K
    static_assert(sizeof(PrefillGDNShared) >= sizeof(prefill_fast_q6k::Q6KGemm64x64Shared),
                  "PrefillGDNShared must overlay Q6KGemm64x64Shared");
    static_assert(sizeof(PrefillGDNShared) >= sizeof(prefill_fast_q6k::Q6KGemm32x64K2Shared),
                  "PrefillGDNShared must overlay Q6KGemm32x32K4Shared");
#endif
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_Q45K) && LLAMINAR_PREFILL_GDN_ENABLE_Q45K
    static_assert(sizeof(PrefillGDNShared) >= sizeof(prefill_fast_dense::DenseGemm64x64Shared),
                  "PrefillGDNShared must overlay DenseGemm64x64Shared");
    static_assert(sizeof(PrefillGDNShared) >= sizeof(prefill_fast_dense::DenseGemm32x64K2Shared),
                  "PrefillGDNShared must overlay DenseGemm32x64K2Shared");
#endif
#if defined(LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_GDN_ENABLE_UNIVERSAL
    static_assert(sizeof(PrefillGDNShared) >= sizeof(prefill_universal::UniversalGemmShared),
                  "PrefillGDNShared must overlay UniversalGemmShared");
    using GDNDecoder = rocm_q8_residual::NativeDecoder;
    __device__ __forceinline__ GDNDecoder makeGDNDecoder(const llaminar2::NativeEmbeddingIQTables &t)
    {
        return GDNDecoder{t};
    }
#else
    struct GDNDecoder {};
    __device__ __forceinline__ GDNDecoder makeGDNDecoder(const llaminar2::NativeEmbeddingIQTables &)
    {
        return GDNDecoder{};
    }
#endif
} // namespace
} // namespace llaminar2::rocm::retained_prefill_gdn
