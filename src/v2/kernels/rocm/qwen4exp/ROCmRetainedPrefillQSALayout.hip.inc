/**
 * @file ROCmRetainedPrefillQSALayout.hip.inc
 * @brief Shared scratch layouts, LDS unions, grid barrier, and shard dispatch declarations
 *        for ROCm persistent prefill QSA Pre-Attention & Post-Attention megakernels.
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

#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillQSA.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastQ6K.cuh"
#endif

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillFastDense.cuh"
#endif

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
#include "kernels/rocm/qwen4exp/ROCmRetainedPrefillUniversalCodebook.cuh"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#endif

#include <cmath>
#include <cstdint>

namespace llaminar2::rocm::retained_prefill_qsa
{
namespace detail
{
    enum class QSAKernelMode : int
    {
        Q8Only = 0,
        Q6Fast = 1,
        General = 2,
        Q5Fast = 3,
        Q4Fast = 4,
        FloatFast = 5,
        IQ4Fast = 6,
    };

    const void *getQSAPreKernelFnQ8(bool short_chunk, bool skip_hc) noexcept;
    const void *getQSAPreKernelFnQ6(bool short_chunk, bool skip_hc) noexcept;
    const void *getQSAPreKernelFnQ5(bool short_chunk, bool skip_hc) noexcept;
    const void *getQSAPreKernelFnQ4(bool short_chunk, bool skip_hc) noexcept;
    const void *getQSAPreKernelFnMix(bool short_chunk, bool skip_hc) noexcept;
    const void *getQSAPreKernelFnFloat(bool short_chunk, bool skip_hc) noexcept;
    const void *getQSAPreKernelFnGen(bool short_chunk, bool skip_hc) noexcept;
    const void *getQSAPostKernelFnQ8(bool short_chunk) noexcept;
    const void *getQSAPostKernelFnQ6(bool short_chunk) noexcept;
    const void *getQSAPostKernelFnQ5(bool short_chunk) noexcept;
    const void *getQSAPostKernelFnQ4(bool short_chunk) noexcept;
    const void *getQSAPostKernelFnFloat(bool short_chunk) noexcept;
    const void *getQSAPostKernelFnGen(bool short_chunk) noexcept;
    const void *getPLEKernelFnQ8(bool short_chunk) noexcept;
    const void *getPLEKernelFnFloat(bool short_chunk) noexcept;
    const void *getPLEKernelFnIQ4(bool short_chunk) noexcept;
    const void *getPLEKernelFnGen(bool short_chunk) noexcept;
} // namespace detail

namespace
{
    constexpr int kThreads = 256;
    constexpr int kHeadDim = 256;
    // Preserve [0..511] exclusively for persistent generation barriers across all serial-overlaid
    // megakernels; place dynamic work-queue counters in [512..767] (4 x 64B) and keep 1024 B header
    // (2 x 512 B) to preserve exact mod-512 B HBM2 channel alignment of scratch buffers.
    constexpr std::size_t kDynQueueWordBase = 128u;
    constexpr std::size_t kBarrierBytes = 1024u;

    __host__ __device__ __forceinline__ std::size_t align64(std::size_t v) noexcept
    {
        return (v + 63u) & ~std::size_t(63u);
    }

    __device__ __forceinline__ int freshTid() noexcept
    {
        int t = static_cast<int>(threadIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__("" : "+v"(t));
#endif
        return t;
    }

    __device__ __forceinline__ float shflXor32(float v, int mask) noexcept
    {
#if defined(__GFX9__)
        return __shfl_xor(v, mask, 64);
#else
        return __shfl_xor(v, mask, 32);
#endif
    }

    __host__ __device__ __forceinline__ int selectHCDownSplitK(int live_rows, int k_blocks) noexcept
    {
        int sk = (live_rows <= 128) ? 12 : 6;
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

    __host__ __device__ __forceinline__ int selectIndexerSplitK(int live_rows, int n_cols, int k_tiles16) noexcept
    {
        const int mTiles = (live_rows + 63) >> 6;
        const int nTiles = (n_cols + 63) >> 6;
        const int base = (mTiles * nTiles > 0) ? (mTiles * nTiles) : 1;
        int sk = 180 / base;
        if (sk > 16) sk = 16;
        if (sk < 1) sk = 1;
        if (sk > k_tiles16) sk = (k_tiles16 > 0) ? k_tiles16 : 1;
        return sk;
    }

    __host__ __device__ __forceinline__ int selectWoSplitK(int live_rows, int k_blocks) noexcept
    {
        int sk = (live_rows <= 64) ? 2 : 1;
        if (sk > k_blocks) sk = (k_blocks > 0) ? k_blocks : 1;
        return sk;
    }

    // Canonical split-K compact plane-stride & reserved-row helpers (single source of truth
    // shared by host layout sizing, device GEMM producers, and device split-K reducers).
    // Using compact plane stride live_rows bounds every required extent <= reserved_rows
    // for all row_cap >= 1 and 1 <= live_rows <= row_cap (eliminates the M=1024, m=1 W_O overrun).
    __host__ __device__ __forceinline__ int splitKCompactPlaneStrideRows(int live_rows) noexcept
    {
        return (live_rows > 0) ? live_rows : 1;
    }

    __host__ __device__ __forceinline__ std::size_t hcDownSplitKReservedRows(int row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t m_le_128 = (M < 128u) ? M : 128u;
        const std::size_t lo = 12u * m_le_128; // live_rows <= 128 -> selectHCDownSplitK <= 12
        const std::size_t hi = 6u * M;         // live_rows > 128  -> selectHCDownSplitK <= 6
        return (hi > lo) ? hi : lo;
    }

    __host__ __device__ __forceinline__ std::size_t indexerSplitKReservedRows(int row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        return 16u * M; // selectIndexerSplitK <= 16 -> sk * live_rows <= 16 * M
    }

    __host__ __device__ __forceinline__ std::size_t woSplitKReservedRows(int row_cap) noexcept
    {
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        // selectWoSplitK(m, k) == 2 iff m <= 64, else 1 (direct write, 0 partials).
        // With compact plane stride m, required extent <= 2 * min(M, 64) for all 1 <= m <= M.
        return 2u * ((M < 64u) ? M : 64u);
    }

    // Pre-Attention scratch offset indices
    constexpr int kPreOffMixedQ8      = 0;
    constexpr int kPreOffMixedScales  = 1;
    constexpr int kPreOffInjPartials  = 2;
    constexpr int kPreOffNormQ8       = 3;
    constexpr int kPreOffNormScales   = 4;
    constexpr int kPreOffDownPartials = 5;
    constexpr int kPreOffDownP        = 6;
    constexpr int kPreOffDownR        = 7;
    constexpr int kPreOffDownPs       = 8;
    constexpr int kPreOffDownRs       = 9;
    constexpr int kPreOffIdxPartials  = 10;

    // Post-Attention scratch offset indices
    constexpr int kPostOffAttnQ8      = 0;
    constexpr int kPostOffAttnScales  = 1;
    constexpr int kPostOffWoPartials  = 2;

    struct PreScratchLayout
    {
        std::size_t mixed_q8_off = 0;
        std::size_t mixed_scales_off = 0;
        std::size_t inj_partials_off = 0;
        std::size_t norm_q8_off = 0;
        std::size_t norm_scales_off = 0;
        std::size_t down_partials_off = 0;
        std::size_t down_p_off = 0;
        std::size_t down_r_off = 0;
        std::size_t down_ps_off = 0;
        std::size_t down_rs_off = 0;
        std::size_t idx_partials_off = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ PreScratchLayout computePreScratchLayout(
        int row_cap, int hidden, int low_rank) noexcept
    {
        PreScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t R = static_cast<std::size_t>(low_rank > 0 ? low_rank : 1);

        std::size_t off = kBarrierBytes;
        L.mixed_q8_off = off; off += align64(M * (H + 64u));
        L.mixed_scales_off = off; off += align64(M * ((H / 32u) + 2u) * sizeof(float));
        const std::size_t overlay_base = off;

        // Overlay A: HC prefix (Phases 1..3; inj_partials holds 16 floats/row + 4 inv_rms floats/row = 20 floats/row;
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

        // Overlay B: Floating indexer split-K partials (max 512 cols x 16 splits, compact stride live_rows)
        std::size_t b = overlay_base;
        L.idx_partials_off = b; b += align64(indexerSplitKReservedRows(row_cap) * 512u * sizeof(float));

        L.total_bytes = align64(a > b ? a : b);
        return L;
    }

    struct PostScratchLayout
    {
        std::size_t attn_q8_off = 0;
        std::size_t attn_scales_off = 0;
        std::size_t wo_partials_off = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ PostScratchLayout computePostScratchLayout(
        int row_cap, int hidden, int feature_dim) noexcept
    {
        PostScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);
        const std::size_t F = static_cast<std::size_t>(feature_dim > 0 ? feature_dim : 1);

        std::size_t off = kBarrierBytes;
        L.attn_q8_off = off; off += align64(M * F);
        L.attn_scales_off = off; off += align64(M * (F / 32u) * sizeof(float));
        // Compact split-K partials: selectWoSplitK <= 2 iff live_rows <= 64 -> <= 2 * min(M, 64) rows.
        const std::size_t max_sk_rows = woSplitKReservedRows(row_cap);
        L.wo_partials_off = off; off += align64(max_sk_rows * H * sizeof(float));
        L.total_bytes = align64(off);
        return L;
    }

    constexpr int kPLEOffCtrl         = 0;
    constexpr int kPLEOffRowToUniq    = 1;
    constexpr int kPLEOffUniqToRow    = 2;
    constexpr int kPLEOffEmbQ8        = 3;
    constexpr int kPLEOffEmbScales    = 4;
    constexpr int kPLEOffUniqEmbFP32  = 5;

    struct PLEScratchLayout
    {
        std::size_t ctrl_off = 0;
        std::size_t row_to_uniq_off = 0;
        std::size_t uniq_to_row_off = 0;
        std::size_t emb_q8_off = 0;
        std::size_t emb_scales_off = 0;
        std::size_t uniq_emb_fp32_off = 0;
        std::size_t total_bytes = 0;
    };

    __host__ __device__ __forceinline__ PLEScratchLayout computePLEScratchLayout(
        int row_cap, int hidden) noexcept
    {
        PLEScratchLayout L{};
        const std::size_t M = static_cast<std::size_t>(row_cap > 0 ? row_cap : 1);
        const std::size_t H = static_cast<std::size_t>(hidden > 0 ? hidden : 1);

        std::size_t off = kBarrierBytes;
        L.ctrl_off          = off; off += 64u;
        L.row_to_uniq_off   = off; off += align64(M * sizeof(std::int32_t));
        L.uniq_to_row_off   = off; off += align64(M * sizeof(std::int32_t));
        L.emb_q8_off        = off; off += align64(M * H);
        L.emb_scales_off    = off; off += align64(M * (H / 32u) * sizeof(float));
        L.uniq_emb_fp32_off = off; off += align64(M * H * sizeof(float));
        L.total_bytes       = align64(off);
        return L;
    }

    template <unsigned Phase>
    __device__ __forceinline__ void prefillGridSync(void *scratch_base)
    {
        static_assert(Phase < 8u, "Max 8 resident grid barrier phases");
        constexpr unsigned kStride = 65536u;
        constexpr unsigned kMask = kStride - 1u;
        std::uint32_t *counter = reinterpret_cast<std::uint32_t *>(scratch_base) + Phase * 16u;
#if defined(__GFX9__)
        const unsigned members = __builtin_amdgcn_readfirstlane(gridDim.x);
        const unsigned bid0 = __builtin_amdgcn_readfirstlane(blockIdx.x);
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
                if ((cur & ~kMask) != before) break;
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
            const unsigned members = gridDim.x;
            const unsigned add_v = (blockIdx.x == 0u) ? (kStride - members + 1u) : 1u;
            const unsigned old = atomicAdd(counter, add_v);
            const unsigned before = old & ~kMask;
            while ((__hip_atomic_load(counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) & ~kMask) == before)
            {
            }
        }
        __syncthreads();
        __threadfence();
#endif
    }

    /**
     * @brief Reset an integer-only dynamic tile work-queue counter in the scratch header.
     *
     * Must execute before the `prefillGridSync` preceding the consuming GEMM phase so all CTAs
     * observe `init_val` (typically `gridDim.x`, since each CTA computes static tile `blockIdx.x`
     * first). Integer-only work assignment; each tile writes disjoint coordinates in fixed K-order.
     */
    template <unsigned Slot>
    __device__ __forceinline__ void resetDynTileCounter(void *scratch_base, unsigned init_val) noexcept
    {
        static_assert(Slot < 4u, "Max 4 dedicated 64B dynamic tile queue slots in QSA header");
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

    /** @brief Phase-exclusive static LDS union (<= 21,504 B -> 3 CTAs/CU on gfx906!). */
    union alignas(16) PrefillQSAShared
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
        } norm_red; // 2,304 B (<< 21,504 B; both rows stay in VGPRs -> ZERO sV LDS traffic!)
        struct
        {
            struct {
                alignas(16) int4 b0[8][17];
                alignas(16) int4 pad[4];
                alignas(16) int4 b1[8][17];
            } sA[2];
            alignas(16) int4 sB[2][16][17];
            alignas(16) float4 sAS[2][2][20];
            alignas(16) float4 sBS[2][2][16];
        } q8_gemm;
        struct
        {
            alignas(16) int4 sA[2][2][8][9];   // 4,608 B
            alignas(16) int4 sB[2][2][8][17];  // 8,704 B
            alignas(16) float sAs[2][2][32];   // 512 B
            alignas(16) float sBs[2][2][64];   // 1,024 B
        } q8_32; // 14,848 B (32x64 K-parallel BPT=2 tile for M<=128)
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
        } f_gemm;
        struct
        {
            alignas(16) uint4 sA[16][33]; // 8,448 B: 128 rows x 16 FP16-pairs (+1 uint4 pad)
            alignas(16) uint4 sB[16][17]; // 4,352 B:  64 cols x 16 FP16-pairs (+1 uint4 pad)
        } ple_f128x64; // 12,800 B <= 21,504 B (single-buffered + reg-prefetched 3-CTA/CU PLE BF16/FP16!)
        struct
        {
            alignas(16) int4 sA[2][8][4];           //  1,024 B: 2 buffers x 8 k-words x 16 rows
            alignas(16) float4 sAs[2][4];           //    128 B: 2 buffers x 16 FP32 A scales
            alignas(16) float4 sAsum[2][4];         //    128 B: 2 buffers x 16 FP32 A block sums
            alignas(16) int4 sB[2][8][64];          // 16,384 B: 2 buffers x 8 k-words x 256 head dims
            alignas(16) uint4 sBm0[2][32];          //  1,024 B: Q8=FP16 scale | Q6=d16 | Q5/Q4=FP16 sBs
            alignas(16) uint4 sBm1[2][32];          //  1,024 B: Q6=c16 (2x int8) | Q5/Q4=FP16 sBm
            alignas(16) std::uint32_t sQhLut[256];  //  1,024 B: GFX9 Q6_K 256-entry LUT (zero HBM reads)
        } direct_kv; // 20,736 B <= 21,504 B (3 CTAs/CU on gfx906; direct-to-FP16 K/V head tile!)
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
        struct
        {
            alignas(16) int4 sA[16][2];             //    512 B: 16 rows x 32B Q8 activations
            alignas(16) float sAs[16];              //     64 B: 16 FP32 A scales
            alignas(16) std::int32_t sAsum[16][4];  //    256 B: 16 x 4 subgroup sums
            alignas(16) int4 sWLo[256];             //  4,096 B: 256 cols x w[0..3]
            alignas(16) int4 sWHi[256];             //  4,096 B: 256 cols x w[4..7]
            alignas(16) float sWsLo[256];           //  1,024 B
            alignas(16) float sWsHi[256];           //  1,024 B
            alignas(16) float sWmLo[256];           //  1,024 B
            alignas(16) float sWmHi[256];           //  1,024 B
            alignas(16) std::uint32_t sWf[256];     //  1,024 B
        } direct_kv_gen; // 14,144 B <= 21,504 B (all-19-codebook direct-to-FP16 K/V head tile!)
#endif
        struct
        {
            alignas(16) std::int32_t htab[2048];    //  8,192 B: open-addressed 16-tuple dedup hash table
            alignas(16) std::uint32_t h0[1024];     //  4,096 B: low 32-bit SplitMix64 fingerprint per row
            alignas(16) std::uint32_t h1[1024];     //  4,096 B: high 32-bit SplitMix64 fingerprint per row
            alignas(16) std::uint16_t u2r[1024];    //  2,048 B: LDS uniq_to_row (zero global traffic in CTA0 probe!)
            alignas(16) std::uint16_t r2u[1024];    //  2,048 B: LDS row_to_uniq (coalesced parallel flush!)
        } ple_dedup; // 20,480 B <= 21,504 B (exact collision-verified 16-tuple dedup for live_rows <= 1024!)
    };
    static_assert(sizeof(PrefillQSAShared) <= 21504u, "PrefillQSAShared must stay <= 21,504 B for 3 CTAs/CU on gfx906");

#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q6K) && LLAMINAR_PREFILL_QSA_ENABLE_Q6K
    static_assert(sizeof(PrefillQSAShared) >= sizeof(prefill_fast_q6k::Q6KGemm64x64Shared),
                  "PrefillQSAShared must overlay Q6KGemm64x64Shared");
    static_assert(sizeof(PrefillQSAShared) >= sizeof(prefill_fast_q6k::Q6KGemm32x64K2Shared),
                  "PrefillQSAShared must overlay Q6KGemm32x64K2Shared");
#endif
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_Q45K) && LLAMINAR_PREFILL_QSA_ENABLE_Q45K
    static_assert(sizeof(PrefillQSAShared) >= sizeof(prefill_fast_dense::DenseGemm64x64Shared),
                  "PrefillQSAShared must overlay DenseGemm64x64Shared");
    static_assert(sizeof(PrefillQSAShared) >= sizeof(prefill_fast_dense::DenseGemm32x64K2Shared),
                  "PrefillQSAShared must overlay DenseGemm32x64K2Shared");
#endif
#if defined(LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL) && LLAMINAR_PREFILL_QSA_ENABLE_UNIVERSAL
    static_assert(sizeof(PrefillQSAShared) >= sizeof(prefill_universal::UniversalGemmShared),
                  "PrefillQSAShared must overlay UniversalGemmShared");
    using QSADecoder = rocm_q8_residual::NativeDecoder;
    __device__ __forceinline__ QSADecoder makeQSADecoder(const llaminar2::NativeEmbeddingIQTables &t)
    {
        return QSADecoder{t};
    }
#else
    struct QSADecoder {};
    __device__ __forceinline__ QSADecoder makeQSADecoder(const llaminar2::NativeEmbeddingIQTables &)
    {
        return QSADecoder{};
    }
#endif
    /** @brief Dedicated <=16 KB LDS for ShortChunk QSAPost -> unlocks 4 CTAs/CU (240 CTAs) on gfx906! */
    struct alignas(16) PrefillQSAPostShortShared
    {
        struct
        {
            alignas(16) int4 sA[2][2][8][9];   // 4,608 B
            alignas(16) int4 sB[2][2][8][17];  // 8,704 B
            alignas(16) float sAs[2][2][32];   //   512 B
            alignas(16) float sBs[2][2][64];   // 1,024 B
        } q8_32; // 14,848 B <= 16,384 B (4 CTAs/CU on gfx906!)
    };
    static_assert(sizeof(PrefillQSAPostShortShared) <= 16384u, "ShortChunk QSAPost LDS must fit 4 CTAs/CU on gfx906");

} // namespace
} // namespace llaminar2::rocm::retained_prefill_qsa
