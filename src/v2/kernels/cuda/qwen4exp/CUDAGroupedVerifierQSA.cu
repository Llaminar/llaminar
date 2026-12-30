/**
 * @file CUDAGroupedVerifierQSA.cu
 * @brief Cooperative admission, fast 4-CTA/SM M = 1 Q8_0 DenseFA specializations, compat-guard
 *        instrumentation, and launchers for M = 1..16 CUDA Grouped Verifier QSA / DenseFA.
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/GPUHCDownPublication.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/OriginalSingleQ8Block32.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/qwen4exp/GPUBranchRMSNormBody.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaminar2::cudamoe_detail
{
    bool ensureCudaMoEIQGridTablesInitialized(int device_ordinal);
}

namespace llaminar2::cuda::grouped_verifier_qsa
{
namespace detail
{
    const void *lookupVerifierQSAPreShard1Entry(VerifierQSACodebookMode mode) noexcept;
    const void *lookupVerifierQSAPreShard2Entry(VerifierQSACodebookMode mode) noexcept;
    const void *lookupVerifierQSAPreShardFloatEntry() noexcept;
    const void *lookupVerifierQSAPreShardCompatEntry() noexcept;
    const void *lookupVerifierQSAPostShard1Entry(VerifierQSACodebookMode mode) noexcept;
    const void *lookupVerifierQSAPostShardFloatEntry() noexcept;
    const void *lookupVerifierQSAPostShardCompatEntry() noexcept;
} // namespace detail

namespace
{
    constexpr unsigned kThreads = 256u;
    constexpr unsigned kMaxM1Hidden = 2560u;
    constexpr unsigned kMaxM1Rank = 320u;
    constexpr unsigned kMaxM1RankBlocks = 10u;
    constexpr unsigned kM1PartChunk = 16u;

    bool isFloatingWeight(const PrefillMatrixOperand &op) noexcept
    {
        return op.encoding == WeightEncoding::FP16 ||
               op.encoding == WeightEncoding::BF16 ||
               op.encoding == WeightEncoding::FP32;
    }

    bool validProj(const VerifierProjection &p, int n, int k, bool require_out = true) noexcept
    {
        return p.validFor(n, k) && (!require_out || p.output != nullptr);
    }

    bool isFloatOrQ8Proj(const VerifierProjection &p) noexcept
    {
        return p.isFloating() ||
               (p.encoding == WeightEncoding::NativeQuantised && p.weights.codebook_id == 19u);
    }

    __device__ __forceinline__ int2 ldCsInt2(const int2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint2 ldCsU2(const uint2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ int4 ldCsInt4(const int4 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        int4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ uint16_t ldCsU16(const uint16_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    __device__ __forceinline__ void prefetchGlobalL2(const void *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
        (void)p;
#endif
    }

    __device__ __forceinline__ float qsaM1HeadRMSNorm256(
        float val, const float *__restrict__ gamma, float eps, float *__restrict__ warp_sums)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        float sq = val * val;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, m);
        if (lane == 0u) warp_sums[warp] = sq;
        __syncthreads();
        const float total =
            ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
            ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
        const float inv_rms = rsqrtf(total / 256.0f + eps);
        return val * inv_rms * gamma[tid];
    }

    /** @brief Exact TwoTermQ8 warp-32 block quantization matching `GPUHCDownPublication.cuh`. */
    __device__ __forceinline__ void quantizeTwoTermBlock32M1(
        float value,
        std::int8_t *__restrict__ p_codes,
        float *__restrict__ p_scale,
        std::int8_t *__restrict__ r_codes,
        float *__restrict__ r_scale,
        unsigned lane)
    {
        float maximum = fabsf(value);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, dist, 32));
        const float stored = hc_down_publication::scale(maximum);
        const int primary = hc_down_publication::quantize(value, stored);
        p_codes[lane] = static_cast<std::int8_t>(primary);
        const float residual = device_fp32_contract::add(
            value, -device_fp32_contract::multiply(stored, static_cast<float>(primary)));
        if (!isfinite(residual))
            __trap();
        float res_max = fabsf(residual);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1)
            res_max = fmaxf(res_max, __shfl_xor_sync(0xffffffffu, res_max, dist, 32));
        const float res_scale = hc_down_publication::scale(res_max);
        r_codes[lane] = static_cast<std::int8_t>(hc_down_publication::quantize(residual, res_scale));
        if (lane == 0u)
        {
            *p_scale = stored;
            *r_scale = res_scale;
        }
    }

    /** @brief 2-block software-pipelined 8-col Q8_0 warp range (4 lanes/col x int2 = 256B coalesced `ld.global.cs`). */
    __device__ __forceinline__ float accQ8SubTile8CsSmem(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *__restrict__ w_scales,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col_base,
        unsigned b_begin,
        unsigned b_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col = col_base + (lane >> 2);
        const unsigned q_part = lane & 3u;
        const bool valid_col = (col < n);
        if (b_begin >= b_end)
            return 0.0f;

        unsigned elem = b_begin * n + col;
        int2 w_cur = valid_col
            ? ldCsInt2(reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
            : make_int2(0, 0);
        uint16_t sc_cur = (q_part == 0u && valid_col) ? ldCsU16(w_scales + elem) : 0u;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            int2 w_nxt = make_int2(0, 0);
            uint16_t sc_nxt = 0u;
            if (b + 1u < b_end && valid_col)
            {
                const unsigned ne = elem + n;
                w_nxt = ldCsInt2(reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                if (q_part == 0u)
                    sc_nxt = ldCsU16(w_scales + ne);
            }
            const int2 a2 = reinterpret_cast<const int2 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w_cur.y, a2.y, __dp4a(w_cur.x, a2.x, 0));
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (q_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(sc_cur));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            w_cur = w_nxt;
            sc_cur = sc_nxt;
            elem += n;
        }
        return sum;
    }

    /** @brief 1-block-ahead 16-col Q8_0 warp range (2 lanes/col x int4 = 512B payload + exact 32B scale sector, 1 shuffle, 0-ULP!). */
    __device__ __forceinline__ float accQ8SubTile16CsL1(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *__restrict__ w_scales,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col_base,
        unsigned b_begin,
        unsigned b_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col = col_base + (lane >> 1);
        const unsigned q_part = lane & 1u;
        const bool valid_col = (col < n);
        if (b_begin >= b_end)
            return 0.0f;

        unsigned elem = b_begin * n + col;
        int4 w_cur = valid_col
            ? ldCsInt4(reinterpret_cast<const int4 *>(w.payload + static_cast<std::size_t>(elem) * 32u) + q_part)
            : make_int4(0, 0, 0, 0);
        uint16_t sc_cur = (q_part == 0u && valid_col) ? ldCsU16(w_scales + elem) : 0u;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            int4 w_nxt = make_int4(0, 0, 0, 0);
            uint16_t sc_nxt = 0u;
            if (b + 1u < b_end && valid_col)
            {
                const unsigned ne = elem + n;
                w_nxt = ldCsInt4(reinterpret_cast<const int4 *>(w.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                if (q_part == 0u)
                    sc_nxt = ldCsU16(w_scales + ne);
            }
            const int4 a4 = reinterpret_cast<const int4 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w_cur.x, a4.x, 0);
            d = __dp4a(w_cur.y, a4.y, d);
            d = __dp4a(w_cur.z, a4.z, d);
            d = __dp4a(w_cur.w, a4.w, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (q_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(sc_cur));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            w_cur = w_nxt;
            sc_cur = sc_nxt;
            elem += n;
        }
        return sum;
    }

    /** @brief Exact 0-ULP single-thread Q6_K (CB=8, 24B/blk) column partition accumulator with cached superblock metadata. */
    __device__ __forceinline__ float accQ6KColCsL1(
        const DeviceNativeQuantisedMatrixDesc &w,
        const std::int8_t *__restrict__ act_codes,
        const float *__restrict__ act_scales,
        unsigned col,
        unsigned b_begin,
        unsigned b_end)
    {
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        const unsigned n = static_cast<unsigned>(w.n);
        if (col >= n || b_begin >= b_end)
            return 0.0f;

        const auto mp = metadataPlanes(w);
        const bool is_coded = mp.coded();
        std::size_t cached_sb_idx = ~std::size_t{0};
        uint32_t cached_sb_raw = 0u;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = b_begin; b < b_end; ++b)
        {
            const std::size_t elem = static_cast<std::size_t>(b) * n + col;
            const uint2 *p2 = reinterpret_cast<const uint2 *>(w.payload + elem * 24u);
            const uint2 q0 = ldCsU2(p2 + 0u);
            const uint2 q1 = ldCsU2(p2 + 1u);
            const uint2 qh = ldCsU2(p2 + 2u);
            const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
            const int4 *a4p = reinterpret_cast<const int4 *>(act_codes + static_cast<std::size_t>(b) * 32u);
            const int4 alo = a4p[0], ahi = a4p[1];
            const int32_t alo_a[4] = {alo.x, alo.y, alo.z, alo.w};
            const int32_t ahi_a[4] = {ahi.x, ahi.y, ahi.z, ahi.w};
            int32_t d_lo = 0, d_hi = 0;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                const int32_t wl = static_cast<int32_t>(q6k_decode_4_signed(raw[g] & 0x0F0F0F0Fu, (qh.x >> (g * 8)) & 0xFFu));
                const int32_t wh = static_cast<int32_t>(q6k_decode_4_signed((raw[g] >> 4) & 0x0F0F0F0Fu, (qh.y >> (g * 8)) & 0xFFu));
                d_lo = __dp4a(wl, alo_a[g], d_lo);
                d_hi = __dp4a(wh, ahi_a[g], d_hi);
            }
            const auto addr = blockMajorAddress(mp, static_cast<int>(b), static_cast<int>(col), static_cast<int>(n));
            auto meta = is_coded
                ? [&]() __attribute__((always_inline)) {
                      const uint32_t code = sb::loadCode<8>(mp.primary, addr.linear, mp.code_bit_shift);
                      if (addr.superblock != cached_sb_idx)
                      {
                          cached_sb_idx = addr.superblock;
                          cached_sb_raw = sb::loadSuperblock<8>(mp.secondary, addr.superblock);
                      }
                      return sb::decodeSuperblockMetadata<8>(code, cached_sb_raw);
                  }()
                : loadBlockMetadata<8>(mp, addr);
            const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
            sum = __fadd_rn(sum, device_native_quantised_contract::dualScaleBlock(d_lo, d_hi, ds.low, ds.high, act_scales[b]));
        }
        return sum;
    }

    /** @brief Run one M=1 Q8_0 projection using 100%-active warp groups with SMEM-staged activations (0-ULP!). */
    template <bool SplitQGate>
    __device__ __forceinline__ void runM1Q8ProjSmem(
        const VerifierProjection &proj,
        const std::int8_t *__restrict__ s_codes,
        const float *__restrict__ s_scales,
        float (*s_parts)[kM1PartChunk][8],
        float (*s_acc)[8],
        float *__restrict__ dst_q,
        float *__restrict__ dst_gate,
        unsigned bid,
        unsigned gdim,
        unsigned tid)
    {
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned total_blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const auto *w_scales = static_cast<const uint16_t *>(w.scales);
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned col_in_sub = lane >> 2;
        const unsigned q_part = lane & 3u;
        const unsigned num_sub8 = (n + 7u) >> 3;

        auto storeCol = [&](unsigned col, float val) __attribute__((always_inline)) {
            if constexpr (SplitQGate)
            {
                const unsigned head = col >> 9;
                const unsigned within = col & 511u;
                const unsigned off = head * 256u;
                if (within < 256u)
                    dst_q[off + within] = val;
                else
                    dst_gate[off + (within - 256u)] = val;
            }
            else
            {
                proj.output[col] = val;
            }
        };

        if (kb == 1u)
        {
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_warps = gdim * 8u;
#pragma unroll 1
            for (unsigned sub = g_warp; sub < num_sub8; sub += total_warps)
            {
                const unsigned col_base = sub << 3;
                const float val = accQ8SubTile8CsSmem(
                    w, w_scales, s_codes, s_scales, col_base, 0u, total_blocks, lane);
                if (q_part == 0u && (col_base + col_in_sub) < n)
                    storeCol(col_base + col_in_sub, val);
            }
            return;
        }

        // Pack 4 (kb<=2), 2 (kb<=4), or 1 (kb>=5) concurrent 8-col tiles per 8-warp CTA -> 100% active warps!
        const unsigned grp_warps = (kb <= 2u) ? 2u : ((kb <= 4u) ? 4u : 8u);
        const unsigned grps_per_cta = 8u / grp_warps;
        const unsigned grp = warp / grp_warps;
        const unsigned lw = warp - grp * grp_warps;
        const unsigned cta_rounds = (num_sub8 + grps_per_cta - 1u) / grps_per_cta;

        // Fast single-chunk path (kb <= kM1PartChunk, e.g. wq/wk/wv/wo): 1 __syncthreads() per tile!
        if (kb <= kM1PartChunk)
        {
#pragma unroll 1
            for (unsigned r = bid; r < cta_rounds; r += gdim)
            {
                const unsigned sub = r * grps_per_cta + grp;
                const unsigned col_base = sub << 3;
                const bool active_grp = (sub < num_sub8);
                if (active_grp)
                {
#pragma unroll 1
                    for (unsigned dp = lw; dp < kb; dp += grp_warps)
                    {
                        const unsigned b0 = dp * bps;
                        const unsigned b1 = min(total_blocks, b0 + bps);
                        const float sum = accQ8SubTile8CsSmem(
                            w, w_scales, s_codes, s_scales, col_base, b0, b1, lane);
                        if (q_part == 0u)
                            s_parts[grp][dp][col_in_sub] = sum;
                    }
                }
                __syncthreads();
                if (active_grp && lw == 0u && lane < 8u && (col_base + lane) < n)
                {
                    float tot = 0.0f;
#pragma unroll 1
                    for (unsigned dp = 0u; dp < kb; ++dp)
                        tot = __fadd_rn(tot, s_parts[grp][dp][lane]);
                    storeCol(col_base + lane, tot);
                }
                if (r + gdim < cta_rounds)
                    __syncthreads();
            }
            return;
        }

#pragma unroll 1
        for (unsigned r = bid; r < cta_rounds; r += gdim)
        {
            const unsigned sub = r * grps_per_cta + grp;
            const unsigned col_base = sub << 3;
            const bool active_grp = (sub < num_sub8);
            if (lw == 0u && lane < 8u)
                s_acc[grp][lane] = 0.0f;
            __syncthreads();

#pragma unroll 1
            for (unsigned p_base = 0u; p_base < kb; p_base += kM1PartChunk)
            {
                const unsigned chunk = min(kM1PartChunk, kb - p_base);
                if (active_grp)
                {
#pragma unroll 1
                    for (unsigned dp = lw; dp < chunk; dp += grp_warps)
                    {
                        const unsigned b0 = (p_base + dp) * bps;
                        const unsigned b1 = min(total_blocks, b0 + bps);
                        const float sum = accQ8SubTile8CsSmem(
                            w, w_scales, s_codes, s_scales, col_base, b0, b1, lane);
                        if (q_part == 0u)
                            s_parts[grp][dp][col_in_sub] = sum;
                    }
                }
                __syncthreads();
                if (active_grp && lw == 0u && lane < 8u && (col_base + lane) < n)
                {
                    float tot = s_acc[grp][lane];
#pragma unroll 1
                    for (unsigned dp = 0u; dp < chunk; ++dp)
                        tot = __fadd_rn(tot, s_parts[grp][dp][lane]);
                    s_acc[grp][lane] = tot;
                }
                __syncthreads();
            }
            if (active_grp && lw == 0u && lane < 8u && (col_base + lane) < n)
                storeCol(col_base + lane, s_acc[grp][lane]);
            if (r + gdim < cta_rounds)
                __syncthreads();
        }
    }

    /** @brief Phase-exclusive SMEM for 4-CTA/SM M=1 DenseFA Pre (<= 8,192 B, fits default 48 KB SMEM!). */
    union DenseFAM1PreShared
    {
        float norm256[256];
        float inj_blk[(4u * kMaxM1Hidden) >> 5]; // 320 floats = 1,280 B for 4-CTA parallel Q8_0 hc_injection!
        float part16[80][17];                    // 5,440 B (in-CTA SMEM fold for wq, kb <= 80!)
        float part8[80][9];                      // 2,880 B (in-CTA SMEM fold for wk/wv, kb <= 80!)
        struct
        {
            alignas(16) std::int8_t p_codes[kMaxM1Rank];
            alignas(16) std::int8_t r_codes[kMaxM1Rank];
            alignas(16) float p_scales[kMaxM1RankBlocks];
            alignas(16) float r_scales[kMaxM1RankBlocks];
            float up_p[4][kMaxM1RankBlocks][8];
            float up_r[4][kMaxM1RankBlocks][8];
            float logit[4][8];
            float mixed32[32];
            unsigned done;
        } hc;
        struct
        {
            alignas(16) std::int8_t act_codes[kMaxM1Hidden];        // 2,560 B
            alignas(16) float act_scales[kMaxM1Hidden / 32u];       //   320 B
            float parts[4][kM1PartChunk][8];                        // 2,048 B
            float acc[4][8];                                        //   128 B
        } qkv;                                                      // 5,056 B
        struct
        {
            float vals[256];
            float warp_sums[8];
            float s_sin[128];
            float s_cos[128];
        } post;
    };
    static_assert(sizeof(DenseFAM1PreShared) <= 8192u);

    /**
     * @brief Persistent 4-CTA/SM M=1 Q8_0 DenseFA Pre-Attention megakernel (`blk.48` draft hops).
     *
     * Replaces padded 16-row IMMA (`160` CTAs, `20,992 B` SMEM, ~79 us) with a 4-CTA/SM (`320` CTAs
     * on 82-SM sm_86, `<= 8 KB` SMEM, `<= 64` regs, `0B` spills) streaming `ld.global.cs` DP4A pipeline:
     *   - Phase 1: Optional `ResidualWrite` + exact `BranchRMSNorm` + `SingleQ8` (4 CTAs).
     *   - Phase 2: Flat warp-level `(part, subtile8)` `hc_down` || Q8_0 `hc_injection` (zero extra barrier!).
     *   - Phase 3: In-CTA L2-hot fold of `hc_down` partials -> `/4-SiLU` + `TwoTermQ8` in SMEM ->
     *              coalesced 8-ch x 4-branch `hc_up` + fused `ResidualRead -> mixed_out` (320 exact tiles!).
     *   - Phase 4: Inline SingleQ8 of `mixed_out` directly into CTA SMEM -> 100%-active streaming
     *              `wq(SplitQGate)` + `wk` + `wv` (zero global Q8 round-trip for `mixed_out`!).
     *   - Phase 5: Per-head Q/K RMSNorm + split-half RoPE + FP16 KV ring append + metadata advance.
     */
    template <uint8_t HcUpCb, uint8_t QkvCb>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 4)
#endif
    void cudaGroupedVerifierDenseFAPreM1Kernel(
        const __grid_constant__ GroupedVerifierQSAPreInvocation inv)
    {
        static_assert(HcUpCb == 19u || HcUpCb == 8u);
        static_assert(QkvCb == 19u || QkvCb == 8u);
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > 1)
            __trap();

        __shared__ DenseFAM1PreShared sh;
        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned H = static_cast<unsigned>(inv.hidden);
        const unsigned blocks_h = H >> 5;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *norm_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_p_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[2]);
        auto *down_p_scales = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
        auto *down_r_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[4]);
        auto *down_r_scales = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
        auto *down_partials = reinterpret_cast<float *>(sb + inv.scratch_off[8]);
        const std::size_t qsa_part_cap = (inv.scratch_bytes > inv.scratch_off[8])
            ? ((inv.scratch_bytes - inv.scratch_off[8]) / sizeof(float))
            : 0u;
        const std::size_t up_done_off =
            static_cast<std::size_t>(inv.hc_down.k_partitions) * static_cast<std::size_t>(inv.low_rank);
        const bool fuse_up_q8 = (up_done_off + blocks_h <= qsa_part_cap) && ((H & 31u) == 0u);
        if (bid == 0u && fuse_up_q8)
        {
            auto *up_done = reinterpret_cast<std::uint32_t *>(down_partials + up_done_off);
            for (unsigned i = tid; i < blocks_h; i += kThreads)
                up_done[i] = 0u;
        }

        // Phase 0: Pre-append replay & row_params_out[0] for QSA layers (0 extra barriers!).
        if (bid == 0u && tid == 0u && (inv.replay_out != nullptr || inv.row_params_out != nullptr))
        {
            const int prefix0 = *inv.d_cached_tokens;
            const int cursor0 = *inv.d_ring_head;
            const int cap0 = inv.kv_token_capacity;
            const int origin0 = (cursor0 >= prefix0) ? (cursor0 - prefix0) : (cursor0 - prefix0 + cap0);
            const int pos0_0 = inv.position_ids_device[0];
            if (inv.replay_out != nullptr)
            {
                if (cursor0 < 0 || cursor0 >= cap0 || prefix0 < 0 || prefix0 + 1 > cap0 || pos0_0 < prefix0)
                    __trap();
                *inv.replay_out = {prefix0, 1, pos0_0 - prefix0};
            }
            if (inv.row_params_out != nullptr)
                inv.row_params_out[0] = {prefix0 + 1, cap0, pos0_0, 0, origin0, cap0};
        }

        // Phase 1: Optional ResidualWrite + exact 256-lane BranchRMSNorm + SingleQ8 (4 CTAs);
        // idle CTAs warm hc_down (3.48 MB <= 6 MB L2) via non-blocking prefetch.global.L2.
        if (bid < 4u)
        {
            for (unsigned br = bid; br < 4u; br += gdim)
            {
                const std::size_t base = static_cast<std::size_t>(br) * H;
                const float *gain = inv.norm_gain + base;
                float *trunk = inv.trunk_out + base;
                float *norm_out = inv.normalized_out + base;
                float partial = 0.0f;
                if (inv.has_previous_write)
                {
                    const float gate = qwen4exp::branch_norm_native::residualGate(inv.prev_write_gates[br]);
                    const float *res = inv.prev_write_residual + base;
                    const float *blk = inv.prev_write_block;
                    for (unsigned c = tid; c < H; c += kThreads)
                    {
                        const float x = qwen4exp::branch_norm_native::residualValue(res[c], gate, blk[c]);
                        trunk[c] = x;
                        partial = fmaf(x, x, partial);
                    }
                }
                else
                {
                    for (unsigned c = tid; c < H; c += kThreads)
                    {
                        const float x = trunk[c];
                        partial = fmaf(x, x, partial);
                    }
                }
                const float total = qwen4exp::branch_norm_native::squareSum(partial, sh.norm256, tid, true);
                const float inv_rms = qwen4exp::branch_norm_native::normalizationInverse(total, static_cast<int>(H), inv.hc_eps);
#pragma unroll 1
                for (unsigned b = warp; b < blocks_h; b += 8u)
                {
                    const unsigned c = (b << 5) | lane;
                    const float nv = qwen4exp::branch_norm_native::normalizedElement(trunk[c], inv_rms, gain[c]);
                    norm_out[c] = nv;
                    original_single_q8::publish(
                        nv, true, norm_codes + base + (b << 5), norm_scales + br * blocks_h + b, nullptr, lane);
                }
                if (br + gdim < 4u)
                    __syncthreads();
            }
        }
        else if (gdim > 4u)
        {
            const unsigned r_dim = static_cast<unsigned>(inv.low_rank);
            const std::size_t d_elems = static_cast<std::size_t>(inv.hc_down.weights.blocks_per_row) * r_dim;
            const std::size_t p_lines = (d_elems * 32u) >> 7;
            const std::size_t s_lines = (d_elems * 2u) >> 7;
            const std::size_t cl = static_cast<std::size_t>(bid - 4u) * kThreads + tid;
            if (cl < p_lines)
                prefetchGlobalL2(inv.hc_down.weights.payload + (cl << 7));
            else if (cl - p_lines < s_lines)
                prefetchGlobalL2(static_cast<const unsigned char *>(inv.hc_down.weights.scales) + ((cl - p_lines) << 7));
        }
        grid.sync();

        // Phase 2: Flat warp-level hc_down [R, 4*H] || Q8_0 hc_injection [4, 4*H].
        const unsigned r_dim = static_cast<unsigned>(inv.low_rank);
        const unsigned r_blocks = r_dim >> 5;
        const unsigned r_half_blocks = r_blocks >> 1;
        const unsigned down_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
        {
            const auto &wd = inv.hc_down.weights;
            const auto *wd_scales = static_cast<const uint16_t *>(wd.scales);
            const unsigned total_blocks = static_cast<unsigned>(wd.blocks_per_row);
            const unsigned bps = static_cast<unsigned>(inv.hc_down.blocks_per_partition);
            const unsigned sub_tiles = r_dim >> 3;
            const unsigned down_tasks = down_kb * sub_tiles;
            const bool has_q_inj = (inv.injection_out != nullptr &&
                                    inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const bool has_f_inj = (inv.injection_out != nullptr &&
                                    (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                                     inv.hc_injection.encoding == WeightEncoding::FP16 ||
                                     inv.hc_injection.encoding == WeightEncoding::BF16));
            const unsigned down_min_ctas = (down_tasks + 7u) >> 3;
            const bool overlap_inj = (has_f_inj || has_q_inj) && (gdim >= down_min_ctas + 4u);
            const unsigned hd_gdim = overlap_inj ? (gdim - 4u) : gdim;
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_warps = hd_gdim * 8u;
            const unsigned col_in_sub = lane >> 2;
            const unsigned q_part = lane & 3u;

            if (bid < hd_gdim)
            {
#pragma unroll 1
                for (unsigned task = g_warp; task < down_tasks; task += total_warps)
                {
                    const unsigned part = task / sub_tiles;
                    const unsigned sub = task - part * sub_tiles;
                    const unsigned col = (sub << 3) | col_in_sub;
                    const unsigned b0 = part * bps;
                    const unsigned b1 = min(total_blocks, b0 + bps);
                    float sum = 0.0f;
                    if (b0 < b1)
                    {
                        unsigned elem = b0 * r_dim + col;
                        int2 w_cur = ldCsInt2(
                            reinterpret_cast<const int2 *>(wd.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
                        uint16_t sc_cur = (q_part == 0u) ? ldCsU16(wd_scales + elem) : 0u;
#pragma unroll 1
                        for (unsigned b = b0; b < b1; ++b)
                        {
                            int2 w_nxt = make_int2(0, 0);
                            uint16_t sc_nxt = 0u;
                            if (b + 1u < b1)
                            {
                                const unsigned ne = elem + r_dim;
                                w_nxt = ldCsInt2(
                                    reinterpret_cast<const int2 *>(wd.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                                if (q_part == 0u)
                                    sc_nxt = ldCsU16(wd_scales + ne);
                            }
                            const int2 a2 =
                                reinterpret_cast<const int2 *>(norm_codes + static_cast<std::size_t>(b) * 32u)[q_part];
                            int d = __dp4a(w_cur.y, a2.y, __dp4a(w_cur.x, a2.x, 0));
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
                            if (q_part == 0u)
                            {
                                const float ws = __half2float(__ushort_as_half(sc_cur));
                                sum = __fadd_rn(sum,
                                    device_native_quantised_contract::singleScaleBlock(d, ws, norm_scales[b]));
                            }
                            w_cur = w_nxt;
                            sc_cur = sc_nxt;
                            elem += r_dim;
                        }
                    }
                    if (q_part == 0u)
                        down_partials[part * r_dim + col] = sum;
                }
            } // if (bid < hd_gdim)

            // Exact 0-ULP 4-CTA parallel 256T int4 Q8_0 hc_injection (128 2-lane pairs/CTA -> 3 parallel steps
            // for 320 K-blocks + exact ascending K-partition fold from SMEM, 100% hidden inside hc_down!).
            if (has_q_inj && (!overlap_inj || bid >= hd_gdim))
            {
                const auto &wi = inv.hc_injection_quant.weights;
                const auto *wi_scales = static_cast<const uint16_t *>(wi.scales);
                const unsigned i_blocks = static_cast<unsigned>(wi.blocks_per_row);
                const unsigned i_kb = static_cast<unsigned>(inv.hc_injection_quant.k_partitions);
                const unsigned i_bps = static_cast<unsigned>(inv.hc_injection_quant.blocks_per_partition);
                const unsigned n_i = static_cast<unsigned>(wi.n); // 4
                const unsigned col_start = overlap_inj ? (bid - hd_gdim) : bid;
                const unsigned col_step = overlap_inj ? 4u : gdim;
                const unsigned pair_id = tid >> 1;   // 0..127
                const unsigned pair_part = tid & 1u; // 0..1

                for (unsigned inj_col = col_start; inj_col < n_i; inj_col += col_step)
                {
#pragma unroll 1
                    for (unsigned b_base = 0u; b_base < i_blocks; b_base += 128u)
                    {
                        const unsigned b = b_base + pair_id;
                        int d = 0;
                        if (b < i_blocks)
                        {
                            const unsigned elem = b * n_i + inj_col;
                            const int4 w4 = ldCsInt4(
                                reinterpret_cast<const int4 *>(wi.payload + static_cast<std::size_t>(elem) * 32u) + pair_part);
                            const int4 a4 =
                                reinterpret_cast<const int4 *>(norm_codes + static_cast<std::size_t>(b) * 32u)[pair_part];
                            d = __dp4a(w4.x, a4.x, 0);
                            d = __dp4a(w4.y, a4.y, d);
                            d = __dp4a(w4.z, a4.z, d);
                            d = __dp4a(w4.w, a4.w, d);
                        }
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        if (pair_part == 0u && b < i_blocks)
                        {
                            const unsigned elem = b * n_i + inj_col;
                            const float ws = __half2float(__ushort_as_half(ldCsU16(wi_scales + elem)));
                            sh.inj_blk[b] =
                                device_native_quantised_contract::singleScaleBlock(d, ws, norm_scales[b]);
                        }
                    }
                    __syncthreads();
                    if (warp == 0u)
                    {
                        float total = 0.0f;
#pragma unroll 1
                        for (unsigned p_base = 0u; p_base < i_kb; p_base += 32u)
                        {
                            const unsigned p = p_base + lane;
                            float psum = 0.0f;
                            if (p < i_kb)
                            {
                                const unsigned b0 = p * i_bps;
                                const unsigned b1 = min(i_blocks, b0 + i_bps);
#pragma unroll 1
                                for (unsigned b = b0; b < b1; ++b)
                                    psum = __fadd_rn(psum, sh.inj_blk[b]);
                            }
                            const unsigned chunk = min(32u, i_kb - p_base);
#pragma unroll 1
                            for (unsigned k = 0u; k < chunk; ++k)
                            {
                                const float pv = __shfl_sync(0xffffffffu, psum, static_cast<int>(k));
                                if (lane == 0u)
                                    total = __fadd_rn(total, pv);
                            }
                        }
                        if (lane == 0u)
                            inv.injection_out[inj_col] = total;
                    }
                    if (inj_col + col_step < n_i)
                        __syncthreads();
                }
            }

            // Exact 0-ULP floating hc_injection (FP32/FP16/BF16, stride-256 + 128..1 tree matching verifierFloatingRowProjectionSlice).
            if (has_f_inj && (!overlap_inj || bid >= hd_gdim))
            {
                const unsigned col_start = overlap_inj ? (bid - hd_gdim) : bid;
                const unsigned col_step = overlap_inj ? 4u : gdim;
                const int K4 = static_cast<int>(H * 4u);
                const float *x0 = inv.normalized_out;
                const WeightEncoding enc = inv.hc_injection.encoding;
                const void *w_ptr = inv.hc_injection.floating_weights;
                for (unsigned col = col_start; col < 4u; col += col_step)
                {
                    const std::size_t w_row_off = static_cast<std::size_t>(col) * static_cast<std::size_t>(K4);
                    float a0 = 0.0f;
                    if (enc == WeightEncoding::BF16)
                    {
                        const auto *wb = static_cast<const std::uint16_t *>(w_ptr) + w_row_off;
                        int k = static_cast<int>(tid);
#pragma unroll 1
                        for (; k + 768 < K4; k += 1024)
                        {
                            const float v0 = x0[k],       w0 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16);
                            const float v1 = x0[k + 256], w1 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 256)) << 16);
                            const float v2 = x0[k + 512], w2 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 512)) << 16);
                            const float v3 = x0[k + 768], w3 = __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k + 768)) << 16);
                            a0 = fmaf(v0, w0, a0);
                            a0 = fmaf(v1, w1, a0);
                            a0 = fmaf(v2, w2, a0);
                            a0 = fmaf(v3, w3, a0);
                        }
                        for (; k < K4; k += 256)
                            a0 = fmaf(x0[k], __uint_as_float(static_cast<std::uint32_t>(__ldg(wb + k)) << 16), a0);
                    }
                    else
                    {
                        for (int k = static_cast<int>(tid); k < K4; k += 256)
                        {
                            const float wv = (enc == WeightEncoding::FP16)
                                ? __half2float(__ushort_as_half(__ldg(static_cast<const std::uint16_t *>(w_ptr) + w_row_off + k)))
                                : __ldg(static_cast<const float *>(w_ptr) + w_row_off + k);
                            a0 = fmaf(x0[k], wv, a0);
                        }
                    }
                    sh.norm256[tid] = a0;
                    __syncthreads();
                    if (warp == 0u)
                    {
                        const float low = (sh.norm256[lane] + sh.norm256[lane + 128u]) +
                                          (sh.norm256[lane + 64u] + sh.norm256[lane + 192u]);
                        const float high = (sh.norm256[lane + 32u] + sh.norm256[lane + 160u]) +
                                           (sh.norm256[lane + 96u] + sh.norm256[lane + 224u]);
                        float res = low + high;
#pragma unroll
                        for (int stride = 16; stride > 0; stride >>= 1)
                            res += __shfl_down_sync(0xffffffffu, res, stride);
                        if (lane == 0u)
                            inv.injection_out[col] = res;
                    }
                    __syncthreads();
                }
            }
        }
        grid.sync();

        // Phase 2b: 10-CTA parallel fold of hc_down partials -> /4-SiLU + TwoTermQ8; idle CTAs warm hc_up into L2.
        if (bid < r_blocks)
        {
            if (warp == 0u)
            {
                for (unsigned blk = bid; blk < r_blocks; blk += gdim)
                {
                    const unsigned col = (blk << 5) | lane;
                    float raw = 0.0f;
                    const float *dp = down_partials + col;
                    unsigned p = 0u;
#pragma unroll 1
                    for (; p + 3u < down_kb; p += 4u)
                    {
                        const float v0 = dp[(p + 0u) * r_dim];
                        const float v1 = dp[(p + 1u) * r_dim];
                        const float v2 = dp[(p + 2u) * r_dim];
                        const float v3 = dp[(p + 3u) * r_dim];
                        raw = __fadd_rn(raw, v0);
                        raw = __fadd_rn(raw, v1);
                        raw = __fadd_rn(raw, v2);
                        raw = __fadd_rn(raw, v3);
                    }
                    for (; p < down_kb; ++p)
                        raw = __fadd_rn(raw, dp[p * r_dim]);
                    inv.hc_down.output[col] = raw;
                    const float scaled = raw * 0.25f;
                    const float val = scaled * (1.0f / (1.0f + expf(-scaled)));
                    if (!isfinite(val))
                        __trap();
                    if (inv.activated_down_out != nullptr)
                        inv.activated_down_out[col] = val;
                    quantizeTwoTermBlock32M1(
                        val,
                        down_p_codes + (blk << 5), down_p_scales + blk,
                        down_r_codes + (blk << 5), down_r_scales + blk,
                        lane);
                }
            }
        }
        else if (gdim > r_blocks)
        {
            const std::size_t u_elems = static_cast<std::size_t>(r_blocks) * static_cast<std::size_t>(H) * 4u;
            constexpr std::size_t kUpPayBytes = (HcUpCb == 19u) ? 32u : 24u;
            const std::size_t p_lines = (u_elems * kUpPayBytes) >> 7;
            const std::size_t cl = static_cast<std::size_t>(bid - r_blocks) * kThreads + tid;
            if (cl < p_lines)
                prefetchGlobalL2(inv.hc_up_weights.payload + (cl << 7));
            else if constexpr (HcUpCb == 19u)
            {
                const std::size_t s_lines = (u_elems * 2u) >> 7;
                if (cl - p_lines < s_lines)
                    prefetchGlobalL2(static_cast<const unsigned char *>(inv.hc_up_weights.scales) + ((cl - p_lines) << 7));
            }
        }
        grid.sync();

        // Phase 3: Broadcast compact TwoTermQ8 vector into SMEM -> coalesced hc_up + ResidualRead.
        {
            if (tid < (r_dim >> 4))
            {
                reinterpret_cast<uint4 *>(sh.hc.p_codes)[tid] =
                    reinterpret_cast<const uint4 *>(down_p_codes)[tid];
                reinterpret_cast<uint4 *>(sh.hc.r_codes)[tid] =
                    reinterpret_cast<const uint4 *>(down_r_codes)[tid];
            }
            if (tid < r_blocks)
            {
                sh.hc.p_scales[tid] = down_p_scales[tid];
                sh.hc.r_scales[tid] = down_r_scales[tid];
            }
            __syncthreads();

            const auto &wu = inv.hc_up_weights;
            const unsigned n_up = H * 4u;
            const unsigned ch_tiles = H >> 3;
            const unsigned br_w = warp >> 1;
            const unsigned bk0 = (warp & 1u) * r_half_blocks;
#pragma unroll 1
            for (unsigned tile = bid; tile < ch_tiles; tile += gdim)
            {
                const unsigned ch_base = tile << 3;
                if constexpr (HcUpCb == 19u)
                {
                    const auto *wu_scales = static_cast<const uint16_t *>(wu.scales);
                    const unsigned ch_in_tile = lane >> 2;
                    const unsigned q_part = lane & 3u;
                    const unsigned col = br_w * H + ch_base + ch_in_tile;
                    unsigned elem = bk0 * n_up + col;
                    int2 w_cur = ldCsInt2(
                        reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(elem) * 32u) + q_part);
                    uint16_t sc_cur = (q_part == 0u) ? ldCsU16(wu_scales + elem) : 0u;
#pragma unroll 1
                    for (unsigned j = 0u; j < r_half_blocks; ++j)
                    {
                        const unsigned bk = bk0 + j;
                        int2 w_nxt = make_int2(0, 0);
                        uint16_t sc_nxt = 0u;
                        if (j + 1u < r_half_blocks)
                        {
                            const unsigned ne = elem + n_up;
                            w_nxt = ldCsInt2(
                                reinterpret_cast<const int2 *>(wu.payload + static_cast<std::size_t>(ne) * 32u) + q_part);
                            if (q_part == 0u)
                                sc_nxt = ldCsU16(wu_scales + ne);
                        }
                        const int2 p2 = reinterpret_cast<const int2 *>(sh.hc.p_codes + bk * 32u)[q_part];
                        const int2 r2 = reinterpret_cast<const int2 *>(sh.hc.r_codes + bk * 32u)[q_part];
                        int dp = __dp4a(w_cur.y, p2.y, __dp4a(w_cur.x, p2.x, 0));
                        int dr = __dp4a(w_cur.y, r2.y, __dp4a(w_cur.x, r2.x, 0));
                        dp += __shfl_xor_sync(0xffffffffu, dp, 1);
                        dp += __shfl_xor_sync(0xffffffffu, dp, 2);
                        dr += __shfl_xor_sync(0xffffffffu, dr, 1);
                        dr += __shfl_xor_sync(0xffffffffu, dr, 2);
                        if (q_part == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(sc_cur));
                            sh.hc.up_p[br_w][bk][ch_in_tile] =
                                device_native_quantised_contract::singleScaleBlock(dp, ws, sh.hc.p_scales[bk]);
                            sh.hc.up_r[br_w][bk][ch_in_tile] =
                                device_native_quantised_contract::singleScaleBlock(dr, ws, sh.hc.r_scales[bk]);
                        }
                        w_cur = w_nxt;
                        sc_cur = sc_nxt;
                        elem += n_up;
                    }
                }
                else
                {
                    using namespace ::llaminar2::cuda_native_quantised;
                    using namespace ::llaminar2::native_quantised_scale;
                    const auto mp = metadataPlanes(wu);
                    const unsigned ch_in_tile = lane & 7u;
                    const unsigned col = br_w * H + ch_base + ch_in_tile;
#pragma unroll 1
                    for (unsigned j = (lane >> 3); j < r_half_blocks; j += 4u)
                    {
                        const unsigned bk = bk0 + j;
                        const std::size_t elem = static_cast<std::size_t>(bk) * n_up + col;
                        const uint2 *p2 = reinterpret_cast<const uint2 *>(wu.payload + elem * 24u);
                        const uint2 q0 = ldCsU2(p2 + 0u);
                        const uint2 q1 = ldCsU2(p2 + 1u);
                        const uint2 qh = ldCsU2(p2 + 2u);
                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                        const int4 *pp = reinterpret_cast<const int4 *>(sh.hc.p_codes + bk * 32u);
                        const int4 *rp = reinterpret_cast<const int4 *>(sh.hc.r_codes + bk * 32u);
                        const int4 plo = pp[0], phi = pp[1];
                        const int4 rlo = rp[0], rhi = rp[1];
                        const int32_t plo_a[4] = {plo.x, plo.y, plo.z, plo.w};
                        const int32_t phi_a[4] = {phi.x, phi.y, phi.z, phi.w};
                        const int32_t rlo_a[4] = {rlo.x, rlo.y, rlo.z, rlo.w};
                        const int32_t rhi_a[4] = {rhi.x, rhi.y, rhi.z, rhi.w};
                        int32_t dp_lo = 0, dp_hi = 0, dr_lo = 0, dr_hi = 0;
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const int32_t wl = static_cast<int32_t>(q6k_decode_4_signed(raw[g] & 0x0F0F0F0Fu, (qh.x >> (g * 8)) & 0xFFu));
                            const int32_t wh = static_cast<int32_t>(q6k_decode_4_signed((raw[g] >> 4) & 0x0F0F0F0Fu, (qh.y >> (g * 8)) & 0xFFu));
                            dp_lo = __dp4a(wl, plo_a[g], dp_lo);
                            dp_hi = __dp4a(wh, phi_a[g], dp_hi);
                            dr_lo = __dp4a(wl, rlo_a[g], dr_lo);
                            dr_hi = __dp4a(wh, rhi_a[g], dr_hi);
                        }
                        const auto meta = loadBlockMetadata<8>(mp, blockMajorAddress(mp, static_cast<int>(bk), static_cast<int>(col), static_cast<int>(n_up)));
                        const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        sh.hc.up_p[br_w][bk][ch_in_tile] =
                            device_native_quantised_contract::dualScaleBlock(dp_lo, dp_hi, ds.low, ds.high, sh.hc.p_scales[bk]);
                        sh.hc.up_r[br_w][bk][ch_in_tile] =
                            device_native_quantised_contract::dualScaleBlock(dr_lo, dr_hi, ds.low, ds.high, sh.hc.r_scales[bk]);
                    }
                }
                __syncthreads();
                if (tid < 32u)
                {
                    const unsigned br = tid >> 3;
                    const unsigned ch = tid & 7u;
                    float sp = 0.0f, sr = 0.0f;
#pragma unroll 1
                    for (unsigned bk = 0u; bk < r_blocks; ++bk)
                    {
                        sp = __fadd_rn(sp, sh.hc.up_p[br][bk][ch]);
                        sr = __fadd_rn(sr, sh.hc.up_r[br][bk][ch]);
                    }
                    const float logit = __fadd_rn(sp, sr);
                    inv.read_logits_out[br * H + ch_base + ch] = logit;
                    const float l0 = __shfl_sync(0xffffffffu, logit, ch);
                    const float l1 = __shfl_sync(0xffffffffu, logit, 8u + ch);
                    const float l2 = __shfl_sync(0xffffffffu, logit, 16u + ch);
                    const float l3 = __shfl_sync(0xffffffffu, logit, 24u + ch);
                    if (tid < 8u)
                    {
                        const unsigned gc = ch_base + tid;
                        float mixed = 0.0f;
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l0, inv.normalized_out[0u * H + gc]);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l1, inv.normalized_out[1u * H + gc]);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l2, inv.normalized_out[2u * H + gc]);
                        mixed = qwen4exp::branch_norm_native::appendReadBranch(mixed, l3, inv.normalized_out[3u * H + gc]);
                        inv.mixed_out[gc] = mixed * 0.25f;
                    }
                }
                if (fuse_up_q8)
                {
                    __syncthreads();
                    const unsigned blk32 = tile >> 2;
                    if (tid == 0u)
                    {
                        auto *up_done = reinterpret_cast<std::uint32_t *>(down_partials + up_done_off);
                        std::uint32_t prev = 0u;
                        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                     : "=r"(prev) : "l"(up_done + blk32) : "memory");
                        sh.hc.done = prev + 1u;
                    }
                    __syncthreads();
                    if (sh.hc.done == 4u && warp == 0u)
                    {
                        const float v = __ldcg(inv.mixed_out + ((blk32 << 5) | lane));
                        original_single_q8::publish(
                            v, true, norm_codes + (blk32 << 5), norm_scales + blk32, nullptr, lane);
                    }
                }
                if (tile + gdim < ch_tiles)
                    __syncthreads();
            }
        }
        grid.sync();

        // Phase 4: Inline SingleQ8 of L2-hot mixed_out + 1-wave in-CTA SMEM-folded Wq/Wk/Wv (ZERO DRAM partials!).
        const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
        const unsigned wk_n = static_cast<unsigned>(inv.wk.weights.n);
        const unsigned wv_n = static_cast<unsigned>(inv.wv.weights.n);
        const unsigned wq_kb = static_cast<unsigned>(inv.wq.k_partitions);
        const unsigned wk_kb = static_cast<unsigned>(inv.wk.k_partitions);
        const unsigned wv_kb = static_cast<unsigned>(inv.wv.k_partitions);
        const std::size_t q_part_elems = static_cast<std::size_t>(wq_kb) * wq_n;
        const std::size_t k_part_elems = static_cast<std::size_t>(wk_kb) * wk_n;
        const std::size_t v_part_elems = static_cast<std::size_t>(wv_kb) * wv_n;
        const std::size_t scratch_part_cap = (inv.scratch_bytes > inv.scratch_off[8])
            ? ((inv.scratch_bytes - inv.scratch_off[8]) / sizeof(float))
            : 0u;
        const bool use_smem_qkv =
            ((wq_n & 15u) == 0u) && ((wk_n & 7u) == 0u) && ((wv_n & 7u) == 0u) &&
            (wq_kb <= 80u) && (wk_kb <= 80u) && (wv_kb <= 80u);
        const bool flat_qkv = !use_smem_qkv && (QkvCb == 19u) &&
            (q_part_elems + k_part_elems + v_part_elems <= scratch_part_cap);
        float *wq_part = down_partials;
        float *wk_part = wq_part + q_part_elems;
        float *wv_part = wk_part + k_part_elems;
        {
            const float *mixed = inv.mixed_out;
            if (use_smem_qkv)
            {
                if (!fuse_up_q8)
                {
                    const unsigned q_ctas = (blocks_h + 7u) >> 3;
                    if (bid < q_ctas)
                    {
                        for (unsigned b = bid * 8u + warp; b < blocks_h; b += gdim * 8u)
                        {
                            const float v = mixed[(b << 5) | lane];
                            original_single_q8::publish(v, true, norm_codes + (b << 5), norm_scales + b, nullptr, lane);
                        }
                    }
                    else if (gdim > q_ctas)
                    {
                        constexpr std::size_t kQkvPayBytes = (QkvCb == 19u) ? 32u : 24u;
                        const std::size_t wq_bytes = static_cast<std::size_t>(blocks_h) * wq_n * kQkvPayBytes;
                        const std::size_t cap_lines = min(wq_bytes, std::size_t{4u << 20}) >> 7;
                        const std::size_t cl = static_cast<std::size_t>(bid - q_ctas) * kThreads + tid;
                        if (cl < cap_lines)
                            prefetchGlobalL2(inv.wq.weights.payload + (cl << 7));
                    }
                    grid.sync();
                }

                const unsigned wq_bps = static_cast<unsigned>(inv.wq.blocks_per_partition);
                const unsigned wk_bps = static_cast<unsigned>(inv.wk.blocks_per_partition);
                const unsigned wv_bps = static_cast<unsigned>(inv.wv.blocks_per_partition);
                const unsigned wq_sub16 = wq_n >> 4;
                const bool use_kv16 = (((wk_n | wv_n) & 15u) == 0u) &&
                    ((wq_sub16 + (wk_n >> 3) + (wv_n >> 3)) > gdim);
                const unsigned wk_sub = use_kv16 ? (wk_n >> 4) : (wk_n >> 3);
                const unsigned wv_sub = use_kv16 ? (wv_n >> 4) : (wv_n >> 3);
                const unsigned tot_qkv = wq_sub16 + wk_sub + wv_sub;

#pragma unroll 1
                for (unsigned tile = bid; tile < tot_qkv; tile += gdim)
                {
                    if (tile < wq_sub16)
                    {
                        const unsigned col_base = tile << 4;
                        if constexpr (QkvCb == 19u)
                        {
                            const auto *wq_sc = static_cast<const uint16_t *>(inv.wq.weights.scales);
                            const unsigned col_in_sub = lane >> 1;
                            const unsigned q_part = lane & 1u;
#pragma unroll 1
                            for (unsigned p = warp; p < wq_kb; p += 8u)
                            {
                                const unsigned b0 = p * wq_bps;
                                const unsigned b1 = min(blocks_h, b0 + wq_bps);
                                const float sum = accQ8SubTile16CsL1(
                                    inv.wq.weights, wq_sc, norm_codes, norm_scales, col_base, b0, b1, lane);
                                if (q_part == 0u)
                                    sh.part16[p][col_in_sub] = sum;
                            }
                        }
                        else
                        {
                            const unsigned hw = tid >> 4;
                            const unsigned col_in_sub = tid & 15u;
#pragma unroll 1
                            for (unsigned p = hw; p < wq_kb; p += 16u)
                            {
                                const unsigned b0 = p * wq_bps;
                                const unsigned b1 = min(blocks_h, b0 + wq_bps);
                                sh.part16[p][col_in_sub] = accQ6KColCsL1(
                                    inv.wq.weights, norm_codes, norm_scales, col_base + col_in_sub, b0, b1);
                            }
                        }
                        __syncthreads();
                        if (tid < 16u)
                        {
                            float tot = 0.0f;
                            unsigned p = 0u;
#pragma unroll 1
                            for (; p + 3u < wq_kb; p += 4u)
                            {
                                const float v0 = sh.part16[p + 0u][tid];
                                const float v1 = sh.part16[p + 1u][tid];
                                const float v2 = sh.part16[p + 2u][tid];
                                const float v3 = sh.part16[p + 3u][tid];
                                tot = __fadd_rn(tot, v0);
                                tot = __fadd_rn(tot, v1);
                                tot = __fadd_rn(tot, v2);
                                tot = __fadd_rn(tot, v3);
                            }
                            for (; p < wq_kb; ++p)
                                tot = __fadd_rn(tot, sh.part16[p][tid]);
                            const unsigned col = col_base + tid;
                            const unsigned head = col >> 9;
                            const unsigned within = col & 511u;
                            if (within < 256u)
                                inv.Q[head * 256u + within] = tot;
                            else
                                inv.fa_gate[head * 256u + (within - 256u)] = tot;
                        }
                    }
                    else
                    {
                        const bool is_k = (tile < wq_sub16 + wk_sub);
                        const unsigned sub = is_k ? (tile - wq_sub16) : (tile - wq_sub16 - wk_sub);
                        const unsigned col_base = sub << (use_kv16 ? 4u : 3u);
                        const unsigned kb = is_k ? wk_kb : wv_kb;
                        const unsigned bps = is_k ? wk_bps : wv_bps;
                        const auto &w_mat = is_k ? inv.wk.weights : inv.wv.weights;
                        if (use_kv16)
                        {
                            if constexpr (QkvCb == 19u)
                            {
                                const auto *w_sc = static_cast<const uint16_t *>(w_mat.scales);
                                const unsigned col_in_sub = lane >> 1;
                                const unsigned q_part = lane & 1u;
#pragma unroll 1
                                for (unsigned p = warp; p < kb; p += 8u)
                                {
                                    const unsigned b0 = p * bps;
                                    const unsigned b1 = min(blocks_h, b0 + bps);
                                    const float sum = accQ8SubTile16CsL1(
                                        w_mat, w_sc, norm_codes, norm_scales, col_base, b0, b1, lane);
                                    if (q_part == 0u)
                                        sh.part16[p][col_in_sub] = sum;
                                }
                            }
                            else
                            {
                                const unsigned hw = tid >> 4;
                                const unsigned col_in_sub = tid & 15u;
#pragma unroll 1
                                for (unsigned p = hw; p < kb; p += 16u)
                                {
                                    const unsigned b0 = p * bps;
                                    const unsigned b1 = min(blocks_h, b0 + bps);
                                    sh.part16[p][col_in_sub] = accQ6KColCsL1(
                                        w_mat, norm_codes, norm_scales, col_base + col_in_sub, b0, b1);
                                }
                            }
                            __syncthreads();
                            if (tid < 16u)
                            {
                                float tot = 0.0f;
                                unsigned p = 0u;
#pragma unroll 1
                                for (; p + 3u < kb; p += 4u)
                                {
                                    const float v0 = sh.part16[p + 0u][tid];
                                    const float v1 = sh.part16[p + 1u][tid];
                                    const float v2 = sh.part16[p + 2u][tid];
                                    const float v3 = sh.part16[p + 3u][tid];
                                    tot = __fadd_rn(tot, v0);
                                    tot = __fadd_rn(tot, v1);
                                    tot = __fadd_rn(tot, v2);
                                    tot = __fadd_rn(tot, v3);
                                }
                                for (; p < kb; ++p)
                                    tot = __fadd_rn(tot, sh.part16[p][tid]);
                                (is_k ? inv.wk.output : inv.wv.output)[col_base + tid] = tot;
                            }
                        }
                        else
                        {
                            if constexpr (QkvCb == 19u)
                            {
                                const auto *w_sc = static_cast<const uint16_t *>(w_mat.scales);
                                const unsigned col_in_sub = lane >> 2;
                                const unsigned q_part = lane & 3u;
#pragma unroll 1
                                for (unsigned p = warp; p < kb; p += 8u)
                                {
                                    const unsigned b0 = p * bps;
                                    const unsigned b1 = min(blocks_h, b0 + bps);
                                    const float sum = accQ8SubTile8CsSmem(
                                        w_mat, w_sc, norm_codes, norm_scales, col_base, b0, b1, lane);
                                    if (q_part == 0u)
                                        sh.part8[p][col_in_sub] = sum;
                                }
                            }
                            else
                            {
                                const unsigned sg = tid >> 3;
                                const unsigned col_in_sub = tid & 7u;
#pragma unroll 1
                                for (unsigned p = sg; p < kb; p += 32u)
                                {
                                    const unsigned b0 = p * bps;
                                    const unsigned b1 = min(blocks_h, b0 + bps);
                                    sh.part8[p][col_in_sub] = accQ6KColCsL1(
                                        w_mat, norm_codes, norm_scales, col_base + col_in_sub, b0, b1);
                                }
                            }
                            __syncthreads();
                            if (tid < 8u)
                            {
                                float tot = 0.0f;
                                unsigned p = 0u;
#pragma unroll 1
                                for (; p + 3u < kb; p += 4u)
                                {
                                    const float v0 = sh.part8[p + 0u][tid];
                                    const float v1 = sh.part8[p + 1u][tid];
                                    const float v2 = sh.part8[p + 2u][tid];
                                    const float v3 = sh.part8[p + 3u][tid];
                                    tot = __fadd_rn(tot, v0);
                                    tot = __fadd_rn(tot, v1);
                                    tot = __fadd_rn(tot, v2);
                                    tot = __fadd_rn(tot, v3);
                                }
                                for (; p < kb; ++p)
                                    tot = __fadd_rn(tot, sh.part8[p][tid]);
                                (is_k ? inv.wk.output : inv.wv.output)[col_base + tid] = tot;
                            }
                        }
                    }
                    if (tile + gdim < tot_qkv)
                        __syncthreads();
                }
            }
            else if constexpr (QkvCb == 19u)
            {
            if (flat_qkv)
            {
                if (!fuse_up_q8)
                {
                    const unsigned q_ctas = (blocks_h + 7u) >> 3;
                    if (bid < q_ctas)
                    {
                        for (unsigned b = bid * 8u + warp; b < blocks_h; b += gdim * 8u)
                        {
                            const float v = mixed[(b << 5) | lane];
                            original_single_q8::publish(v, true, norm_codes + (b << 5), norm_scales + b, nullptr, lane);
                        }
                    }
                    else if (gdim > q_ctas)
                    {
                        const std::size_t wq_bytes = static_cast<std::size_t>(blocks_h) * wq_n * 32u;
                        const std::size_t cap_lines = min(wq_bytes, std::size_t{4u << 20}) >> 7;
                        const std::size_t cl = static_cast<std::size_t>(bid - q_ctas) * kThreads + tid;
                        if (cl < cap_lines)
                            prefetchGlobalL2(inv.wq.weights.payload + (cl << 7));
                    }
                    grid.sync();
                }

                const unsigned wq_bps = static_cast<unsigned>(inv.wq.blocks_per_partition);
                const unsigned wk_bps = static_cast<unsigned>(inv.wk.blocks_per_partition);
                const unsigned wv_bps = static_cast<unsigned>(inv.wv.blocks_per_partition);
                const auto *wq_sc = static_cast<const uint16_t *>(inv.wq.weights.scales);
                const auto *wk_sc = static_cast<const uint16_t *>(inv.wk.weights.scales);
                const auto *wv_sc = static_cast<const uint16_t *>(inv.wv.weights.scales);

                if (((wq_n | wk_n | wv_n) & 15u) == 0u)
                {
                    // Exact 0-barrier 16-col int4 (512B payload + 32B scale sector, 1 shuffle, 742 GB/s!):
                    // keep Wq on its minimum wave-exact CTA count (e.g. 240 CTAs = 2.000 exact waves for
                    // 3,840 tasks on 320-CTA sm_86!) and overlap 100% of Wk + Wv on the free CTAs!
                    const unsigned wq_sub16 = wq_n >> 4;
                    const unsigned wq_tasks = wq_sub16 * wq_kb;
                    const unsigned full_warps = gdim * 8u;
                    const unsigned wq_waves = max(1u, (wq_tasks + full_warps - 1u) / full_warps);
                    const unsigned wq_min_ctas = max(1u, (((wq_tasks + wq_waves - 1u) / wq_waves) + 7u) >> 3);
                    const bool overlap_kv = (gdim >= wq_min_ctas + 16u);
                    const unsigned wq_ctas = overlap_kv ? wq_min_ctas : gdim;
                    const unsigned col_in_sub = lane >> 1;
                    const unsigned q_part = lane & 1u;

                    if (bid < wq_ctas)
                    {
                        const unsigned gw = bid * 8u + warp;
                        const unsigned tw = wq_ctas * 8u;
#pragma unroll 1
                        for (unsigned task = gw; task < wq_tasks; task += tw)
                        {
                            const unsigned part = task / wq_sub16;
                            const unsigned sub = task - part * wq_sub16;
                            const unsigned col_base = sub << 4;
                            const unsigned b0 = part * wq_bps;
                            const unsigned b1 = min(blocks_h, b0 + wq_bps);
                            const float sum = accQ8SubTile16CsL1(
                                inv.wq.weights, wq_sc, norm_codes, norm_scales, col_base, b0, b1, lane);
                            if (q_part == 0u)
                                wq_part[static_cast<std::size_t>(part) * wq_n + col_base + col_in_sub] = sum;
                        }
                    }

                    if (!overlap_kv || bid >= wq_ctas)
                    {
                        const unsigned kv_bid = overlap_kv ? (bid - wq_ctas) : bid;
                        const unsigned kv_ctas = overlap_kv ? (gdim - wq_ctas) : gdim;
                        const unsigned gw = kv_bid * 8u + warp;
                        const unsigned tw = kv_ctas * 8u;
                        const unsigned wk_sub16 = wk_n >> 4;
                        const unsigned wv_sub16 = wv_n >> 4;
                        const unsigned wk_tasks = wk_sub16 * wk_kb;
                        const unsigned kv_tasks = wk_tasks + wv_sub16 * wv_kb;
#pragma unroll 1
                        for (unsigned task = gw; task < kv_tasks; task += tw)
                        {
                            const bool is_k = (task < wk_tasks);
                            const unsigned lt = is_k ? task : (task - wk_tasks);
                            const unsigned s16 = is_k ? wk_sub16 : wv_sub16;
                            const unsigned pn = is_k ? wk_n : wv_n;
                            const unsigned bps = is_k ? wk_bps : wv_bps;
                            const unsigned part = lt / s16;
                            const unsigned sub = lt - part * s16;
                            const unsigned col_base = sub << 4;
                            const unsigned b0 = part * bps;
                            const unsigned b1 = min(blocks_h, b0 + bps);
                            const float sum = accQ8SubTile16CsL1(
                                is_k ? inv.wk.weights : inv.wv.weights,
                                is_k ? wk_sc : wv_sc,
                                norm_codes, norm_scales, col_base, b0, b1, lane);
                            if (q_part == 0u)
                                (is_k ? wk_part : wv_part)[static_cast<std::size_t>(part) * pn + col_base + col_in_sub] = sum;
                        }
                    }
                }
                else
                {
                    const unsigned g_warp = bid * 8u + warp;
                    const unsigned total_warps = gdim * 8u;
                    const unsigned col_in_sub = lane >> 2;
                    const unsigned q_part = lane & 3u;
                    const unsigned wq_sub8 = (wq_n + 7u) >> 3;
                    const unsigned wq_tasks = wq_sub8 * wq_kb;
#pragma unroll 1
                    for (unsigned task = g_warp; task < wq_tasks; task += total_warps)
                    {
                        const unsigned part = task / wq_sub8;
                        const unsigned sub = task - part * wq_sub8;
                        const unsigned col_base = sub << 3;
                        const unsigned b0 = part * wq_bps;
                        const unsigned b1 = min(blocks_h, b0 + wq_bps);
                        const float sum = accQ8SubTile8CsSmem(
                            inv.wq.weights, wq_sc, norm_codes, norm_scales, col_base, b0, b1, lane);
                        if (q_part == 0u && (col_base + col_in_sub) < wq_n)
                            wq_part[static_cast<std::size_t>(part) * wq_n + col_base + col_in_sub] = sum;
                    }
                    const unsigned wk_sub8 = (wk_n + 7u) >> 3;
                    const unsigned wv_sub8 = (wv_n + 7u) >> 3;
                    const unsigned wk_tasks = wk_sub8 * wk_kb;
                    const unsigned kv_tasks = wk_tasks + wv_sub8 * wv_kb;
#pragma unroll 1
                    for (unsigned task = g_warp; task < kv_tasks; task += total_warps)
                    {
                        const bool is_k = (task < wk_tasks);
                        const unsigned lt = is_k ? task : (task - wk_tasks);
                        const unsigned s8 = is_k ? wk_sub8 : wv_sub8;
                        const unsigned pn = is_k ? wk_n : wv_n;
                        const unsigned bps = is_k ? wk_bps : wv_bps;
                        const unsigned part = lt / s8;
                        const unsigned sub = lt - part * s8;
                        const unsigned col_base = sub << 3;
                        const unsigned b0 = part * bps;
                        const unsigned b1 = min(blocks_h, b0 + bps);
                        const float sum = accQ8SubTile8CsSmem(
                            is_k ? inv.wk.weights : inv.wv.weights,
                            is_k ? wk_sc : wv_sc,
                            norm_codes, norm_scales, col_base, b0, b1, lane);
                        if (q_part == 0u && (col_base + col_in_sub) < pn)
                            (is_k ? wk_part : wv_part)[static_cast<std::size_t>(part) * pn + col_base + col_in_sub] = sum;
                    }
                }
            }
            else
            {
#pragma unroll 1
                for (unsigned b = warp; b < blocks_h; b += 8u)
                {
                    const float v = mixed[(b << 5) + lane];
                    original_single_q8::publish(v, true, sh.qkv.act_codes + (b << 5), sh.qkv.act_scales + b, nullptr, lane);
                }
                __syncthreads();
                runM1Q8ProjSmem<true>(inv.wq, sh.qkv.act_codes, sh.qkv.act_scales,
                    sh.qkv.parts, sh.qkv.acc, inv.Q, inv.fa_gate, bid, gdim, tid);
                __syncthreads();
                const unsigned wq_sub = (wq_n + 7u) >> 3;
                const unsigned bid_k = (bid + gdim - (wq_sub % gdim)) % gdim;
                runM1Q8ProjSmem<false>(inv.wk, sh.qkv.act_codes, sh.qkv.act_scales,
                    sh.qkv.parts, sh.qkv.acc, nullptr, nullptr, bid_k, gdim, tid);
                __syncthreads();
                const unsigned wk_sub = (wk_n + 7u) >> 3;
                const unsigned bid_v = (bid_k + gdim - (wk_sub % gdim)) % gdim;
                runM1Q8ProjSmem<false>(inv.wv, sh.qkv.act_codes, sh.qkv.act_scales,
                    sh.qkv.parts, sh.qkv.acc, nullptr, nullptr, bid_v, gdim, tid);
            }
            } // else if constexpr (QkvCb == 19u)

            // Optional QSA indexer key/query projections (exact 0-ULP matching verifierFloatRouterProjectionWarp / Q8_0!).
            const bool run_qry = (inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only ||
                 (*inv.d_cached_tokens + 1) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            const bool has_key_f = (inv.qsa_key_out != nullptr && inv.qsa_key_float.encoding != WeightEncoding::Absent);
            const bool has_qry_f = (run_qry && inv.qsa_query_float.encoding != WeightEncoding::Absent);
            if (has_key_f || has_qry_f)
            {
                const unsigned g_warp = bid * 8u + warp;
                const unsigned total_warps = gdim * 8u;
                const unsigned k_cols = has_key_f ? static_cast<unsigned>(inv.qsa_key_float.n) : 0u;
                const unsigned q_cols = has_qry_f ? static_cast<unsigned>(inv.qsa_query_float.n) : 0u;
                const unsigned tot_cols = k_cols + q_cols;
                const unsigned kv4 = H >> 2;
                const auto *x4 = reinterpret_cast<const float4 *>(mixed);
#pragma unroll 1
                for (unsigned ci = g_warp; ci < tot_cols; ci += total_warps)
                {
                    const bool is_q = (ci >= k_cols);
                    const unsigned col = is_q ? (ci - k_cols) : ci;
                    const auto &fd = is_q ? inv.qsa_query_float : inv.qsa_key_float;
                    float *fout = is_q ? inv.qsa_query_out : inv.qsa_key_out;
                    const std::size_t woff = static_cast<std::size_t>(col) * H;
                    const auto enc = static_cast<std::uint8_t>(fd.encoding);
                    float s = 0.0f;
                    if (enc == 4u)
                    {
                        const auto *wp = reinterpret_cast<const float4 *>(static_cast<const float *>(fd.floating_weights) + woff);
#pragma unroll 1
                        for (unsigned kv = lane; kv < kv4; kv += 32u)
                        {
                            const float4 wf = __ldg(wp + kv);
                            const float4 xf = __ldg(x4 + kv);
                            s = fmaf(xf.x, wf.x, s); s = fmaf(xf.y, wf.y, s);
                            s = fmaf(xf.z, wf.z, s); s = fmaf(xf.w, wf.w, s);
                        }
                    }
                    else if (enc == 3u)
                    {
                        const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fd.floating_weights) + woff);
#pragma unroll 1
                        for (unsigned kv = lane; kv < kv4; kv += 32u)
                        {
                            const uint2 u = __ldg(wp + kv);
                            const float4 xf = __ldg(x4 + kv);
                            s = fmaf(xf.x, __uint_as_float((u.x & 0xFFFFu) << 16), s);
                            s = fmaf(xf.y, __uint_as_float(u.x & 0xFFFF0000u), s);
                            s = fmaf(xf.z, __uint_as_float((u.y & 0xFFFFu) << 16), s);
                            s = fmaf(xf.w, __uint_as_float(u.y & 0xFFFF0000u), s);
                        }
                    }
                    else
                    {
                        const auto *wp = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fd.floating_weights) + woff);
#pragma unroll 1
                        for (unsigned kv = lane; kv < kv4; kv += 32u)
                        {
                            const uint2 u = __ldg(wp + kv);
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                            const float4 xf = __ldg(x4 + kv);
                            s = fmaf(xf.x, f0.x, s); s = fmaf(xf.y, f0.y, s);
                            s = fmaf(xf.z, f1.x, s); s = fmaf(xf.w, f1.y, s);
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1)
                        s += __shfl_xor_sync(0xffffffffu, s, off);
                    if (lane == 0u)
                        fout[col] = s;
                }
            }
            const bool has_key_q = (inv.qsa_key_out != nullptr && inv.qsa_key_float.encoding == WeightEncoding::Absent &&
                                    inv.qsa_key_quant.weights.n > 0);
            const bool has_qry_q = (run_qry && inv.qsa_query_float.encoding == WeightEncoding::Absent &&
                                    inv.qsa_query_quant.weights.n > 0);
            if (has_key_q || has_qry_q)
            {
                const std::int8_t *ac = (use_smem_qkv || flat_qkv) ? norm_codes : sh.qkv.act_codes;
                const float *as = (use_smem_qkv || flat_qkv) ? norm_scales : sh.qkv.act_scales;
                if (has_key_q)
                {
                    __syncthreads();
                    runM1Q8ProjSmem<false>(inv.qsa_key_quant, ac, as,
                        sh.qkv.parts, sh.qkv.acc, nullptr, nullptr, bid, gdim, tid);
                }
                if (has_qry_q)
                {
                    __syncthreads();
                    runM1Q8ProjSmem<false>(inv.qsa_query_quant, ac, as,
                        sh.qkv.parts, sh.qkv.acc, nullptr, nullptr, bid, gdim, tid);
                }
            }
        }

        const int prefix = *inv.d_cached_tokens;
        const int cursor = *inv.d_ring_head;
        const int cap = inv.kv_token_capacity;
        const int pos0 = inv.position_ids_device[0];
        grid.sync();

        // Phase 5: Fused exact ascending partial fold + per-head Q/K RMSNorm + RoPE + FP16 KV append + metadata.
        if (bid == 0u && tid == 0u)
        {
            *inv.d_ring_head = (cursor + 1) % cap;
            const int next_cached = prefix + 1;
            *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
        }

        const unsigned n_q = static_cast<unsigned>(inv.local_q_heads);
        const unsigned n_kv = static_cast<unsigned>(inv.local_kv_heads);
        const unsigned total_heads = n_q + n_kv;
        const unsigned total_p5 = flat_qkv ? (total_heads + n_q) : total_heads;
        if (bid >= total_p5)
            return;

        const unsigned rotary_dim = static_cast<unsigned>(inv.rotary_dim);
        const unsigned half_rotary = rotary_dim >> 1;
        if (bid < total_heads)
        {
            if (tid < half_rotary)
            {
                const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
                const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                __sincosf(static_cast<float>(pos0) * inv_freq, &sh.post.s_sin[tid], &sh.post.s_cos[tid]);
            }
            __syncthreads();
        }

        auto foldParts = [&](const float *__restrict__ base, unsigned stride, unsigned kb, unsigned col)
            __attribute__((always_inline)) -> float {
            const float *p = base + col;
            float acc = 0.0f;
            unsigned k = 0u;
#pragma unroll 1
            for (; k + 3u < kb; k += 4u)
            {
                const float v0 = p[static_cast<std::size_t>(k + 0u) * stride];
                const float v1 = p[static_cast<std::size_t>(k + 1u) * stride];
                const float v2 = p[static_cast<std::size_t>(k + 2u) * stride];
                const float v3 = p[static_cast<std::size_t>(k + 3u) * stride];
                acc = __fadd_rn(acc, v0);
                acc = __fadd_rn(acc, v1);
                acc = __fadd_rn(acc, v2);
                acc = __fadd_rn(acc, v3);
            }
            for (; k < kb; ++k)
                acc = __fadd_rn(acc, p[static_cast<std::size_t>(k) * stride]);
            return acc;
        };

#pragma unroll 1
        for (unsigned h = bid; h < total_p5; h += gdim)
        {
            if (h < n_q)
            {
                float *q_head = inv.Q + static_cast<std::size_t>(h) * 256u;
                float val = flat_qkv ? foldParts(wq_part, wq_n, wq_kb, h * 512u + tid) : q_head[tid];
                if (inv.q_norm_gamma != nullptr)
                    val = qsaM1HeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                sh.post.vals[tid] = val;
                __syncthreads();
                float out = val;
                if (tid < half_rotary)
                    out = sh.post.vals[tid] * sh.post.s_cos[tid] -
                          sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                else if (tid < rotary_dim)
                {
                    const unsigned p = tid - half_rotary;
                    out = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                }
                q_head[tid] = out;
                __syncthreads();
            }
            else if (h < total_heads)
            {
                const unsigned kv_h = h - n_q;
                float *k_head = inv.wk.output + static_cast<std::size_t>(kv_h) * 256u;
                float *v_head = inv.wv.output + static_cast<std::size_t>(kv_h) * 256u;
                float kval = flat_qkv ? foldParts(wk_part, wk_n, wk_kb, kv_h * 256u + tid) : k_head[tid];
                const float vval = flat_qkv ? foldParts(wv_part, wv_n, wv_kb, kv_h * 256u + tid) : v_head[tid];
                if (flat_qkv)
                    v_head[tid] = vval;
                if (inv.k_norm_gamma != nullptr)
                    kval = qsaM1HeadRMSNorm256(kval, inv.k_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                if (!inv.skip_k_rope)
                {
                    sh.post.vals[tid] = kval;
                    __syncthreads();
                    if (tid < half_rotary)
                        kval = sh.post.vals[tid] * sh.post.s_cos[tid] -
                               sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                    else if (tid < rotary_dim)
                    {
                        const unsigned p = tid - half_rotary;
                        kval = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                    }
                    __syncthreads();
                }
                k_head[tid] = kval;
                const std::size_t byte_off =
                    static_cast<std::size_t>(cursor) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                if (inv.kv_is_q8_1)
                {
#pragma unroll 1
                    for (int is_v = 0; is_v < 2; ++is_v)
                    {
                        const float kv_val = is_v ? vval : kval;
                        const auto basis = is_v ? inv.kv_v_hadamard_basis : inv.kv_k_hadamard_basis;
                        const int rdim = is_v ? 0 : static_cast<int>(rotary_dim);
                        const float rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            kv_val, sh.post.vals, static_cast<int>(tid), 256, basis, rdim);
                        auto *dst = reinterpret_cast<Q8_1Block *>(
                            static_cast<unsigned char *>(is_v ? inv.kv_values_data : inv.kv_keys_data) + byte_off);
                        llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(
                            rot, dst + (tid >> 5), static_cast<int>(tid & 31u));
                    }
                }
                else
                {
                    reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off)[tid] =
                        __float2half_rn(kval);
                    reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off)[tid] =
                        __float2half_rn(vval);
                }
            }
            else
            {
                const unsigned gh = h - total_heads;
                inv.fa_gate[static_cast<std::size_t>(gh) * 256u + tid] =
                    foldParts(wq_part, wq_n, wq_kb, gh * 512u + 256u + tid);
            }
        }
    }

    /** @brief Persistent 4-CTA/SM M=1 Q8_0 DenseFA Post megakernel (L1-cached Q8, exact 7-warp kb=7 mode!). */
    template <unsigned Warps>
    __global__ __launch_bounds__(Warps * 32u, 4)
    void cudaGroupedVerifierDenseFAPostM1Q8Kernel(
        const __grid_constant__ GroupedVerifierQSAPostInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > 1)
            __trap();

        __shared__ struct
        {
            float parts[Warps == 7u ? 1u : 4u][kM1PartChunk][8];
            float acc[Warps == 7u ? 1u : 4u][8];
        } sh; // 288 B (Warps=7) or 2,176 B (Warps=8) -> full 100 KB L1 cache for 6.9 KB Q8 activations!

        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned n_q = static_cast<unsigned>(inv.local_q_heads);
        const unsigned feature_dim = n_q * 256u;
        const unsigned total_blocks = feature_dim >> 5;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        // Phase 1: Exact sigmoid(fa_gate) * attn_output + inline blockwise SingleQ8 (flat warp-level, 1 wave!);
        // idle CTAs warm the first ~4 MiB of Wo payload into 6 MiB L2 via non-blocking prefetch.global.L2.
        const unsigned p1_ctas = (total_blocks + Warps - 1u) / Warps;
        if (bid < p1_ctas)
        {
            const unsigned g_warp = bid * Warps + warp;
            const unsigned total_warps = gdim * Warps;
#pragma unroll 1
            for (unsigned blk = g_warp; blk < total_blocks; blk += total_warps)
            {
                const unsigned off = (blk << 5) | lane;
                const float gate = 1.0f / (1.0f + expf(-inv.fa_gate[off]));
                const float gated = gate * inv.attn_output[off];
                inv.attn_output[off] = gated;
                original_single_q8::publish(gated, true, q8_codes + (blk << 5), q8_scales + blk, nullptr, lane);
            }
        }
        else if (gdim > p1_ctas)
        {
            const std::size_t wo_bytes = static_cast<std::size_t>(total_blocks) * static_cast<std::size_t>(inv.wo.weights.n) * 32u;
            const std::size_t cap_lines = min(wo_bytes, std::size_t{4u << 20}) >> 7;
            const std::size_t cl = static_cast<std::size_t>(bid - p1_ctas) * (Warps * 32u) + tid;
            if (cl < cap_lines)
                prefetchGlobalL2(inv.wo.weights.payload + (cl << 7));
        }
        grid.sync();

        // Phase 2: Streaming Wo reading L1-hot q8_codes/scales directly (no 2.2 MB L2->SMEM copy!).
        if constexpr (Warps == 7u)
        {
            const auto &w = inv.wo.weights;
            const unsigned n = static_cast<unsigned>(w.n);
            const unsigned bps = static_cast<unsigned>(inv.wo.blocks_per_partition);
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const unsigned num_sub8 = (n + 7u) >> 3;
            const unsigned col_in_sub = lane >> 2;
            const unsigned q_part = lane & 3u;
            const unsigned b0 = warp * bps;
            const unsigned b1 = min(total_blocks, b0 + bps);
#pragma unroll 1
            for (unsigned sub = bid; sub < num_sub8; sub += gdim)
            {
                const unsigned col_base = sub << 3;
                const float sum = accQ8SubTile8CsSmem(w, w_scales, q8_codes, q8_scales, col_base, b0, b1, lane);
                if (q_part == 0u)
                    sh.parts[0][warp][col_in_sub] = sum;
                __syncthreads();
                if (tid < 8u && (col_base + tid) < n)
                {
                    float tot = 0.0f;
#pragma unroll
                    for (unsigned p = 0u; p < 7u; ++p)
                        tot = __fadd_rn(tot, sh.parts[0][p][tid]);
                    inv.wo.output[col_base + tid] = tot;
                }
                if (sub + gdim < num_sub8)
                    __syncthreads();
            }
        }
        else
        {
            runM1Q8ProjSmem<false>(inv.wo, q8_codes, q8_scales,
                sh.parts, sh.acc, nullptr, nullptr, bid, gdim, tid);
        }
    }

    /** @brief Persistent 4-CTA/SM M=1 Q6_K DenseFA Post megakernel (1-wave 8-col/CTA in-CTA SMEM fold, 0-ULP, 0B spills). */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(kThreads, 3)
#else
    __global__ __launch_bounds__(kThreads, 4)
#endif
    void cudaGroupedVerifierDenseFAPostM1Q6Kernel(
        const __grid_constant__ GroupedVerifierQSAPostInvocation inv)
    {
        const int live = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live <= 0)
            return;
        if (live > 1)
            __trap();

        __shared__ float s_part8[128][9]; // 4,608 B -> 4 CTAs/SM!
        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned bid = blockIdx.x;
        const unsigned gdim = gridDim.x;
        const unsigned n_q = static_cast<unsigned>(inv.local_q_heads);
        const unsigned feature_dim = n_q * 256u;
        const unsigned total_blocks = feature_dim >> 5;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes = reinterpret_cast<std::int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        const unsigned p1_ctas = (total_blocks + 7u) >> 3;
        if (bid < p1_ctas)
        {
            const unsigned g_warp = bid * 8u + warp;
            const unsigned total_warps = gdim * 8u;
#pragma unroll 1
            for (unsigned blk = g_warp; blk < total_blocks; blk += total_warps)
            {
                const unsigned off = (blk << 5) | lane;
                const float gate = 1.0f / (1.0f + expf(-inv.fa_gate[off]));
                const float gated = gate * inv.attn_output[off];
                inv.attn_output[off] = gated;
                original_single_q8::publish(gated, true, q8_codes + (blk << 5), q8_scales + blk, nullptr, lane);
            }
        }
        else if (gdim > p1_ctas)
        {
            const std::size_t wo_bytes = static_cast<std::size_t>(total_blocks) * static_cast<std::size_t>(inv.wo.weights.n) * 24u;
            const std::size_t cap_lines = min(wo_bytes, std::size_t{4u << 20}) >> 7;
            const std::size_t cl = static_cast<std::size_t>(bid - p1_ctas) * kThreads + tid;
            if (cl < cap_lines)
                prefetchGlobalL2(inv.wo.weights.payload + (cl << 7));
        }
        grid.sync();

        const unsigned wo_n = static_cast<unsigned>(inv.wo.weights.n);
        const unsigned wo_kb = static_cast<unsigned>(inv.wo.k_partitions);
        const unsigned wo_bps = static_cast<unsigned>(inv.wo.blocks_per_partition);
        const unsigned num_sub8 = (wo_n + 7u) >> 3;
        const unsigned sg = tid >> 3;
        const unsigned col_in_sub = tid & 7u;
#pragma unroll 1
        for (unsigned sub = bid; sub < num_sub8; sub += gdim)
        {
            const unsigned col_base = sub << 3;
#pragma unroll 1
            for (unsigned p = sg; p < wo_kb; p += 32u)
            {
                const unsigned b0 = p * wo_bps;
                const unsigned b1 = min(total_blocks, b0 + wo_bps);
                s_part8[p][col_in_sub] = accQ6KColCsL1(
                    inv.wo.weights, q8_codes, q8_scales, col_base + col_in_sub, b0, b1);
            }
            __syncthreads();
            if (tid < 8u && (col_base + tid) < wo_n)
            {
                float acc = 0.0f;
                unsigned p = 0u;
#pragma unroll 1
                for (; p + 3u < wo_kb; p += 4u)
                {
                    const float v0 = s_part8[p + 0u][tid];
                    const float v1 = s_part8[p + 1u][tid];
                    const float v2 = s_part8[p + 2u][tid];
                    const float v3 = s_part8[p + 3u][tid];
                    acc = __fadd_rn(acc, v0);
                    acc = __fadd_rn(acc, v1);
                    acc = __fadd_rn(acc, v2);
                    acc = __fadd_rn(acc, v3);
                }
                for (; p < wo_kb; ++p)
                    acc = __fadd_rn(acc, s_part8[p][tid]);
                inv.wo.output[col_base + tid] = acc;
            }
            if (sub + gdim < num_sub8)
                __syncthreads();
        }
    }
} // namespace

GroupedVerifierQSAPreAdmission prepareCUDAGroupedVerifierQSAPre(
    DeviceId device,
    GroupedVerifierQSAPreInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAGroupedVerifierQSAPreScratchOffsets(
        inv.row_capacity, inv.hidden, inv.low_rank, inv.scratch_off);
    const bool hc_up_is_float = isFloatingWeight(inv.hc_up_float) &&
        inv.hc_up_float.n == 4 * inv.hidden && inv.hc_up_float.k == inv.low_rank &&
        inv.hc_up_float.floating_weights != nullptr;
    const bool hc_up_is_quant = !hc_up_is_float &&
        inv.hc_up_weights.valid() && inv.hc_up_weights.n == 4 * inv.hidden && inv.hc_up_weights.k == inv.low_rank;
    const bool has_ring_kv = (inv.d_ring_head != nullptr);
    const bool ring_kv_ok = has_ring_kv
        ? (inv.d_cached_tokens != nullptr && inv.kv_token_capacity > 0 &&
           inv.kv_keys_data != nullptr && inv.kv_values_data != nullptr &&
           (static_cast<bool>(inv.replay_out) == static_cast<bool>(inv.row_params_out)))
        : (inv.d_cached_tokens == nullptr && inv.kv_keys_data == nullptr &&
           inv.kv_values_data == nullptr && inv.replay_out == nullptr &&
           inv.row_params_out == nullptr && inv.transaction_prior_out == nullptr &&
           !inv.qsa_query_ranking_only);
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        inv.low_rank <= 0 || (inv.low_rank % 32) != 0 ||
        inv.local_q_heads <= 0 || inv.local_kv_heads <= 0 ||
        !inv.trunk_out || !inv.norm_gain || !inv.normalized_out ||
        !inv.read_logits_out || !inv.mixed_out ||
        !validProj(inv.hc_down, inv.low_rank, 4 * inv.hidden) ||
        (!hc_up_is_float && !hc_up_is_quant) ||
        !validProj(inv.wq, inv.local_q_heads * 512, inv.hidden, false) ||
        !validProj(inv.wk, inv.local_kv_heads * 256, inv.hidden) ||
        !validProj(inv.wv, inv.local_kv_heads * 256, inv.hidden) ||
        !inv.Q || !inv.fa_gate || !inv.position_ids_device ||
        !ring_kv_ok ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierQSAPre failed to initialize device IQ lookup tables");

    const bool has_core_float =
        inv.hc_down.isFloating() || hc_up_is_float ||
        inv.wq.isFloating() || inv.wk.isFloating() || inv.wv.isFloating();

    const std::uint8_t wq_cb = inv.wq.weights.codebook_id;
    const unsigned hd_kb = inv.hc_down.isFloating() ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
    const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots1 = (static_cast<unsigned>(inv.local_q_heads) * 256u) / static_cast<unsigned>(inv.low_rank);
    const unsigned hd_slots2 = (inv.fa_gate != nullptr) ? hd_slots1 : 0u;
    const unsigned hd_slots3 = (inv.mixed_out != nullptr)
        ? (static_cast<unsigned>(inv.hidden) / static_cast<unsigned>(inv.low_rank))
        : 0u;
    const bool hc_allwarp_ok = !inv.hc_down.isFloating() &&
        ((inv.hc_injection.encoding != WeightEncoding::NativeQuantised) ||
         (inv.hc_injection_quant.weights.valid() && inv.hc_injection_quant.weights.codebook_id == 19u)) &&
        (hd_kb >= 8u) && ((inv.low_rank & 15) == 0) &&
        (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2 + hd_slots3) &&
        (hardware.sm_count > 18);
    const bool key_fast = !inv.qsa_key_out || (inv.qsa_key_float.encoding != WeightEncoding::Absent) ||
        (inv.qsa_key_quant.weights.valid() &&
         (inv.qsa_key_quant.weights.codebook_id == 19u || inv.qsa_key_quant.weights.codebook_id == wq_cb));
    const bool query_fast = !inv.qsa_query_out || (inv.qsa_query_float.encoding != WeightEncoding::Absent) ||
        (inv.qsa_query_quant.weights.valid() &&
         (inv.qsa_query_quant.weights.codebook_id == 19u || inv.qsa_query_quant.weights.codebook_id == wq_cb));

    bool dense_fa_m1_fast = false;
    VerifierQSACodebookMode mode = VerifierQSACodebookMode::GeneralCompat;
    const void *entry = nullptr;

    if (has_core_float)
    {
        const bool inj_q8_or_float =
            (inv.hc_injection.encoding != WeightEncoding::NativeQuantised) ||
            (inv.hc_injection_quant.weights.valid() && inv.hc_injection_quant.weights.codebook_id == 19u);
        const bool hc_up_q8_or_float = hc_up_is_float || (inv.hc_up_weights.codebook_id == 19u);
        const bool key_q8_or_float = !inv.qsa_key_out || isFloatingWeight(inv.qsa_key_float) ||
            (inv.qsa_key_quant.weights.valid() && inv.qsa_key_quant.weights.codebook_id == 19u);
        const bool qry_q8_or_float = !inv.qsa_query_out || isFloatingWeight(inv.qsa_query_float) ||
            (inv.qsa_query_quant.weights.valid() && inv.qsa_query_quant.weights.codebook_id == 19u);
        const bool float_q8_only =
            isFloatOrQ8Proj(inv.hc_down) && hc_up_q8_or_float && inj_q8_or_float &&
            isFloatOrQ8Proj(inv.wq) && isFloatOrQ8Proj(inv.wk) && isFloatOrQ8Proj(inv.wv) &&
            key_q8_or_float && qry_q8_or_float;
        if (float_q8_only && has_ring_kv)
        {
            mode = VerifierQSACodebookMode::FloatMixed;
            entry = detail::lookupVerifierQSAPreShardFloatEntry();
        }
        else
        {
            mode = VerifierQSACodebookMode::GeneralCompat;
            entry = detail::lookupVerifierQSAPreShardCompatEntry();
        }
    }
    else
    {
    const bool inj_m1_ok =
        (inv.injection_out == nullptr) ||
        (inv.hc_injection.encoding == WeightEncoding::FP32) ||
        (inv.hc_injection.encoding == WeightEncoding::FP16) ||
        (inv.hc_injection.encoding == WeightEncoding::BF16) ||
        (inv.hc_injection.encoding == WeightEncoding::NativeQuantised &&
         inv.hc_injection_quant.weights.valid() &&
         inv.hc_injection_quant.weights.codebook_id == 19u);
    const bool qsa_key_m1_ok =
        (inv.qsa_key_out == nullptr) ||
        (inv.qsa_key_float.encoding == WeightEncoding::FP32 ||
         inv.qsa_key_float.encoding == WeightEncoding::FP16 ||
         inv.qsa_key_float.encoding == WeightEncoding::BF16) ||
        (inv.qsa_key_float.encoding == WeightEncoding::Absent &&
         inv.qsa_key_quant.weights.valid() && inv.qsa_key_quant.weights.codebook_id == 19u);
    const bool qsa_qry_m1_ok =
        (inv.qsa_query_out == nullptr) ||
        (inv.qsa_query_float.encoding == WeightEncoding::FP32 ||
         inv.qsa_query_float.encoding == WeightEncoding::FP16 ||
         inv.qsa_query_float.encoding == WeightEncoding::BF16) ||
        (inv.qsa_query_float.encoding == WeightEncoding::Absent &&
         inv.qsa_query_quant.weights.valid() && inv.qsa_query_quant.weights.codebook_id == 19u);
    const bool dense_fa_m1_base =
        has_ring_kv &&
        (inv.row_capacity == 1) &&
        (inv.low_rank == 256 || inv.low_rank == 320) &&
        (static_cast<unsigned>(inv.hidden) <= kMaxM1Hidden) &&
        ((inv.hidden & 3) == 0) &&
        (inv.hc_down.weights.codebook_id == 19u) &&
        qsa_key_m1_ok && qsa_qry_m1_ok &&
        (inv.transaction_prior_out == nullptr) &&
        (inv.tree_meta == nullptr) &&
        inj_m1_ok;
    const bool dense_fa_m1_q8 = dense_fa_m1_base &&
        (inv.hc_up_weights.codebook_id == 19u) &&
        (wq_cb == 19u) && (inv.wk.weights.codebook_id == 19u) && (inv.wv.weights.codebook_id == 19u);
    const bool dense_fa_m1_q6_hc6 = dense_fa_m1_base &&
        (inv.hc_up_weights.codebook_id == 8u) &&
        (wq_cb == 8u) && (inv.wk.weights.codebook_id == 8u) && (inv.wv.weights.codebook_id == 8u) &&
        ((inv.wq.weights.n & 15) == 0) && ((inv.wk.weights.n & 7) == 0) && ((inv.wv.weights.n & 7) == 0) &&
        (inv.wq.k_partitions <= 80) && (inv.wk.k_partitions <= 80) && (inv.wv.k_partitions <= 80);
    dense_fa_m1_fast = dense_fa_m1_q8 || dense_fa_m1_q6_hc6;

    if (inv.row_capacity == 1 && !dense_fa_m1_fast && (wq_cb == 19u || wq_cb == 8u))
    {
        static std::atomic<bool> logged_miss{false};
        if (!logged_miss.exchange(true, std::memory_order_relaxed))
            LOG_INFO("[CUDAGroupedVerifierQSAPre] M=1 DenseFA skipped: R=" << inv.low_rank
                     << " H=" << inv.hidden << " down_cb=" << int(inv.hc_down.weights.codebook_id)
                     << " up_cb=" << int(inv.hc_up_weights.codebook_id)
                     << " wq=" << int(wq_cb)
                     << " wk=" << int(inv.wk.weights.codebook_id) << " wv=" << int(inv.wv.weights.codebook_id)
                     << " qkey=" << (inv.qsa_key_out != nullptr) << " qqry=" << (inv.qsa_query_out != nullptr)
                     << " replay=" << (inv.replay_out != nullptr) << " prior=" << (inv.transaction_prior_out != nullptr)
                     << " tree=" << (inv.tree_meta != nullptr) << " inj_out=" << (inv.injection_out != nullptr)
                     << " inj_enc=" << int(inv.hc_injection.encoding)
                     << " inj_cb=" << int(inv.hc_injection_quant.weights.codebook_id));
    }

    const bool inj_q8_ok =
        (inv.hc_injection.encoding != WeightEncoding::NativeQuantised) ||
        (inv.hc_injection_quant.weights.valid() && inv.hc_injection_quant.weights.codebook_id == 19u);
    const bool q4_all_shape = !inv.hc_down.isFloating() &&
        (inv.hc_down.weights.codebook_id == 5u) && (inv.hc_up_weights.codebook_id == 5u) &&
        (wq_cb == 5u) && (inv.wk.weights.codebook_id == 5u) && (inv.wv.weights.codebook_id == 5u);
    mode = dense_fa_m1_q8
        ? VerifierQSACodebookMode::Q8Only
        : (dense_fa_m1_q6_hc6
               ? VerifierQSACodebookMode::Q6Fast_HC6
               : selectVerifierQSAPreCodebookMode(
                     inv.hc_down.weights.codebook_id, inv.hc_up_weights.codebook_id,
                     wq_cb, inv.wk.weights.codebook_id, inv.wv.weights.codebook_id,
                     key_fast, query_fast, q4_all_shape ? inj_q8_ok : hc_allwarp_ok));

    entry = dense_fa_m1_q8
        ? reinterpret_cast<const void *>(&cudaGroupedVerifierDenseFAPreM1Kernel<19u, 19u>)
        : (dense_fa_m1_q6_hc6
               ? reinterpret_cast<const void *>(&cudaGroupedVerifierDenseFAPreM1Kernel<8u, 8u>)
               : detail::lookupVerifierQSAPreShard1Entry(mode));
    if (!entry) entry = detail::lookupVerifierQSAPreShard2Entry(mode);
    if (!entry)
    {
        mode = VerifierQSACodebookMode::GeneralCompat;
        entry = detail::lookupVerifierQSAPreShardCompatEntry();
    }
    }

    // DenseFA M=1 uses <= 8 KB SMEM -> 4 CTAs/SM (320 CTAs on 82-SM sm_86!).
    // General M=1..16 uses <= 24 KB SMEM -> 2 CTAs/SM (160 CTAs), keeping 80 KB L1 cache for Q8 activations.
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    bool occupancy_demoted = false;
    if (!dense_fa_m1_fast && !isVerifierQSACompatCodebookMode(mode) && admitted.maximumGrid() <= 32u)
    {
        occupancy_demoted = true;
        mode = VerifierQSACodebookMode::GeneralCompat;
        entry = detail::lookupVerifierQSAPreShardCompatEntry();
        admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
            device, entry, kThreads, 0u, workspace_generation,
            NativeResidentLaunchPolicy::Cooperative, co_residency);
    }

    if (isVerifierQSACompatCodebookMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDAGroupedVerifierQSAPre",
            device.toString(),
            "hc=(" + std::to_string(int(inv.hc_down.weights.codebook_id)) + "," +
                std::to_string(int(inv.hc_up_weights.codebook_id)) + ") wq=" +
                std::to_string(int(wq_cb)) + " wk=" + std::to_string(int(inv.wk.weights.codebook_id)) +
                " wv=" + std::to_string(int(inv.wv.weights.codebook_id)),
            occupancy_demoted ? "low_occupancy_demotion" : "codebook_or_shape",
            "allwarp=" + std::to_string(int(hc_allwarp_ok)) +
                " key_ok=" + std::to_string(int(key_fast)) +
                " qry_ok=" + std::to_string(int(query_fast)) +
                " hd_kb=" + std::to_string(hd_kb) +
                " slots=" + std::to_string(hd_slots0 + hd_slots1 + hd_slots2 + hd_slots3) +
                " inj_enc=" + std::to_string(int(inv.hc_injection.encoding)) +
                " inj_cb=" + std::to_string(int(inv.hc_injection_quant.weights.codebook_id)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_qsa_pre_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wq_cb", std::to_string(wq_cb)}});
    }

    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires zero register spills");
    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierQSAPre(
    const GroupedVerifierQSAPreAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPre received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}

GroupedVerifierQSAPostAdmission prepareCUDAGroupedVerifierQSAPost(
    DeviceId device,
    GroupedVerifierQSAPostInvocation inv,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda() || device.ordinal < 0 || workspace_generation == 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires a valid CUDA device and workspace generation");

    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const std::size_t req_scratch = populateCUDAGroupedVerifierQSAPostScratchOffsets(
        inv.row_capacity, inv.local_q_heads, inv.scratch_off);
    const bool dense_fa_post = (inv.gpu_partials == nullptr);
    const bool valid_parts = dense_fa_post
        ? (inv.attention_parts == 0)
        : (inv.attention_parts == 33 || inv.attention_parts == 8);
    if (inv.row_capacity <= 0 || inv.row_capacity > kMaxVerifierRows ||
        inv.local_q_heads <= 0 || inv.hidden <= 0 || (inv.hidden % 64) != 0 ||
        !valid_parts || !inv.fa_gate || !inv.attn_output ||
        !validProj(inv.wo, inv.hidden, inv.local_q_heads * 256) ||
        !inv.scratch || inv.scratch_bytes < req_scratch)
    {
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost received invalid operands or scratch");
    }

    if (!llaminar2::cudamoe_detail::ensureCudaMoEIQGridTablesInitialized(device.ordinal))
        throw std::runtime_error("CUDAGroupedVerifierQSAPost failed to initialize device IQ lookup tables");

    const std::uint8_t wo_cb = inv.wo.weights.codebook_id;
    VerifierQSACodebookMode mode = VerifierQSACodebookMode::GeneralCompat;
    bool use_m1_dense_post = false;
    bool use_m1_q8_post_w7 = false;
    unsigned post_threads = kThreads;
    const void *entry = nullptr;
    if (inv.wo.isFloating())
    {
        mode = VerifierQSACodebookMode::FloatMixed;
        entry = detail::lookupVerifierQSAPostShardFloatEntry();
    }
    else
    {
        mode = selectVerifierQSAPostCodebookMode(wo_cb);
        const bool use_m1_q8_dense_post =
            dense_fa_post && (inv.row_capacity == 1) && (wo_cb == 19u);
        const bool use_m1_q6_dense_post =
            dense_fa_post && (inv.row_capacity == 1) && (wo_cb == 8u) && (inv.wo.k_partitions <= 128);
        use_m1_dense_post = use_m1_q8_dense_post || use_m1_q6_dense_post;
        use_m1_q8_post_w7 = use_m1_q8_dense_post && (inv.wo.k_partitions == 7);
        post_threads = use_m1_q8_post_w7 ? (7u * 32u) : kThreads;

        entry = use_m1_q8_dense_post
            ? (use_m1_q8_post_w7
                   ? reinterpret_cast<const void *>(&cudaGroupedVerifierDenseFAPostM1Q8Kernel<7u>)
                   : reinterpret_cast<const void *>(&cudaGroupedVerifierDenseFAPostM1Q8Kernel<8u>))
            : (use_m1_q6_dense_post
                   ? reinterpret_cast<const void *>(&cudaGroupedVerifierDenseFAPostM1Q6Kernel)
                   : detail::lookupVerifierQSAPostShard1Entry(mode));
        if (!entry)
        {
            mode = VerifierQSACodebookMode::GeneralCompat;
            use_m1_dense_post = false;
            use_m1_q8_post_w7 = false;
            post_threads = kThreads;
            entry = detail::lookupVerifierQSAPostShardCompatEntry();
        }
    }

    if (isVerifierQSACompatCodebookMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDAGroupedVerifierQSAPost",
            device.toString(),
            "wo=" + std::to_string(int(wo_cb)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_verifier_qsa_post_compat_codebook_dispatches", 1.0,
            "setup", device.toString(), {{"wo_cb", std::to_string(wo_cb)}});
    }

    if (!use_m1_dense_post)
        (void)cudaFuncSetAttribute(entry, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 4 ? 2u : 0u);
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, post_threads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires zero register spills");
    unsigned grid = admitted.maximumGrid();
    if (use_m1_q8_post_w7)
    {
        const unsigned num_sub8 = (static_cast<unsigned>(inv.wo.weights.n) + 7u) >> 3;
        if (num_sub8 >= 4u && grid > num_sub8)
            grid = num_sub8;
    }
    if (grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost requires at least 4 resident CTAs");

    return {inv, admitted, grid, mode};
}

void launchCUDAGroupedVerifierQSAPost(
    const GroupedVerifierQSAPostAdmission &admission, void *stream, std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
        throw std::invalid_argument("CUDAGroupedVerifierQSAPost received invalid stream, grid, or workspace generation");
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::grouped_verifier_qsa
