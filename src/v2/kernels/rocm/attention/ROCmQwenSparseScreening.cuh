/**
 * @file ROCmQwenSparseScreening.cuh
 * @brief Phase 2A exact per-pool symmetric INT8 (`sdot4`) QSA indexer screening and refinement.
 *
 * Implements Track 50/53/56 formally verified exact interval screening with O(1) exact
 * Joint ReLU bounds (zero inter-lane shuffles during scoring), sound histogram cutoffs,
 * and streaming exact FP32 `4+5+4+1` refinement on surviving pools only:
 * - Multi-CTA `P`-way FP16 9-bit (`lo16 >> 6`) path for decode/MTP (`select_rows <= 16` and `block_capacity >= 2048`).
 * - Single-CTA BF16 10-bit dual `(lo16, hi16)` path for prefill (`select_rows > 16` or `block_capacity < 2048`)
 *   combining 16x64 `uint4` `sdot4` + swizzled K-tile grid + LDS-staged branchless BF16 Joint ReLU with
 *   rotated dual 1024-bin histograms, sound `DefIn` skip (`lo16 > t_H`), 1-op `dyn_tL = min_key >> 48`
 *   tightening, and 16-lane zero-`ds_bpermute` DPP `reduce16ExactLane0` exact FP32 refinement.
 *
 * Output `selected` and `selected_count` are strictly bit-identical (`memcmp == 0`)
 * to the unscreened FP32 `scorePools` + `selectPools` oracle across all finite inputs,
 * score ties, ULP-boundary witnesses, and degenerate/overflow edge cases.
 */
#pragma once
#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include <cstdint>

namespace llaminar2::qwen4exp::rocm_sparse_detail
{

inline constexpr float kQsaInvSqrt128Lo = 0.08838833f;  ///< Strictly below `fl(1/sqrt(128))` (`0x3db504f3`).
inline constexpr float kQsaInvSqrt128Hi = 0.08838836f;  ///< Strictly above `fl(1/sqrt(128))` (`0x3db504f3`).
inline constexpr float kQsaInvSqrt128   = 0.08838834764831844055f; ///< Exact `fl(1/sqrt(128))` matching `scorePools`.

__device__ __forceinline__ float qsaDecodeFP16(std::uint16_t bits) noexcept
{
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float qsaWaveMax(float v) noexcept
{
    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor(v, off, kQsaWaveSize));
    return v;
}

__device__ __forceinline__ float qsaWaveSum(float v) noexcept
{
    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
        v += __shfl_xor(v, off, kQsaWaveSize);
    return v;
}

/**
 * @brief Quantize a contiguous range of already-prepared FP32 pooled keys into 136 B Q8 records.
 * @details Executes the exact `emitPoolQ8Record` helper shared with `preparePoolBlock`, ensuring
 * prefix-cache restored pools are bit-identical to live-prepared pools.
 */
__global__ __launch_bounds__(128, 4) void quantizePoolsRangeKernel(
    const float *pooled_keys, QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block, int block_count)
{
    const int idx = int(blockIdx.x);
    if (idx >= block_count)
        return;
    const int block = first_block + idx;
    __shared__ float shared[128];
    const float value = pooled_keys[std::size_t(block) * QwenSparseIndexDim + int(threadIdx.x)];
    emitPoolQ8Record(value, shared, pooled_keys_q8 + block);
}

/**
 * @brief Quantize each live ranking row's 4 prepared query heads and precompute 16-subset Joint ReLU bounds.
 * @tparam ClearMultiHist When true, also clears `p.selected[row, 0..511]` for the multi-CTA histogram pass.
 * @details Launches 1 CTA (128 threads) per admitted ranking row.
 */
template <bool ClearMultiHist>
__global__ __launch_bounds__(128, 4) void prepareQueryQ8Kernel(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    if (row < 0 || row >= r.live_rows)
        return;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;

    const int d = int(threadIdx.x);
    if constexpr (ClearMultiHist)
    {
        auto *hist_dst = p.selected + std::size_t(row) * QwenSparseSelected;
        hist_dst[d] = 0;
        hist_dst[128 + d] = 0;
        hist_dst[256 + d] = 0;
        hist_dst[384 + d] = 0;
    }

    constexpr int kWaves128 = 128 / kQsaWaveSize;
    __shared__ float sQ[4][128];
    __shared__ float sE[4][128];
    __shared__ float sHeadWave[kWaves128][4];
    __shared__ float sQL2[16];
    __shared__ std::uint32_t sBad;

    const int wave_id = d / kQsaWaveSize;
    const int wave_lane = d % kQsaWaveSize;
    if (d == 0)
        sBad = 0u;

    const float *q_row = p.prepared_query + std::size_t(row) * 512 + d;
    float qv[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        qv[h] = q_row[h * 128];
        sQ[h][d] = qv[h];
        const float wmax = qsaWaveMax(fabsf(qv[h]));
        if (wave_lane == 0)
            sHeadWave[wave_id][h] = wmax;
    }
    __syncthreads();

    QwenSparseQueryQ8Meta *meta = p.query_q8_meta + row;
    float qs[4];
    int qi[4];
    bool bad_q = false;
    #pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        float max_abs = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWaves128; ++w)
            max_abs = fmaxf(max_abs, sHeadWave[w][h]);
        float eq_val = 0.0f;
        if (max_abs == 0.0f)
        {
            qs[h] = 0.0f;
            qi[h] = 0;
        }
        else
        {
            const float s = max_abs * (1.0f / 127.0f);
            if (!isfinite(max_abs) || !isfinite(s) || s < 1.0e-34f || s > 1.0e34f)
            {
                bad_q = true;
                qs[h] = 0.0f;
                qi[h] = 0;
            }
            else
            {
                qs[h] = s;
                const float inv = 1.0f / s;
                const float scaled = fminf(127.0f, fmaxf(-127.0f, qv[h] * inv));
                qi[h] = static_cast<int>(rintf(scaled));
                eq_val = fmaf(-static_cast<float>(qi[h]), s, qv[h]);
            }
        }
        sE[h][d] = eq_val;
    }

    const int wave_group = wave_lane & ~3;
    #pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        const std::uint32_t b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl(qi[h], wave_group + 0, kQsaWaveSize)));
        const std::uint32_t b1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl(qi[h], wave_group + 1, kQsaWaveSize)));
        const std::uint32_t b2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl(qi[h], wave_group + 2, kQsaWaveSize)));
        const std::uint32_t b3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl(qi[h], wave_group + 3, kQsaWaveSize)));
        if ((d & 3) == 0)
            meta->q_packed[h][d >> 2] = static_cast<std::int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (d == 0)
    {
        #pragma unroll
        for (int h = 0; h < 4; ++h)
            meta->q_scale[h] = qs[h];
        meta->sub_q_l2[0] = 0.0f;
        meta->sub_q_l1[0] = 0.0f;
        meta->sub_eq_l2[0] = 0.0f;
        sQL2[0] = 0.0f;
        if (bad_q)
            sBad = 1u;
    }
    __syncthreads();

    // Evaluate all 15 non-empty subsets in parallel (16 aligned 8-lane groups; 3 shfl_xor steps vs 45 full wave reductions).
    constexpr float k4Ulp = 4.0f * 0x1.0p-24f;
    const int m = d >> 3;
    const int lane8 = d & 7;
    if (m >= 1)
    {
        float sum_q2 = 0.0f, sum_q1 = 0.0f, sum_e2 = 0.0f;
        #pragma unroll 4
        for (int i = lane8; i < 128; i += 8)
        {
            float sq = 0.0f, abs_sq = 0.0f;
            float se = 0.0f, abs_se = 0.0f;
            if (m & 1) { const float q = sQ[0][i], e = sE[0][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            if (m & 2) { const float q = sQ[1][i], e = sE[1][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            if (m & 4) { const float q = sQ[2][i], e = sE[2][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            if (m & 8) { const float q = sQ[3][i], e = sE[3][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            const float sq_hi = fabsf(sq) + k4Ulp * abs_sq;
            const float se_hi = fabsf(se) + k4Ulp * abs_se + (0.5f * k4Ulp) * abs_sq;
            float sq2 = sq_hi * sq_hi; if (sq_hi != 0.0f && !(sq2 > 0.0f)) sq2 = 1.0e-30f;
            float se2 = se_hi * se_hi; if (se_hi != 0.0f && !(se2 > 0.0f)) se2 = 1.0e-30f;
            sum_q2 += sq2;
            sum_q1 += sq_hi;
            sum_e2 += se2;
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1)
        {
            sum_q2 += __shfl_xor(sum_q2, off, kQsaWaveSize);
            sum_q1 += __shfl_xor(sum_q1, off, kQsaWaveSize);
            sum_e2 += __shfl_xor(sum_e2, off, kQsaWaveSize);
        }
        if (lane8 == 0)
        {
            const float ql2 = sqrtf(sum_q2) * 1.00002f;
            const float ql1 = sum_q1 * 1.00002f;
            const float el2 = sqrtf(sum_e2) * 1.00002f;
            if (!isfinite(ql2) || !isfinite(ql1) || !isfinite(el2))
                atomicOr(&sBad, 1u);
            meta->sub_q_l2[m] = ql2;
            meta->sub_q_l1[m] = ql1;
            meta->sub_eq_l2[m] = el2;
            sQL2[m] = ql2;
        }
    }
    __syncthreads();

    if (d == 0)
    {
        const float sum_q_l2 = (sQL2[1] + sQL2[2] + sQL2[4] + sQL2[8]) * 1.00002f;
        meta->sum_q_l2 = isfinite(sum_q_l2) ? sum_q_l2 : 0.0f;
        meta->flags = (sBad != 0u || !isfinite(sum_q_l2)) ? 1u : 0u;
    }
}

/**
 * @brief Exact O(1) Joint ReLU interval packer with Track 50 `gamma_14 A` FP32 rounding cushion.
 * @details Evaluates exact per-head dual-cap bounds plus O(1) subset tightening:
 *   - Lower bound: for ANY subset `S` (`mask_pos`), `sum_h max(0, q_h.k) >= q_S.k >= c_S - r_S`.
 *   - Upper bound: when EVERY head has certified sign (`mask_lo == mask_hi`, where `mask_lo` has
 *     `c_h - r_h > 0` and `mask_hi` has `c_h + r_h > 0`), `mask_hi` is the exact support without
 *     dead-head erasure, so `sum_h max(0, q_h.k) = q_S.k <= c_S + r_S`.
 */
__device__ __forceinline__ std::uint32_t q8PackJointReLU(
    const QwenSparseQueryQ8Meta &m, float ks, std::uint16_t kr16, std::uint16_t kp16,
    std::int32_t d0, std::int32_t d1, std::int32_t d2, std::int32_t d3) noexcept
{
    if (m.flags != 0u || kr16 >= 0x7c00u || kp16 >= 0x7c00u || !isfinite(ks))
        return 0x7c000000u; // [0, +Inf] forces exact FP32 refinement.
    if (ks == 0.0f && kr16 == 0u && kp16 == 0u)
        return 0x00000000u; // Exact zero pool -> exact score 0.0f.

    const float kr = qsaDecodeFP16(kr16);
    const float kpl2 = qsaDecodeFP16(kp16);
    const float hk = 0.5001f * ks;
    const float c0 = (m.q_scale[0] * ks) * static_cast<float>(d0);
    const float c1 = (m.q_scale[1] * ks) * static_cast<float>(d1);
    const float c2 = (m.q_scale[2] * ks) * static_cast<float>(d2);
    const float c3 = (m.q_scale[3] * ks) * static_cast<float>(d3);

    const float r0 = (fminf(m.sub_q_l2[1] * kr, m.sub_q_l1[1] * hk) + m.sub_eq_l2[1] * kpl2) * 1.00001f;
    const float r1 = (fminf(m.sub_q_l2[2] * kr, m.sub_q_l1[2] * hk) + m.sub_eq_l2[2] * kpl2) * 1.00001f;
    const float r2 = (fminf(m.sub_q_l2[4] * kr, m.sub_q_l1[4] * hk) + m.sub_eq_l2[4] * kpl2) * 1.00001f;
    const float r3 = (fminf(m.sub_q_l2[8] * kr, m.sub_q_l1[8] * hk) + m.sub_eq_l2[8] * kpl2) * 1.00001f;

    float lo_s = fmaxf(0.0f, c0 - r0) + fmaxf(0.0f, c1 - r1) + fmaxf(0.0f, c2 - r2) + fmaxf(0.0f, c3 - r3);
    float hi_s = fmaxf(0.0f, c0 + r0) + fmaxf(0.0f, c1 + r1) + fmaxf(0.0f, c2 + r2) + fmaxf(0.0f, c3 + r3);

    const int mask_pos = (c0 > 0.0f ? 1 : 0) | (c1 > 0.0f ? 2 : 0) | (c2 > 0.0f ? 4 : 0) | (c3 > 0.0f ? 8 : 0);
    const int mask_lo  = (c0 - r0 > 0.0f ? 1 : 0) | (c1 - r1 > 0.0f ? 2 : 0) | (c2 - r2 > 0.0f ? 4 : 0) | (c3 - r3 > 0.0f ? 8 : 0);
    const int mask_hi  = (c0 + r0 > 0.0f ? 1 : 0) | (c1 + r1 > 0.0f ? 2 : 0) | (c2 + r2 > 0.0f ? 4 : 0) | (c3 + r3 > 0.0f ? 8 : 0);

    if (mask_pos != 0 && (mask_pos & (mask_pos - 1)) != 0)
    {
        const float cS = ((mask_pos & 1) ? c0 : 0.0f) + ((mask_pos & 2) ? c1 : 0.0f)
                       + ((mask_pos & 4) ? c2 : 0.0f) + ((mask_pos & 8) ? c3 : 0.0f);
        const float rS = (fminf(m.sub_q_l2[mask_pos] * kr, m.sub_q_l1[mask_pos] * hk) + m.sub_eq_l2[mask_pos] * kpl2) * 1.00001f;
        lo_s = fmaxf(lo_s, cS - rS);
        if (mask_lo == mask_hi && mask_hi == mask_pos)
            hi_s = fminf(hi_s, cS + rS);
    }
    else if (mask_lo == mask_hi && mask_hi != 0 && (mask_hi & (mask_hi - 1)) != 0)
    {
        const float cS = ((mask_hi & 1) ? c0 : 0.0f) + ((mask_hi & 2) ? c1 : 0.0f)
                       + ((mask_hi & 4) ? c2 : 0.0f) + ((mask_hi & 8) ? c3 : 0.0f);
        const float rS = (fminf(m.sub_q_l2[mask_hi] * kr, m.sub_q_l1[mask_hi] * hk) + m.sub_eq_l2[mask_hi] * kpl2) * 1.00001f;
        hi_s = fminf(hi_s, cS + rS);
    }

    const float abs_c = fabsf(c0) + fabsf(c1) + fabsf(c2) + fabsf(c3);
    const float fp_eps = (32.0f * 0x1.0p-24f) * (m.sum_q_l2 * (kpl2 + kr) + abs_c) + 1.0e-30f;
    const float lo = fmaxf(0.0f, (lo_s - fp_eps) * kQsaInvSqrt128Lo);
    const float hi = (hi_s + fp_eps) * kQsaInvSqrt128Hi;
    if (!isfinite(lo) || !isfinite(hi))
        return 0x7c000000u;
    const std::uint16_t lo16 = qsaEncodeFP16RoundDown(lo);
    const std::uint16_t hi16 = qsaEncodeFP16RoundUp(hi);
    const std::uint16_t safe_hi = (hi16 < lo16) ? lo16 : hi16;
    return (static_cast<std::uint32_t>(safe_hi) << 16) | static_cast<std::uint32_t>(lo16);
}

/**
 * @brief Compact LDS-staged per-row metadata for branchless BF16 Joint-ReLU screening (192 B/row).
 * @details Pre-scales `q_scale`, `sub_q_l2`, `sub_eq_l2`, and `sum_q_l2` by `1/sqrt(128)` once per CTA
 * so the inner pool loop performs zero global metadata loads and zero per-pool `1/sqrt(128)` multiplies.
 */
struct alignas(16) Q8RowMetaBF16LDS
{
    float qs[4];          ///< `q_scale[h] * fl(1/sqrt(128))`.
    float l2[4];          ///< `sub_q_l2[1<<h] * 1.00002f * kQsaInvSqrt128Hi`.
    float eq[4];          ///< `sub_eq_l2[1<<h] * 1.00002f * kQsaInvSqrt128Hi`.
    float eps_q;          ///< `(48 * 2^-24) * sum_q_l2 * kQsaInvSqrt128Hi`.
    std::uint32_t flags;  ///< Non-zero if row query contains non-finite values.
    std::uint32_t pad[2]; ///< Align `sub_l2_eq` to 16 B.
    float2 sub_l2_eq[16]; ///< 16-subset Joint ReLU `(||sum q_h||_2, ||sum e_{q,h}||_2)` pre-scaled.
};

/**
 * @brief Branchless sound BF16 interval packer for prefill QSA screening.
 * @details Uses the exact mathematical identity `mask_lo == mask_hi => mask_pos == mask_hi` (detected
 * via `!any_straddle` without building `mask_lo`/`mask_hi` bitmasks) and directed-rounding BF16
 * truncation (`lo16 = u_lo >> 16`, `hi16 = (u_hi + 0xffffu) >> 16`) covering full FP32 exponent range
 * with zero overflow at 65504 and sentinel `0x7f800000u` for any non-finite input.
 */
__device__ __forceinline__ std::uint32_t q8PackJointReLUBF16(
    const Q8RowMetaBF16LDS &lm,
    float qs0, float qs1, float qs2, float qs3,
    float l2_0, float l2_1, float l2_2, float l2_3,
    float eq_0, float eq_1, float eq_2, float eq_3,
    float eps_q, bool bad_row,
    const float4 &pmf,
    std::int32_t d0, std::int32_t d1, std::int32_t d2, std::int32_t d3) noexcept
{
    const float ks = pmf.x;
    const float kr = pmf.y;
    const float kpl2 = pmf.z;
    const std::uint32_t bad_k = __float_as_uint(pmf.w);

    const float c0 = (qs0 * ks) * static_cast<float>(d0);
    const float c1 = (qs1 * ks) * static_cast<float>(d1);
    const float c2 = (qs2 * ks) * static_cast<float>(d2);
    const float c3 = (qs3 * ks) * static_cast<float>(d3);

    const float r0 = fmaf(l2_0, kr, eq_0 * kpl2);
    const float r1 = fmaf(l2_1, kr, eq_1 * kpl2);
    const float r2 = fmaf(l2_2, kr, eq_2 * kpl2);
    const float r3 = fmaf(l2_3, kr, eq_3 * kpl2);

    const float cm0 = c0 - r0, cm1 = c1 - r1, cm2 = c2 - r2, cm3 = c3 - r3;
    const float cp0 = c0 + r0, cp1 = c1 + r1, cp2 = c2 + r2, cp3 = c3 + r3;

    float lo_s = fmaxf(0.0f, cm0) + fmaxf(0.0f, cm1) + fmaxf(0.0f, cm2) + fmaxf(0.0f, cm3);
    float hi_s = fmaxf(0.0f, cp0) + fmaxf(0.0f, cp1) + fmaxf(0.0f, cp2) + fmaxf(0.0f, cp3);

    const int mask_pos = (c0 > 0.0f ? 1 : 0) | (c1 > 0.0f ? 2 : 0) | (c2 > 0.0f ? 4 : 0) | (c3 > 0.0f ? 8 : 0);
    const bool any_straddle = ((cm0 <= 0.0f) & (cp0 > 0.0f)) | ((cm1 <= 0.0f) & (cp1 > 0.0f))
                            | ((cm2 <= 0.0f) & (cp2 > 0.0f)) | ((cm3 <= 0.0f) & (cp3 > 0.0f));
    const float cS = fmaxf(0.0f, c0) + fmaxf(0.0f, c1) + fmaxf(0.0f, c2) + fmaxf(0.0f, c3);
    const float2 se = lm.sub_l2_eq[mask_pos];
    const float rS = fmaf(se.x, kr, se.y * kpl2);
    lo_s = fmaxf(lo_s, cS - rS);
    hi_s = any_straddle ? hi_s : fminf(hi_s, cS + rS);

    const float abs_c = fabsf(c0) + fabsf(c1) + fabsf(c2) + fabsf(c3);
    const float fp_eps = fmaf(48.0f * 0x1.0p-24f, abs_c, fmaf(eps_q, kpl2 + kr, 1.0e-30f));
    const float lo = fmaxf(0.0f, lo_s - fp_eps);
    const float hi = fmaxf(0.0f, hi_s + fp_eps);

    const std::uint32_t u_lo = __float_as_uint(lo);
    const std::uint32_t u_hi = __float_as_uint(hi);
    const std::uint32_t lo16 = u_lo >> 16;
    const std::uint32_t hi16 = (u_hi + 0x0000ffffu) >> 16;
    const bool bad = bad_row || (bad_k != 0u) || (u_lo >= 0x7f800000u) || (u_hi >= 0x7f800000u);
    const std::uint32_t safe_hi = (hi16 < lo16) ? lo16 : hi16;
    return bad ? 0x7f800000u : ((safe_hi << 16) | lo16);
}

/**
 * @brief Prefill 16x64 1x4 `uint4` `sdot4` screener with LDS-staged metadata, swizzled K-tile grid,
 * and branchless BF16 Joint-ReLU packing (20,480 B LDS -> 3 CTAs/CU, 0 B spills on gfx906 & gfx1100).
 * @details Grid is `(ceil(select_rows/16), ceil(block_capacity/KChunk))`. Swizzling `ky` across
 * `blockIdx.x` eliminates 64 KiB (`block_capacity == 16384`) HBM2/L2 channel aliasing on MI50.
 * Handles both multi-row prefill and `p.terminal_row_only` small-context (`block_capacity < 2048`) lanes.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 3) void screenPoolsQ8Tiled16x64BF16(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = p.terminal_row_only ? (r.live_rows - 1) : (int(blockIdx.x) * 16);
    if (row_base >= r.live_rows)
        return;
    const int max_row = p.terminal_row_only
        ? (r.live_rows - 1)
        : ((row_base + 15 < r.live_rows - 1) ? (row_base + 15) : (r.live_rows - 1));
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int ky = (int(blockIdx.y) + int(blockIdx.x) * 7) % int(gridDim.y);
    const int k_start = ky * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ uint4 sQ[16][4][8];         // 8,192 B
    __shared__ uint4 sK[64][8];            // 8,192 B
    __shared__ float4 sKm[64];             // 1,024 B (pre-decoded once per pool)
    __shared__ Q8RowMetaBF16LDS sMeta[16]; // 3,072 B -> 20,480 B total (3 CTAs/CU on MI50)

    const int tid = int(threadIdx.x);
    #pragma unroll
    for (int it = 0; it < 2; ++it)
    {
        const int i = it * 256 + tid;
        const int rl = i >> 5;
        const int h = (i >> 3) & 3;
        const int w4 = i & 7;
        const int row = p.terminal_row_only ? ((rl == 0) ? (r.live_rows - 1) : r.live_rows) : (row_base + rl);
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        sQ[rl][h][w4] = (rb > QwenSparseBlocks)
            ? *reinterpret_cast<const uint4 *>(&p.query_q8_meta[row].q_packed[h][w4 * 4])
            : make_uint4(0u, 0u, 0u, 0u);
    }
    {
        const int rl = tid >> 4;
        const int m = tid & 15;
        const int row = p.terminal_row_only ? ((rl == 0) ? (r.live_rows - 1) : r.live_rows) : (row_base + rl);
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        if (rb > QwenSparseBlocks)
        {
            const auto &gm = p.query_q8_meta[row];
            constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
            sMeta[rl].sub_l2_eq[m] = make_float2(
                (m == 0) ? 0.0f : gm.sub_q_l2[m] * kRadScale,
                (m == 0) ? 0.0f : gm.sub_eq_l2[m] * kRadScale);
            if (m < 4)
            {
                const int bit = 1 << m;
                sMeta[rl].qs[m] = gm.q_scale[m] * kQsaInvSqrt128;
                sMeta[rl].l2[m] = gm.sub_q_l2[bit] * kRadScale;
                sMeta[rl].eq[m] = gm.sub_eq_l2[bit] * kRadScale;
            }
            if (m == 0)
            {
                sMeta[rl].eps_q = (48.0f * 0x1.0p-24f) * gm.sum_q_l2 * kQsaInvSqrt128Hi;
                sMeta[rl].flags = gm.flags;
            }
        }
        else if (m == 0)
        {
            sMeta[rl].flags = 1u;
        }
    }
    __syncthreads();

    const int r_loc = tid >> 4;
    const int k_loc = tid & 15;
    const int row = p.terminal_row_only ? ((r_loc == 0) ? (r.live_rows - 1) : r.live_rows) : (row_base + r_loc);
    const int raw_b = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
    const int row_blocks = (raw_b > QwenSparseBlocks) ? raw_b : 0;
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
    const int sw = k_loc & 7;
    const int kl0 = k_loc;
    const int kl1 = k_loc + 16;
    const int kl2 = k_loc + 32;
    const int kl3 = k_loc + 48;

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 64)
    {
        const int tlen = (k_end - tb < 64) ? (k_end - tb) : 64;
        #pragma unroll
        for (int it = 0; it < 2; ++it)
        {
            const int idx = it * 256 + tid;
            const int kl = idx >> 3;
            const int w4 = idx & 7;
            if (kl < tlen)
                sK[kl][w4 ^ (kl & 7)] = *reinterpret_cast<const uint4 *>(
                    p.pooled_keys_q8[tb + kl].codes + w4 * 16);
        }
        if (tid < tlen)
        {
            const uint2 km = *reinterpret_cast<const uint2 *>(&p.pooled_keys_q8[tb + tid].scale);
            const float ks = __uint_as_float(km.x);
            const std::uint16_t kr16 = static_cast<std::uint16_t>(km.y & 0xffffu);
            const std::uint16_t kp16 = static_cast<std::uint16_t>(km.y >> 16);
            const std::uint32_t bad = (kr16 >= 0x7c00u || kp16 >= 0x7c00u || !isfinite(ks)) ? 1u : 0u;
            sKm[tid] = make_float4(ks, qsaDecodeFP16(kr16), qsaDecodeFP16(kp16), __uint_as_float(bad));
        }
        __syncthreads();

        std::int32_t a0[4] = {0, 0, 0, 0};
        std::int32_t a1[4] = {0, 0, 0, 0};
        std::int32_t a2[4] = {0, 0, 0, 0};
        std::int32_t a3[4] = {0, 0, 0, 0};
        #pragma unroll 1
        for (int w4 = 0; w4 < 8; ++w4)
        {
            const int ws = w4 ^ sw;
            const uint4 kv0 = sK[kl0][ws];
            const uint4 kv1 = sK[kl1][ws];
            const uint4 kv2 = sK[kl2][ws];
            const uint4 kv3 = sK[kl3][ws];
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const uint4 q = sQ[r_loc][h][w4];
                a0[h] = rocm_integer_contract::signedDot4(q.w, kv0.w,
                        rocm_integer_contract::signedDot4(q.z, kv0.z,
                        rocm_integer_contract::signedDot4(q.y, kv0.y,
                        rocm_integer_contract::signedDot4(q.x, kv0.x, a0[h]))));
                a1[h] = rocm_integer_contract::signedDot4(q.w, kv1.w,
                        rocm_integer_contract::signedDot4(q.z, kv1.z,
                        rocm_integer_contract::signedDot4(q.y, kv1.y,
                        rocm_integer_contract::signedDot4(q.x, kv1.x, a1[h]))));
                a2[h] = rocm_integer_contract::signedDot4(q.w, kv2.w,
                        rocm_integer_contract::signedDot4(q.z, kv2.z,
                        rocm_integer_contract::signedDot4(q.y, kv2.y,
                        rocm_integer_contract::signedDot4(q.x, kv2.x, a2[h]))));
                a3[h] = rocm_integer_contract::signedDot4(q.w, kv3.w,
                        rocm_integer_contract::signedDot4(q.z, kv3.z,
                        rocm_integer_contract::signedDot4(q.y, kv3.y,
                        rocm_integer_contract::signedDot4(q.x, kv3.x, a3[h]))));
            }
        }
        if (row_blocks > 0)
        {
            const Q8RowMetaBF16LDS &lm = sMeta[r_loc];
            const float qs0 = lm.qs[0], qs1 = lm.qs[1], qs2 = lm.qs[2], qs3 = lm.qs[3];
            const float l2_0 = lm.l2[0], l2_1 = lm.l2[1], l2_2 = lm.l2[2], l2_3 = lm.l2[3];
            const float eq_0 = lm.eq[0], eq_1 = lm.eq[1], eq_2 = lm.eq[2], eq_3 = lm.eq[3];
            const float eps_q = lm.eps_q;
            const bool bad_row = (lm.flags != 0u);
            auto *dst = packed_out + std::size_t(row) * p.block_capacity + tb;
            if (tlen == 64 && tb + 64 <= row_blocks)
            {
                dst[kl0] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                               eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl0], a0[0], a0[1], a0[2], a0[3]);
                dst[kl1] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                               eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl1], a1[0], a1[1], a1[2], a1[3]);
                dst[kl2] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                               eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl2], a2[0], a2[1], a2[2], a2[3]);
                dst[kl3] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                               eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl3], a3[0], a3[1], a3[2], a3[3]);
            }
            else
            {
                if (kl0 < tlen && (tb + kl0) < row_blocks)
                    dst[kl0] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl0], a0[0], a0[1], a0[2], a0[3]);
                if (kl1 < tlen && (tb + kl1) < row_blocks)
                    dst[kl1] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl1], a1[0], a1[1], a1[2], a1[3]);
                if (kl2 < tlen && (tb + kl2) < row_blocks)
                    dst[kl2] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl2], a2[0], a2[1], a2[2], a2[3]);
                if (kl3 < tlen && (tb + kl3) < row_blocks)
                    dst[kl3] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl3], a3[0], a3[1], a3[2], a3[3]);
            }
        }
        __syncthreads();
    }
}

/**
 * @brief Grouped 16x16 1x1 `sdot4` screener (0 shuffles, V=39 -> 4+ CTAs/CU on gfx906).
 * @details Ideal for M = 2..32 grouped verifier and medium-M decode.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void screenPoolsQ8Tiled16x16(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = int(blockIdx.x) * 16;
    if (row_base >= r.live_rows)
        return;
    const int max_row = (row_base + 15 < r.live_rows - 1) ? (row_base + 15) : (r.live_rows - 1);
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.y) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ uint2 sQ[16][4][16]; // 8,192 B
    __shared__ uint2 sK[16 * 17];    // 2,176 B -> 10,368 B (4+ CTAs/CU)

    const int tid = int(threadIdx.x);
    for (int i = tid; i < 16 * 4 * 16; i += 256)
    {
        const int rl = i >> 6;
        const int h = (i >> 4) & 3;
        const int w2 = i & 15;
        const int row = row_base + rl;
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        sQ[rl][h][w2] = (rb > QwenSparseBlocks)
            ? *reinterpret_cast<const uint2 *>(&p.query_q8_meta[row].q_packed[h][w2 * 2])
            : make_uint2(0u, 0u);
    }
    __syncthreads();

    const int r0_loc = tid >> 4;
    const int k0_loc = tid & 15;
    const int row = row_base + r0_loc;
    const int raw_b = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
    const int row_blocks = (raw_b > QwenSparseBlocks) ? raw_b : 0;
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);

    for (int tb = k_start; tb < k_end; tb += 16)
    {
        const int tlen = (k_end - tb < 16) ? (k_end - tb) : 16;
        const auto *src = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        const int v = tlen * 17;
        sK[tid] = (tid < v) ? src[tid] : make_uint2(0u, 0u);
        if (tid < 16)
            sK[256 + tid] = (256 + tid < v) ? src[256 + tid] : make_uint2(0u, 0u);
        __syncthreads();

        const int blk = tb + k0_loc;
        if (row_blocks > 0 && k0_loc < tlen && blk < row_blocks)
        {
            const uint2 *kp = sK + k0_loc * 17;
            std::int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            #pragma unroll 4
            for (int w2 = 0; w2 < 16; ++w2)
            {
                const uint2 kv = kp[w2];
                const uint2 q0 = sQ[r0_loc][0][w2], q1 = sQ[r0_loc][1][w2];
                const uint2 q2 = sQ[r0_loc][2][w2], q3 = sQ[r0_loc][3][w2];
                d0 = rocm_integer_contract::signedDot4(q0.y, kv.y, rocm_integer_contract::signedDot4(q0.x, kv.x, d0));
                d1 = rocm_integer_contract::signedDot4(q1.y, kv.y, rocm_integer_contract::signedDot4(q1.x, kv.x, d1));
                d2 = rocm_integer_contract::signedDot4(q2.y, kv.y, rocm_integer_contract::signedDot4(q2.x, kv.x, d2));
                d3 = rocm_integer_contract::signedDot4(q3.y, kv.y, rocm_integer_contract::signedDot4(q3.x, kv.x, d3));
            }
            const uint2 km = kp[16];
            packed_out[std::size_t(row) * p.block_capacity + blk] = q8PackJointReLU(
                p.query_q8_meta[row], __uint_as_float(km.x),
                static_cast<std::uint16_t>(km.y & 0xffffu), static_cast<std::uint16_t>(km.y >> 16),
                d0, d1, d2, d3);
        }
        __syncthreads();
    }
}

/**
 * @brief Single-row `sdot4` screener (1 thread/pool, 0 shuffles, 512 B LDS, 14.5 us at 64K M=1).
 * @details Used for `M = 1` decode and Track 31B `terminal_row_only` prefill.
 */
__global__ __launch_bounds__(256, 4) void screenPoolsQ8SingleRow256(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : 0;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;

    __shared__ uint2 sQ[4][16]; // 512 B
    const int tid = int(threadIdx.x);
    if (tid < 64)
    {
        const int h = tid >> 4;
        const int w2 = tid & 15;
        sQ[h][w2] = *reinterpret_cast<const uint2 *>(&p.query_q8_meta[row].q_packed[h][w2 * 2]);
    }
    __syncthreads();

    const int blk = int(blockIdx.x) * 256 + tid;
    if (blk >= blocks)
        return;

    const auto *kp = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + blk);
    std::int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    #pragma unroll 4
    for (int w2 = 0; w2 < 16; ++w2)
    {
        const uint2 kv = kp[w2];
        const uint2 q0 = sQ[0][w2], q1 = sQ[1][w2], q2 = sQ[2][w2], q3 = sQ[3][w2];
        d0 = rocm_integer_contract::signedDot4(q0.y, kv.y, rocm_integer_contract::signedDot4(q0.x, kv.x, d0));
        d1 = rocm_integer_contract::signedDot4(q1.y, kv.y, rocm_integer_contract::signedDot4(q1.x, kv.x, d1));
        d2 = rocm_integer_contract::signedDot4(q2.y, kv.y, rocm_integer_contract::signedDot4(q2.x, kv.x, d2));
        d3 = rocm_integer_contract::signedDot4(q3.y, kv.y, rocm_integer_contract::signedDot4(q3.x, kv.x, d3));
    }
    const uint2 km = kp[16];
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
    packed_out[std::size_t(row) * p.block_capacity + blk] = q8PackJointReLU(
        p.query_q8_meta[row], __uint_as_float(km.x),
        static_cast<std::uint16_t>(km.y & 0xffffu), static_cast<std::uint16_t>(km.y >> 16),
        d0, d1, d2, d3);
}

/** @brief Compact shared bank storage for exact top-512 refinement (~18.6 KiB -> fits 3 CTAs/CU on MI50). */
struct Q8RefineBankStorage final
{
    std::uint64_t bank[2][1024]; // 16,384 B
    std::int32_t ambig_blk[256]; //  1,024 B
    std::uint32_t hist[256];     //  1,024 B
    std::uint64_t wave_min[8];   //     64 B
    std::uint64_t wave_max[8];   //     64 B
    std::uint32_t wave_cnt[16];  //     64 B
    std::uint64_t prefix;
    int shift;
    int rank;
    int done;
    std::uint64_t obs_compactions;
    std::uint64_t obs_compacted_keys;
    std::uint64_t obs_radix_passes;
};

/** @brief 32-lane parallel suffix scan over a 512-bin histogram (`lo16 >> 6`) returning sound `t_L <= exact t_L`. */
__device__ __forceinline__ std::uint32_t q8FindHist512Cutoff(
    const std::uint32_t *hist512, int &shared_out)
{
    const int tid = int(threadIdx.x);
    if (tid < 32)
    {
        std::uint32_t c[16];
        std::uint32_t tot = 0u;
        #pragma unroll
        for (int i = 0; i < 16; ++i)
        {
            c[i] = hist512[tid * 16 + i];
            tot += c[i];
        }
        std::uint32_t suf = tot;
        #pragma unroll
        for (int d = 1; d <= 16; d <<= 1)
        {
            const auto o = __shfl_down(suf, d, 32);
            if (tid + d < 32)
                suf += o;
        }
        const auto parent_total = __shfl(suf, 0, 32);
        require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
        std::uint32_t gt = suf - tot;
        const bool owns = (gt < static_cast<std::uint32_t>(QwenSparseBlocks)) &&
                          (static_cast<std::uint32_t>(QwenSparseBlocks) <= suf);
        const auto owners = ballot(owns);
        require(__popc(owners) == 1);
        if (owns)
        {
            int sel = -1;
            #pragma unroll
            for (int i = 15; i >= 0; --i)
            {
                if (sel < 0)
                {
                    if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + c[i])
                        sel = i;
                    else
                        gt += c[i];
                }
            }
            require(sel >= 0);
            shared_out = (tid * 16 + sel) << 6;
        }
    }
    __syncthreads();
    return static_cast<std::uint32_t>(shared_out);
}

/** @brief Stable ascending-ID top-512 radix compaction of `s.bank[bank_act][0..bank_sz-1]`. */
__device__ __forceinline__ void q8CompactBank512(
    Q8RefineBankStorage &s, int &bank_sz, int &bank_act, std::uint64_t &min_key)
{
    if (bank_sz <= QwenSparseBlocks)
        return;
    const int tid = int(threadIdx.x);
    require(bank_sz <= 1024);
    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};
    const auto *src = s.bank[bank_act];
    auto *dst = s.bank[bank_act ^ 1];

    std::uint64_t mn = UINT64_MAX, mx = 0ULL;
    for (int i = tid; i < bank_sz; i += 256)
    {
        const auto v = src[i];
        mn = v < mn ? v : mn;
        mx = v > mx ? v : mx;
    }
    mn = reduceKeyWave(mn, true);
    mx = reduceKeyWave(mx, false);
    if (wave_lane == 0)
    {
        s.wave_min[wave_id] = mn;
        s.wave_max[wave_id] = mx;
    }
    __syncthreads();
    if (tid == 0)
    {
        mn = UINT64_MAX;
        mx = 0ULL;
        #pragma unroll
        for (int w = 0; w < kQsaWaves256; ++w)
        {
            mn = s.wave_min[w] < mn ? s.wave_min[w] : mn;
            mx = s.wave_max[w] > mx ? s.wave_max[w] : mx;
        }
        s.shift = bounded_selection::firstShift(mn, mx);
        s.prefix = (s.shift < 32)
            ? (mn & 0xffffffff00000000ULL)
            : (mx & bounded_selection::prefixMask(s.shift));
        s.rank = QwenSparseBlocks;
        s.done = (s.shift < 32) ? 1 : 0;
    }
    __syncthreads();

    while (!s.done)
    {
        s.hist[tid] = 0u;
        __syncthreads();
        const int sh = s.shift;
        const auto mask = bounded_selection::prefixMask(sh);
        const auto pref = s.prefix;
        for (int base = 0; base < bank_sz; base += 256)
        {
            const int idx = base + tid;
            const bool v = (idx < bank_sz) && ((src[idx] & mask) == pref);
            const std::uint32_t b = v ? static_cast<std::uint32_t>((src[idx] >> sh) & 255u) : 0u;
            const QsaWaveMask vm = qsaWaveBallot(v);
            if (vm != 0ULL)
            {
                const int first_lane = __ffsll(static_cast<unsigned long long>(vm)) - 1;
                const std::uint32_t b0 = __shfl(b, first_lane, kQsaWaveSize);
                if (qsaWaveBallot(v && (b == b0)) == vm)
                {
                    if (wave_lane == first_lane)
                        atomicAdd(&s.hist[b0], static_cast<std::uint32_t>(qsaWavePopc(vm)));
                }
                else if (v)
                {
                    atomicAdd(&s.hist[b], 1u);
                }
            }
        }
        __syncthreads();
        if (tid < 32)
        {
            std::uint32_t tot = 0u;
            for (int i = 0; i < 8; ++i)
                tot += s.hist[tid * 8 + i];
            std::uint32_t suf = tot;
            #pragma unroll
            for (int d = 1; d <= 16; d <<= 1)
            {
                const auto o = __shfl_down(suf, d, 32);
                if (tid + d < 32)
                    suf += o;
            }
            const auto parent_total = __shfl(suf, 0, 32);
            const std::uint32_t tr = static_cast<std::uint32_t>(s.rank);
            require(tr >= 1u && tr <= parent_total);
            std::uint32_t gt = suf - tot;
            const bool owns = (gt < tr) && (tr <= suf);
            const auto owners = ballot(owns);
            require(__popc(owners) == 1);
            if (owns)
            {
                int sel = -1;
                std::uint32_t res = 0u, pop = 0u;
                for (int i = 7; i >= 0; --i)
                {
                    const std::uint32_t cv = s.hist[tid * 8 + i];
                    if (sel < 0)
                    {
                        if (tr <= gt + cv) { sel = i; res = tr - gt; pop = cv; }
                        else gt += cv;
                    }
                }
                require(sel >= 0 && res >= 1u && res <= pop);
                ++s.obs_radix_passes;
                s.prefix |= (std::uint64_t(tid * 8 + sel) << sh);
                s.rank = static_cast<int>(res);
                s.done = (res == pop || sh == 32) ? 1 : 0;
                if (!s.done)
                    s.shift = sh - 8;
            }
        }
        __syncthreads();
    }

    const std::uint64_t piv = s.prefix;
    const int rank = s.rank;
    int written = 0, eq_seen = 0;
    mn = UINT64_MAX;
    for (int base = 0; base < bank_sz; base += 256)
    {
        const int idx = base + tid;
        const bool v = idx < bank_sz;
        const std::uint64_t val = v ? src[idx] : 0ULL;
        const std::uint64_t sc = val & 0xffffffff00000000ULL;
        const bool gt = v && (sc > piv);
        const bool eq = v && (sc == piv);
        const QsaWaveMask gm = qsaWaveBallot(gt);
        const QsaWaveMask em = qsaWaveBallot(eq);
        std::uint32_t *cnt = s.hist + (((base >> 8) & 1) * (2 * kQsaWaves256));
        if (wave_lane == 0)
        {
            cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(gm));
            cnt[kQsaWaves256 + wave_id] = static_cast<std::uint32_t>(qsaWavePopc(em));
        }
        __syncthreads();
        int eq_p = 0, eq_bw = 0, kept_bw = 0, ck = 0;
        #pragma unroll
        for (int w = 0; w < kQsaWaves256; ++w)
        {
            const int wg = static_cast<int>(cnt[w]);
            const int we = static_cast<int>(cnt[kQsaWaves256 + w]);
            const int r = rank - (eq_seen + eq_p);
            const int wek = r > 0 ? (we < r ? we : r) : 0;
            if (w < wave_id) { kept_bw += wg + wek; eq_bw += we; }
            ck += wg + wek;
            eq_p += we;
        }
        const int giw = qsaWavePopc(gm & prior_wave);
        const int eiw = qsaWavePopc(em & prior_wave);
        const int riw = rank - (eq_seen + eq_bw);
        const int ekiw = riw > 0 ? (eiw < riw ? eiw : riw) : 0;
        if (gt || (eq && eq_seen + eq_bw + eiw < rank))
        {
            const int d_idx = written + kept_bw + giw + ekiw;
            require(d_idx < QwenSparseBlocks);
            dst[d_idx] = val;
            mn = val < mn ? val : mn;
        }
        written += ck;
        eq_seen += eq_p;
    }
    mn = reduceKeyWave(mn, true);
    if (wave_lane == 0)
        s.wave_min[wave_id] = mn;
    __syncthreads();
    mn = UINT64_MAX;
    #pragma unroll
    for (int w = 0; w < kQsaWaves256; ++w)
        mn = s.wave_min[w] < mn ? s.wave_min[w] : mn;
    require(written == QwenSparseBlocks && mn >= min_key);
    if (tid == 0)
    {
        ++s.obs_compactions;
        s.obs_compacted_keys += static_cast<std::uint64_t>(bank_sz);
    }
    min_key = mn;
    bank_sz = QwenSparseBlocks;
    bank_act ^= 1;
    __syncthreads();
}

/** @brief Exact FP32 `4+5+4+1` refinement of `s.ambig_blk[0..n_buf-1]` with stable ascending append. */
__device__ __forceinline__ void q8FlushRefineBuffer(
    const QwenSparseIndexer &p, Q8RefineBankStorage &s, const float *sQ,
    int &n_buf, int &bank_sz, int &bank_act, std::uint64_t &min_key)
{
    const int tid = int(threadIdx.x);
    const int sg = tid >> 5;
    const int lane32 = tid & 31;
    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};

    // Note: bounded_selection::key bitwise-inverts originalId (< 2^28), so min_key == 0ULL iff no compaction yet.
    std::uint64_t *dbuf = (min_key == 0ULL)
        ? (s.bank[bank_act] + bank_sz)
        : s.bank[bank_act ^ 1];
    for (int i = sg; i < n_buf; i += 8)
    {
        const int b = s.ambig_blk[i];
        const float *kp = p.pooled_keys + std::size_t(b) * 128 + lane32;
        const float k0 = kp[0], k1 = kp[32], k2 = kp[64], k3 = kp[96];
        const float *q0 = sQ + lane32;
        const float v0 = reduce32ExactLane0(fmaf(q0[96], k3, fmaf(q0[64], k2, fmaf(q0[32], k1, fmaf(q0[0], k0, 0.0f)))));
        const float *q1 = sQ + 128 + lane32;
        const float v1 = reduce32ExactLane0(fmaf(q1[96], k3, fmaf(q1[64], k2, fmaf(q1[32], k1, fmaf(q1[0], k0, 0.0f)))));
        const float *q2 = sQ + 256 + lane32;
        const float v2 = reduce32ExactLane0(fmaf(q2[96], k3, fmaf(q2[64], k2, fmaf(q2[32], k1, fmaf(q2[0], k0, 0.0f)))));
        const float *q3 = sQ + 384 + lane32;
        const float v3 = reduce32ExactLane0(fmaf(q3[96], k3, fmaf(q3[64], k2, fmaf(q3[32], k1, fmaf(q3[0], k0, 0.0f)))));
        if (lane32 == 0)
        {
            float score = 0.0f;
            score += fmaxf(0.0f, v0);
            score += fmaxf(0.0f, v1);
            score += fmaxf(0.0f, v2);
            score += fmaxf(0.0f, v3);
            score *= kQsaInvSqrt128;
            require(isfinite(score));
            dbuf[i] = bounded_selection::key(detail::floatBits(score), static_cast<std::uint32_t>(b));
        }
    }
    __syncthreads();

    if (min_key == 0ULL)
    {
        bank_sz += n_buf;
    }
    else
    {
        const bool ok = tid < n_buf;
        const std::uint64_t val = ok ? dbuf[tid] : 0ULL;
        const bool keep = ok && (val > min_key);
        const QsaWaveMask km = qsaWaveBallot(keep);
        if (wave_lane == 0)
            s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(km));
        __syncthreads();
        int kb = qsaWavePopc(km & prior_wave), kt = 0;
        #pragma unroll
        for (int w = 0; w < kQsaWaves256; ++w)
        {
            const int wc = static_cast<int>(s.wave_cnt[w]);
            if (w < wave_id) kb += wc;
            kt += wc;
        }
        if (keep)
        {
            const int dst_idx = bank_sz + kb;
            require(dst_idx < 1024);
            s.bank[bank_act][dst_idx] = val;
        }
        bank_sz += kt;
        __syncthreads();
    }
    n_buf = 0;
    if (bank_sz > 768)
        q8CompactBank512(s, bank_sz, bank_act, min_key);
}

// ============================================================================
// Multi-CTA (P-way parallel per row) path for M <= 16 and terminal_row_only
// ============================================================================

/** @brief Stage M1: P CTAs/row accumulate a 512-bin (`lo16 >> 6`) histogram into `p.selected[row, 0..511]`. */
__global__ __launch_bounds__(256, 4) void histLo9MultiCTAKernel(
    QwenSparseIndexer p, int P, int slice_cap)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.y);
    if (row < 0 || row >= r.live_rows)
        return;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;

    const int part = int(blockIdx.x);
    const int beg = part * slice_cap;
    if (beg >= blocks)
        return;
    const int end = (part == P - 1) ? blocks : ((beg + slice_cap < blocks) ? (beg + slice_cap) : blocks);

    __shared__ std::uint32_t sH[512];
    const int tid = int(threadIdx.x);
    const int wave_lane = tid % kQsaWaveSize;
    sH[tid] = 0u;
    sH[tid + 256] = 0u;
    __syncthreads();

    const auto *pk = reinterpret_cast<const std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);
    std::uint32_t z0 = 0u;
    for (int blk = beg + tid; blk < end; blk += 256)
    {
        const std::uint32_t bin = (pk[blk] & 0x7fffu) >> 6;
        if (bin == 0u)
            ++z0;
        else
            atomicAdd(&sH[bin], 1u);
    }
    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
        z0 += __shfl_xor(z0, off, kQsaWaveSize);
    if (wave_lane == 0 && z0 != 0u)
        atomicAdd(&sH[0], z0);
    __syncthreads();

    auto *gH = reinterpret_cast<std::uint32_t *>(p.selected + std::size_t(row) * QwenSparseSelected);
    if (sH[tid] != 0u)
        atomicAdd(&gH[tid], sH[tid]);
    if (sH[tid + 256] != 0u)
        atomicAdd(&gH[tid + 256], sH[tid + 256]);
}

/**
 * @brief Stage M2: P CTAs/row refine ONLY `hi16 >= t_L_9bit` in their disjoint slice of `p.scores`,
 * compact to `k_p <= 512` exact keys, and store them in place at `pk + beg` (2 uint32s/key, 4B aligned).
 */
__global__ __launch_bounds__(256, 3) void refineSliceMultiCTAKernel(
    QwenSparseIndexer p, int P, int slice_cap)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.y);
    if (row < 0 || row >= r.live_rows)
        return;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;

    const int part = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int beg = part * slice_cap;
    std::int32_t *sel_row = p.selected + std::size_t(row) * QwenSparseSelected;
    if (beg >= blocks)
    {
        if (tid == 0)
            sel_row[512 + part] = 0;
        return;
    }
    const int end = (part == P - 1) ? blocks : ((beg + slice_cap < blocks) ? (beg + slice_cap) : blocks);

    __shared__ Q8RefineBankStorage s;
    __shared__ float sQ[512];
    const float *qb = p.prepared_query + std::size_t(row) * 512;
    sQ[tid] = qb[tid];
    sQ[tid + 256] = qb[tid + 256];
    if (tid == 0)
    {
        s.obs_compactions = 0ULL;
        s.obs_compacted_keys = 0ULL;
        s.obs_radix_passes = 0ULL;
    }
    const auto *gH = reinterpret_cast<const std::uint32_t *>(sel_row);
    const std::uint32_t t_L = q8FindHist512Cutoff(gH, s.shift);

    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};
    auto *pk = reinterpret_cast<std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);

    int bank_sz = 0, bank_act = 0, n_buf = 0;
    std::uint64_t min_key = 0ULL;
    for (int base = beg; base < end; base += 256)
    {
        const int blk = base + tid;
        const bool v = blk < end;
        const bool pass = v && ((pk[blk] >> 16) >= t_L);
        const QsaWaveMask pm = qsaWaveBallot(pass);
        if (wave_lane == 0)
            s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(pm));
        __syncthreads();
        int before = qsaWavePopc(pm & prior_wave), total = 0;
        #pragma unroll
        for (int w = 0; w < kQsaWaves256; ++w)
        {
            const int wc = static_cast<int>(s.wave_cnt[w]);
            if (w < wave_id) before += wc;
            total += wc;
        }
        if (total > 0)
        {
            if (n_buf + total > 256)
                q8FlushRefineBuffer(p, s, sQ, n_buf, bank_sz, bank_act, min_key);
            if (pass)
                s.ambig_blk[n_buf + before] = blk;
            n_buf += total;
        }
        __syncthreads();
    }
    if (n_buf > 0)
        q8FlushRefineBuffer(p, s, sQ, n_buf, bank_sz, bank_act, min_key);
    if (bank_sz > QwenSparseBlocks)
        q8CompactBank512(s, bank_sz, bank_act, min_key);

    // Store <= 512 ascending keys in place into our disjoint slice (2 uint32s/key -> 4B aligned safe).
    // Note: beg..beg+slice_cap has >= 1024 uint32s >= 2*512 uint32s, so zero overlap with neighbor slices!
    std::uint32_t *dst32 = pk + beg;
    const auto *src64 = s.bank[bank_act];
    for (int i = tid; i < bank_sz; i += 256)
    {
        const std::uint64_t val = src64[i];
        dst32[2 * i + 0] = static_cast<std::uint32_t>(val & 0xffffffffULL);
        dst32[2 * i + 1] = static_cast<std::uint32_t>(val >> 32);
    }
    if (tid == 0)
        sel_row[512 + part] = bank_sz;
}

/** @brief Stage M3: 1 CTA/row merges `P` disjoint ascending refined key slices -> final `p.selected`. */
__global__ __launch_bounds__(256, 3) void mergeSlicesMultiCTAKernel(
    QwenSparseIndexer p, int P, int slice_cap)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    require(P >= 1 && P <= 16);
    const int tid = int(threadIdx.x);
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    if (row < 0 || row >= p.row_capacity)
        return;
    if (row >= r.live_rows)
    {
        if (tid == 0)
        {
            p.selected_count[row] = 0;
            if (p.selection_observations)
                p.selection_observations[row] = {0, 0, 0, 0};
        }
        return;
    }
    const int visible = r.prefix_tokens + row + 1;
    const int blocks = visible / 4;
    std::int32_t *output = p.selected + std::size_t(row) * QwenSparseSelected;
    if (blocks <= QwenSparseBlocks)
    {
        for (int token = tid; token < visible; token += 256)
            output[token] = token;
        if (tid == 0)
        {
            p.selected_count[row] = visible;
            if (p.selection_observations)
                p.selection_observations[row] = {0, 0, 0, 0};
        }
        return;
    }

    __shared__ Q8RefineBankStorage s;
    __shared__ int sOff[17];
    if (tid == 0)
    {
        int acc = 0;
        for (int part = 0; part < P; ++part)
        {
            sOff[part] = acc;
            acc += output[512 + part];
        }
        for (int part = P; part <= 16; ++part)
            sOff[part] = acc;
        s.obs_compactions = 0ULL;
        s.obs_compacted_keys = 0ULL;
        s.obs_radix_passes = 0ULL;
    }
    __syncthreads();

    const int N = sOff[P];
    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};
    const auto *pk = reinterpret_cast<const std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);

    int bank_sz = 0, bank_act = 0;
    std::uint64_t min_key = 0ULL;
    for (int base = 0; base < N; base += 256)
    {
        const int g = base + tid;
        const bool v = g < N;
        std::uint64_t val = 0ULL;
        if (v)
        {
            int part = 0;
            if (g >= sOff[part + 8]) part += 8;
            if (g >= sOff[part + 4]) part += 4;
            if (g >= sOff[part + 2]) part += 2;
            if (g >= sOff[part + 1]) part += 1;
            const int loc = g - sOff[part];
            const std::uint32_t *src32 = pk + part * slice_cap;
            val = static_cast<std::uint64_t>(src32[2 * loc + 0])
                | (static_cast<std::uint64_t>(src32[2 * loc + 1]) << 32);
        }
        if (min_key == 0ULL)
        {
            if (v)
                s.bank[bank_act][bank_sz + tid] = val;
            bank_sz += (N - base < 256) ? (N - base) : 256;
            if (bank_sz > 768)
            {
                __syncthreads();
                q8CompactBank512(s, bank_sz, bank_act, min_key);
            }
        }
        else
        {
            const bool keep = v && (val > min_key);
            const QsaWaveMask km = qsaWaveBallot(keep);
            if (wave_lane == 0)
                s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(km));
            __syncthreads();
            int kb = qsaWavePopc(km & prior_wave), kt = 0;
            #pragma unroll
            for (int w = 0; w < kQsaWaves256; ++w)
            {
                const int wc = static_cast<int>(s.wave_cnt[w]);
                if (w < wave_id) kb += wc;
                kt += wc;
            }
            if (keep)
            {
                const int dst_idx = bank_sz + kb;
                require(dst_idx < 1024);
                s.bank[bank_act][dst_idx] = val;
            }
            bank_sz += kt;
            __syncthreads();
            if (bank_sz > 768)
                q8CompactBank512(s, bank_sz, bank_act, min_key);
        }
    }
    __syncthreads();
    require(bank_sz >= QwenSparseBlocks);
    if (bank_sz > QwenSparseBlocks)
        q8CompactBank512(s, bank_sz, bank_act, min_key);

    const auto *fb = s.bank[bank_act];
    for (int i = tid; i < QwenSparseBlocks; i += 256)
    {
        const int blk = bounded_selection::originalId(fb[i]);
        #pragma unroll
        for (int member = 0; member < 4; ++member)
            output[i * 4 + member] = blk * 4 + member;
    }
    if (tid < visible % 4)
        output[2048 + tid] = blocks * 4 + tid;
    if (tid == 0)
    {
        p.selected_count[row] = 2048 + visible % 4;
        if (p.selection_observations)
            p.selection_observations[row] = {
                static_cast<std::uint64_t>(blocks),
                s.obs_compactions,
                s.obs_compacted_keys,
                s.obs_radix_passes};
    }
}

// ============================================================================
// Single-CTA per row path for prefill M > 16 (already saturates all 60 CUs)
// ============================================================================

inline constexpr int kQsaBf16HistBase = 0x3b80; ///< BF16 lower bin anchor (`~0.0039`); spans `[0x3b80..0x437e]` (`~254.0`) at 1.56%/bin.

/** @brief Monotonic 1024-bin mapping of non-negative 16-bit BF16 keys (`[0x0000..0x7f80] -> [0..1023]`). */
__device__ __forceinline__ std::uint32_t q8Bf16ToBin1024(std::uint32_t v) noexcept
{
    const int d = static_cast<int>(v) - kQsaBf16HistBase;
    if (d <= 0)
        return 0u;
    const std::uint32_t b = static_cast<std::uint32_t>(d) >> 1;
    return (b > 1023u) ? 1023u : b;
}

/**
 * @brief Parallel suffix scan over a 1024-bin BF16 histogram returning exact sound lower (`t_L`) or upper (`t_H`) bound.
 * @details Wave64/Wave32 safe; reads `hist1024` directly from LDS without an array spill to preserve `0 B` spills.
 */
__device__ __forceinline__ std::uint32_t q8FindHistBF16_1024(
    const std::uint32_t *hist1024, int &shared_out, bool upper_edge)
{
    const int tid = int(threadIdx.x);
    if constexpr (kQsaWaveSize >= 64)
    {
        if (tid < 64)
        {
            std::uint32_t tot = 0u;
            for (int i = 0; i < 16; ++i)
                tot += hist1024[tid * 16 + i];
            std::uint32_t suf = tot;
            #pragma unroll
            for (int d = 1; d <= 32; d <<= 1)
            {
                const auto o = __shfl_down(suf, d, 64);
                if (tid + d < 64)
                    suf += o;
            }
            const auto parent_total = __shfl(suf, 0, 64);
            require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
            std::uint32_t gt = suf - tot;
            if (gt < static_cast<std::uint32_t>(QwenSparseBlocks) &&
                static_cast<std::uint32_t>(QwenSparseBlocks) <= suf)
            {
                int sel = -1;
                for (int i = 15; i >= 0; --i)
                {
                    const std::uint32_t cv = hist1024[tid * 16 + i];
                    if (sel < 0)
                    {
                        if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + cv)
                            sel = i;
                        else
                            gt += cv;
                    }
                }
                require(sel >= 0);
                const int bin = tid * 16 + sel;
                shared_out = upper_edge
                    ? ((bin >= 1023) ? 0x7f80 : (kQsaBf16HistBase + (bin << 1) + 1))
                    : ((bin <= 0) ? 0x0000 : (kQsaBf16HistBase + (bin << 1)));
            }
        }
    }
    else
    {
        if (tid < 32)
        {
            std::uint32_t tot = 0u;
            for (int i = 0; i < 32; ++i)
                tot += hist1024[tid * 32 + i];
            std::uint32_t suf = tot;
            #pragma unroll
            for (int d = 1; d <= 16; d <<= 1)
            {
                const auto o = __shfl_down(suf, d, 32);
                if (tid + d < 32)
                    suf += o;
            }
            const auto parent_total = __shfl(suf, 0, 32);
            require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
            std::uint32_t gt = suf - tot;
            if (gt < static_cast<std::uint32_t>(QwenSparseBlocks) &&
                static_cast<std::uint32_t>(QwenSparseBlocks) <= suf)
            {
                int sel = -1;
                for (int i = 31; i >= 0; --i)
                {
                    const std::uint32_t cv = hist1024[tid * 32 + i];
                    if (sel < 0)
                    {
                        if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + cv)
                            sel = i;
                        else
                            gt += cv;
                    }
                }
                require(sel >= 0);
                const int bin = tid * 32 + sel;
                shared_out = upper_edge
                    ? ((bin >= 1023) ? 0x7f80 : (kQsaBf16HistBase + (bin << 1) + 1))
                    : ((bin <= 0) ? 0x0000 : (kQsaBf16HistBase + (bin << 1)));
            }
        }
    }
    __syncthreads();
    return static_cast<std::uint32_t>(shared_out);
}

/**
 * @brief Fused 1-CTA/row 10-bit dual BF16 histogram + `DefIn` skip + 16-lane zero-`ds_bpermute` DPP
 * exact FP32 `4+5+4+1` refinement (0 B spills on gfx906 & gfx1100, strictly bit-exact `memcmp == 0`).
 * @details
 * - Overlays dual 2-bank privatized 1024-bin `(lo16, hi16)` histograms onto `s.bank[0]` + `s.bank[1]`
 *   (zero extra LDS) with rotated `uint4` scan to break MI50 64 KiB channel aliasing.
 * - Sound `t_H` (`#{q : hi16(q) > t_H} <= 511`) lets `DefIn` pools (`lo16 > t_H`) emit synthetic
 *   `key(0x7f800000u, blk)` skipping FP32 key loads & dot products while mathematically guaranteeing
 *   `min_key` at rank 512 is always a real finite score.
 * - Tightens `dyn_tL` monotonically via 1-op `min_key >> 48` on every compaction.
 * - Computes exact `4+5+4+1` dots with 16 lanes/pool (`a[l] + a[l+16]` in regs + `reduce16ExactLane0`
 *   DPP `row_shl:8/4/2/1`, zero `ds_bpermute`/`ds_swizzle`, 16 pools/iter, exact 64 B cache-line loads).
 * - Unifies flush & compaction into a single loop site to hold `0 B` spills on gfx906 & gfx1100.
 */
__global__ __launch_bounds__(256, 3) void refineAndSelectSingleCTAKernel(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    const int tid = int(threadIdx.x);
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    if (row < 0 || row >= p.row_capacity)
        return;
    if (row >= r.live_rows)
    {
        if (tid == 0)
        {
            p.selected_count[row] = 0;
            if (p.selection_observations)
                p.selection_observations[row] = {0, 0, 0, 0};
        }
        return;
    }
    const int visible = r.prefix_tokens + row + 1;
    const int blocks = visible / 4;
    std::int32_t *output = p.selected + std::size_t(row) * QwenSparseSelected;
    if (blocks <= QwenSparseBlocks)
    {
        for (int token = tid; token < visible; token += 256)
            output[token] = token;
        if (tid == 0)
        {
            p.selected_count[row] = visible;
            if (p.selection_observations)
                p.selection_observations[row] = {0, 0, 0, 0};
        }
        return;
    }

    __shared__ Q8RefineBankStorage s;
    __shared__ float sQ[512];
    const float *qb = p.prepared_query + std::size_t(row) * 512;
    sQ[tid] = qb[tid];
    sQ[tid + 256] = qb[tid + 256];

    auto *sHLo = reinterpret_cast<std::uint32_t *>(s.bank[0]);
    auto *sHHi = reinterpret_cast<std::uint32_t *>(s.bank[1]);
    for (int i = tid; i < 2048; i += 256)
    {
        sHLo[i] = 0u;
        sHHi[i] = 0u;
    }
    if (tid == 0)
    {
        s.obs_compactions = 0ULL;
        s.obs_compacted_keys = 0ULL;
        s.obs_radix_passes = 0ULL;
    }
    __syncthreads();

    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};
    const auto *pk = reinterpret_cast<const std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);

    std::uint32_t *wLo = sHLo + (wave_id & 1) * 1024;
    std::uint32_t *wHi = sHHi + (wave_id & 1) * 1024;
    std::uint32_t zlo = 0u;
    std::uint32_t zhi = 0u;
    const int ve = blocks & ~3;
    const int n4 = ve >> 2;
    const int rot4 = (n4 > 0) ? ((row * 37) % n4) : 0;
    const auto *pk4 = reinterpret_cast<const uint4 *>(pk);
    for (int v = tid; v < n4; v += 256)
    {
        const int idx = (v + rot4 < n4) ? (v + rot4) : (v + rot4 - n4);
        const uint4 wv = pk4[idx];
        const std::uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::uint32_t blo = q8Bf16ToBin1024(ws[j] & 0xffffu);
            const std::uint32_t bhi = q8Bf16ToBin1024(ws[j] >> 16);
            if (blo == 0u) ++zlo; else atomicAdd(&wLo[blo], 1u);
            if (bhi == 0u) ++zhi; else atomicAdd(&wHi[bhi], 1u);
        }
    }
    for (int blk = ve + tid; blk < blocks; blk += 256)
    {
        const std::uint32_t w = pk[blk];
        const std::uint32_t blo = q8Bf16ToBin1024(w & 0xffffu);
        const std::uint32_t bhi = q8Bf16ToBin1024(w >> 16);
        if (blo == 0u) ++zlo; else atomicAdd(&wLo[blo], 1u);
        if (bhi == 0u) ++zhi; else atomicAdd(&wHi[bhi], 1u);
    }
    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
    {
        zlo += __shfl_xor(zlo, off, kQsaWaveSize);
        zhi += __shfl_xor(zhi, off, kQsaWaveSize);
    }
    if (wave_lane == 0)
    {
        if (zlo != 0u) atomicAdd(&wLo[0], zlo);
        if (zhi != 0u) atomicAdd(&wHi[0], zhi);
    }
    __syncthreads();
    for (int i = tid; i < 1024; i += 256)
    {
        sHLo[i] += sHLo[1024 + i];
        sHHi[i] += sHHi[1024 + i];
    }
    __syncthreads();

    const std::uint32_t t_L = q8FindHistBF16_1024(sHLo, s.shift, false);
    const std::uint32_t t_H = q8FindHistBF16_1024(sHHi, s.rank, true);

    std::uint32_t dyn_tL = t_L;
    int bank_sz = 0, bank_act = 0, n_buf = 0;
    std::uint64_t min_key = 0ULL;

    const int n_chunks = (blocks + 1023) >> 10;
    int c_idx = 0;
    int sub_j = -1;
    int cur_base = 0;
    bool need_flush = false;
    bool pending_emit = false;
    bool pend_pass = false;
    int pend_blk = 0;
    std::uint32_t pend_w = 0u;
    int pend_exc = 0, pend_tot = 0;

    #pragma unroll 1
    while (true)
    {
        if (need_flush)
        {
            if (n_buf > 0)
            {
                std::uint64_t *dbuf = (min_key == 0ULL) ? (s.bank[bank_act] + bank_sz) : s.bank[bank_act ^ 1];
                const int lane = tid & 15;
                const int sg = tid >> 4;
                const float *qA = sQ + lane;
                const float *qB = sQ + lane + 16;
                #pragma unroll 1
                for (int i = sg; i < n_buf; i += 16)
                {
                    const std::uint32_t tag = static_cast<std::uint32_t>(s.ambig_blk[i]);
                    const int b = static_cast<int>(tag & 0x7fffffffu);
                    if ((tag & 0x80000000u) != 0u)
                    {
                        if (lane == 0)
                            dbuf[i] = bounded_selection::key(0x7f800000u, static_cast<std::uint32_t>(b));
                        continue;
                    }
                    const float *kp = p.pooled_keys + std::size_t(b) * 128 + lane;
                    float a0, a1, a2, a3;
                    {
                        const float k0 = kp[0], k1 = kp[32], k2 = kp[64], k3 = kp[96];
                        a0 = fmaf(qA[96],  k3, fmaf(qA[64],  k2, fmaf(qA[32],  k1, fmaf(qA[0],   k0, 0.0f))));
                        a1 = fmaf(qA[224], k3, fmaf(qA[192], k2, fmaf(qA[160], k1, fmaf(qA[128], k0, 0.0f))));
                        a2 = fmaf(qA[352], k3, fmaf(qA[320], k2, fmaf(qA[288], k1, fmaf(qA[256], k0, 0.0f))));
                        a3 = fmaf(qA[480], k3, fmaf(qA[448], k2, fmaf(qA[416], k1, fmaf(qA[384], k0, 0.0f))));
                    }
                    {
                        const float k4 = kp[16], k5 = kp[48], k6 = kp[80], k7 = kp[112];
                        a0 += fmaf(qB[96],  k7, fmaf(qB[64],  k6, fmaf(qB[32],  k5, fmaf(qB[0],   k4, 0.0f))));
                        a1 += fmaf(qB[224], k7, fmaf(qB[192], k6, fmaf(qB[160], k5, fmaf(qB[128], k4, 0.0f))));
                        a2 += fmaf(qB[352], k7, fmaf(qB[320], k6, fmaf(qB[288], k5, fmaf(qB[256], k4, 0.0f))));
                        a3 += fmaf(qB[480], k7, fmaf(qB[448], k6, fmaf(qB[416], k5, fmaf(qB[384], k4, 0.0f))));
                    }
                    const float v0 = reduce16ExactLane0(a0);
                    const float v1 = reduce16ExactLane0(a1);
                    const float v2 = reduce16ExactLane0(a2);
                    const float v3 = reduce16ExactLane0(a3);
                    if (lane == 0)
                    {
                        float score = 0.0f;
                        score += fmaxf(0.0f, v0);
                        score += fmaxf(0.0f, v1);
                        score += fmaxf(0.0f, v2);
                        score += fmaxf(0.0f, v3);
                        score *= kQsaInvSqrt128;
                        require(isfinite(score));
                        dbuf[i] = bounded_selection::key(detail::floatBits(score), static_cast<std::uint32_t>(b));
                    }
                }
                __syncthreads();
                if (min_key == 0ULL)
                {
                    bank_sz += n_buf;
                }
                else
                {
                    const bool ok = tid < n_buf;
                    const std::uint64_t val = ok ? dbuf[tid] : 0ULL;
                    const bool keep = ok && (val > min_key);
                    const QsaWaveMask km = qsaWaveBallot(keep);
                    if (wave_lane == 0)
                        s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(km));
                    __syncthreads();
                    int kb = qsaWavePopc(km & prior_wave), kt = 0;
                    #pragma unroll
                    for (int w = 0; w < kQsaWaves256; ++w)
                    {
                        const int wc = static_cast<int>(s.wave_cnt[w]);
                        if (w < wave_id) kb += wc;
                        kt += wc;
                    }
                    if (keep)
                    {
                        const int dst_idx = bank_sz + kb;
                        require(dst_idx < 1024);
                        s.bank[bank_act][dst_idx] = val;
                    }
                    bank_sz += kt;
                    __syncthreads();
                }
                n_buf = 0;
            }
            const bool is_final = (c_idx >= n_chunks) && !pending_emit;
            if (bank_sz > (is_final ? QwenSparseBlocks : 768))
            {
                q8CompactBank512(s, bank_sz, bank_act, min_key);
                const std::uint32_t tg = static_cast<std::uint32_t>(min_key >> 48);
                if (tg > dyn_tL)
                    dyn_tL = tg;
            }
            need_flush = false;
            if (is_final)
                break;
            if (pending_emit)
            {
                if (pend_pass)
                    s.ambig_blk[n_buf + pend_exc] = static_cast<std::int32_t>(
                        static_cast<std::uint32_t>(pend_blk) | (((pend_w & 0xffffu) > t_H) ? 0x80000000u : 0u));
                n_buf += pend_tot;
                pending_emit = false;
                __syncthreads();
            }
            continue;
        }

        if (sub_j < 0)
        {
            if (c_idx >= n_chunks)
            {
                need_flush = true;
                continue;
            }
            cur_base = c_idx << 10;
            const int b0 = cur_base + tid;
            const int b1 = b0 + 256;
            const int b2 = b0 + 512;
            const int b3 = b0 + 768;
            const std::uint32_t w0 = (b0 < blocks) ? pk[b0] : 0u;
            const std::uint32_t w1 = (b1 < blocks) ? pk[b1] : 0u;
            const std::uint32_t w2 = (b2 < blocks) ? pk[b2] : 0u;
            const std::uint32_t w3 = (b3 < blocks) ? pk[b3] : 0u;
            const bool p0 = (b0 < blocks) && ((w0 >> 16) >= dyn_tL);
            const bool p1 = (b1 < blocks) && ((w1 >> 16) >= dyn_tL);
            const bool p2 = (b2 < blocks) && ((w2 >> 16) >= dyn_tL);
            const bool p3 = (b3 < blocks) && ((w3 >> 16) >= dyn_tL);
            const QsaWaveMask m0 = qsaWaveBallot(p0);
            const QsaWaveMask m1 = qsaWaveBallot(p1);
            const QsaWaveMask m2 = qsaWaveBallot(p2);
            const QsaWaveMask m3 = qsaWaveBallot(p3);
            if (wave_lane == 0)
            {
                s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(m0))
                                    | (static_cast<std::uint32_t>(qsaWavePopc(m1)) << 8)
                                    | (static_cast<std::uint32_t>(qsaWavePopc(m2)) << 16)
                                    | (static_cast<std::uint32_t>(qsaWavePopc(m3)) << 24);
            }
            __syncthreads();

            int e0 = qsaWavePopc(m0 & prior_wave), e1 = qsaWavePopc(m1 & prior_wave);
            int e2 = qsaWavePopc(m2 & prior_wave), e3 = qsaWavePopc(m3 & prior_wave);
            int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
            #pragma unroll
            for (int wv = 0; wv < kQsaWaves256; ++wv)
            {
                const std::uint32_t pkc = s.wave_cnt[wv];
                const int c0 = static_cast<int>(pkc & 255u);
                const int c1 = static_cast<int>((pkc >> 8) & 255u);
                const int c2 = static_cast<int>((pkc >> 16) & 255u);
                const int c3 = static_cast<int>(pkc >> 24);
                if (wv < wave_id) { e0 += c0; e1 += c1; e2 += c2; e3 += c3; }
                t0 += c0; t1 += c1; t2 += c2; t3 += c3;
            }
            const int tot1024 = t0 + t1 + t2 + t3;
            if (n_buf + tot1024 <= 256)
            {
                if (tot1024 > 0)
                {
                    if (p0) s.ambig_blk[n_buf + e0] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b0) | (((w0 & 0xffffu) > t_H) ? 0x80000000u : 0u));
                    if (p1) s.ambig_blk[n_buf + t0 + e1] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b1) | (((w1 & 0xffffu) > t_H) ? 0x80000000u : 0u));
                    if (p2) s.ambig_blk[n_buf + t0 + t1 + e2] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b2) | (((w2 & 0xffffu) > t_H) ? 0x80000000u : 0u));
                    if (p3) s.ambig_blk[n_buf + t0 + t1 + t2 + e3] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b3) | (((w3 & 0xffffu) > t_H) ? 0x80000000u : 0u));
                    n_buf += tot1024;
                }
                __syncthreads();
                ++c_idx;
            }
            else
            {
                __syncthreads();
                sub_j = 0;
            }
        }
        else
        {
            const int bj = cur_base + sub_j * 256 + tid;
            const std::uint32_t wj = (bj < blocks) ? pk[bj] : 0u;
            const bool pj = (bj < blocks) && ((wj >> 16) >= dyn_tL);
            const QsaWaveMask mj = qsaWaveBallot(pj);
            if (wave_lane == 0)
                s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(mj));
            __syncthreads();
            int ej = qsaWavePopc(mj & prior_wave), tj = 0;
            #pragma unroll
            for (int wv = 0; wv < kQsaWaves256; ++wv)
            {
                const int wc = static_cast<int>(s.wave_cnt[wv]);
                if (wv < wave_id) ej += wc;
                tj += wc;
            }
            if (tj > 0)
            {
                if (n_buf + tj > 256)
                {
                    pend_pass = pj;
                    pend_blk = bj;
                    pend_w = wj;
                    pend_exc = ej;
                    pend_tot = tj;
                    pending_emit = true;
                    need_flush = true;
                    if (++sub_j == 4) { sub_j = -1; ++c_idx; }
                    continue;
                }
                if (pj)
                    s.ambig_blk[n_buf + ej] = static_cast<std::int32_t>(
                        static_cast<std::uint32_t>(bj) | (((wj & 0xffffu) > t_H) ? 0x80000000u : 0u));
                n_buf += tj;
            }
            __syncthreads();
            if (++sub_j == 4) { sub_j = -1; ++c_idx; }
        }
    }

    require(bank_sz == QwenSparseBlocks);
    const auto *fb = s.bank[bank_act];
    for (int i = tid; i < QwenSparseBlocks; i += 256)
    {
        const int blk = bounded_selection::originalId(fb[i]);
        #pragma unroll
        for (int member = 0; member < 4; ++member)
            output[i * 4 + member] = blk * 4 + member;
    }
    if (tid < visible % 4)
        output[2048 + tid] = blocks * 4 + tid;
    if (tid == 0)
    {
        p.selected_count[row] = 2048 + visible % 4;
        if (p.selection_observations)
            p.selection_observations[row] = {
                static_cast<std::uint64_t>(blocks),
                s.obs_compactions,
                s.obs_compacted_keys,
                s.obs_radix_passes};
    }
}

} // namespace llaminar2::qwen4exp::rocm_sparse_detail
