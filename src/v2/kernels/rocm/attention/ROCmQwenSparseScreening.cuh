/**
 * @file ROCmQwenSparseScreening.cuh
 * @brief Phase 2A exact per-pool symmetric INT8 (`sdot4`) QSA indexer screening and refinement.
 *
 * Implements Track 50/53 formally verified exact interval screening with O(1) exact
 * Joint ReLU dual-cap bounds (zero inter-lane shuffles during scoring), 512-bin
 * 9-bit `lo16 >> 6` sound cutoff, and streaming exact FP32 `4+5+4+1` refinement on
 * surviving pools only (multi-CTA `P`-way parallel for `M <= 16` / `terminal_row_only`,
 * single-CTA 1024-pool-chunked for prefill `M > 16`).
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
 * @brief Prefill 32x32 2x2 tiled `sdot4` screener (0 shuffles, V<=62 -> 3 CTAs/CU on gfx906).
 * @details Grid is `(ceil(rows/32), ceil(blocks/KChunk))` so all row groups share `K_q8` in L2.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 3) void screenPoolsQ8Tiled32x32(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = int(blockIdx.x) * 32;
    if (row_base >= r.live_rows)
        return;
    const int max_row = (row_base + 31 < r.live_rows - 1) ? (row_base + 31) : (r.live_rows - 1);
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.y) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ uint2 sQ[32][4][16]; // 16,384 B
    __shared__ uint2 sK[32 * 17];    //  4,352 B -> 20,736 B (3 CTAs/CU on MI50)

    const int tid = int(threadIdx.x);
    for (int i = tid; i < 32 * 4 * 16; i += 256)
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

    const int r0_loc = (tid >> 4) * 2;
    const int k0_loc = tid & 15;
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);

    for (int tb = k_start; tb < k_end; tb += 32)
    {
        const int tlen = (k_end - tb < 32) ? (k_end - tb) : 32;
        const auto *src = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        const int v = tlen * 17;
        for (int i = tid; i < v; i += 256)
            sK[i] = src[i];
        __syncthreads();

        const uint2 *kp0 = sK + k0_loc * 17;
        const uint2 *kp1 = sK + (k0_loc + 16) * 17;
        std::int32_t a00=0,a01=0,a02=0,a03=0, b00=0,b01=0,b02=0,b03=0;
        std::int32_t a10=0,a11=0,a12=0,a13=0, b10=0,b11=0,b12=0,b13=0;
        #pragma unroll 1
        for (int w2 = 0; w2 < 16; ++w2)
        {
            const uint2 kv0 = kp0[w2];
            const uint2 kv1 = kp1[w2];
            const uint2 q00 = sQ[r0_loc][0][w2];
            a00 = rocm_integer_contract::signedDot4(q00.y, kv0.y, rocm_integer_contract::signedDot4(q00.x, kv0.x, a00));
            b00 = rocm_integer_contract::signedDot4(q00.y, kv1.y, rocm_integer_contract::signedDot4(q00.x, kv1.x, b00));
            const uint2 q01 = sQ[r0_loc][1][w2];
            a01 = rocm_integer_contract::signedDot4(q01.y, kv0.y, rocm_integer_contract::signedDot4(q01.x, kv0.x, a01));
            b01 = rocm_integer_contract::signedDot4(q01.y, kv1.y, rocm_integer_contract::signedDot4(q01.x, kv1.x, b01));
            const uint2 q02 = sQ[r0_loc][2][w2];
            a02 = rocm_integer_contract::signedDot4(q02.y, kv0.y, rocm_integer_contract::signedDot4(q02.x, kv0.x, a02));
            b02 = rocm_integer_contract::signedDot4(q02.y, kv1.y, rocm_integer_contract::signedDot4(q02.x, kv1.x, b02));
            const uint2 q03 = sQ[r0_loc][3][w2];
            a03 = rocm_integer_contract::signedDot4(q03.y, kv0.y, rocm_integer_contract::signedDot4(q03.x, kv0.x, a03));
            b03 = rocm_integer_contract::signedDot4(q03.y, kv1.y, rocm_integer_contract::signedDot4(q03.x, kv1.x, b03));

            const uint2 q10 = sQ[r0_loc + 1][0][w2];
            a10 = rocm_integer_contract::signedDot4(q10.y, kv0.y, rocm_integer_contract::signedDot4(q10.x, kv0.x, a10));
            b10 = rocm_integer_contract::signedDot4(q10.y, kv1.y, rocm_integer_contract::signedDot4(q10.x, kv1.x, b10));
            const uint2 q11 = sQ[r0_loc + 1][1][w2];
            a11 = rocm_integer_contract::signedDot4(q11.y, kv0.y, rocm_integer_contract::signedDot4(q11.x, kv0.x, a11));
            b11 = rocm_integer_contract::signedDot4(q11.y, kv1.y, rocm_integer_contract::signedDot4(q11.x, kv1.x, b11));
            const uint2 q12 = sQ[r0_loc + 1][2][w2];
            a12 = rocm_integer_contract::signedDot4(q12.y, kv0.y, rocm_integer_contract::signedDot4(q12.x, kv0.x, a12));
            b12 = rocm_integer_contract::signedDot4(q12.y, kv1.y, rocm_integer_contract::signedDot4(q12.x, kv1.x, b12));
            const uint2 q13 = sQ[r0_loc + 1][3][w2];
            a13 = rocm_integer_contract::signedDot4(q13.y, kv0.y, rocm_integer_contract::signedDot4(q13.x, kv0.x, a13));
            b13 = rocm_integer_contract::signedDot4(q13.y, kv1.y, rocm_integer_contract::signedDot4(q13.x, kv1.x, b13));
        }

        const uint2 km0 = kp0[16];
        const uint2 km1 = kp1[16];
        const float ks0 = __uint_as_float(km0.x), ks1 = __uint_as_float(km1.x);
        const std::uint16_t kr0 = static_cast<std::uint16_t>(km0.y & 0xffffu), kp_0 = static_cast<std::uint16_t>(km0.y >> 16);
        const std::uint16_t kr1 = static_cast<std::uint16_t>(km1.y & 0xffffu), kp_1 = static_cast<std::uint16_t>(km1.y >> 16);

        const int row0 = row_base + r0_loc;
        const int raw_b0 = (row0 < r.live_rows) ? ((r.prefix_tokens + row0 + 1) / 4) : 0;
        if (raw_b0 > QwenSparseBlocks)
        {
            const QwenSparseQueryQ8Meta &m0 = p.query_q8_meta[row0];
            auto *dst = packed_out + std::size_t(row0) * p.block_capacity + tb;
            if (k0_loc < tlen && (tb + k0_loc) < raw_b0)
                dst[k0_loc] = q8PackJointReLU(m0, ks0, kr0, kp_0, a00, a01, a02, a03);
            if (k0_loc + 16 < tlen && (tb + k0_loc + 16) < raw_b0)
                dst[k0_loc + 16] = q8PackJointReLU(m0, ks1, kr1, kp_1, b00, b01, b02, b03);
        }
        const int row1 = row0 + 1;
        const int raw_b1 = (row1 < r.live_rows) ? ((r.prefix_tokens + row1 + 1) / 4) : 0;
        if (raw_b1 > QwenSparseBlocks)
        {
            const QwenSparseQueryQ8Meta &m1 = p.query_q8_meta[row1];
            auto *dst = packed_out + std::size_t(row1) * p.block_capacity + tb;
            if (k0_loc < tlen && (tb + k0_loc) < raw_b1)
                dst[k0_loc] = q8PackJointReLU(m1, ks0, kr0, kp_0, a10, a11, a12, a13);
            if (k0_loc + 16 < tlen && (tb + k0_loc + 16) < raw_b1)
                dst[k0_loc + 16] = q8PackJointReLU(m1, ks1, kr1, kp_1, b10, b11, b12, b13);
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
        for (int i = tid; i < bank_sz; i += 256)
        {
            const auto v = src[i];
            if ((v & mask) == pref)
                atomicAdd(&s.hist[(v >> sh) & 255u], 1u);
        }
        __syncthreads();
        if (tid < 32)
        {
            std::uint32_t c[8];
            std::uint32_t tot = 0u;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                c[i] = s.hist[tid * 8 + i];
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
                #pragma unroll
                for (int i = 7; i >= 0; --i)
                {
                    if (sel < 0)
                    {
                        if (tr <= gt + c[i]) { sel = i; res = tr - gt; pop = c[i]; }
                        else gt += c[i];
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

/**
 * @brief Fused 1-CTA/row 512-bin (`lo16 >> 6`) histogram + 1024-pool-chunked exact FP32 `4+5+4+1` refinement.
 * @details Accumulates `bin == 0` in registers (eliminating >90% of serialized LDS atomics), overlays the
 * 2 KiB histogram onto `s.bank[0]` (zero extra LDS), keeps the row query in 2 KiB LDS (`sQ[512]`, 3 CTAs/CU on MI50),
 * packs 4 wave counts per 1024-pool chunk into 1 uint32/wave, and guarantees `memcmp == 0`.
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
    auto *sH = reinterpret_cast<std::uint32_t *>(s.bank[0]);
    sH[tid] = 0u;
    sH[tid + 256] = 0u;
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

    std::uint32_t z0 = 0u;
    for (int blk = tid; blk < blocks; blk += 256)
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

    const std::uint32_t t_L = q8FindHist512Cutoff(sH, s.shift);

    int bank_sz = 0, bank_act = 0, n_buf = 0;
    std::uint64_t min_key = 0ULL;

    for (int base = 0; base < blocks; base += 1024)
    {
        const int b0 = base + tid;
        const int b1 = base + 256 + tid;
        const int b2 = base + 512 + tid;
        const int b3 = base + 768 + tid;
        const bool p0 = (b0 < blocks) && ((pk[b0] >> 16) >= t_L);
        const bool p1 = (b1 < blocks) && ((pk[b1] >> 16) >= t_L);
        const bool p2 = (b2 < blocks) && ((pk[b2] >> 16) >= t_L);
        const bool p3 = (b3 < blocks) && ((pk[b3] >> 16) >= t_L);
        const QsaWaveMask m0 = qsaWaveBallot(p0);
        const QsaWaveMask m1 = qsaWaveBallot(p1);
        const QsaWaveMask m2 = qsaWaveBallot(p2);
        const QsaWaveMask m3 = qsaWaveBallot(p3);
        if (wave_lane == 0)
        {
            const std::uint32_t c0 = static_cast<std::uint32_t>(qsaWavePopc(m0));
            const std::uint32_t c1 = static_cast<std::uint32_t>(qsaWavePopc(m1));
            const std::uint32_t c2 = static_cast<std::uint32_t>(qsaWavePopc(m2));
            const std::uint32_t c3 = static_cast<std::uint32_t>(qsaWavePopc(m3));
            s.wave_cnt[wave_id] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        }
        __syncthreads();

        int t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        int bf0 = qsaWavePopc(m0 & prior_wave);
        int bf1 = qsaWavePopc(m1 & prior_wave);
        int bf2 = qsaWavePopc(m2 & prior_wave);
        int bf3 = qsaWavePopc(m3 & prior_wave);
        #pragma unroll
        for (int w = 0; w < kQsaWaves256; ++w)
        {
            const std::uint32_t wc = s.wave_cnt[w];
            const int w0 = static_cast<int>(wc & 255u);
            const int w1 = static_cast<int>((wc >> 8) & 255u);
            const int w2 = static_cast<int>((wc >> 16) & 255u);
            const int w3 = static_cast<int>(wc >> 24);
            if (w < wave_id) { bf0 += w0; bf1 += w1; bf2 += w2; bf3 += w3; }
            t0 += w0; t1 += w1; t2 += w2; t3 += w3;
        }
        const int tot1024 = t0 + t1 + t2 + t3;
        if (tot1024 > 0)
        {
            if (n_buf + tot1024 <= 256)
            {
                // Fast common path: all 4 sub-chunks fit directly in s.ambig_blk with 0 extra barriers!
                if (p0) s.ambig_blk[n_buf + bf0] = b0;
                if (p1) s.ambig_blk[n_buf + t0 + bf1] = b1;
                if (p2) s.ambig_blk[n_buf + t0 + t1 + bf2] = b2;
                if (p3) s.ambig_blk[n_buf + t0 + t1 + t2 + bf3] = b3;
                n_buf += tot1024;
                __syncthreads();
            }
            else
            {
                #pragma unroll 1
                for (int sub = 0; sub < 4; ++sub)
                {
                    const int sub_t = (sub == 0) ? t0 : (sub == 1 ? t1 : (sub == 2 ? t2 : t3));
                    if (sub_t == 0)
                        continue;
                    if (n_buf + sub_t > 256)
                        q8FlushRefineBuffer(p, s, sQ, n_buf, bank_sz, bank_act, min_key);
                    const bool pred = (sub == 0) ? p0 : (sub == 1 ? p1 : (sub == 2 ? p2 : p3));
                    const int blk = (sub == 0) ? b0 : (sub == 1 ? b1 : (sub == 2 ? b2 : b3));
                    const int bf = (sub == 0) ? bf0 : (sub == 1 ? bf1 : (sub == 2 ? bf2 : bf3));
                    if (pred)
                        s.ambig_blk[n_buf + bf] = blk;
                    n_buf += sub_t;
                    __syncthreads();
                }
            }
        }
        else
        {
            __syncthreads();
        }
    }
    if (n_buf > 0)
        q8FlushRefineBuffer(p, s, sQ, n_buf, bank_sz, bank_act, min_key);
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

} // namespace llaminar2::qwen4exp::rocm_sparse_detail
