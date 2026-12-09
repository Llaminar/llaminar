/**
 * @file CUDAQwenSparseScreening.cuh
 * @brief Phase 2A exact per-pool symmetric INT8 (`__dp4a`) QSA indexer screening and Track 56 refinement.
 *
 * Implements Track 50/53 formally verified exact interval screening with O(1) exact
 * Joint ReLU dual-cap bounds (zero inter-lane shuffles during scoring), 512-bin
 * 9-bit `lo16 >> 6` sound cutoff, and streaming exact FP32 `4+5+4+1` refinement on
 * surviving pools only:
 * - Multi-CTA `P`-way parallel refinement for `M <= 16` and `terminal_row_only` (`block_capacity >= 2048`).
 * - Batch 18 Track 56 Cross-Row Active-Row Sparse refinement (`B = 32` rows/CTA, coalesced 32-pool slab
 *   scan -> `uint32_t` active-row mask `m_p` -> union SMEM staging `sK[16][128]` reading each distinct
 *   pool `p in U` ONCE -> native SM86 `__fns` 8-warp exact `4+5+4+1` FP32 scoring on active set-bit rows
 *   only with lossless bit-31 tagging -> zero-recompute top-512 compaction) for prefill `M > 16` (`>= 2048`).
 * - Single-CTA fused fallback for `block_capacity < 2048`.
 *
 * Output `selected` and `selected_count` are strictly bit-identical (`memcmp == 0`)
 * to the unscreened FP32 `scorePools` + `selectPools` oracle across all finite inputs,
 * score ties, ULP-boundary witnesses, and degenerate/overflow edge cases.
 */
#pragma once
#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include <cstdint>

namespace llaminar2::qwen4exp::cuda_sparse_detail
{

inline constexpr int kCudaQsaWaveSize = 32;
inline constexpr int kCudaQsaWaves256 = 8;
inline constexpr float kQsaInvSqrt128Lo = 0.08838833f;  ///< Strictly below `fl(1/sqrt(128))` (`0x3db504f3`).
inline constexpr float kQsaInvSqrt128Hi = 0.08838836f;  ///< Strictly above `fl(1/sqrt(128))` (`0x3db504f3`).
inline constexpr float kQsaInvSqrt128   = 0.08838834764831844055f; ///< Exact `fl(1/sqrt(128))` matching `scorePools`.

__device__ __forceinline__ float qsaDecodeFP16(std::uint16_t bits) noexcept
{
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ std::int32_t qsaSignedDot4(
    std::uint32_t a, std::uint32_t b, std::int32_t acc) noexcept
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(static_cast<int>(a), static_cast<int>(b), acc);
#else
    const auto a0 = static_cast<std::int8_t>(a & 0xffu);
    const auto a1 = static_cast<std::int8_t>((a >> 8) & 0xffu);
    const auto a2 = static_cast<std::int8_t>((a >> 16) & 0xffu);
    const auto a3 = static_cast<std::int8_t>((a >> 24) & 0xffu);
    const auto b0 = static_cast<std::int8_t>(b & 0xffu);
    const auto b1 = static_cast<std::int8_t>((b >> 8) & 0xffu);
    const auto b2 = static_cast<std::int8_t>((b >> 16) & 0xffu);
    const auto b3 = static_cast<std::int8_t>((b >> 24) & 0xffu);
    return acc + int(a0) * int(b0) + int(a1) * int(b1) + int(a2) * int(b2) + int(a3) * int(b3);
#endif
}

__device__ __forceinline__ float qsaReduce32ExactLane0(float v) noexcept
{
    v += __shfl_down_sync(0xffffffffu, v, 16, 32);
    v += __shfl_down_sync(0xffffffffu, v, 8, 32);
    v += __shfl_down_sync(0xffffffffu, v, 4, 32);
    v += __shfl_down_sync(0xffffffffu, v, 2, 32);
    v += __shfl_down_sync(0xffffffffu, v, 1, 32);
    return v;
}

__device__ __forceinline__ float qsaWaveMax(float v) noexcept
{
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    return v;
}

__device__ __forceinline__ std::uint32_t qsaWaveBallot(bool pred) noexcept
{
    return __ballot_sync(0xffffffffu, pred);
}

__device__ __forceinline__ int qsaWavePopc(std::uint32_t mask) noexcept
{
    return __popc(mask);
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
__global__ __launch_bounds__(128, 4) void prepareQueryQ8Kernel(
    const __grid_constant__ QwenSparseIndexer p)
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

    constexpr int kWaves128 = 128 / kCudaQsaWaveSize;
    __shared__ float sQ[4][128];
    __shared__ float sE[4][128];
    __shared__ float sHeadWave[kWaves128][4];
    __shared__ float sQL2[16];
    __shared__ std::uint32_t sBad;

    const int wave_id = d >> 5;
    const int wave_lane = d & 31;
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
        const std::uint32_t b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 0, 32)));
        const std::uint32_t b1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 1, 32)));
        const std::uint32_t b2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 2, 32)));
        const std::uint32_t b3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 3, 32)));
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

    // Evaluate all 15 non-empty subsets in parallel (16 aligned 8-lane groups; 3 shfl_xor steps).
    // Keep all 32 lanes of warp 0 convergent across __shfl_xor_sync(0xffffffffu, ...); gate only the write on m >= 1.
    constexpr float k4Ulp = 4.0f * 0x1.0p-24f;
    const int m = d >> 3;
    const int lane8 = d & 7;
    float sum_q2 = 0.0f, sum_q1 = 0.0f, sum_e2 = 0.0f;
    if (m >= 1)
    {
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
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
    {
        sum_q2 += __shfl_xor_sync(0xffffffffu, sum_q2, off, 8);
        sum_q1 += __shfl_xor_sync(0xffffffffu, sum_q1, off, 8);
        sum_e2 += __shfl_xor_sync(0xffffffffu, sum_e2, off, 8);
    }
    if (m >= 1 && lane8 == 0)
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
 * @details Output packs `(safe_hi << 16) | lo16` with `safe_hi <= 0x7c00u` (bit 31 is guaranteed 0).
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
 * @brief Compact SMEM-staged per-row metadata for branchless BF16 Joint-ReLU screening (192 B/row).
 * @details Mirrors `ROCmQwenSparseScreening.cuh::Q8RowMetaBF16LDS`: pre-scales `q_scale`, `sub_q_l2`,
 * `sub_eq_l2`, and `sum_q_l2` by `1/sqrt(128)` once per CTA so the inner pool loop performs zero
 * global metadata loads and zero per-pool `1/sqrt(128)` multiplies.
 */
struct alignas(16) Q8RowMetaBF16Smem final
{
    float qs[4];          ///< `q_scale[h] * fl(1/sqrt(128))`.
    float l2[4];          ///< `sub_q_l2[1<<h] * 1.00002f * kQsaInvSqrt128Hi`.
    float eq[4];          ///< `sub_eq_l2[1<<h] * 1.00002f * kQsaInvSqrt128Hi`.
    float eps_q;          ///< `(48 * 2^-24) * sum_q_l2 * kQsaInvSqrt128Hi`.
    std::uint32_t flags;  ///< Non-zero if row query contains non-finite or out-of-range scales.
    std::uint32_t pad[2]; ///< Align `sub_l2_eq` to 16 B.
    float2 sub_l2_eq[16]; ///< 16-subset Joint ReLU `(||sum q_h||_2, ||sum e_{q,h}||_2)` pre-scaled.
};
static_assert(sizeof(Q8RowMetaBF16Smem) == 192u && alignof(Q8RowMetaBF16Smem) == 16u);

/**
 * @brief Branchless sound outward-rounded BF16 interval packer for prefill QSA screening.
 * @details Packs `(safe_hi << 16) | lo16` using directed BF16 rounding (`lo16 = u_lo >> 16`,
 * `hi16 = (u_hi + 0xffffu) >> 16`) across the full IEEE-754 FP32 exponent range without FP16
 * overflow at 65504. Uses `bad_k == 2u` for exact all-zero pools (`[0, 0]`) and sentinel
 * `0x7f800000u` (`[0, +Inf]`) for any non-finite or degenerate input to force exact FP32 refinement.
 * `mask_lo == mask_hi => mask_pos == mask_hi` is evaluated branchlessly via `!any_straddle`.
 */
__device__ __forceinline__ std::uint32_t q8PackJointReLUBF16(
    const Q8RowMetaBF16Smem &lm,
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
    if (bad_k == 2u && !bad_row)
        return 0u; // Exact all-zero pool -> exact score +0.0f.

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
    const bool bad = bad_row || (bad_k == 1u) || (u_lo >= 0x7f800000u) || (u_hi >= 0x7f800000u);
    const std::uint32_t safe_hi = (hi16 < lo16) ? lo16 : hi16;
    return bad ? 0x7f800000u : ((safe_hi << 16) | lo16);
}

/**
 * @brief Native SM80+ INT8 Tensor Core (`mma.m16n8k32.s8`) 32x64 BF16 interval screener.
 * @tparam KChunk Complete pools processed per `blockIdx.y` tile (`256` balances L2 reuse and tail waves).
 * @details
 * - Stages `sQ[32][4][8]` `uint4` (16 KB), `sK[64][8]` `uint4` (8 KB), `sKm[64]` `float4` (1 KB),
 *   and `sMeta[32]` (6 KB) = **31,744 B SMEM** (`3 CTAs/SM` on SM86, `0 B` stack/spills).
 * - Uses XOR-swizzled `w4 ^ (row & 7)` addressing for bank-conflict-free `ldmatrix.x4` loads.
 * - Uses `__ldg` on 8B-aligned `const uint2 *` because `sizeof(QwenSparsePoolQ8Record) == 136`
 *   (`17 * uint2`, `alignof == 8`, so odd pool records are not 16B-aligned).
 * - Guards vectorized `uint2` score stores with `(uintptr_t(dst) & 7u) == 0u` to safely handle odd
 *   `block_capacity` values (notably `kQwenSparsePhase2AMinBlockCapacity = 4097`).
 * - Supports `p.terminal_row_only` (maps `rl == 0` to `r.live_rows - 1`) and pre-Ampere targets
 *   via an exact `__dp4a` compile-time `#else` loop producing identical `d[4][2][4]` dot products.
 * - Swizzles `ky = (blockIdx.y + blockIdx.x * 7) % gridDim.y` to spread DRAM bank traffic while
 *   keeping hot pool chunks resident in L2 across active row tiles.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 3) void screenPoolsQ8Imma32x64BF16(
    const __grid_constant__ QwenSparseIndexer p)
{
    static_assert(sizeof(QwenSparsePoolQ8Record) == 17u * sizeof(uint2),
                  "QwenSparsePoolQ8Record must be exactly 17 uint2 words (136 B)");
    static_assert(offsetof(QwenSparsePoolQ8Record, scale) == 128u &&
                  offsetof(QwenSparsePoolQ8Record, residual_l2_hi) == 132u &&
                  offsetof(QwenSparsePoolQ8Record, proxy_l2_hi) == 134u,
                  "Unexpected QwenSparsePoolQ8Record tail metadata layout");

    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    if (p.terminal_row_only && blockIdx.x != 0)
        return;
    const int row_base = int(blockIdx.x) * 32;
    if (!p.terminal_row_only && row_base >= r.live_rows)
        return;
    const int max_row = p.terminal_row_only
        ? (r.live_rows - 1)
        : ((row_base + 31 < r.live_rows - 1) ? (row_base + 31) : (r.live_rows - 1));
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int ky = (int(blockIdx.y) + int(blockIdx.x) * 7) % int(gridDim.y);
    const int k_start = ky * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ __align__(16) uint4 sQ[32][4][8];       // 16,384 B
    __shared__ __align__(16) uint4 sK[64][8];          //  8,192 B
    __shared__ __align__(16) float4 sKm[64];           //  1,024 B
    __shared__ __align__(16) Q8RowMetaBF16Smem sMeta[32]; // 6,144 B -> 31,744 B total

    const int tid = int(threadIdx.x);
    auto mapRow = [&](int rl) noexcept -> int {
        return p.terminal_row_only ? ((rl == 0) ? (r.live_rows - 1) : r.live_rows) : (row_base + rl);
    };

    #pragma unroll
    for (int it = 0; it < 4; ++it)
    {
        const int i = it * 256 + tid;
        const int rl = i >> 5;
        const int h = (i >> 3) & 3;
        const int w4 = i & 7;
        const int row = mapRow(rl);
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        sQ[rl][h][w4 ^ (rl & 7)] = (rb > QwenSparseBlocks)
            ? *reinterpret_cast<const uint4 *>(&p.query_q8_meta[row].q_packed[h][w4 * 4])
            : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it)
    {
        const int i = it * 256 + tid;
        const int rl = i >> 4;
        const int m = i & 15;
        const int row = mapRow(rl);
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        if (rb > QwenSparseBlocks)
        {
            const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
            constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
            sMeta[rl].sub_l2_eq[m] = make_float2(
                m ? gm.sub_q_l2[m] * kRadScale : 0.0f,
                m ? gm.sub_eq_l2[m] * kRadScale : 0.0f);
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

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wr = warp >> 2;
    const int wk = warp & 3;
    const int rl0 = wr * 16 + (lane >> 2);
    const int rl1 = rl0 + 8;
    const int row0 = mapRow(rl0);
    const int row1 = mapRow(rl1);
    const int raw0 = (row0 < r.live_rows) ? ((r.prefix_tokens + row0 + 1) / 4) : 0;
    const int raw1 = (row1 < r.live_rows) ? ((r.prefix_tokens + row1 + 1) / 4) : 0;
    const int rb0 = (raw0 > QwenSparseBlocks) ? raw0 : 0;
    const int rb1 = (raw1 > QwenSparseBlocks) ? raw1 : 0;

    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
    const int c_off = wk * 16 + (lane & 3) * 2;
    const int q_rl = wr * 16 + (lane & 15);
    const int q_half = lane >> 4;
    const int k_kl = wk * 16 + (lane >> 4) * 8 + (lane & 7);
    const int k_half = (lane >> 3) & 1;

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 64)
    {
        const int tlen = (k_end - tb < 64) ? (k_end - tb) : 64;
        const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            uint2 *dst = reinterpret_cast<uint2 *>(&sK[kl][(w2 >> 1) ^ (kl & 7)]) + (w2 & 1);
            *dst = (kl < tlen) ? __ldg(baseRec + kl * 17 + w2) : make_uint2(0u, 0u);
        }
        if (tid < 64)
        {
            if (tid < tlen)
            {
                const uint2 km = __ldg(baseRec + tid * 17 + 16);
                const float ks = __uint_as_float(km.x);
                const auto kr16 = static_cast<std::uint16_t>(km.y & 0xffffu);
                const auto kp16 = static_cast<std::uint16_t>(km.y >> 16);
                const bool isBad = (kr16 >= 0x7c00u) || (kp16 >= 0x7c00u) || ((km.x & 0x7f800000u) == 0x7f800000u);
                const bool isZero = (!isBad && ks == 0.0f && kr16 == 0u && kp16 == 0u);
                sKm[tid] = isBad
                    ? make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u))
                    : make_float4(ks, qsaDecodeFP16(kr16), qsaDecodeFP16(kp16),
                                  __uint_as_float(isZero ? 2u : 0u));
            }
            else
            {
                sKm[tid] = make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
            }
        }
        __syncthreads();

        std::int32_t d[4][2][4]{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32)
        {
            const unsigned pk = static_cast<unsigned>(
                __cvta_generic_to_shared(&sK[k_kl][(k32 * 2 + k_half) ^ (k_kl & 7)]));
            unsigned bf[4];
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(bf[0]), "=r"(bf[1]), "=r"(bf[2]), "=r"(bf[3]) : "r"(pk));
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const unsigned pq = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sQ[q_rl][h][(k32 * 2 + q_half) ^ (q_rl & 7)]));
                unsigned af[4];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3]) : "r"(pq));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d[h][0][0]), "+r"(d[h][0][1]), "+r"(d[h][0][2]), "+r"(d[h][0][3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[0]), "r"(bf[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d[h][1][0]), "+r"(d[h][1][1]), "+r"(d[h][1][2]), "+r"(d[h][1][3])
                    : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf[2]), "r"(bf[3]));
            }
        }
#else
        (void)q_rl;
        (void)q_half;
        (void)k_kl;
        (void)k_half;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            #pragma unroll 1
            for (int w4 = 0; w4 < 8; ++w4)
            {
                const uint4 qa = sQ[rl0][h][w4 ^ (rl0 & 7)];
                const uint4 qb = sQ[rl1][h][w4 ^ (rl1 & 7)];
                #pragma unroll
                for (int nh = 0; nh < 2; ++nh)
                {
                    const int k0 = c_off + nh * 8;
                    const int k1 = k0 + 1;
                    const uint4 ka = sK[k0][w4 ^ (k0 & 7)];
                    const uint4 kb = sK[k1][w4 ^ (k1 & 7)];
                    d[h][nh][0] = qsaSignedDot4(qa.w, ka.w, qsaSignedDot4(qa.z, ka.z, qsaSignedDot4(qa.y, ka.y, qsaSignedDot4(qa.x, ka.x, d[h][nh][0]))));
                    d[h][nh][1] = qsaSignedDot4(qa.w, kb.w, qsaSignedDot4(qa.z, kb.z, qsaSignedDot4(qa.y, kb.y, qsaSignedDot4(qa.x, kb.x, d[h][nh][1]))));
                    d[h][nh][2] = qsaSignedDot4(qb.w, ka.w, qsaSignedDot4(qb.z, ka.z, qsaSignedDot4(qb.y, ka.y, qsaSignedDot4(qb.x, ka.x, d[h][nh][2]))));
                    d[h][nh][3] = qsaSignedDot4(qb.w, kb.w, qsaSignedDot4(qb.z, kb.z, qsaSignedDot4(qb.y, kb.y, qsaSignedDot4(qb.x, kb.x, d[h][nh][3]))));
                }
            }
        }
#endif

        // Read sMeta/sKm directly per row inside emitRow so registers stay at <=80 (3 CTAs/SM, 0B spill).
        auto emitRow = [&](int row, int rb, int rsub, const Q8RowMetaBF16Smem &lm) __attribute__((always_inline)) {
            if (rb <= 0)
                return;
            const float q0 = lm.qs[0], q1 = lm.qs[1], q2 = lm.qs[2], q3 = lm.qs[3];
            const float l0 = lm.l2[0], l1 = lm.l2[1], l2 = lm.l2[2], l3 = lm.l2[3];
            const float e0 = lm.eq[0], e1 = lm.eq[1], e2 = lm.eq[2], e3 = lm.eq[3];
            const float eps = lm.eps_q;
            const bool badr = (lm.flags != 0u);
            std::uint32_t *dst = packed_out + std::size_t(row) * p.block_capacity + tb + c_off;
            // tb is a multiple of 64 and c_off is even, so dst and dst+8 share 8B alignment.
            const bool aligned8 = (reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u;
            if (c_off + 1 < tlen && tb + c_off + 1 < rb)
            {
                const std::uint32_t w0 = q8PackJointReLUBF16(
                    lm, q0, q1, q2, q3, l0, l1, l2, l3, e0, e1, e2, e3, eps, badr,
                    sKm[c_off + 0], d[0][0][rsub], d[1][0][rsub], d[2][0][rsub], d[3][0][rsub]);
                const std::uint32_t w1 = q8PackJointReLUBF16(
                    lm, q0, q1, q2, q3, l0, l1, l2, l3, e0, e1, e2, e3, eps, badr,
                    sKm[c_off + 1], d[0][0][rsub + 1], d[1][0][rsub + 1], d[2][0][rsub + 1], d[3][0][rsub + 1]);
                if (aligned8)
                    *reinterpret_cast<uint2 *>(dst) = make_uint2(w0, w1);
                else
                {
                    dst[0] = w0;
                    dst[1] = w1;
                }
            }
            else if (c_off < tlen && tb + c_off < rb)
            {
                dst[0] = q8PackJointReLUBF16(
                    lm, q0, q1, q2, q3, l0, l1, l2, l3, e0, e1, e2, e3, eps, badr,
                    sKm[c_off + 0], d[0][0][rsub], d[1][0][rsub], d[2][0][rsub], d[3][0][rsub]);
            }
            if (c_off + 9 < tlen && tb + c_off + 9 < rb)
            {
                const std::uint32_t w0 = q8PackJointReLUBF16(
                    lm, q0, q1, q2, q3, l0, l1, l2, l3, e0, e1, e2, e3, eps, badr,
                    sKm[c_off + 8], d[0][1][rsub], d[1][1][rsub], d[2][1][rsub], d[3][1][rsub]);
                const std::uint32_t w1 = q8PackJointReLUBF16(
                    lm, q0, q1, q2, q3, l0, l1, l2, l3, e0, e1, e2, e3, eps, badr,
                    sKm[c_off + 9], d[0][1][rsub + 1], d[1][1][rsub + 1], d[2][1][rsub + 1], d[3][1][rsub + 1]);
                if (aligned8)
                    *reinterpret_cast<uint2 *>(dst + 8) = make_uint2(w0, w1);
                else
                {
                    dst[8] = w0;
                    dst[9] = w1;
                }
            }
            else if (c_off + 8 < tlen && tb + c_off + 8 < rb)
            {
                dst[8] = q8PackJointReLUBF16(
                    lm, q0, q1, q2, q3, l0, l1, l2, l3, e0, e1, e2, e3, eps, badr,
                    sKm[c_off + 8], d[0][1][rsub], d[1][1][rsub], d[2][1][rsub], d[3][1][rsub]);
            }
        };
        emitRow(row0, rb0, 0, sMeta[rl0]);
        emitRow(row1, rb1, 2, sMeta[rl1]);
        __syncthreads();
    }
}

/**
 * @brief Grouped 16x16 1x1 `__dp4a` screener (0 shuffles, 10.4 KB SMEM -> 4+ CTAs/SM on SM86).
 * @details Ideal for M = 2..32 grouped verifier and medium-M decode.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void screenPoolsQ8Tiled16x16(
    const __grid_constant__ QwenSparseIndexer p)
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
    __shared__ uint2 sK[16 * 17];    // 2,176 B -> 10,368 B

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

    #pragma unroll 1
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
                d0 = qsaSignedDot4(q0.y, kv.y, qsaSignedDot4(q0.x, kv.x, d0));
                d1 = qsaSignedDot4(q1.y, kv.y, qsaSignedDot4(q1.x, kv.x, d1));
                d2 = qsaSignedDot4(q2.y, kv.y, qsaSignedDot4(q2.x, kv.x, d2));
                d3 = qsaSignedDot4(q3.y, kv.y, qsaSignedDot4(q3.x, kv.x, d3));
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
 * @brief Single-row `__dp4a` screener (1 thread/pool, 0 shuffles, 512 B SMEM).
 * @details Used for `M = 1` decode and Track 31B `terminal_row_only` prefill.
 */
__global__ __launch_bounds__(256, 4) void screenPoolsQ8SingleRow256(
    const __grid_constant__ QwenSparseIndexer p)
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
        d0 = qsaSignedDot4(q0.y, kv.y, qsaSignedDot4(q0.x, kv.x, d0));
        d1 = qsaSignedDot4(q1.y, kv.y, qsaSignedDot4(q1.x, kv.x, d1));
        d2 = qsaSignedDot4(q2.y, kv.y, qsaSignedDot4(q2.x, kv.x, d2));
        d3 = qsaSignedDot4(q3.y, kv.y, qsaSignedDot4(q3.x, kv.x, d3));
    }
    const uint2 km = kp[16];
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
    packed_out[std::size_t(row) * p.block_capacity + blk] = q8PackJointReLU(
        p.query_q8_meta[row], __uint_as_float(km.x),
        static_cast<std::uint16_t>(km.y & 0xffffu), static_cast<std::uint16_t>(km.y >> 16),
        d0, d1, d2, d3);
}

/** @brief Compact shared bank storage for exact top-512 refinement (~18.6 KiB). */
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
            const auto o = __shfl_down_sync(0xffffffffu, suf, d, 32);
            if (tid + d < 32)
                suf += o;
        }
        const auto parent_total = __shfl_sync(0xffffffffu, suf, 0, 32);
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
template <bool CacheHist = true>
__device__ __forceinline__ void q8CompactBank512(
    Q8RefineBankStorage &s, int &bank_sz, int &bank_act, std::uint64_t &min_key)
{
    if (bank_sz <= QwenSparseBlocks)
        return;
    const int tid = int(threadIdx.x);
    require(bank_sz <= 1024);
    const int wave_id = tid >> 5;
    const int wave_lane = tid & 31;
    const std::uint32_t prior_wave = (1u << wave_lane) - 1u;
    const auto *src = s.bank[bank_act];
    auto *dst = s.bank[bank_act ^ 1];

    std::uint64_t mn = UINT64_MAX, mx = 0ULL;
    for (int i = tid; i < bank_sz; i += 256)
    {
        const auto v = src[i];
        mn = v < mn ? v : mn;
        mx = v > mx ? v : mx;
    }
    mn = reduceKey(mn, true);
    mx = reduceKey(mx, false);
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
        for (int w = 0; w < kCudaQsaWaves256; ++w)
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
            if constexpr (CacheHist)
            {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    c[i] = s.hist[tid * 8 + i];
                    tot += c[i];
                }
            }
            else
            {
                for (int i = 0; i < 8; ++i)
                    tot += s.hist[tid * 8 + i];
            }
            std::uint32_t suf = tot;
            #pragma unroll
            for (int d = 1; d <= 16; d <<= 1)
            {
                const auto o = __shfl_down_sync(0xffffffffu, suf, d, 32);
                if (tid + d < 32)
                    suf += o;
            }
            const auto parent_total = __shfl_sync(0xffffffffu, suf, 0, 32);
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
                if constexpr (CacheHist)
                {
                    #pragma unroll
                    for (int i = 7; i >= 0; --i)
                    {
                        if (sel < 0)
                        {
                            if (tr <= gt + c[i]) { sel = i; res = tr - gt; pop = c[i]; }
                            else gt += c[i];
                        }
                    }
                }
                else
                {
                    for (int i = 7; i >= 0; --i)
                    {
                        if (sel < 0)
                        {
                            const std::uint32_t cv = s.hist[tid * 8 + i];
                            if (tr <= gt + cv) { sel = i; res = tr - gt; pop = cv; }
                            else gt += cv;
                        }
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
        const std::uint32_t gm = qsaWaveBallot(gt);
        const std::uint32_t em = qsaWaveBallot(eq);
        std::uint32_t *cnt = s.hist + (((base >> 8) & 1) * (2 * kCudaQsaWaves256));
        if (wave_lane == 0)
        {
            cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(gm));
            cnt[kCudaQsaWaves256 + wave_id] = static_cast<std::uint32_t>(qsaWavePopc(em));
        }
        __syncthreads();
        int eq_p = 0, eq_bw = 0, kept_bw = 0, ck = 0;
        #pragma unroll
        for (int w = 0; w < kCudaQsaWaves256; ++w)
        {
            const int wg = static_cast<int>(cnt[w]);
            const int we = static_cast<int>(cnt[kCudaQsaWaves256 + w]);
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
    mn = reduceKey(mn, true);
    if (wave_lane == 0)
        s.wave_min[wave_id] = mn;
    __syncthreads();
    mn = UINT64_MAX;
    #pragma unroll
    for (int w = 0; w < kCudaQsaWaves256; ++w)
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
    const std::uint32_t prior_wave = (1u << lane32) - 1u;

    std::uint64_t *dbuf = (min_key == 0ULL)
        ? (s.bank[bank_act] + bank_sz)
        : s.bank[bank_act ^ 1];
    for (int i = sg; i < n_buf; i += 8)
    {
        const int b = s.ambig_blk[i];
        const float *kp = p.pooled_keys + std::size_t(b) * 128 + lane32;
        const float k0 = kp[0], k1 = kp[32], k2 = kp[64], k3 = kp[96];
        const float *q0 = sQ + lane32;
        const float v0 = qsaReduce32ExactLane0(fmaf(q0[96], k3, fmaf(q0[64], k2, fmaf(q0[32], k1, fmaf(q0[0], k0, 0.0f)))));
        const float *q1 = sQ + 128 + lane32;
        const float v1 = qsaReduce32ExactLane0(fmaf(q1[96], k3, fmaf(q1[64], k2, fmaf(q1[32], k1, fmaf(q1[0], k0, 0.0f)))));
        const float *q2 = sQ + 256 + lane32;
        const float v2 = qsaReduce32ExactLane0(fmaf(q2[96], k3, fmaf(q2[64], k2, fmaf(q2[32], k1, fmaf(q2[0], k0, 0.0f)))));
        const float *q3 = sQ + 384 + lane32;
        const float v3 = qsaReduce32ExactLane0(fmaf(q3[96], k3, fmaf(q3[64], k2, fmaf(q3[32], k1, fmaf(q3[0], k0, 0.0f)))));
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
        const std::uint32_t km = qsaWaveBallot(keep);
        if (lane32 == 0)
            s.wave_cnt[sg] = static_cast<std::uint32_t>(qsaWavePopc(km));
        __syncthreads();
        int kb = qsaWavePopc(km & prior_wave), kt = 0;
        #pragma unroll
        for (int w = 0; w < kCudaQsaWaves256; ++w)
        {
            const int wc = static_cast<int>(s.wave_cnt[w]);
            if (w < sg) kb += wc;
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
    const __grid_constant__ QwenSparseIndexer p, int P, int slice_cap)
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
    const int wave_lane = tid & 31;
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
    for (int off = 16; off > 0; off >>= 1)
        z0 += __shfl_xor_sync(0xffffffffu, z0, off, 32);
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
 * @brief Stage M2: P CTAs/row refine ONLY `hi16 >= t_L_9bit` in their disjoint slice of `p.scores`.
 */
__global__ __launch_bounds__(256, 3) void refineSliceMultiCTAKernel(
    const __grid_constant__ QwenSparseIndexer p, int P, int slice_cap)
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

    const int wave_id = tid >> 5;
    const int wave_lane = tid & 31;
    const std::uint32_t prior_wave = (1u << wave_lane) - 1u;
    auto *pk = reinterpret_cast<std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);

    int bank_sz = 0, bank_act = 0, n_buf = 0;
    std::uint64_t min_key = 0ULL;
    for (int base = beg; base < end; base += 256)
    {
        const int blk = base + tid;
        const bool v = blk < end;
        const bool pass = v && ((pk[blk] >> 16) >= t_L);
        const std::uint32_t pm = qsaWaveBallot(pass);
        if (wave_lane == 0)
            s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(pm));
        __syncthreads();
        int before = qsaWavePopc(pm & prior_wave), total = 0;
        #pragma unroll
        for (int w = 0; w < kCudaQsaWaves256; ++w)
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
    const __grid_constant__ QwenSparseIndexer p, int P, int slice_cap)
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
    const int wave_id = tid >> 5;
    const int wave_lane = tid & 31;
    const std::uint32_t prior_wave = (1u << wave_lane) - 1u;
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
            const std::uint32_t km = qsaWaveBallot(keep);
            if (wave_lane == 0)
                s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(km));
            __syncthreads();
            int kb = qsaWavePopc(km & prior_wave), kt = 0;
            #pragma unroll
            for (int w = 0; w < kCudaQsaWaves256; ++w)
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
// Single-CTA per row BF16 dual-cutoff path (prefill M > 16 & block_capacity < 2048)
// ============================================================================

/** @brief Exact 1-BF16-ULP histogram bin mapping over `[0x3b80 (2^-8), 0x437f (255.0)]` into `[0, 2047]`. */
__device__ __forceinline__ std::uint32_t q8Bf16ToBin2048(std::uint32_t bf16) noexcept
{
    const int d = static_cast<int>(bf16) - 0x3b80;
    return (d <= 0) ? 0u : ((d > 2047) ? 2047u : static_cast<std::uint32_t>(d));
}

/**
 * @brief 32-lane parallel suffix scan over a 2048-bin 1-BF16-ULP histogram returning sound cutoff.
 * @param hist2048 Shared histogram (`2048` uint32 bins, overlaid on `s.bank[0]` or `s.bank[1]`).
 * @param shared_out Shared scalar slot receiving the selected BF16 bit pattern.
 * @param upper False -> sound lower bound `t_L <= exact 512th lo16` (`bin==0 -> 0`);
 *              True  -> sound upper bound `t_H >= exact 512th hi16` (`bin==0 -> 0x3b80`, `bin==2047 -> 0x7f80`).
 */
__device__ __forceinline__ std::uint32_t q8FindHistBF16_2048(
    const std::uint32_t *hist2048, int &shared_out, bool upper)
{
    const int tid = int(threadIdx.x);
    if (tid < 32)
    {
        std::uint32_t tot = 0u;
        for (int i = 0; i < 64; ++i)
            tot += hist2048[tid * 64 + i];
        std::uint32_t suf = tot;
        #pragma unroll
        for (int d = 1; d <= 16; d <<= 1)
        {
            const std::uint32_t o = __shfl_down_sync(0xffffffffu, suf, d, 32);
            if (tid + d < 32)
                suf += o;
        }
        const std::uint32_t parent_total = __shfl_sync(0xffffffffu, suf, 0, 32);
        require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
        std::uint32_t gt = suf - tot;
        const bool owns = (gt < static_cast<std::uint32_t>(QwenSparseBlocks)) &&
                          (static_cast<std::uint32_t>(QwenSparseBlocks) <= suf);
        const auto owners = ballot(owns);
        require(__popc(owners) == 1);
        if (owns)
        {
            int sel = -1;
            for (int i = 63; i >= 0; --i)
            {
                const std::uint32_t cv = hist2048[tid * 64 + i];
                if (sel < 0)
                {
                    if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + cv)
                        sel = i;
                    else
                        gt += cv;
                }
            }
            require(sel >= 0);
            const int bin = tid * 64 + sel;
            shared_out = upper
                ? ((bin >= 2047) ? 0x7f80 : (0x3b80 + bin))
                : ((bin <= 0) ? 0 : (0x3b80 + bin));
        }
    }
    __syncthreads();
    return static_cast<std::uint32_t>(shared_out);
}

/**
 * @brief Exact 16-lane sub-warp sum matching the `8 -> 4 -> 2 -> 1` tail of `qsaReduce32ExactLane0`.
 * @param mask16 Explicit half-warp member mask (`0x0000ffffu` for lanes 0..15, `0xffff0000u` for
 *               lanes 16..31) required on SM70+ independent thread scheduling whenever the two
 *               16-lane sub-warps inside a 32-lane warp diverge on `DefIn` or odd buffer lengths.
 */
__device__ __forceinline__ float qsaReduce16ExactLane0(float v, std::uint32_t mask16) noexcept
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Inline PTX prevents -rdc=true from outlining __cuda_sm70_shflsync_* ABI calls.
    // c = ((32 - 16) << 8) | 0x1f = 0x101f clamps each 16-lane sub-warp to [0..15] / [16..31].
    float o;
    asm volatile("shfl.sync.down.b32 %0, %1, 8, 0x101f, %2;\n" : "=f"(o) : "f"(v), "r"(mask16));
    v += o;
    asm volatile("shfl.sync.down.b32 %0, %1, 4, 0x101f, %2;\n" : "=f"(o) : "f"(v), "r"(mask16));
    v += o;
    asm volatile("shfl.sync.down.b32 %0, %1, 2, 0x101f, %2;\n" : "=f"(o) : "f"(v), "r"(mask16));
    v += o;
    asm volatile("shfl.sync.down.b32 %0, %1, 1, 0x101f, %2;\n" : "=f"(o) : "f"(v), "r"(mask16));
    v += o;
    return v;
#else
    v += __shfl_down_sync(mask16, v, 8, 16);
    v += __shfl_down_sync(mask16, v, 4, 16);
    v += __shfl_down_sync(mask16, v, 2, 16);
    v += __shfl_down_sync(mask16, v, 1, 16);
    return v;
#endif
}

/**
 * @brief Fused 1-CTA/row 2048-bin 1-BF16-ULP dual-cutoff (`t_L`, `t_H`) + `DefIn` bypass +
 *        dynamic `dyn_tL` tightening + 16-lane exact FP32 `4+5+4+1` refinement (`memcmp == 0`).
 * @details Replaces the 3-kernel Track 56 prefill path (`histLo9PrefillKernel`,
 * `refineActiveRowSparse32Kernel`, `selectRefinedSingleCTAKernel`) to eliminate redundant global
 * `p.scores` passes and global `prepared_query` re-reads while staging `sQ[512]` once per row CTA.
 *
 * Soundness invariants:
 * - `count(hi16 > t_H) <= 511`, so every `DefIn` pool (`lo16 > t_H`, bit 31 tagged in `s.ambig_blk`)
 *   strictly beats every pool with `hi16 <= t_H` and is guaranteed in the exact top-512; at most
 *   511 pools carry sentinel key `0x7f800000u`, so `min_key` (the 512th key) is always a genuine
 *   finite exact FP32 score strictly below every `DefIn` pool's true score.
 * - `dyn_tL = max(dyn_tL, min_key >> 48)` truncates the exact 512th FP32 score downward to BF16,
 *   so any skipped pool (`hi16 < dyn_tL`) satisfies `score_exact <= bf16(hi16) < score_512`.
 * - Each 16-lane sub-warp computes `(fma4(qA, kA) + fma4(qB, kB))` (exact `offset=16` fold)
 *   followed by `8 -> 4 -> 2 -> 1` `__shfl_down_sync(mask16, ..., 16)` for bit-identical `4+5+4+1`
 *   reduction against `scorePools`.
 * - Consumes `20,720 B` SMEM (`4 CTAs/SM` on SM86, `0 B` stack/spills) with `__ldcs` streaming
 *   reads on `p.scores` to avoid evicting shared FP32 `pooled_keys` from L2.
 */
__global__ __launch_bounds__(256, 4) void refineAndSelectSingleCTAKernel(
    const __grid_constant__ QwenSparseIndexer p)
{
    static_assert(sizeof(Q8RefineBankStorage::bank[0]) >= 2048u * sizeof(std::uint32_t),
                  "s.bank[0..1] must fit dual 2048-bin uint32 BF16 histograms");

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
    if (blocks <= QwenSparseBlocks)
    {
        std::int32_t *output = p.selected + std::size_t(row) * QwenSparseSelected;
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
        s.wave_cnt[8] = static_cast<std::uint32_t>(visible & 3);
        s.wave_cnt[9] = static_cast<std::uint32_t>(row);
        s.obs_compactions = 0ULL;
        s.obs_compacted_keys = 0ULL;
        s.obs_radix_passes = 0ULL;
    }
    __syncthreads();

    const int wave_id = tid >> 5;
    const int wave_lane = tid & 31;
    const std::uint32_t prior_wave = (1u << wave_lane) - 1u;
    const auto *pk = reinterpret_cast<const std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);

    // Alignment-guarded vectorized 16B streaming scan over packed BF16 intervals.
    std::uint32_t zlo = 0u, zhi = 0u;
    const int vec_end = (reinterpret_cast<std::uintptr_t>(pk) % 16u == 0u) ? (blocks & ~3) : 0;
    const auto *pk4 = reinterpret_cast<const uint4 *>(pk);
    for (int v = tid; v < (vec_end >> 2); v += 256)
    {
        const uint4 wv = __ldcs(pk4 + v);
        const std::uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const std::uint32_t blo = q8Bf16ToBin2048(ws[j] & 0xffffu);
            const std::uint32_t bhi = q8Bf16ToBin2048(ws[j] >> 16);
            if (blo == 0u) ++zlo; else atomicAdd(&sHLo[blo], 1u);
            if (bhi == 0u) ++zhi; else atomicAdd(&sHHi[bhi], 1u);
        }
    }
    for (int blk = vec_end + tid; blk < blocks; blk += 256)
    {
        const std::uint32_t w = __ldcs(pk + blk);
        const std::uint32_t blo = q8Bf16ToBin2048(w & 0xffffu);
        const std::uint32_t bhi = q8Bf16ToBin2048(w >> 16);
        if (blo == 0u) ++zlo; else atomicAdd(&sHLo[blo], 1u);
        if (bhi == 0u) ++zhi; else atomicAdd(&sHHi[bhi], 1u);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
    {
        zlo += __shfl_xor_sync(0xffffffffu, zlo, off, 32);
        zhi += __shfl_xor_sync(0xffffffffu, zhi, off, 32);
    }
    if (wave_lane == 0)
    {
        if (zlo != 0u) atomicAdd(&sHLo[0], zlo);
        if (zhi != 0u) atomicAdd(&sHHi[0], zhi);
    }
    __syncthreads();

    std::uint32_t dyn_tL = q8FindHistBF16_2048(sHLo, s.shift, false);
    {
        // Keep uniform t_H in unused upper s.wave_cnt[10] (CUDA uses [0..7]) so live regs stay <=64 (4 CTAs/SM, 0B spill).
        const std::uint32_t t_H_val = q8FindHistBF16_2048(sHHi, s.rank, true);
        if (tid == 0)
            s.wave_cnt[10] = t_H_val;
        __syncthreads();
    }

    int bank_sz = 0, bank_act = 0, n_buf = 0;
    std::uint64_t min_key = 0ULL;
    const int n_chunks = (blocks + 1023) >> 10;
    int c_idx = 0, sub_j = -1;
    bool need_flush = false;

    #pragma unroll 1
    while (true)
    {
        if (need_flush)
        {
            if (n_buf > 0)
            {
                const int sub_lane = tid & 15;
                const int sub_grp = tid >> 4;
                const std::uint32_t mask16 = ((tid & 16) != 0) ? 0xffff0000u : 0x0000ffffu;
                std::uint64_t *dbuf = (min_key == 0ULL)
                    ? (s.bank[bank_act] + bank_sz)
                    : s.bank[bank_act ^ 1];
                #pragma unroll 1
                for (int i = sub_grp; i < n_buf; i += 16)
                {
                    const std::uint32_t tag = static_cast<std::uint32_t>(s.ambig_blk[i]);
                    const int b = static_cast<int>(tag & 0x7fffffffu);
                    if ((tag & 0x80000000u) != 0u)
                    {
                        if (sub_lane == 0)
                            dbuf[i] = bounded_selection::key(0x7f800000u, static_cast<std::uint32_t>(b));
                        continue;
                    }
                    const float *kp = p.pooled_keys + std::size_t(b) * 128 + sub_lane;
                    const float k0 = __ldg(kp),      k1 = __ldg(kp + 32);
                    const float k2 = __ldg(kp + 64), k3 = __ldg(kp + 96);
                    const float k4 = __ldg(kp + 16), k5 = __ldg(kp + 48);
                    const float k6 = __ldg(kp + 80), k7 = __ldg(kp + 112);
                    const float a0 = fmaf(sQ[sub_lane + 96],  k3, fmaf(sQ[sub_lane + 64],  k2, fmaf(sQ[sub_lane + 32],  k1, fmaf(sQ[sub_lane + 0],   k0, 0.0f))))
                                   + fmaf(sQ[sub_lane + 112], k7, fmaf(sQ[sub_lane + 80],  k6, fmaf(sQ[sub_lane + 48],  k5, fmaf(sQ[sub_lane + 16],  k4, 0.0f))));
                    const float a1 = fmaf(sQ[sub_lane + 224], k3, fmaf(sQ[sub_lane + 192], k2, fmaf(sQ[sub_lane + 160], k1, fmaf(sQ[sub_lane + 128], k0, 0.0f))))
                                   + fmaf(sQ[sub_lane + 240], k7, fmaf(sQ[sub_lane + 208], k6, fmaf(sQ[sub_lane + 176], k5, fmaf(sQ[sub_lane + 144], k4, 0.0f))));
                    const float a2 = fmaf(sQ[sub_lane + 352], k3, fmaf(sQ[sub_lane + 320], k2, fmaf(sQ[sub_lane + 288], k1, fmaf(sQ[sub_lane + 256], k0, 0.0f))))
                                   + fmaf(sQ[sub_lane + 368], k7, fmaf(sQ[sub_lane + 336], k6, fmaf(sQ[sub_lane + 304], k5, fmaf(sQ[sub_lane + 272], k4, 0.0f))));
                    const float a3 = fmaf(sQ[sub_lane + 480], k3, fmaf(sQ[sub_lane + 448], k2, fmaf(sQ[sub_lane + 416], k1, fmaf(sQ[sub_lane + 384], k0, 0.0f))))
                                   + fmaf(sQ[sub_lane + 496], k7, fmaf(sQ[sub_lane + 464], k6, fmaf(sQ[sub_lane + 432], k5, fmaf(sQ[sub_lane + 400], k4, 0.0f))));
                    const float v0 = qsaReduce16ExactLane0(a0, mask16);
                    const float v1 = qsaReduce16ExactLane0(a1, mask16);
                    const float v2 = qsaReduce16ExactLane0(a2, mask16);
                    const float v3 = qsaReduce16ExactLane0(a3, mask16);
                    if (sub_lane == 0)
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
                    const std::uint32_t km = qsaWaveBallot(keep);
                    if (wave_lane == 0)
                        s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(km));
                    __syncthreads();
                    int kb = qsaWavePopc(km & prior_wave), kt = 0;
                    #pragma unroll
                    for (int w = 0; w < kCudaQsaWaves256; ++w)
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
            const bool is_final = (c_idx >= n_chunks);
            if (bank_sz > (is_final ? QwenSparseBlocks : 768))
            {
                q8CompactBank512<false>(s, bank_sz, bank_act, min_key);
                const std::uint32_t tightened = static_cast<std::uint32_t>(min_key >> 48);
                if (tightened > dyn_tL)
                    dyn_tL = tightened;
            }
            need_flush = false;
            if (is_final)
                break;
            continue;
        }

        if (sub_j < 0)
        {
            if (c_idx >= n_chunks)
            {
                need_flush = true;
                continue;
            }
            const int cur_base = c_idx << 10;
            const int b0 = cur_base + tid;
            const int b1 = b0 + 256;
            const int b2 = b0 + 512;
            const int b3 = b0 + 768;
            const std::uint32_t w0 = (b0 < blocks) ? __ldcs(pk + b0) : 0u;
            const std::uint32_t w1 = (b1 < blocks) ? __ldcs(pk + b1) : 0u;
            const std::uint32_t w2 = (b2 < blocks) ? __ldcs(pk + b2) : 0u;
            const std::uint32_t w3 = (b3 < blocks) ? __ldcs(pk + b3) : 0u;
            const bool p0 = (b0 < blocks) && ((w0 >> 16) >= dyn_tL);
            const bool p1 = (b1 < blocks) && ((w1 >> 16) >= dyn_tL);
            const bool p2 = (b2 < blocks) && ((w2 >> 16) >= dyn_tL);
            const bool p3 = (b3 < blocks) && ((w3 >> 16) >= dyn_tL);
            const std::uint32_t m0 = qsaWaveBallot(p0);
            const std::uint32_t m1 = qsaWaveBallot(p1);
            const std::uint32_t m2 = qsaWaveBallot(p2);
            const std::uint32_t m3 = qsaWaveBallot(p3);
            if (wave_lane == 0)
            {
                s.wave_cnt[wave_id] =
                    static_cast<std::uint32_t>(qsaWavePopc(m0)) |
                    (static_cast<std::uint32_t>(qsaWavePopc(m1)) << 8) |
                    (static_cast<std::uint32_t>(qsaWavePopc(m2)) << 16) |
                    (static_cast<std::uint32_t>(qsaWavePopc(m3)) << 24);
            }
            __syncthreads();
            int e0 = qsaWavePopc(m0 & prior_wave);
            int e1 = qsaWavePopc(m1 & prior_wave);
            int e2 = qsaWavePopc(m2 & prior_wave);
            int e3 = qsaWavePopc(m3 & prior_wave);
            int t0s = 0, t1s = 0, t2s = 0, t3s = 0;
            #pragma unroll
            for (int wv = 0; wv < kCudaQsaWaves256; ++wv)
            {
                const std::uint32_t pc = s.wave_cnt[wv];
                const int c0 = static_cast<int>(pc & 255u);
                const int c1 = static_cast<int>((pc >> 8) & 255u);
                const int c2 = static_cast<int>((pc >> 16) & 255u);
                const int c3 = static_cast<int>(pc >> 24);
                if (wv < wave_id) { e0 += c0; e1 += c1; e2 += c2; e3 += c3; }
                t0s += c0; t1s += c1; t2s += c2; t3s += c3;
            }
            const int tot = t0s + t1s + t2s + t3s;
            if (n_buf + tot <= 256)
            {
                if (tot > 0)
                {
                    const std::uint32_t t_H_cur = s.wave_cnt[10];
                    if (p0) s.ambig_blk[n_buf + e0] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b0) | (((w0 & 0xffffu) > t_H_cur) ? 0x80000000u : 0u));
                    if (p1) s.ambig_blk[n_buf + t0s + e1] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b1) | (((w1 & 0xffffu) > t_H_cur) ? 0x80000000u : 0u));
                    if (p2) s.ambig_blk[n_buf + t0s + t1s + e2] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b2) | (((w2 & 0xffffu) > t_H_cur) ? 0x80000000u : 0u));
                    if (p3) s.ambig_blk[n_buf + t0s + t1s + t2s + e3] = static_cast<std::int32_t>(static_cast<std::uint32_t>(b3) | (((w3 & 0xffffu) > t_H_cur) ? 0x80000000u : 0u));
                    n_buf += tot;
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
            const int bj = (c_idx << 10) + sub_j * 256 + tid;
            const std::uint32_t wj = (bj < blocks) ? __ldcs(pk + bj) : 0u;
            const bool pj = (bj < blocks) && ((wj >> 16) >= dyn_tL);
            const std::uint32_t mj = qsaWaveBallot(pj);
            if (wave_lane == 0)
                s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(mj));
            __syncthreads();
            int ej = qsaWavePopc(mj & prior_wave), tj = 0;
            #pragma unroll
            for (int wv = 0; wv < kCudaQsaWaves256; ++wv)
            {
                const int wc = static_cast<int>(s.wave_cnt[wv]);
                if (wv < wave_id) ej += wc;
                tj += wc;
            }
            if (tj > 0)
            {
                if (n_buf + tj > 256)
                {
                    // Flush current buffer (n_buf > 0 since tj <= 256) and retry this sub-chunk
                    // with n_buf == 0 (and possibly tightened dyn_tL) without loop-carried pend_* regs.
                    need_flush = true;
                    continue;
                }
                if (pj)
                {
                    const std::uint32_t def_bit = ((wj & 0xffffu) > s.wave_cnt[10]) ? 0x80000000u : 0u;
                    s.ambig_blk[n_buf + ej] = static_cast<std::int32_t>(static_cast<std::uint32_t>(bj) | def_bit);
                }
                n_buf += tj;
            }
            __syncthreads();
            if (++sub_j == 4) { sub_j = -1; ++c_idx; }
        }
    }

    require(bank_sz == QwenSparseBlocks);
    const int out_row = static_cast<int>(s.wave_cnt[9]);
    const int tail = static_cast<int>(s.wave_cnt[8]);
    std::int32_t *output = p.selected + std::size_t(out_row) * QwenSparseSelected;
    const auto *fb = s.bank[bank_act];
    for (int i = tid; i < QwenSparseBlocks; i += 256)
    {
        const int blk = bounded_selection::originalId(fb[i]);
        #pragma unroll
        for (int member = 0; member < 4; ++member)
            output[i * 4 + member] = blk * 4 + member;
    }
    if (tid < tail)
        output[2048 + tid] = blocks * 4 + tid;
    if (tid == 0)
    {
        p.selected_count[out_row] = 2048 + tail;
        if (p.selection_observations)
            p.selection_observations[out_row] = {
                static_cast<std::uint64_t>(blocks),
                s.obs_compactions,
                s.obs_compacted_keys,
                s.obs_radix_passes};
    }
}

} // namespace llaminar2::qwen4exp::cuda_sparse_detail
