/**
 * @file ROCmQwenSparseScreening.cuh
 * @brief Exact per-pool QSA indexer screening (Track 50/53/56 + Track 76 zero-query-error decode).
 *
 * Implements formally verified exact interval screening with directed outward BF16 endpoints,
 * full 16-subset Joint ReLU bounds, dual-cutoff (`t_L`, `t_H`) sound `DefIn` bypass, dynamic
 * `dyn_tL` tightening, and streaming 16-lane zero-`ds_bpermute` DPP exact FP32 `4+5+4+1` refinement:
 * - Multi-CTA `P`-way parallel decode (`M <= 16` or `terminal_row_only`, `block_capacity >= 2048`):
 *   supports zero-query-error `FP32 Q x K8` (`e_q == 0`), `2-Slice Q8` (`sdot4` with Track 76
 *   `gamma_3` combine-mass guard), and `1-Slice Q8`, paired with dual 992-bin (2-BF16-ULP)
 *   histograms, sound `DefIn` skip, and `P`-way 16-lane DPP exact refine.
 * - Single-CTA fused prefill (`M > 16` or `block_capacity < 2048`): 16x64 `uint4` `sdot4` BF16
 *   screener + rotated dual 1024-bin fused refinement.
 *
 * Output `selected` and `selected_count` are strictly bit-identical (`memcmp == 0`)
 * to the unscreened FP32 `scorePools` + `selectPools` oracle across all finite inputs,
 * score ties, Track 76 nearest-even combine witnesses, and degenerate/overflow edge cases.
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

__device__ __forceinline__ float qsaExactRcp(float x) noexcept
{
    return 1.0f / x;
}

/**
 * @brief Exact Track 76 second-slice INT8 quantization shared between `prepareQueryQ8Kernel`
 *        and on-the-fly `screenPools2Q*` CTA prologues to guarantee bit-identical `q2` codes.
 */
__device__ __forceinline__ int qsaQuantizeSlice2(
    float qv, int qi1, float s1, float inv_s2) noexcept
{
    const float e1 = fmaf(-static_cast<float>(qi1), s1, qv);
    return static_cast<int>(rintf(fminf(127.0f, fmaxf(-127.0f, e1 * inv_s2))));
}

/** @brief Decode 8-byte pool Q8 tail metadata `(scale, residual_l2_hi, proxy_l2_hi)` with fail-closed flags. */
__device__ __forceinline__ float4 qsaDecodeKeyMeta(uint2 km) noexcept
{
    const float ks = __uint_as_float(km.x);
    const auto kr16 = static_cast<std::uint16_t>(km.y & 0xffffu);
    const auto kp16 = static_cast<std::uint16_t>(km.y >> 16);
    const bool isBad = (kr16 >= 0x7c00u) || (kp16 >= 0x7c00u) ||
                       ((km.x & 0x7f800000u) == 0x7f800000u) || (ks < 0.0f);
    const bool isZero = (!isBad && ks == 0.0f && kr16 == 0u && kp16 == 0u);
    return isBad
        ? make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u))
        : make_float4(ks, qsaDecodeFP16(kr16), qsaDecodeFP16(kp16),
                      __uint_as_float(isZero ? 2u : 0u));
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
 * @tparam ClearMultiHist When true, also clears `p.selected[row, 0..1983]` for dual 992-bin BF16 histograms.
 * @tparam QueryMode `0 = OneSlice`, `1 = FP32 (e_q == 0)`, `2 = TwoSlice (q = s1*q1 + s2*q2 + e2)`.
 * @details Launches 1 CTA (128 threads) per admitted ranking row.
 */
template <bool ClearMultiHist, int QueryMode = 0>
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
        // `QwenSparseSelected == 2051` (8,204 B, 4B-aligned row stride); 1984 ints = 496 4B-aligned quads.
        struct alignas(4) QsaU32x4 { std::uint32_t x, y, z, w; };
        auto *hist4 = reinterpret_cast<QsaU32x4 *>(p.selected + std::size_t(row) * QwenSparseSelected);
        constexpr QsaU32x4 z4{0u, 0u, 0u, 0u};
        #pragma unroll
        for (int i = d; i < 496; i += 128)
            hist4[i] = z4;
    }

    constexpr int kWaves128 = 128 / kQsaWaveSize;
    __shared__ float sQ[4][128];
    __shared__ float sE[QueryMode == 1 ? 1 : 4][QueryMode == 1 ? 1 : 128];
    __shared__ float sHeadWave[kWaves128][4];
    __shared__ float sQL2[16];
    __shared__ std::uint32_t sBad;

    const int wave_id = d / kQsaWaveSize;
    const int wave_lane = d % kQsaWaveSize;
    if (d == 0)
        sBad = 0u;

    const float *q_row = p.prepared_query + std::size_t(row) * 512 + d;
    float qv[4];
    bool any_nf = false;
    #pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        qv[h] = q_row[h * 128];
        sQ[h][d] = qv[h];
        if (!isfinite(qv[h]))
            any_nf = true;
        const float wmax = qsaWaveMax(fabsf(qv[h]));
        if (wave_lane == 0)
            sHeadWave[wave_id][h] = wmax;
    }
    if (qsaWaveBallot(any_nf) != QsaWaveMask{0} && wave_lane == 0)
        atomicOr(&sBad, 1u);
    __syncthreads();

    QwenSparseQueryQ8Meta *meta = p.query_q8_meta + row;
    if constexpr (QueryMode == 1)
    {
        // FP32 zero-query-error mode: `sQ` is already visible after the first barrier, so skip `sE`
        // and the second workgroup barrier completely (strict 0-ULP identical metadata).
        if (d == 0)
        {
            bool bad_q = false;
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                float max_abs = 0.0f;
                #pragma unroll
                for (int w = 0; w < kWaves128; ++w)
                    max_abs = fmaxf(max_abs, sHeadWave[w][h]);
                if (!isfinite(max_abs) || max_abs > 1.0e18f)
                    bad_q = true;
                meta->q_scale[h] = 0.0f;
                meta->q2_scale[h] = 0.0f;
            }
            meta->sub_q_l2[0] = 0.0f;
            meta->sub_q_l1[0] = 0.0f;
            meta->sub_u_l2[0] = 0.0f;
            meta->sub_eq_l2[0] = 0.0f;
            sQL2[0] = 0.0f;
            if (bad_q)
                atomicOr(&sBad, 1u);
        }
    }
    else
    {
        float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q2s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool bad_q = false;
        int qi[4];
        float e1[4];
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
            e1[h] = eq_val;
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

        if constexpr (QueryMode == 2)
        {
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const float wmax2 = qsaWaveMax(fabsf(e1[h]));
                if (wave_lane == 0)
                    sHeadWave[wave_id][h] = wmax2;
            }
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                float max_e1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < kWaves128; ++w)
                    max_e1 = fmaxf(max_e1, sHeadWave[w][h]);
                float e2_val = e1[h];
                if (max_e1 == 0.0f || qs[h] == 0.0f)
                {
                    q2s[h] = 0.0f;
                }
                else
                {
                    const float s2 = max_e1 * (1.0f / 127.0f);
                    if (!isfinite(max_e1) || !isfinite(s2) || s2 > 1.0e34f)
                    {
                        bad_q = true;
                        q2s[h] = 0.0f;
                    }
                    else if (s2 < 1.0e-34f)
                    {
                        q2s[h] = 0.0f;
                    }
                    else
                    {
                        q2s[h] = s2;
                        const float inv2 = qsaExactRcp(s2);
                        const int qi2 = qsaQuantizeSlice2(qv[h], qi[h], qs[h], inv2);
                        e2_val = fmaf(-static_cast<float>(qi2), s2, e1[h]);
                    }
                }
                sE[h][d] = e2_val;
            }
        }
        else
        {
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                sE[h][d] = e1[h];
        }

        if (d == 0)
        {
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                meta->q_scale[h] = qs[h];
                meta->q2_scale[h] = q2s[h];
            }
            meta->sub_q_l2[0] = 0.0f;
            meta->sub_q_l1[0] = 0.0f;
            meta->sub_u_l2[0] = 0.0f;
            meta->sub_eq_l2[0] = 0.0f;
            sQL2[0] = 0.0f;
            if (bad_q)
                atomicOr(&sBad, 1u);
        }
        __syncthreads();
    }

    // Evaluate all 15 non-empty subsets in parallel (16 aligned 8-lane groups; 3 shfl_xor steps).
    constexpr float k4Ulp = 4.0f * 0x1.0p-24f;
    const int m = d >> 3;
    const int lane8 = d & 7;
    float sum_q2 = 0.0f, sum_q1 = 0.0f, sum_e2 = 0.0f, sum_u2 = 0.0f;
    if (m >= 1)
    {
        #pragma unroll 4
        for (int i = lane8; i < 128; i += 8)
        {
            float sq = 0.0f, abs_sq = 0.0f;
            float se = 0.0f, abs_se = 0.0f;
            if constexpr (QueryMode == 1)
            {
                if (m & 1) { const float q = sQ[0][i]; sq += q; abs_sq += fabsf(q); }
                if (m & 2) { const float q = sQ[1][i]; sq += q; abs_sq += fabsf(q); }
                if (m & 4) { const float q = sQ[2][i]; sq += q; abs_sq += fabsf(q); }
                if (m & 8) { const float q = sQ[3][i]; sq += q; abs_sq += fabsf(q); }
            }
            else
            {
                if (m & 1) { const float q = sQ[0][i], e = sE[0][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
                if (m & 2) { const float q = sQ[1][i], e = sE[1][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
                if (m & 4) { const float q = sQ[2][i], e = sE[2][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
                if (m & 8) { const float q = sQ[3][i], e = sE[3][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            }
            const float sq_hi = fabsf(sq) + k4Ulp * abs_sq;
            float sq2 = sq_hi * sq_hi; if (sq_hi != 0.0f && !(sq2 > 0.0f)) sq2 = 1.0e-30f;
            sum_q2 += sq2;
            sum_q1 += sq_hi;
            if constexpr (QueryMode != 1)
            {
                const float se_hi = fabsf(se) + k4Ulp * (abs_se + abs_sq);
                const float su_hi = fabsf(sq - se) + k4Ulp * (abs_sq + abs_se);
                float se2 = se_hi * se_hi; if (se_hi != 0.0f && !(se2 > 0.0f)) se2 = 1.0e-30f;
                float su2 = su_hi * su_hi; if (su_hi != 0.0f && !(su2 > 0.0f)) su2 = 1.0e-30f;
                sum_e2 += se2;
                sum_u2 += su2;
            }
        }
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
    {
        sum_q2 += __shfl_xor(sum_q2, off, kQsaWaveSize);
        sum_q1 += __shfl_xor(sum_q1, off, kQsaWaveSize);
        if constexpr (QueryMode != 1)
        {
            sum_e2 += __shfl_xor(sum_e2, off, kQsaWaveSize);
            sum_u2 += __shfl_xor(sum_u2, off, kQsaWaveSize);
        }
    }
    if (m >= 1 && lane8 == 0)
    {
        const float ql2 = sqrtf(sum_q2) * 1.00002f;
        const float ql1 = sum_q1 * 1.00002f;
        const float el2 = (QueryMode == 1) ? 0.0f : (sqrtf(sum_e2) * 1.00002f);
        const float ul2 = (QueryMode == 1) ? ql2 : (sqrtf(sum_u2) * 1.00002f);
        if (!isfinite(ql2) || !isfinite(ql1) || !isfinite(el2) || !isfinite(ul2))
            atomicOr(&sBad, 1u);
        meta->sub_q_l2[m] = ql2;
        meta->sub_q_l1[m] = ql1;
        meta->sub_u_l2[m] = ul2;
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
 * @brief Compact LDS-staged per-row metadata for zero-query-error `FP32 Q x K8` Joint-16 BF16 screening (144 B/row).
 */
struct alignas(16) QsaFP32RowMetaLDS final
{
    float eps_q;          ///< `(64 * 2^-24) * sum_q_l2 * kQsaInvSqrt128Hi`.
    std::uint32_t flags;  ///< Non-zero if row query contains non-finite or extreme magnitudes.
    std::uint32_t pad[2]; ///< Align `sub_l2_l1` to 16 B.
    float2 sub_l2_l1[16]; ///< 16-subset `(||sum q_h||_2, ||sum q_h||_1) * 1.00002f * kQsaInvSqrt128Hi`.
};
static_assert(sizeof(QsaFP32RowMetaLDS) == 144u && alignof(QsaFP32RowMetaLDS) == 16u);

/**
 * @brief Track 76 zero-query-error (`e_q == 0`) full 16-subset Joint ReLU outward BF16 interval packer.
 */
__device__ __forceinline__ std::uint32_t qsaPackFP32Joint16BF16(
    const QsaFP32RowMetaLDS &lm,
    const float4 &pmf,
    float dot0, float dot1, float dot2, float dot3) noexcept
{
    const float ks = pmf.x;
    const float kr = pmf.y;
    const float kpl2 = pmf.z;
    const std::uint32_t bad_k = __float_as_uint(pmf.w);
    const bool bad_row = (lm.flags != 0u);
    if (bad_k == 2u && !bad_row)
        return 0u;

    const float scale = ks * kQsaInvSqrt128;
    const float c0 = dot0 * scale;
    const float c1 = dot1 * scale;
    const float c2 = dot2 * scale;
    const float c3 = dot3 * scale;
    const float hk = 0.5001f * ks;

    float lo_s = 0.0f, hi_s = 0.0f;
    #pragma unroll
    for (int m = 1; m < 16; ++m)
    {
        const float cS = ((m & 1) ? c0 : 0.0f) + ((m & 2) ? c1 : 0.0f)
                       + ((m & 4) ? c2 : 0.0f) + ((m & 8) ? c3 : 0.0f);
        const float2 sl = lm.sub_l2_l1[m];
        const float rS = fminf(sl.x * kr, sl.y * hk);
        lo_s = fmaxf(lo_s, cS - rS);
        hi_s = fmaxf(hi_s, cS + rS);
    }

    const float abs_c = fabsf(c0) + fabsf(c1) + fabsf(c2) + fabsf(c3);
    const float fp_eps = fmaf(64.0f * 0x1.0p-24f, abs_c,
                              fmaf(lm.eps_q, kpl2 + kr, 1.0e-30f));
    const float lo = fmaxf(0.0f, lo_s - fp_eps);
    const float hi = fmaxf(0.0f, hi_s + fp_eps);

    const std::uint32_t u_lo = __float_as_uint(lo);
    const std::uint32_t u_hi = __float_as_uint(hi);
    const std::uint32_t lo16 = u_lo >> 16;
    const std::uint32_t hi16 = (u_hi + 0x0000ffffu) >> 16;
    const bool bad = bad_row || (bad_k == 1u)
                   || ((__float_as_uint(abs_c) & 0x7f800000u) == 0x7f800000u)
                   || ((__float_as_uint(fp_eps) & 0x7f800000u) == 0x7f800000u)
                   || (u_lo >= 0x7f800000u) || (u_hi >= 0x7f800000u);
    const std::uint32_t safe_hi = (hi16 < lo16) ? lo16 : hi16;
    return bad ? 0x7f800000u : ((safe_hi << 16) | lo16);
}

/**
 * @brief Compact LDS-staged per-row metadata for Track 76 `2-Slice Q8` / `1-Slice Q8` Joint-16 BF16 screening (304 B/row).
 */
struct alignas(16) Qsa2QRowMetaLDS final
{
    float qs1[4];         ///< `q_scale[h] * fl(1/sqrt(128))`.
    float qs2[4];         ///< `q2_scale[h] * fl(1/sqrt(128))` (`0` for `OneSlice`).
    float eps_q;          ///< `(48 * 2^-24) * sum_q_l2 * kQsaInvSqrt128Hi`.
    std::uint32_t flags;  ///< Non-zero if row query contains non-finite or out-of-range scales.
    std::uint32_t pad[2]; ///< Align `sub` to 16 B.
    float4 sub[16];       ///< 16-subset `(sub_q_l2, sub_q_l1, sub_u_l2, sub_eq_l2) * 1.00002f * kQsaInvSqrt128Hi`.
};
static_assert(sizeof(Qsa2QRowMetaLDS) == 304u && alignof(Qsa2QRowMetaLDS) == 16u);

/**
 * @brief Track 76 full 16-subset Joint ReLU + mixed-endpoint + `gamma_3` combine-mass BF16 packer.
 */
template <bool HasSlice2>
__device__ __forceinline__ std::uint32_t qsaPack2QJoint16BF16(
    const Qsa2QRowMetaLDS &lm,
    const float4 &pmf,
    std::int32_t d1_0, std::int32_t d1_1, std::int32_t d1_2, std::int32_t d1_3,
    std::int32_t d2_0, std::int32_t d2_1, std::int32_t d2_2, std::int32_t d2_3) noexcept
{
    const float ks = pmf.x;
    const float kr = pmf.y;
    const float kpl2 = pmf.z;
    const std::uint32_t bad_k = __float_as_uint(pmf.w);
    const bool bad_row = (lm.flags != 0u);
    if (bad_k == 2u && !bad_row)
        return 0u;

    float c0, c1, c2, c3, combine_mass;
    if constexpr (HasSlice2)
    {
        const float a0 = lm.qs1[0] * static_cast<float>(d1_0);
        const float b0 = lm.qs2[0] * static_cast<float>(d2_0);
        const float a1 = lm.qs1[1] * static_cast<float>(d1_1);
        const float b1 = lm.qs2[1] * static_cast<float>(d2_1);
        const float a2 = lm.qs1[2] * static_cast<float>(d1_2);
        const float b2 = lm.qs2[2] * static_cast<float>(d2_2);
        const float a3 = lm.qs1[3] * static_cast<float>(d1_3);
        const float b3 = lm.qs2[3] * static_cast<float>(d2_3);
        c0 = ks * (a0 + b0);
        c1 = ks * (a1 + b1);
        c2 = ks * (a2 + b2);
        c3 = ks * (a3 + b3);
        combine_mass = ks * ((fabsf(a0) + fabsf(b0)) + (fabsf(a1) + fabsf(b1))
                           + (fabsf(a2) + fabsf(b2)) + (fabsf(a3) + fabsf(b3)));
    }
    else
    {
        (void)d2_0; (void)d2_1; (void)d2_2; (void)d2_3;
        c0 = (lm.qs1[0] * ks) * static_cast<float>(d1_0);
        c1 = (lm.qs1[1] * ks) * static_cast<float>(d1_1);
        c2 = (lm.qs1[2] * ks) * static_cast<float>(d1_2);
        c3 = (lm.qs1[3] * ks) * static_cast<float>(d1_3);
        combine_mass = fabsf(c0) + fabsf(c1) + fabsf(c2) + fabsf(c3);
    }

    const float hk = 0.5001f * ks;
    const float k_tot = kpl2 + kr;
    float lo_s = 0.0f, hi_s = 0.0f;
    #pragma unroll
    for (int m = 1; m < 16; ++m)
    {
        const float cS = ((m & 1) ? c0 : 0.0f) + ((m & 2) ? c1 : 0.0f)
                       + ((m & 4) ? c2 : 0.0f) + ((m & 8) ? c3 : 0.0f);
        const float4 sv = lm.sub[m];
        const float rA = fmaf(sv.w, kpl2, fminf(sv.x * kr, sv.y * hk));
        const float rB = fmaf(sv.z, kr, sv.w * k_tot);
        const float rS = fminf(rA, rB);
        lo_s = fmaxf(lo_s, cS - rS);
        hi_s = fmaxf(hi_s, cS + rS);
    }

    const float fp_eps = fmaf(32.0f * 0x1.0p-24f, combine_mass,
                              fmaf(lm.eps_q, k_tot, 1.0e-30f));
    const float lo = fmaxf(0.0f, lo_s - fp_eps);
    const float hi = fmaxf(0.0f, hi_s + fp_eps);

    const std::uint32_t u_lo = __float_as_uint(lo);
    const std::uint32_t u_hi = __float_as_uint(hi);
    const std::uint32_t lo16 = u_lo >> 16;
    const std::uint32_t hi16 = (u_hi + 0x0000ffffu) >> 16;
    const bool bad = bad_row || (bad_k == 1u)
                   || ((__float_as_uint(combine_mass) & 0x7f800000u) == 0x7f800000u)
                   || ((__float_as_uint(fp_eps) & 0x7f800000u) == 0x7f800000u)
                   || (u_lo >= 0x7f800000u) || (u_hi >= 0x7f800000u);
    const std::uint32_t safe_hi = (hi16 < lo16) ? lo16 : hi16;
    return bad ? 0x7f800000u : ((safe_hi << 16) | lo16);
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
        sQ[rl][h][w4 ^ (rl & 7)] = (rb > QwenSparseBlocks)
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
    const int qsw = r_loc & 7;
    const int kl0 = k_loc;
    const int kl1 = k_loc + 16;
    const int kl2 = k_loc + 32;
    const int kl3 = k_loc + 48;

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 64)
    {
        const int tlen = (k_end - tb < 64) ? (k_end - tb) : 64;
        // Batch all 5 global_load_dwordx2 (4 payload + 1 metadata) in flight together before LDS stores.
        {
            const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
            uint2 pfK[4];
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int idx = it * 256 + tid;
                const int kl = idx >> 4;
                const int w2 = idx & 15;
                pfK[it] = (kl < tlen) ? baseRec[kl * 17 + w2] : make_uint2(0u, 0u);
            }
            const uint2 pfKmRaw = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int idx = it * 256 + tid;
                const int kl = idx >> 4;
                const int w2 = idx & 15;
                reinterpret_cast<uint2 *>(&sK[kl][(w2 >> 1) ^ (kl & 7)])[w2 & 1] = pfK[it];
            }
            if (tid < 64)
            {
                const float ks = __uint_as_float(pfKmRaw.x);
                const std::uint16_t kr16 = static_cast<std::uint16_t>(pfKmRaw.y & 0xffffu);
                const std::uint16_t kp16 = static_cast<std::uint16_t>(pfKmRaw.y >> 16);
                const std::uint32_t bad = (kr16 >= 0x7c00u || kp16 >= 0x7c00u || !isfinite(ks)) ? 1u : 0u;
                sKm[tid] = make_float4(ks, qsaDecodeFP16(kr16), qsaDecodeFP16(kp16), __uint_as_float(bad));
            }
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
            const int qw = w4 ^ qsw;
            const uint4 kv0 = sK[kl0][ws];
            const uint4 kv1 = sK[kl1][ws];
            const uint4 kv2 = sK[kl2][ws];
            const uint4 kv3 = sK[kl3][ws];
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const uint4 q = sQ[r_loc][h][qw];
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
            int rem = row_blocks - tb;
            if (rem > tlen)
                rem = tlen;
            if (rem == 64)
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
                if (kl0 < rem)
                    dst[kl0] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl0], a0[0], a0[1], a0[2], a0[3]);
                if (kl1 < rem)
                    dst[kl1] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl1], a1[0], a1[1], a1[2], a1[3]);
                if (kl2 < rem)
                    dst[kl2] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl2], a2[0], a2[1], a2[2], a2[3]);
                if (kl3 < rem)
                    dst[kl3] = q8PackJointReLUBF16(lm, qs0, qs1, qs2, qs3, l2_0, l2_1, l2_2, l2_3,
                                                   eq_0, eq_1, eq_2, eq_3, eps_q, bad_row, sKm[kl3], a3[0], a3[1], a3[2], a3[3]);
            }
        }
        __syncthreads();
    }
}

/**
 * @brief Track 76 single-row zero-query-error `FP32 Q x K8` screener (coalesced `64`-pool tile, 4L/pool).
 * @details Stages `sQ[4][128]` (2 KB), conflict-free `sK[64][33]` (8.4 KB), `sKm[64]` (1 KB), and
 * `sMeta` (144 B) = **11,664 B LDS** (`5 CTAs/CU` on gfx906, eliminates 16 KiB L1 strided thrashing).
 */
__global__ __launch_bounds__(256, 4) void screenPoolsFP32SingleRow256(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : 0;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;
    const int tb = int(blockIdx.x) * 64;
    if (tb >= blocks)
        return;
    const int tlen = (blocks - tb < 64) ? (blocks - tb) : 64;

    __shared__ __align__(16) float sQ[4][128];         // 2,048 B
    __shared__ __align__(16) std::uint32_t sK[64][33]; // 8,448 B
    __shared__ __align__(16) float4 sKm[64];           // 1,024 B
    __shared__ __align__(16) QsaFP32RowMetaLDS sMeta;  //   144 B -> 11,664 B total

    const int tid = int(threadIdx.x);
    const float *qb = p.prepared_query + std::size_t(row) * 512;
    reinterpret_cast<float *>(sQ)[tid] = qb[tid];
    reinterpret_cast<float *>(sQ)[tid + 256] = qb[tid + 256];

    if (tid < 16)
    {
        const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
        constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
        sMeta.sub_l2_l1[tid] = make_float2(
            tid ? gm.sub_q_l2[tid] * kRadScale : 0.0f,
            tid ? gm.sub_q_l1[tid] * kRadScale : 0.0f);
        if (tid == 0)
        {
            sMeta.eps_q = (64.0f * 0x1.0p-24f) * gm.sum_q_l2 * kQsaInvSqrt128Hi;
            sMeta.flags = gm.flags;
        }
    }

    {
        const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        uint2 pfK[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            pfK[it] = (kl < tlen) ? baseRec[kl * 17 + w2] : make_uint2(0u, 0u);
        }
        const uint2 pfKm = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            sK[kl][w2 * 2 + 0] = pfK[it].x;
            sK[kl][w2 * 2 + 1] = pfK[it].y;
        }
        if (tid < 64)
            sKm[tid] = qsaDecodeKeyMeta(pfKm);
    }
    __syncthreads();

    const int kl = tid >> 2;
    const int sub4 = tid & 3;
    if (kl >= tlen)
        return;

    const auto *q0_4 = reinterpret_cast<const float4 *>(sQ[0]);
    const auto *q1_4 = reinterpret_cast<const float4 *>(sQ[1]);
    const auto *q2_4 = reinterpret_cast<const float4 *>(sQ[2]);
    const auto *q3_4 = reinterpret_cast<const float4 *>(sQ[3]);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int w_beg = sub4 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int w = w_beg + j;
        const std::uint32_t kw = sK[kl][w];
        const float k0 = static_cast<float>(static_cast<std::int8_t>(kw & 0xffu));
        const float k1 = static_cast<float>(static_cast<std::int8_t>((kw >> 8) & 0xffu));
        const float k2 = static_cast<float>(static_cast<std::int8_t>((kw >> 16) & 0xffu));
        const float k3 = static_cast<float>(static_cast<std::int8_t>(kw >> 24));
        const float4 q0 = q0_4[w];
        d0 = fmaf(q0.w, k3, fmaf(q0.z, k2, fmaf(q0.y, k1, fmaf(q0.x, k0, d0))));
        const float4 q1 = q1_4[w];
        d1 = fmaf(q1.w, k3, fmaf(q1.z, k2, fmaf(q1.y, k1, fmaf(q1.x, k0, d1))));
        const float4 q2 = q2_4[w];
        d2 = fmaf(q2.w, k3, fmaf(q2.z, k2, fmaf(q2.y, k1, fmaf(q2.x, k0, d2))));
        const float4 q3 = q3_4[w];
        d3 = fmaf(q3.w, k3, fmaf(q3.z, k2, fmaf(q3.y, k1, fmaf(q3.x, k0, d3))));
    }
    d0 += __shfl_xor(d0, 2, kQsaWaveSize);
    d1 += __shfl_xor(d1, 2, kQsaWaveSize);
    d2 += __shfl_xor(d2, 2, kQsaWaveSize);
    d3 += __shfl_xor(d3, 2, kQsaWaveSize);
    d0 += __shfl_xor(d0, 1, kQsaWaveSize);
    d1 += __shfl_xor(d1, 1, kQsaWaveSize);
    d2 += __shfl_xor(d2, 1, kQsaWaveSize);
    d3 += __shfl_xor(d3, 1, kQsaWaveSize);

    if (sub4 == 0)
    {
        auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
        packed_out[std::size_t(row) * p.block_capacity + tb + kl] =
            qsaPackFP32Joint16BF16(sMeta, sKm[kl], d0, d1, d2, d3);
    }
}

/**
 * @brief Track 76 multi-row zero-query-error `FP32 Q x K8` screener (`4*RowsPerWave rows x 64 pools`).
 * @details Each 64-lane group owns `RowsPerWave` strided rows (`wave + rr * 4`, maximizing wave
 * occupancy for small `live_rows <= 4` while halving `sK` int8->fp32 unpacks and CTA launches for
 * `RowsPerWave == 2`), reading its prepared FP32 query (`4 heads x 128`, 2 KB/row) as a wave-uniform
 * operand through the scalar cache (`s_load_dwordx16`, 4 words x 4 heads per step). The per-head FMA
 * order is unchanged (word ascending, `x,y,z,w` within a word), so scores are bit-identical to the
 * 1-row/wave LDS-q form.
 * LDS: conflict-free `sK[64][33]` (8.4 KB), `sKm[64]` (1 KB), and `sMeta[4*RowsPerWave]`
 * (`576 B` for `4x64` -> **10,048 B**, `1,152 B` for `8x64` -> **10,624 B**).
 */
template <int KChunk, int RowsPerWave>
__device__ __forceinline__ void screenPoolsFP32MultiRowBody(const QwenSparseIndexer &p)
{
    constexpr int kRowsPerCta = 4 * RowsPerWave;
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = int(blockIdx.x) * kRowsPerCta;
    if (row_base >= r.live_rows)
        return;
    const int max_row = (row_base + kRowsPerCta - 1 < r.live_rows - 1) ? (row_base + kRowsPerCta - 1) : (r.live_rows - 1);
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.y) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ __align__(16) std::uint32_t sK[64][33];              // 8,448 B
    __shared__ __align__(16) float4 sKm[64];                        // 1,024 B
    __shared__ __align__(16) QsaFP32RowMetaLDS sMeta[kRowsPerCta];  // 576 B (4x64) / 1,152 B (8x64)

    const int tid = int(threadIdx.x);
    if (tid < kRowsPerCta * 16)
    {
        const int rl = tid >> 4;
        const int m = tid & 15;
        const int row = row_base + rl;
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        if (rb > QwenSparseBlocks)
        {
            const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
            constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
            sMeta[rl].sub_l2_l1[m] = make_float2(
                m ? gm.sub_q_l2[m] * kRadScale : 0.0f,
                m ? gm.sub_q_l1[m] * kRadScale : 0.0f);
            if (m == 0)
            {
                sMeta[rl].eps_q = (64.0f * 0x1.0p-24f) * gm.sum_q_l2 * kQsaInvSqrt128Hi;
                sMeta[rl].flags = gm.flags;
            }
        }
        else if (m == 0)
        {
            sMeta[rl].flags = 1u;
        }
    }

    // `wave` is uniform across each wave (wave64: one wave/group; wave32: two waves/group), so
    // `rows[]`, `row_blocks[]`, and the single base query pointer `q_wave0` live in SGPRs.
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int kl = tid & 63;
    using QsaF32x16 = float __attribute__((ext_vector_type(16)));
#if defined(__HIP_DEVICE_COMPILE__)
    using QsaConstF32x16 = const QsaF32x16 __attribute__((address_space(4)));
    using QsaConstBytes = const std::uint8_t __attribute__((address_space(4)));
#else
    using QsaConstF32x16 = const QsaF32x16;
    using QsaConstBytes = const std::uint8_t;
#endif
    int rows[RowsPerWave];
    int row_blocks[RowsPerWave];
    int any_active = 0;
    #pragma unroll
    for (int rr = 0; rr < RowsPerWave; ++rr)
    {
        const int rl = wave + rr * 4;
        rows[rr] = row_base + rl;
        const int raw_b = (rows[rr] < r.live_rows) ? ((r.prefix_tokens + rows[rr] + 1) / 4) : 0;
        row_blocks[rr] = (raw_b > QwenSparseBlocks) ? raw_b : 0;
        any_active |= (row_blocks[rr] > 0) ? 1 : 0;
    }
    // Only dereferenced at `rr * 128 + h * 8 + j` when `row_blocks[rr] > 0` (`rows[rr] < live_rows`).
    const auto *q_wave0 = reinterpret_cast<QsaConstF32x16 *>(reinterpret_cast<QsaConstBytes *>(
        reinterpret_cast<std::uintptr_t>(p.prepared_query) + std::size_t(row_base + wave) * 512u * sizeof(float)));
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 64)
    {
        const int tlen = (k_end - tb < 64) ? (k_end - tb) : 64;
        // Batch all 5 global_load_dwordx2 (4 payload + 1 metadata) in flight before LDS stores.
        {
            const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
            uint2 pfK[4];
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                pfK[it] = (pk_l < tlen) ? baseRec[pk_l * 17 + w2] : make_uint2(0u, 0u);
            }
            const uint2 pfKm = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                sK[pk_l][w2 * 2 + 0] = pfK[it].x;
                sK[pk_l][w2 * 2 + 1] = pfK[it].y;
            }
            if (tid < 64)
                sKm[tid] = qsaDecodeKeyMeta(pfKm);
        }
        __syncthreads();

        const int blk = tb + kl;
        if (any_active && kl < tlen)
        {
            float d[RowsPerWave][4] = {};
            #pragma unroll 1
            for (int j = 0; j < 8; ++j)
            {
                // Unpack 4 key words ONCE and reuse across all `RowsPerWave` rows in this wave.
                float kv[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const std::uint32_t kw = sK[kl][j * 4 + i];
                    kv[i][0] = static_cast<float>(static_cast<std::int8_t>(kw & 0xffu));
                    kv[i][1] = static_cast<float>(static_cast<std::int8_t>((kw >> 8) & 0xffu));
                    kv[i][2] = static_cast<float>(static_cast<std::int8_t>((kw >> 16) & 0xffu));
                    kv[i][3] = static_cast<float>(static_cast<std::int8_t>(kw >> 24));
                }
                #pragma unroll
                for (int rr = 0; rr < RowsPerWave; ++rr)
                {
                    if (row_blocks[rr] > 0)
                    {
                        // Row stride = 4 rows * 32 vec16/row = 128 vec16 (8192 B, fits in s_load_dwordx16 imm).
                        const QsaF32x16 Q0 = q_wave0[rr * 128 + 0 * 8 + j];
                        const QsaF32x16 Q1 = q_wave0[rr * 128 + 1 * 8 + j];
                        const QsaF32x16 Q2 = q_wave0[rr * 128 + 2 * 8 + j];
                        const QsaF32x16 Q3 = q_wave0[rr * 128 + 3 * 8 + j];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            d[rr][0] = fmaf(Q0[4 * i + 3], kv[i][3], fmaf(Q0[4 * i + 2], kv[i][2], fmaf(Q0[4 * i + 1], kv[i][1], fmaf(Q0[4 * i + 0], kv[i][0], d[rr][0]))));
                            d[rr][1] = fmaf(Q1[4 * i + 3], kv[i][3], fmaf(Q1[4 * i + 2], kv[i][2], fmaf(Q1[4 * i + 1], kv[i][1], fmaf(Q1[4 * i + 0], kv[i][0], d[rr][1]))));
                            d[rr][2] = fmaf(Q2[4 * i + 3], kv[i][3], fmaf(Q2[4 * i + 2], kv[i][2], fmaf(Q2[4 * i + 1], kv[i][1], fmaf(Q2[4 * i + 0], kv[i][0], d[rr][2]))));
                            d[rr][3] = fmaf(Q3[4 * i + 3], kv[i][3], fmaf(Q3[4 * i + 2], kv[i][2], fmaf(Q3[4 * i + 1], kv[i][1], fmaf(Q3[4 * i + 0], kv[i][0], d[rr][3]))));
                        }
                    }
                }
            }
            const float4 km = sKm[kl];
            #pragma unroll
            for (int rr = 0; rr < RowsPerWave; ++rr)
            {
                if (blk < row_blocks[rr])
                {
                    packed_out[std::size_t(rows[rr]) * p.block_capacity + blk] =
                        qsaPackFP32Joint16BF16(sMeta[wave + rr * 4], km, d[rr][0], d[rr][1], d[rr][2], d[rr][3]);
                }
            }
        }
        if constexpr (KChunk > 64)
            __syncthreads();
    }
}

template <int KChunk>
__global__ __launch_bounds__(256, 6) void screenPoolsFP32Tiled4x64(QwenSparseIndexer p)
{
    screenPoolsFP32MultiRowBody<KChunk, 1>(p);
}

template <int KChunk>
__global__ __launch_bounds__(256, 5) void screenPoolsFP32Tiled8x64(QwenSparseIndexer p)
{
    screenPoolsFP32MultiRowBody<KChunk, 2>(p);
}

/** @brief Helper packing 4 on-the-fly Track 76 slice-2 int8 codes into one uint32 word. */
__device__ __forceinline__ std::uint32_t qsaPackSlice2Word(
    std::uint32_t q1w, float4 qv4, float s1, float inv_s2) noexcept
{
    const int i0 = qsaQuantizeSlice2(qv4.x, static_cast<std::int8_t>(q1w & 0xffu), s1, inv_s2);
    const int i1 = qsaQuantizeSlice2(qv4.y, static_cast<std::int8_t>((q1w >> 8) & 0xffu), s1, inv_s2);
    const int i2 = qsaQuantizeSlice2(qv4.z, static_cast<std::int8_t>((q1w >> 16) & 0xffu), s1, inv_s2);
    const int i3 = qsaQuantizeSlice2(qv4.w, static_cast<std::int8_t>(q1w >> 24), s1, inv_s2);
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i0)))
         | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i1))) << 8)
         | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i2))) << 16)
         | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i3))) << 24);
}

/**
 * @brief Track 76 single-row `2-Slice Q8` (`sdot4`) BF16 Joint-16 screener (`64`-pool tile, 4L/pool).
 */
__global__ __launch_bounds__(256, 4) void screenPools2QSingleRow256BF16(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : 0;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;
    const int tb = int(blockIdx.x) * 64;
    if (tb >= blocks)
        return;
    const int tlen = (blocks - tb < 64) ? (blocks - tb) : 64;

    __shared__ __align__(16) std::uint32_t sQ1[4][32]; //   512 B
    __shared__ __align__(16) std::uint32_t sQ2[4][32]; //   512 B
    __shared__ __align__(16) std::uint32_t sK[64][33]; // 8,448 B
    __shared__ __align__(16) float4 sKm[64];           // 1,024 B
    __shared__ __align__(16) Qsa2QRowMetaLDS sMeta;    //   304 B -> 10,800 B total

    const int tid = int(threadIdx.x);
    if (tid < 128)
    {
        const int h = tid >> 5;
        const int w = tid & 31;
        const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
        const std::uint32_t q1w = static_cast<std::uint32_t>(gm.q_packed[h][w]);
        sQ1[h][w] = q1w;
        const float s2 = gm.q2_scale[h];
        if (s2 > 0.0f)
        {
            const float4 qv4 = reinterpret_cast<const float4 *>(
                p.prepared_query + std::size_t(row) * 512 + h * 128)[w];
            sQ2[h][w] = qsaPackSlice2Word(q1w, qv4, gm.q_scale[h], qsaExactRcp(s2));
        }
        else
        {
            sQ2[h][w] = 0u;
        }
    }
    if (tid < 16)
    {
        const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
        constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
        sMeta.sub[tid] = tid
            ? make_float4(gm.sub_q_l2[tid] * kRadScale, gm.sub_q_l1[tid] * kRadScale,
                          gm.sub_u_l2[tid] * kRadScale, gm.sub_eq_l2[tid] * kRadScale)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < 4)
        {
            sMeta.qs1[tid] = gm.q_scale[tid] * kQsaInvSqrt128;
            sMeta.qs2[tid] = gm.q2_scale[tid] * kQsaInvSqrt128;
        }
        if (tid == 0)
        {
            sMeta.eps_q = (48.0f * 0x1.0p-24f) * gm.sum_q_l2 * kQsaInvSqrt128Hi;
            sMeta.flags = gm.flags;
        }
    }
    {
        const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        uint2 pfK[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            pfK[it] = (kl < tlen) ? baseRec[kl * 17 + w2] : make_uint2(0u, 0u);
        }
        const uint2 pfKm = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            sK[kl][w2 * 2 + 0] = pfK[it].x;
            sK[kl][w2 * 2 + 1] = pfK[it].y;
        }
        if (tid < 64)
            sKm[tid] = qsaDecodeKeyMeta(pfKm);
    }
    __syncthreads();

    const int kl = tid >> 2;
    const int sub4 = tid & 3;
    if (kl >= tlen)
        return;

    std::int32_t d1_0 = 0, d1_1 = 0, d1_2 = 0, d1_3 = 0;
    std::int32_t d2_0 = 0, d2_1 = 0, d2_2 = 0, d2_3 = 0;
    const int w_beg = sub4 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int w = w_beg + j;
        const std::uint32_t kw = sK[kl][w];
        d1_0 = rocm_integer_contract::signedDot4(sQ1[0][w], kw, d1_0);
        d1_1 = rocm_integer_contract::signedDot4(sQ1[1][w], kw, d1_1);
        d1_2 = rocm_integer_contract::signedDot4(sQ1[2][w], kw, d1_2);
        d1_3 = rocm_integer_contract::signedDot4(sQ1[3][w], kw, d1_3);
        d2_0 = rocm_integer_contract::signedDot4(sQ2[0][w], kw, d2_0);
        d2_1 = rocm_integer_contract::signedDot4(sQ2[1][w], kw, d2_1);
        d2_2 = rocm_integer_contract::signedDot4(sQ2[2][w], kw, d2_2);
        d2_3 = rocm_integer_contract::signedDot4(sQ2[3][w], kw, d2_3);
    }
    #pragma unroll
    for (int off = 2; off > 0; off >>= 1)
    {
        d1_0 += __shfl_xor(d1_0, off, kQsaWaveSize);
        d1_1 += __shfl_xor(d1_1, off, kQsaWaveSize);
        d1_2 += __shfl_xor(d1_2, off, kQsaWaveSize);
        d1_3 += __shfl_xor(d1_3, off, kQsaWaveSize);
        d2_0 += __shfl_xor(d2_0, off, kQsaWaveSize);
        d2_1 += __shfl_xor(d2_1, off, kQsaWaveSize);
        d2_2 += __shfl_xor(d2_2, off, kQsaWaveSize);
        d2_3 += __shfl_xor(d2_3, off, kQsaWaveSize);
    }
    if (sub4 == 0)
    {
        auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
        packed_out[std::size_t(row) * p.block_capacity + tb + kl] =
            qsaPack2QJoint16BF16<true>(sMeta, sKm[kl], d1_0, d1_1, d1_2, d1_3, d2_0, d2_1, d2_2, d2_3);
    }
}

/**
 * @brief Track 76 `2-Slice Q8` (`sdot4`) `4 rows x 64 pools` screener (1 full wave64/row for M = 2..16).
 * @details Stages `sQ1[4][4][32]` (2 KB), `sQ2[4][4][32]` (2 KB, reconstructed on-the-fly),
 * `sK[64][33]` (8.4 KB), `sKm[64]` (1 KB), and `sMeta[4]` (1,216 B) = **14,784 B LDS** (`4 CTAs/CU` on gfx906).
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void screenPools2QTiled4x64BF16(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = int(blockIdx.x) * 4;
    if (row_base >= r.live_rows)
        return;
    const int max_row = (row_base + 3 < r.live_rows - 1) ? (row_base + 3) : (r.live_rows - 1);
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.y) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ __align__(16) std::uint32_t sQ1[4][4][32]; // 2,048 B
    __shared__ __align__(16) std::uint32_t sQ2[4][4][32]; // 2,048 B
    __shared__ __align__(16) std::uint32_t sK[64][33];    // 8,448 B
    __shared__ __align__(16) float4 sKm[64];              // 1,024 B
    __shared__ __align__(16) Qsa2QRowMetaLDS sMeta[4];    // 1,216 B -> 14,784 B total

    const int tid = int(threadIdx.x);
    #pragma unroll
    for (int it = 0; it < 2; ++it)
    {
        const int i = it * 256 + tid; // 0..511 across 4 rows x 4 heads x 32 words
        const int rl = i >> 7;
        const int h = (i >> 5) & 3;
        const int w = i & 31;
        const int row = row_base + rl;
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        if (rb > QwenSparseBlocks)
        {
            const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
            const std::uint32_t q1w = static_cast<std::uint32_t>(gm.q_packed[h][w]);
            sQ1[rl][h][w] = q1w;
            const float s2 = gm.q2_scale[h];
            if (s2 > 0.0f)
            {
                const float4 qv4 = reinterpret_cast<const float4 *>(
                    p.prepared_query + std::size_t(row) * 512 + h * 128)[w];
                sQ2[rl][h][w] = qsaPackSlice2Word(q1w, qv4, gm.q_scale[h], qsaExactRcp(s2));
            }
            else
            {
                sQ2[rl][h][w] = 0u;
            }
        }
        else
        {
            sQ1[rl][h][w] = 0u;
            sQ2[rl][h][w] = 0u;
        }
    }
    if (tid < 64)
    {
        const int rl = tid >> 4;
        const int m = tid & 15;
        const int row = row_base + rl;
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        if (rb > QwenSparseBlocks)
        {
            const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
            constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
            sMeta[rl].sub[m] = m
                ? make_float4(gm.sub_q_l2[m] * kRadScale, gm.sub_q_l1[m] * kRadScale,
                              gm.sub_u_l2[m] * kRadScale, gm.sub_eq_l2[m] * kRadScale)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < 4)
            {
                sMeta[rl].qs1[m] = gm.q_scale[m] * kQsaInvSqrt128;
                sMeta[rl].qs2[m] = gm.q2_scale[m] * kQsaInvSqrt128;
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

    const int rl = tid >> 6;
    const int kl = tid & 63;
    const int row = row_base + rl;
    const int raw_b = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
    const int row_blocks = (raw_b > QwenSparseBlocks) ? raw_b : 0;
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 64)
    {
        const int tlen = (k_end - tb < 64) ? (k_end - tb) : 64;
        // Batch all 5 global_load_dwordx2 (4 payload + 1 metadata) in flight before LDS stores.
        {
            const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
            uint2 pfK[4];
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                pfK[it] = (pk_l < tlen) ? baseRec[pk_l * 17 + w2] : make_uint2(0u, 0u);
            }
            const uint2 pfKm = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                sK[pk_l][w2 * 2 + 0] = pfK[it].x;
                sK[pk_l][w2 * 2 + 1] = pfK[it].y;
            }
            if (tid < 64)
                sKm[tid] = qsaDecodeKeyMeta(pfKm);
        }
        __syncthreads();

        const int blk = tb + kl;
        if (row_blocks > 0 && kl < tlen && blk < row_blocks)
        {
            std::int32_t d1_0 = 0, d1_1 = 0, d1_2 = 0, d1_3 = 0;
            std::int32_t d2_0 = 0, d2_1 = 0, d2_2 = 0, d2_3 = 0;
            #pragma unroll 4
            for (int w = 0; w < 32; ++w)
            {
                const std::uint32_t kw = sK[kl][w];
                d1_0 = rocm_integer_contract::signedDot4(sQ1[rl][0][w], kw, d1_0);
                d1_1 = rocm_integer_contract::signedDot4(sQ1[rl][1][w], kw, d1_1);
                d1_2 = rocm_integer_contract::signedDot4(sQ1[rl][2][w], kw, d1_2);
                d1_3 = rocm_integer_contract::signedDot4(sQ1[rl][3][w], kw, d1_3);
                d2_0 = rocm_integer_contract::signedDot4(sQ2[rl][0][w], kw, d2_0);
                d2_1 = rocm_integer_contract::signedDot4(sQ2[rl][1][w], kw, d2_1);
                d2_2 = rocm_integer_contract::signedDot4(sQ2[rl][2][w], kw, d2_2);
                d2_3 = rocm_integer_contract::signedDot4(sQ2[rl][3][w], kw, d2_3);
            }
            packed_out[std::size_t(row) * p.block_capacity + blk] =
                qsaPack2QJoint16BF16<true>(sMeta[rl], sKm[kl], d1_0, d1_1, d1_2, d1_3, d2_0, d2_1, d2_2, d2_3);
        }
        __syncthreads();
    }
}

/**
 * @brief Single-row `1-Slice Q8` (`sdot4`) BF16 Joint-16 screener (`64`-pool tile, 4L/pool).
 */
__global__ __launch_bounds__(256, 4) void screenPools1QSingleRow256BF16(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : 0;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;
    const int tb = int(blockIdx.x) * 64;
    if (tb >= blocks)
        return;
    const int tlen = (blocks - tb < 64) ? (blocks - tb) : 64;

    __shared__ __align__(16) std::uint32_t sQ[4][32];  //   512 B
    __shared__ __align__(16) std::uint32_t sK[64][33]; // 8,448 B
    __shared__ __align__(16) float4 sKm[64];           // 1,024 B
    __shared__ __align__(16) Qsa2QRowMetaLDS sMeta;    //   304 B -> 10,288 B total

    const int tid = int(threadIdx.x);
    if (tid < 128)
    {
        const int h = tid >> 5;
        const int w = tid & 31;
        sQ[h][w] = static_cast<std::uint32_t>(p.query_q8_meta[row].q_packed[h][w]);
    }
    if (tid < 16)
    {
        const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
        constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
        sMeta.sub[tid] = tid
            ? make_float4(gm.sub_q_l2[tid] * kRadScale, gm.sub_q_l1[tid] * kRadScale,
                          gm.sub_u_l2[tid] * kRadScale, gm.sub_eq_l2[tid] * kRadScale)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < 4)
        {
            sMeta.qs1[tid] = gm.q_scale[tid] * kQsaInvSqrt128;
            sMeta.qs2[tid] = 0.0f;
        }
        if (tid == 0)
        {
            sMeta.eps_q = (48.0f * 0x1.0p-24f) * gm.sum_q_l2 * kQsaInvSqrt128Hi;
            sMeta.flags = gm.flags;
        }
    }
    {
        const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        uint2 pfK[4];
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            pfK[it] = (kl < tlen) ? baseRec[kl * 17 + w2] : make_uint2(0u, 0u);
        }
        const uint2 pfKm = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            sK[kl][w2 * 2 + 0] = pfK[it].x;
            sK[kl][w2 * 2 + 1] = pfK[it].y;
        }
        if (tid < 64)
            sKm[tid] = qsaDecodeKeyMeta(pfKm);
    }
    __syncthreads();

    const int kl = tid >> 2;
    const int sub4 = tid & 3;
    if (kl >= tlen)
        return;

    std::int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    const int w_beg = sub4 * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const int w = w_beg + j;
        const std::uint32_t kw = sK[kl][w];
        d0 = rocm_integer_contract::signedDot4(sQ[0][w], kw, d0);
        d1 = rocm_integer_contract::signedDot4(sQ[1][w], kw, d1);
        d2 = rocm_integer_contract::signedDot4(sQ[2][w], kw, d2);
        d3 = rocm_integer_contract::signedDot4(sQ[3][w], kw, d3);
    }
    d0 += __shfl_xor(d0, 2, kQsaWaveSize);
    d1 += __shfl_xor(d1, 2, kQsaWaveSize);
    d2 += __shfl_xor(d2, 2, kQsaWaveSize);
    d3 += __shfl_xor(d3, 2, kQsaWaveSize);
    d0 += __shfl_xor(d0, 1, kQsaWaveSize);
    d1 += __shfl_xor(d1, 1, kQsaWaveSize);
    d2 += __shfl_xor(d2, 1, kQsaWaveSize);
    d3 += __shfl_xor(d3, 1, kQsaWaveSize);

    if (sub4 == 0)
    {
        auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
        packed_out[std::size_t(row) * p.block_capacity + tb + kl] =
            qsaPack2QJoint16BF16<false>(sMeta, sKm[kl], d0, d1, d2, d3, 0, 0, 0, 0);
    }
}

/**
 * @brief Grouped `16x16` `1-Slice Q8` (`sdot4`) BF16 Joint-16 screener (`15,488 B` LDS, 0 shuffles).
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void screenPools1QTiled16x16BF16(QwenSparseIndexer p)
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

    __shared__ __align__(16) uint2 sQ[16][4][16];         // 8,192 B
    __shared__ __align__(16) uint2 sK[16 * 17];           // 2,176 B
    __shared__ __align__(16) float4 sKm[16];              //   256 B
    __shared__ __align__(16) Qsa2QRowMetaLDS sMeta[16];   // 4,864 B -> 15,488 B total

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
    {
        const int rl = tid >> 4;
        const int m = tid & 15;
        const int row = row_base + rl;
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        if (rb > QwenSparseBlocks)
        {
            const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
            constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
            sMeta[rl].sub[m] = m
                ? make_float4(gm.sub_q_l2[m] * kRadScale, gm.sub_q_l1[m] * kRadScale,
                              gm.sub_u_l2[m] * kRadScale, gm.sub_eq_l2[m] * kRadScale)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m < 4)
            {
                sMeta[rl].qs1[m] = gm.q_scale[m] * kQsaInvSqrt128;
                sMeta[rl].qs2[m] = 0.0f;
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
        {
            sK[256 + tid] = (256 + tid < v) ? src[256 + tid] : make_uint2(0u, 0u);
            sKm[tid] = (tid < tlen)
                ? qsaDecodeKeyMeta(src[tid * 17 + 16])
                : make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
        }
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
            packed_out[std::size_t(row) * p.block_capacity + blk] =
                qsaPack2QJoint16BF16<false>(sMeta[r0_loc], sKm[k0_loc], d0, d1, d2, d3, 0, 0, 0, 0);
        }
        __syncthreads();
    }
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

/** @brief Exact 2-BF16-ULP histogram bin mapping over `[0x3b80 (2^-8), 0x433e (190.0)]` into `[0, 991]`. */
__device__ __forceinline__ std::uint32_t q8Bf16ToBin992(std::uint32_t bf16) noexcept
{
    const int d = static_cast<int>(bf16) - 0x3b80;
    if (d <= 0)
        return 0u;
    const int b = d >> 1;
    return (b > 991) ? 991u : static_cast<std::uint32_t>(b);
}

/**
 * @brief Wave64/Wave32-safe parallel suffix scan over a 992-bin 2-BF16-ULP histogram returning sound cutoff.
 * @details Reads directly from `hist992` without a local array to guarantee `0 B` spills on gfx906 & gfx1100.
 */
__device__ __forceinline__ std::uint32_t q8FindHistBF16_992(
    const std::uint32_t *hist992, int &shared_out, bool upper_edge)
{
    const int tid = int(threadIdx.x);
    if constexpr (kQsaWaveSize >= 64)
    {
        if (tid < 64)
        {
            std::uint32_t tot = 0u;
            if (tid < 62)
            {
                for (int i = 0; i < 16; ++i)
                    tot += hist992[tid * 16 + i];
            }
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
                    const std::uint32_t cv = hist992[tid * 16 + i];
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
                    ? ((bin >= 991) ? 0x7f80 : (0x3b80 + (bin << 1) + 1))
                    : ((bin <= 0) ? 0x0000 : (0x3b80 + (bin << 1)));
            }
        }
    }
    else
    {
        if (tid < 32)
        {
            std::uint32_t tot = 0u;
            for (int i = 0; i < 31; ++i)
                tot += hist992[tid * 31 + i];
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
                for (int i = 30; i >= 0; --i)
                {
                    const std::uint32_t cv = hist992[tid * 31 + i];
                    if (sel < 0)
                    {
                        if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + cv)
                            sel = i;
                        else
                            gt += cv;
                    }
                }
                require(sel >= 0);
                const int bin = tid * 31 + sel;
                shared_out = upper_edge
                    ? ((bin >= 991) ? 0x7f80 : (0x3b80 + (bin << 1) + 1))
                    : ((bin <= 0) ? 0x0000 : (0x3b80 + (bin << 1)));
            }
        }
    }
    __syncthreads();
    return static_cast<std::uint32_t>(shared_out);
}

/** @brief Zero-bpermute wave64 uint64 min/max reduction (`ds_swizzle` on gfx9 eliminates 5 hoisted lane-index spills). */
__device__ __forceinline__ std::uint64_t q8ReduceKeyWave(std::uint64_t value, bool minimum) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    auto step = [&](std::uint64_t other) __attribute__((always_inline)) {
        value = minimum ? (other < value ? other : value) : (other > value ? other : value);
    };
    step(__shfl_xor(value, 32, 64));
    auto swiz64 = []<int Pat>(std::uint64_t v) __attribute__((always_inline)) -> std::uint64_t {
        const std::uint32_t lo = static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(v & 0xffffffffULL), Pat));
        const std::uint32_t hi = static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(v >> 32), Pat));
        return std::uint64_t(lo) | (std::uint64_t(hi) << 32);
    };
    step(swiz64.template operator()<0x401f>(value));
    step(swiz64.template operator()<0x201f>(value));
    step(swiz64.template operator()<0x101f>(value));
    step(swiz64.template operator()<0x081f>(value));
    step(swiz64.template operator()<0x041f>(value));
    return value;
#else
    return reduceKeyWave(value, minimum);
#endif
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
    mn = q8ReduceKeyWave(mn, true);
    mx = q8ReduceKeyWave(mx, false);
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
            QsaWaveMask rem = qsaWaveBallot(v);
            if (rem != 0ULL)
            {
                // Peel top-2 dominant byte values per wave (eliminates 64-way DefIn/exponent-byte LDS atomic stalls).
                const int fl0 = __ffsll(static_cast<unsigned long long>(rem)) - 1;
                const std::uint32_t b0 = __shfl(b, fl0, kQsaWaveSize);
                const QsaWaveMask m0 = qsaWaveBallot(v && (b == b0));
                if (wave_lane == fl0)
                    atomicAdd(&s.hist[b0], static_cast<std::uint32_t>(qsaWavePopc(m0)));
                rem &= ~m0;
                if (rem != 0ULL)
                {
                    const int fl1 = __ffsll(static_cast<unsigned long long>(rem)) - 1;
                    const std::uint32_t b1 = __shfl(b, fl1, kQsaWaveSize);
                    const QsaWaveMask m1 = qsaWaveBallot(v && (b == b1));
                    if (wave_lane == fl1)
                        atomicAdd(&s.hist[b1], static_cast<std::uint32_t>(qsaWavePopc(m1)));
                    rem &= ~m1;
                    if (rem != 0ULL && ((rem >> wave_lane) & QsaWaveMask{1}))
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
    mn = q8ReduceKeyWave(mn, true);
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

/**
 * @brief 16-lane zero-`ds_bpermute` DPP exact FP32 `4+5+4+1` refinement of `s.ambig_blk[0..n_buf-1]`
 *        with `DefIn` bypass and dynamic `dyn_tL` tightening.
 */
__device__ __forceinline__ void q8FlushRefineBuffer16(
    const QwenSparseIndexer &p, Q8RefineBankStorage &s, const float *sQ,
    int &n_buf, int &bank_sz, int &bank_act, std::uint64_t &min_key, std::uint32_t &dyn_tL)
{
    const int tid = int(threadIdx.x);
    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};
    const int sub_lane = tid & 15;
    const int sub_grp = tid >> 4;
    const float *qA = sQ + sub_lane;
    const float *qB = sQ + sub_lane + 16;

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
        // Issue all 8 loads together up front so both halves overlap in flight.
        const float k0 = kp[0], k1 = kp[32], k2 = kp[64], k3 = kp[96];
        const float k4 = kp[16], k5 = kp[48], k6 = kp[80], k7 = kp[112];
        float a0 = fmaf(qA[96],  k3, fmaf(qA[64],  k2, fmaf(qA[32],  k1, fmaf(qA[0],   k0, 0.0f))));
        float a1 = fmaf(qA[224], k3, fmaf(qA[192], k2, fmaf(qA[160], k1, fmaf(qA[128], k0, 0.0f))));
        float a2 = fmaf(qA[352], k3, fmaf(qA[320], k2, fmaf(qA[288], k1, fmaf(qA[256], k0, 0.0f))));
        float a3 = fmaf(qA[480], k3, fmaf(qA[448], k2, fmaf(qA[416], k1, fmaf(qA[384], k0, 0.0f))));
        a0 += fmaf(qB[96],  k7, fmaf(qB[64],  k6, fmaf(qB[32],  k5, fmaf(qB[0],   k4, 0.0f))));
        a1 += fmaf(qB[224], k7, fmaf(qB[192], k6, fmaf(qB[160], k5, fmaf(qB[128], k4, 0.0f))));
        a2 += fmaf(qB[352], k7, fmaf(qB[320], k6, fmaf(qB[288], k5, fmaf(qB[256], k4, 0.0f))));
        a3 += fmaf(qB[480], k7, fmaf(qB[448], k6, fmaf(qB[416], k5, fmaf(qB[384], k4, 0.0f))));
        const float v0 = reduce16ExactLane0(a0);
        const float v1 = reduce16ExactLane0(a1);
        const float v2 = reduce16ExactLane0(a2);
        const float v3 = reduce16ExactLane0(a3);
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
    {
        q8CompactBank512(s, bank_sz, bank_act, min_key);
        const std::uint32_t tightened = static_cast<std::uint32_t>(min_key >> 48);
        if (tightened > dyn_tL)
            dyn_tL = tightened;
    }
}

// ============================================================================
// Multi-CTA (P-way parallel per row) path for M <= 16 and terminal_row_only
// ============================================================================

/**
 * @brief Fused single-row `FP32 Q x K8` screener + dual 992-bin LDS histogram for multi-CTA `M = 1`
 *        and `terminal_row_only` decode (`19,600 B` LDS -> `3 CTAs/CU`, `0 B` spills on gfx906 & gfx1100).
 * @details Eliminates the standalone `histBF16Dual992MultiCTAKernel` launch and global `p.scores` re-read
 * by accumulating `(lo16, hi16)` histograms directly in LDS across `KChunk` pools before flushing non-zero
 * bins via `atomicAdd` into `p.selected[row, 0..1983]`.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 3) void screenPoolsFP32SingleRow256FusedHist(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row = p.terminal_row_only ? (r.live_rows - 1) : 0;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.x) * KChunk;
    if (k_start >= blocks)
        return;
    const int k_end = (k_start + KChunk < blocks) ? (k_start + KChunk) : blocks;

    __shared__ __align__(16) float sQ[4][128];         // 2,048 B
    __shared__ __align__(16) std::uint32_t sK[64][33]; // 8,448 B
    __shared__ __align__(16) float4 sKm[64];           // 1,024 B
    __shared__ __align__(16) QsaFP32RowMetaLDS sMeta;  //   144 B
    __shared__ __align__(16) std::uint32_t sHLo[992];  // 3,968 B
    __shared__ __align__(16) std::uint32_t sHHi[992];  // 3,968 B -> 19,600 B total (3 CTAs/CU)

    const int tid = int(threadIdx.x);
    const int wave_lane = tid % kQsaWaveSize;
    const float *qb = p.prepared_query + std::size_t(row) * 512;
    reinterpret_cast<float *>(sQ)[tid] = qb[tid];
    reinterpret_cast<float *>(sQ)[tid + 256] = qb[tid + 256];
    if (tid < 248)
    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4 *>(sHLo)[tid] = z4;
        reinterpret_cast<uint4 *>(sHHi)[tid] = z4;
    }
    if (tid < 16)
    {
        const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[row];
        constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
        sMeta.sub_l2_l1[tid] = make_float2(
            tid ? gm.sub_q_l2[tid] * kRadScale : 0.0f,
            tid ? gm.sub_q_l1[tid] * kRadScale : 0.0f);
        if (tid == 0)
        {
            sMeta.eps_q = (64.0f * 0x1.0p-24f) * gm.sum_q_l2 * kQsaInvSqrt128Hi;
            sMeta.flags = gm.flags;
        }
    }

    const int kl = tid >> 2;
    const int sub4 = tid & 3;
    const auto *q0_4 = reinterpret_cast<const float4 *>(sQ[0]);
    const auto *q1_4 = reinterpret_cast<const float4 *>(sQ[1]);
    const auto *q2_4 = reinterpret_cast<const float4 *>(sQ[2]);
    const auto *q3_4 = reinterpret_cast<const float4 *>(sQ[3]);
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);
    std::uint32_t zlo = 0u, zhi = 0u;

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 64)
    {
        const int tlen = (k_end - tb < 64) ? (k_end - tb) : 64;
        {
            const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
            uint2 pfK[4];
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                pfK[it] = (pk_l < tlen) ? baseRec[pk_l * 17 + w2] : make_uint2(0u, 0u);
            }
            const uint2 pfKm = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                sK[pk_l][w2 * 2 + 0] = pfK[it].x;
                sK[pk_l][w2 * 2 + 1] = pfK[it].y;
            }
            if (tid < 64)
                sKm[tid] = qsaDecodeKeyMeta(pfKm);
        }
        __syncthreads();

        if (kl < tlen)
        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int w_beg = sub4 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int w = w_beg + j;
                const std::uint32_t kw = sK[kl][w];
                const float k0 = static_cast<float>(static_cast<std::int8_t>(kw & 0xffu));
                const float k1 = static_cast<float>(static_cast<std::int8_t>((kw >> 8) & 0xffu));
                const float k2 = static_cast<float>(static_cast<std::int8_t>((kw >> 16) & 0xffu));
                const float k3 = static_cast<float>(static_cast<std::int8_t>(kw >> 24));
                const float4 q0 = q0_4[w];
                d0 = fmaf(q0.w, k3, fmaf(q0.z, k2, fmaf(q0.y, k1, fmaf(q0.x, k0, d0))));
                const float4 q1 = q1_4[w];
                d1 = fmaf(q1.w, k3, fmaf(q1.z, k2, fmaf(q1.y, k1, fmaf(q1.x, k0, d1))));
                const float4 q2 = q2_4[w];
                d2 = fmaf(q2.w, k3, fmaf(q2.z, k2, fmaf(q2.y, k1, fmaf(q2.x, k0, d2))));
                const float4 q3 = q3_4[w];
                d3 = fmaf(q3.w, k3, fmaf(q3.z, k2, fmaf(q3.y, k1, fmaf(q3.x, k0, d3))));
            }
            d0 += __shfl_xor(d0, 2, kQsaWaveSize);
            d1 += __shfl_xor(d1, 2, kQsaWaveSize);
            d2 += __shfl_xor(d2, 2, kQsaWaveSize);
            d3 += __shfl_xor(d3, 2, kQsaWaveSize);
            d0 += __shfl_xor(d0, 1, kQsaWaveSize);
            d1 += __shfl_xor(d1, 1, kQsaWaveSize);
            d2 += __shfl_xor(d2, 1, kQsaWaveSize);
            d3 += __shfl_xor(d3, 1, kQsaWaveSize);
            if (sub4 == 0)
            {
                const std::uint32_t pk = qsaPackFP32Joint16BF16(sMeta, sKm[kl], d0, d1, d2, d3);
                packed_out[tb + kl] = pk;
                const std::uint32_t blo = q8Bf16ToBin992(pk & 0xffffu);
                const std::uint32_t bhi = q8Bf16ToBin992(pk >> 16);
                if (blo == 0u) ++zlo; else atomicAdd(&sHLo[blo], 1u);
                if (bhi == 0u) ++zhi; else atomicAdd(&sHHi[bhi], 1u);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
    {
        zlo += __shfl_xor(zlo, off, kQsaWaveSize);
        zhi += __shfl_xor(zhi, off, kQsaWaveSize);
    }
    if (wave_lane == 0)
    {
        if (zlo != 0u) atomicAdd(&sHLo[0], zlo);
        if (zhi != 0u) atomicAdd(&sHHi[0], zhi);
    }
    __syncthreads();

    auto *gHLo = reinterpret_cast<std::uint32_t *>(p.selected + std::size_t(row) * QwenSparseSelected);
    auto *gHHi = gHLo + 992;
    for (int i = tid; i < 992; i += 256)
    {
        const std::uint32_t vlo = sHLo[i];
        const std::uint32_t vhi = sHHi[i];
        if (vlo != 0u) atomicAdd(&gHLo[i], vlo);
        if (vhi != 0u) atomicAdd(&gHHi[i], vhi);
    }
}

/**
 * @brief Stage M1: P CTAs/row accumulate dual 992-bin (2-BF16-ULP) `lo16` and `hi16` histograms
 *        into `p.selected[row, 0..991]` and `p.selected[row, 992..1983]`.
 */
__global__ __launch_bounds__(256, 4) void histBF16Dual992MultiCTAKernel(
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

    __shared__ __align__(16) std::uint32_t sHLo[992];
    __shared__ __align__(16) std::uint32_t sHHi[992];
    const int tid = int(threadIdx.x);
    const int wave_lane = tid % kQsaWaveSize;
    // 992 uints = 248 uint4s -> 1 iteration per thread vs 4 scalar iterations.
    if (tid < 248)
    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4 *>(sHLo)[tid] = z4;
        reinterpret_cast<uint4 *>(sHHi)[tid] = z4;
    }
    __syncthreads();

    const auto *pk = reinterpret_cast<const std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);
    std::uint32_t zlo = 0u, zhi = 0u;
    auto accW = [&](std::uint32_t w) __attribute__((always_inline)) {
        const std::uint32_t blo = q8Bf16ToBin992(w & 0xffffu);
        const std::uint32_t bhi = q8Bf16ToBin992(w >> 16);
        if (blo == 0u) ++zlo; else atomicAdd(&sHLo[blo], 1u);
        if (bhi == 0u) ++zhi; else atomicAdd(&sHHi[bhi], 1u);
    };
    // Alignment-safe uint4 vectorized streaming across arbitrary `block_capacity` and `[beg, end)` slices.
    const int misalign = static_cast<int>((reinterpret_cast<std::uintptr_t>(pk) >> 2u) & 3u);
    const int aligned_beg = ((beg + misalign + 3) & ~3) - misalign;
    const int aligned_end = ((end + misalign) & ~3) - misalign;
    const int eff_beg = (aligned_beg < end) ? aligned_beg : end;
    if (aligned_end > eff_beg)
    {
        if (beg + tid < eff_beg)
            accW(pk[beg + tid]);
        const int n4 = (aligned_end - eff_beg) >> 2;
        const auto *pk4 = reinterpret_cast<const uint4 *>(pk + eff_beg);
        for (int i = tid; i < n4; i += 256)
        {
            const uint4 v = pk4[i];
            accW(v.x);
            accW(v.y);
            accW(v.z);
            accW(v.w);
        }
        if (aligned_end + tid < end)
            accW(pk[aligned_end + tid]);
    }
    else
    {
        for (int blk = beg + tid; blk < end; blk += 256)
            accW(pk[blk]);
    }
    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
    {
        zlo += __shfl_xor(zlo, off, kQsaWaveSize);
        zhi += __shfl_xor(zhi, off, kQsaWaveSize);
    }
    if (wave_lane == 0)
    {
        if (zlo != 0u) atomicAdd(&sHLo[0], zlo);
        if (zhi != 0u) atomicAdd(&sHHi[0], zhi);
    }
    __syncthreads();

    auto *gHLo = reinterpret_cast<std::uint32_t *>(p.selected + std::size_t(row) * QwenSparseSelected);
    auto *gHHi = gHLo + 992;
    for (int i = tid; i < 992; i += 256)
    {
        const std::uint32_t vlo = sHLo[i];
        const std::uint32_t vhi = sHHi[i];
        if (vlo != 0u) atomicAdd(&gHLo[i], vlo);
        if (vhi != 0u) atomicAdd(&gHHi[i], vhi);
    }
}

/**
 * @brief Stage M2: P CTAs/row refine ONLY ambiguous pools (`hi16 >= dyn_tL && lo16 <= t_H`) via
 *        16-lane DPP exact FP32 `4+5+4+1`, bypassing `DefIn` (`lo16 > t_H`) without reading `pooled_keys`.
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
            sel_row[1984 + part] = 0;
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
    const auto *gHLo = reinterpret_cast<const std::uint32_t *>(sel_row);
    const auto *gHHi = gHLo + 992;
    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    // Parallel 2-wave gHLo (wave 0) + gHHi (wave 1) suffix scan: 1 barrier instead of 3, uint4 loads on wave64.
    if (wave_id < 2)
    {
        const std::uint32_t *hist = (wave_id == 0) ? gHLo : gHHi;
        const bool upper = (wave_id == 1);
        if constexpr (kQsaWaveSize >= 64)
        {
            std::uint32_t tot = 0u;
            struct alignas(4) QsaU32x4 { std::uint32_t x, y, z, w; };
            QsaU32x4 b0{}, b1{}, b2{}, b3{};
            if (wave_lane < 62)
            {
                // `QwenSparseSelected == 2051` (8,204 B, 4B-aligned row stride); alignas(4) emits dwordx4 UB-free.
                const auto *h4 = reinterpret_cast<const QsaU32x4 *>(hist + wave_lane * 16);
                b0 = h4[0]; b1 = h4[1]; b2 = h4[2]; b3 = h4[3];
                tot = (b0.x + b0.y + b0.z + b0.w) + (b1.x + b1.y + b1.z + b1.w) +
                      (b2.x + b2.y + b2.z + b2.w) + (b3.x + b3.y + b3.z + b3.w);
            }
            std::uint32_t suf = tot;
            #pragma unroll
            for (int d = 1; d <= 32; d <<= 1)
            {
                const auto o = __shfl_down(suf, d, 64);
                if (wave_lane + d < 64)
                    suf += o;
            }
            const auto parent_total = __shfl(suf, 0, 64);
            require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
            std::uint32_t gt = suf - tot;
            if (gt < static_cast<std::uint32_t>(QwenSparseBlocks) &&
                static_cast<std::uint32_t>(QwenSparseBlocks) <= suf)
            {
                const std::uint32_t arr[16] = {
                    b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w,
                    b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w};
                int sel = -1;
                for (int i = 15; i >= 0; --i)
                {
                    if (sel < 0)
                    {
                        if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + arr[i])
                            sel = i;
                        else
                            gt += arr[i];
                    }
                }
                require(sel >= 0);
                const int bin = wave_lane * 16 + sel;
                const int val = upper
                    ? ((bin >= 991) ? 0x7f80 : (0x3b80 + (bin << 1) + 1))
                    : ((bin <= 0) ? 0x0000 : (0x3b80 + (bin << 1)));
                if (upper) s.rank = val; else s.shift = val;
            }
        }
        else
        {
            std::uint32_t tot = 0u;
            for (int i = 0; i < 31; ++i)
                tot += hist[wave_lane * 31 + i];
            std::uint32_t suf = tot;
            #pragma unroll
            for (int d = 1; d <= 16; d <<= 1)
            {
                const auto o = __shfl_down(suf, d, 32);
                if (wave_lane + d < 32)
                    suf += o;
            }
            const auto parent_total = __shfl(suf, 0, 32);
            require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
            std::uint32_t gt = suf - tot;
            if (gt < static_cast<std::uint32_t>(QwenSparseBlocks) &&
                static_cast<std::uint32_t>(QwenSparseBlocks) <= suf)
            {
                int sel = -1;
                for (int i = 30; i >= 0; --i)
                {
                    const std::uint32_t cv = hist[wave_lane * 31 + i];
                    if (sel < 0)
                    {
                        if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + cv)
                            sel = i;
                        else
                            gt += cv;
                    }
                }
                require(sel >= 0);
                const int bin = wave_lane * 31 + sel;
                const int val = upper
                    ? ((bin >= 991) ? 0x7f80 : (0x3b80 + (bin << 1) + 1))
                    : ((bin <= 0) ? 0x0000 : (0x3b80 + (bin << 1)));
                if (upper) s.rank = val; else s.shift = val;
            }
        }
    }
    __syncthreads();
    std::uint32_t dyn_tL = static_cast<std::uint32_t>(s.shift);
    const std::uint32_t t_H_val = static_cast<std::uint32_t>(s.rank);

    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};
    auto *pk = reinterpret_cast<std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);

    int bank_sz = 0, bank_act = 0, n_buf = 0;
    std::uint64_t min_key = 0ULL;
    int iter = 0;
    for (int base = beg; base < end; base += 256, ++iter)
    {
        const int blk = base + tid;
        const bool v = blk < end;
        const std::uint32_t w = v ? pk[blk] : 0u;
        const bool pass = v && ((w >> 16) >= dyn_tL);
        const bool def_in = pass && ((w & 0xffffu) > t_H_val);
        const QsaWaveMask pm = qsaWaveBallot(pass);
        const int wc_off = (iter & 1) * kQsaWaves256;
        if (wave_lane == 0)
            s.wave_cnt[wc_off + wave_id] = static_cast<std::uint32_t>(qsaWavePopc(pm));
        __syncthreads();
        int before = qsaWavePopc(pm & prior_wave), total = 0;
        #pragma unroll
        for (int wv = 0; wv < kQsaWaves256; ++wv)
        {
            const int wc = static_cast<int>(s.wave_cnt[wc_off + wv]);
            if (wv < wave_id) before += wc;
            total += wc;
        }
        if (total > 0)
        {
            if (n_buf + total > 256)
                q8FlushRefineBuffer16(p, s, sQ, n_buf, bank_sz, bank_act, min_key, dyn_tL);
            if (pass)
                s.ambig_blk[n_buf + before] = static_cast<std::int32_t>(
                    static_cast<std::uint32_t>(blk) | (def_in ? 0x80000000u : 0u));
            n_buf += total;
        }
    }
    __syncthreads();
    if (n_buf > 0)
        q8FlushRefineBuffer16(p, s, sQ, n_buf, bank_sz, bank_act, min_key, dyn_tL);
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
        sel_row[1984 + part] = bank_sz;
}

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

/** @brief Stage M3: 1 CTA/row merges `P` disjoint ascending refined key slices -> final `p.selected`. */
__global__ __launch_bounds__(256, 3) void mergeSlicesMultiCTAKernel(
    QwenSparseIndexer p, int P, int slice_cap)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    require(P >= 1 && P <= 16);
    const int tid = int(threadIdx.x);
    int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    row = __builtin_amdgcn_readfirstlane(row);
#endif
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
    int visible = r.prefix_tokens + row + 1;
#if defined(__HIP_DEVICE_COMPILE__)
    visible = __builtin_amdgcn_readfirstlane(visible);
#endif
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
    __shared__ int sOff[17];
    std::int32_t *output = p.selected + std::size_t(row) * QwenSparseSelected;
    if (tid < 16)
    {
        const int cnt = (tid < P) ? output[1984 + tid] : 0;
        int inc = cnt;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1)
        {
            const int o = __shfl_up(inc, d, 16);
            if (tid >= d)
                inc += o;
        }
        sOff[tid] = inc - cnt;
        if (tid == 15)
            sOff[16] = inc;
    }
    if (tid == 0)
    {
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

    struct alignas(4) QsaU32x2 { std::uint32_t lo, hi; };
    auto loadSliceKey = [&](int g) __attribute__((always_inline)) -> std::uint64_t {
        int part = 0;
        if (g >= sOff[part + 8]) part += 8;
        if (g >= sOff[part + 4]) part += 4;
        if (g >= sOff[part + 2]) part += 2;
        if (g >= sOff[part + 1]) part += 1;
        const int loc = g - sOff[part];
        const auto *src64 = reinterpret_cast<const QsaU32x2 *>(pk + part * slice_cap);
        const QsaU32x2 v = src64[loc];
        return static_cast<std::uint64_t>(v.lo) | (static_cast<std::uint64_t>(v.hi) << 32);
    };

    int bank_sz = 0, bank_act = 0;
    std::uint64_t min_key = 0ULL;
    if (N <= 1024)
    {
        // 1-pass direct ingest into s.bank[0]: skips h1024 pass, 2nd global read, and ballot filter.
        for (int g = tid; g < N; g += 256)
            s.bank[0][g] = loadSliceKey(g);
        bank_sz = N;
        __syncthreads();
        require(bank_sz >= QwenSparseBlocks);
        if (bank_sz > QwenSparseBlocks)
            q8CompactBank512(s, bank_sz, bank_act, min_key);
    }
    else
    {
        // Sound 1-pass 1024-bin BF16 lower-bound pre-filter (overlaid on s.bank[1], 0B extra LDS)
        // with thread-local z0 + zmax (DefIn 0x7f80) coalescing to eliminate LDS atomic serialization.
        auto *h1024 = reinterpret_cast<std::uint32_t *>(s.bank[1]);
        for (int i = tid; i < 1024; i += 256)
            h1024[i] = 0u;
        __syncthreads();
        std::uint32_t z0 = 0u, zmax = 0u;
        for (int g = tid; g < N; g += 256)
        {
            const std::uint64_t val = loadSliceKey(g);
            const std::uint32_t bin = q8Bf16ToBin1024(static_cast<std::uint32_t>(val >> 48));
            if (bin == 0u) ++z0;
            else if (bin == 1023u) ++zmax;
            else atomicAdd(&h1024[bin], 1u);
        }
        #pragma unroll
        for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
        {
            z0 += __shfl_xor(z0, off, kQsaWaveSize);
            zmax += __shfl_xor(zmax, off, kQsaWaveSize);
        }
        if (wave_lane == 0)
        {
            if (z0 != 0u) atomicAdd(&h1024[0], z0);
            if (zmax != 0u) atomicAdd(&h1024[1023], zmax);
        }
        __syncthreads();
        const std::uint32_t bf16_cut = q8FindHistBF16_1024(h1024, s.shift, false);
        if (tid == 0)
        {
            ++s.obs_compactions;
            s.obs_compacted_keys += static_cast<std::uint64_t>(N);
        }
        const std::uint64_t cut64 = static_cast<std::uint64_t>(bf16_cut) << 48;

        for (int base = 0; base < N; base += 256)
        {
            const int g = base + tid;
            const bool v = g < N;
            const std::uint64_t val = v ? loadSliceKey(g) : 0ULL;
            const bool keep = v && (min_key != 0ULL ? (val > min_key) : (val >= cut64));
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
        __syncthreads();
        require(bank_sz >= QwenSparseBlocks);
        if (bank_sz > QwenSparseBlocks)
            q8CompactBank512(s, bank_sz, bank_act, min_key);
    }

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
// M=1 2-Kernel Cooperative Decode Indexer (FP32 Q x K8 + Dynamic Live-Block Slices)
// ============================================================================

/**
 * @brief Device-wide one-shot arrival barrier for cooperative M=1 QSA indexer phases.
 * @details Uses GFX9 scalar global-coherent atomics + `s_sleep(1)` (KFD CWSR preemption safe)
 *          + `buffer_wbinvl1_vol` / `s_dcache_inv` when waiting, and RDNA3 agent-scope acquire/release
 *          atomics on non-GFX9 targets. Non-waiting CTAs (`wait_for_all == false`) arrive and exit
 *          immediately without spinning.
 */
__device__ __forceinline__ void qsaGridArriveWait(
    std::uint32_t *bar, unsigned expected, bool wait_for_all) noexcept
{
#if defined(__HIP_DEVICE_COMPILE__)
    if (expected <= 1u)
    {
        __syncthreads();
        return;
    }
#if defined(__GFX9__)
    __asm__ volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
    __syncthreads();
    if (__builtin_amdgcn_readfirstlane(threadIdx.x) < 64u)
    {
        unsigned inc = 1u;
        __asm__ volatile("s_atomic_add %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                         : "+s"(inc) : "s"(bar) : "memory");
        if (wait_for_all)
        {
            if ((inc + 1u) < expected)
            {
                while (true)
                {
                    unsigned cur = 0u;
                    __asm__ volatile("s_load_dword %0, %1, 0x0 glc\n\ts_waitcnt lgkmcnt(0)"
                                     : "=s"(cur) : "s"(bar) : "memory");
                    if (cur >= expected)
                        break;
                    __builtin_amdgcn_s_sleep(1);
                }
            }
            __asm__ volatile("buffer_wbinvl1_vol\n\ts_dcache_inv\n\ts_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }
    if (wait_for_all)
        __syncthreads();
#else
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0u)
    {
        const unsigned old = __hip_atomic_fetch_add(bar, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        if (wait_for_all && (old + 1u) < expected)
        {
            while (__hip_atomic_load(bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < expected)
                __builtin_amdgcn_s_sleep(1);
        }
    }
    if (wait_for_all)
    {
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
#endif
#else
    (void)bar; (void)expected; (void)wait_for_all;
#endif
}

/**
 * @brief M=1 Fused Stage 1: prepare completed pool (CTA 0) + all 4 query heads, FP32 Joint-16
 *        query metadata, dual-992 histogram clear, and cooperative barrier clear (CTA 1).
 * @tparam RankingOnly Original query-demand policy matching `preparePoolsAndQueries`.
 * @details Collapses `preparePoolsAndQueries<<<5,128>>>` + `prepareQueryQ8Kernel<true,1><<<1,128>>>`
 *          into 1 launch (`<<<2,128>>>`). Also clears `p.selected[1984..2007]` (slice counts and
 *          one-shot arrival barrier words `selected[2000..2001]`) with zero extra workspace memory.
 */
template <bool RankingOnly>
__global__ __launch_bounds__(128, 4) void preparePoolsAndQueryQ8M1FusedKernel(
    QwenSparseIndexer p, ProjectionRowWork queryWork)
{
    __shared__ float sPool[128];
    const int bid = int(blockIdx.x);
    if (bid == 0)
    {
        preparePoolBlock(p, 0, sPool);
        return;
    }

    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int blocks = (r.prefix_tokens + 1) / 4;
    const int d = int(threadIdx.x);

    if (bid == 2)
    {
        if (blocks <= QwenSparseBlocks)
            return;
        if (blocks <= 1024)
        {
            // Direct exact top-512 path only uses barrier word [2000..2007]; zeroing 8 ints
            // avoids the 8 KiB dual-histogram clear completely.
            if (d < 8)
                p.selected[2000 + d] = 0;
            return;
        }
        // Clear gHLo[0..991], gHHi[992..1983], slice_cnt[1984..1999], and barrier words [2000..2007]
        // (2008 ints = 502 4B-aligned quads). Safe because merge writes final 2048+ indices after bar1.
        struct alignas(4) QsaU32x4 { std::uint32_t x, y, z, w; };
        auto *hist4 = reinterpret_cast<QsaU32x4 *>(p.selected);
        constexpr QsaU32x4 z4{0u, 0u, 0u, 0u};
        #pragma unroll
        for (int i = d; i < 502; i += 128)
            hist4[i] = z4;
        return;
    }
    if (bid != 1)
        return;

    constexpr int kWaves128 = 128 / kQsaWaveSize;
    __shared__ float sQ[4][128];
    __shared__ float sHeadWave[kWaves128][4];
    __shared__ float sQL2[16];
    __shared__ std::uint32_t sBad;

    const int wave_id = d / kQsaWaveSize;
    const int wave_lane = d % kQsaWaveSize;
    if (d == 0)
        sBad = 0u;

    // All 4 M=1 indexer query heads share the exact same position, weight, and rotary factors.
    // Computing rotaryFactors ONCE and iterating non-unrolled (#pragma unroll 1) collapses
    // 12 inlined IEEE sin/cos copies (~52 KiB I-cache bloat) into 1 (~7 KiB) while preserving
    // bit-exact 0-ULP query preparation and eliminating the global readback for query_q8_meta.
    const bool active_row = (!RankingOnly) || queryWork.rowIsActive(0);
    bool any_nf = false;
    if (active_row)
    {
        const int position = r.position_origin + r.prefix_tokens;
        require(position >= 0 && (p.rotary_source != QwenSparseRotarySource::TablePlanes || position < p.position_capacity));
        const auto repr = p.representation;
        const float q_weight = p.query_norm[d];
        float cosine = 1.0f, sine = 0.0f;
        if (d < p.rotary_dim)
        {
            const int half = p.rotary_dim >> 1;
            const int pair = (p.rotary_dim == 64) ? (d & 31) : (d % half);
            float nativeCosine, nativeSine;
            detail::rotaryFactors(p.rotary_source, p.cosine, p.sine, position, pair, p.rotary_dim, p.rope_theta,
                nativeCosine, nativeSine, reinterpret_cast<const float *>(&p.inverse_frequencies));
            cosine = detail::roundRepresentation(nativeCosine, repr);
            sine = detail::roundRepresentation(nativeSine, repr);
        }

        #pragma unroll 1
        for (int h = 0; h < 4; ++h)
        {
            if constexpr (RankingOnly)
                if (!queryWork.rowIsActive(h))
                    continue;
            const float value = detail::roundRepresentation(p.query[std::size_t(h) * 128 + d], repr);
            sPool[d] = value * value;
            __syncthreads();
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__GFX8__) || defined(__GFX9__) || \
     (defined(__AMDGCN_WAVEFRONT_SIZE__) && (__AMDGCN_WAVEFRONT_SIZE__ == 64)))
            if (d < 64)
            {
                float acc = sPool[d] + sPool[d + 64];
                acc += __shfl_xor(acc, 32, 64);
                acc += __shfl_xor(acc, 16, 64);
#if defined(__gfx906__)
                acc += dppRowShl<0x108>(acc);
                acc += dppRowShl<0x104>(acc);
                acc += dppRowShl<0x102>(acc);
                acc += dppRowShl<0x101>(acc);
#else
                acc += __shfl_xor(acc, 8, 64);
                acc += __shfl_xor(acc, 4, 64);
                acc += __shfl_xor(acc, 2, 64);
                acc += __shfl_xor(acc, 1, 64);
#endif
                if (d == 0) sPool[0] = acc;
            }
#else
            if (d < 64) sPool[d] += sPool[d + 64];
            __syncthreads();
            if (d < 32)
            {
                float acc = sPool[d] + sPool[d + 32];
                acc += __shfl_xor(acc, 16, 32);
                acc += __shfl_xor(acc, 8, 32);
                acc += __shfl_xor(acc, 4, 32);
                acc += __shfl_xor(acc, 2, 32);
                acc += __shfl_xor(acc, 1, 32);
                if (d == 0) sPool[0] = acc;
            }
#endif
            __syncthreads();
            const float inverse = 1.0f / sqrtf(sPool[0] / 128.0f + p.norm_epsilon);
            const float normalized = detail::roundRepresentation((value * inverse) * q_weight, repr);
            float partner = 0.0f;
            if (p.rotary_dim == 64)
            {
                const float swapped = __shfl_xor(normalized, 32, 64);
                partner = (d < 32) ? -swapped : swapped;
            }
            else if (p.rotary_dim > 0)
            {
                __syncthreads();
                sPool[d] = normalized;
                __syncthreads();
                if (d < p.rotary_dim)
                {
                    const int half = p.rotary_dim >> 1;
                    partner = (d < half) ? -sPool[d + half] : sPool[d - half];
                }
            }
            float qv = normalized;
            if (d < p.rotary_dim)
            {
                const float first = detail::roundRepresentation(normalized * cosine, repr);
                const float second = detail::roundRepresentation(partner * sine, repr);
                qv = detail::roundRepresentation(first + second, repr);
            }
            require(isfinite(qv));
            p.prepared_query[std::size_t(h) * 128 + d] = qv;
            sQ[h][d] = qv;
            if (blocks > 1024)
            {
                if (!isfinite(qv))
                    any_nf = true;
                const float wmax = qsaWaveMax(fabsf(qv));
                if (wave_lane == 0)
                    sHeadWave[wave_id][h] = wmax;
            }
            __syncthreads();
        }
    }

    // For blocks <= 1024, screenRefineMergeM1CoopKernel uses either the trivial <=512 bypass
    // or the direct exact FP32 top-512 path and never reads query_q8_meta.
    if (blocks <= 1024)
        return;

    if (qsaWaveBallot(any_nf) != QsaWaveMask{0} && wave_lane == 0)
        atomicOr(&sBad, 1u);
    __syncthreads();

    QwenSparseQueryQ8Meta *meta = p.query_q8_meta;
    if (d == 0)
    {
        bool bad_q = false;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            float max_abs = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves128; ++w)
                max_abs = fmaxf(max_abs, sHeadWave[w][h]);
            if (!isfinite(max_abs) || max_abs > 1.0e18f)
                bad_q = true;
            meta->q_scale[h] = 0.0f;
            meta->q2_scale[h] = 0.0f;
        }
        meta->sub_q_l2[0] = 0.0f;
        meta->sub_q_l1[0] = 0.0f;
        meta->sub_u_l2[0] = 0.0f;
        meta->sub_eq_l2[0] = 0.0f;
        sQL2[0] = 0.0f;
        if (bad_q)
            atomicOr(&sBad, 1u);
    }

    constexpr float k4Ulp = 4.0f * 0x1.0p-24f;
    const int m = d >> 3;
    const int lane8 = d & 7;
    float sum_q2 = 0.0f, sum_q1 = 0.0f;
    if (m >= 1)
    {
        #pragma unroll 4
        for (int i = lane8; i < 128; i += 8)
        {
            float sq = 0.0f, abs_sq = 0.0f;
            if (m & 1) { const float q = sQ[0][i]; sq += q; abs_sq += fabsf(q); }
            if (m & 2) { const float q = sQ[1][i]; sq += q; abs_sq += fabsf(q); }
            if (m & 4) { const float q = sQ[2][i]; sq += q; abs_sq += fabsf(q); }
            if (m & 8) { const float q = sQ[3][i]; sq += q; abs_sq += fabsf(q); }
            const float sq_hi = fabsf(sq) + k4Ulp * abs_sq;
            float sq2 = sq_hi * sq_hi;
            if (sq_hi != 0.0f && !(sq2 > 0.0f))
                sq2 = 1.0e-30f;
            sum_q2 += sq2;
            sum_q1 += sq_hi;
        }
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1)
    {
        sum_q2 += __shfl_xor(sum_q2, off, kQsaWaveSize);
        sum_q1 += __shfl_xor(sum_q1, off, kQsaWaveSize);
    }
    if (m >= 1 && lane8 == 0)
    {
        const float ql2 = sqrtf(sum_q2) * 1.00002f;
        const float ql1 = sum_q1 * 1.00002f;
        if (!isfinite(ql2) || !isfinite(ql1))
            atomicOr(&sBad, 1u);
        meta->sub_q_l2[m] = ql2;
        meta->sub_q_l1[m] = ql1;
        meta->sub_u_l2[m] = ql2;
        meta->sub_eq_l2[m] = 0.0f;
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
 * @brief M=1 Fused Stage 2: cooperative FP32 Q x K8 screening + dynamic live-block P-way
 *        16-lane DPP exact refinement + CTA-0 merge -> bit-identical `p.selected`.
 * @details Collapses `screenPoolsFP32SingleRow256FusedHist` + `refineSliceMultiCTAKernel` +
 *          `mergeSlicesMultiCTAKernel` into one resident cooperative dispatch (`G <= min(32, safeCUs)`).
 *          - Phase 1 splits LIVE `blocks` evenly across all `G` CTAs (never capacity-strided).
 *          - Phase 2 dynamically slices LIVE `blocks` across `P_live` CTAs using a disjoint
 *            tail slice of `p.scores` when `((blocks+1)&~1) + P_live * dst_stride <= block_capacity`,
 *            falling back seamlessly to the exact capacity-safe in-place `P` layout at high fill.
 *          - Non-participating CTAs exit immediately after arrival at `bar0`/`bar1`.
 *          - Static LDS overlays Phase 1 and Phase 2/3 via union (~20.8 KiB total -> 0 B spills).
 */
__global__ __launch_bounds__(256, 2) void screenRefineMergeM1CoopKernel(QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    const int bid = int(blockIdx.x);
    const int G = int(gridDim.x);
    const int tid = int(threadIdx.x);

    if (r.live_rows <= 0)
    {
        if (bid == 0 && tid == 0)
        {
            p.selected_count[0] = 0;
            if (p.selection_observations)
                p.selection_observations[0] = {0, 0, 0, 0};
        }
        return;
    }
    const int visible = r.prefix_tokens + 1;
    const int blocks = visible / 4;
    if (blocks <= QwenSparseBlocks)
    {
        if (bid == 0)
        {
            for (int token = tid; token < visible; token += 256)
                p.selected[token] = token;
            if (tid == 0)
            {
                p.selected_count[0] = visible;
                if (p.selection_observations)
                    p.selection_observations[0] = {0, 0, 0, 0};
            }
        }
        return;
    }

    __shared__ __align__(16) float sQ[4][128]; // 2,048 B retained across Phase 1 & Phase 2
    union QsaM1CoopSmem
    {
        struct
        {
            std::uint32_t sK[64][33]; // 8,448 B
            float4 sKm[64];           // 1,024 B
            QsaFP32RowMetaLDS sMeta;  //   144 B
            std::uint32_t sHLo[992];  // 3,968 B
            std::uint32_t sHHi[992];  // 3,968 B -> 17,552 B
        } scr;
        struct
        {
            Q8RefineBankStorage s;    // ~18,672 B
            int sOff[17];             //      68 B
        } ref;
    };
    __shared__ __align__(16) QsaM1CoopSmem smem;

    const int wave_id = tid / kQsaWaveSize;
    const int wave_lane = tid % kQsaWaveSize;
    const float *qb = p.prepared_query;
    reinterpret_cast<float *>(sQ)[tid] = qb[tid];
    reinterpret_cast<float *>(sQ)[tid + 256] = qb[tid + 256];
    std::int32_t *sel_row = p.selected;
    auto *pk = reinterpret_cast<std::uint32_t *>(p.scores);

    int bank_sz = 0, bank_act = 0;
    std::uint64_t min_key = 0ULL;

    if (blocks <= 1024)
    {
        // Direct exact FP32 top-512 path for 512 < blocks <= 1024 (2K..4K context):
        // bypasses Q8 screening, 1,984-bin global histogram atomics, and Phase 2 refinement
        // while executing the exact 16-lane DPP 4+5+4+1 FP32 oracle arithmetic and sharing
        // the single final q8CompactBank512 + p.selected writeback tail (bit-identical memcmp==0).
        const int active_direct = (G < ((blocks + 15) / 16)) ? G : ((blocks + 15) / 16);
        if (bid >= active_direct)
            return;
        __syncthreads();
        const int sub_lane = tid & 15;
        const int sub_grp = tid >> 4;
        const float *qA = &sQ[0][0] + sub_lane;
        const float *qB = qA + 16;
        #pragma unroll 1
        for (int b = bid * 16 + sub_grp; b < blocks; b += active_direct * 16)
        {
            const float *kp = p.pooled_keys + std::size_t(b) * 128 + sub_lane;
            const float k0 = kp[0], k1 = kp[32], k2 = kp[64], k3 = kp[96];
            const float k4 = kp[16], k5 = kp[48], k6 = kp[80], k7 = kp[112];
            float a0 = fmaf(qA[96],  k3, fmaf(qA[64],  k2, fmaf(qA[32],  k1, fmaf(qA[0],   k0, 0.0f))));
            float a1 = fmaf(qA[224], k3, fmaf(qA[192], k2, fmaf(qA[160], k1, fmaf(qA[128], k0, 0.0f))));
            float a2 = fmaf(qA[352], k3, fmaf(qA[320], k2, fmaf(qA[288], k1, fmaf(qA[256], k0, 0.0f))));
            float a3 = fmaf(qA[480], k3, fmaf(qA[448], k2, fmaf(qA[416], k1, fmaf(qA[384], k0, 0.0f))));
            a0 += fmaf(qB[96],  k7, fmaf(qB[64],  k6, fmaf(qB[32],  k5, fmaf(qB[0],   k4, 0.0f))));
            a1 += fmaf(qB[224], k7, fmaf(qB[192], k6, fmaf(qB[160], k5, fmaf(qB[128], k4, 0.0f))));
            a2 += fmaf(qB[352], k7, fmaf(qB[320], k6, fmaf(qB[288], k5, fmaf(qB[256], k4, 0.0f))));
            a3 += fmaf(qB[480], k7, fmaf(qB[448], k6, fmaf(qB[416], k5, fmaf(qB[384], k4, 0.0f))));
            const float v0 = reduce16ExactLane0(a0);
            const float v1 = reduce16ExactLane0(a1);
            const float v2 = reduce16ExactLane0(a2);
            const float v3 = reduce16ExactLane0(a3);
            if (sub_lane == 0)
            {
                float score = 0.0f;
                score += fmaxf(0.0f, v0);
                score += fmaxf(0.0f, v1);
                score += fmaxf(0.0f, v2);
                score += fmaxf(0.0f, v3);
                score *= kQsaInvSqrt128;
                require(isfinite(score));
                const std::uint64_t key = bounded_selection::key(detail::floatBits(score), static_cast<std::uint32_t>(b));
                pk[2 * b + 0] = static_cast<std::uint32_t>(key & 0xffffffffULL);
                pk[2 * b + 1] = static_cast<std::uint32_t>(key >> 32);
            }
        }
        qsaGridArriveWait(reinterpret_cast<std::uint32_t *>(sel_row + 2000), static_cast<unsigned>(active_direct), bid == 0);
        if (bid != 0)
            return;
        if (tid == 0)
        {
            smem.ref.s.obs_compactions = 0ULL;
            smem.ref.s.obs_compacted_keys = 0ULL;
            smem.ref.s.obs_radix_passes = 0ULL;
        }
        struct alignas(4) QsaU32x2 { std::uint32_t lo, hi; };
        const auto *src64 = reinterpret_cast<const QsaU32x2 *>(pk);
        for (int b = tid; b < blocks; b += 256)
        {
            const QsaU32x2 v = src64[b];
            smem.ref.s.bank[0][b] = static_cast<std::uint64_t>(v.lo) | (static_cast<std::uint64_t>(v.hi) << 32);
        }
        bank_sz = blocks;
        bank_act = 0;
        min_key = 0ULL;
        __syncthreads();
    }
    else
    {
    // Cap Phase 1 active CTAs to live 64-block tiles so idle CTAs never zero/flush 1,984 bins.
    const int active_p1 = (G < ((blocks + 63) / 64)) ? G : ((blocks + 63) / 64);
    if (bid >= active_p1)
        return;

    if (tid < 248)
    {
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4 *>(smem.scr.sHLo)[tid] = z4;
        reinterpret_cast<uint4 *>(smem.scr.sHHi)[tid] = z4;
    }
    if (tid < 16)
    {
        const QwenSparseQueryQ8Meta &gm = p.query_q8_meta[0];
        constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
        smem.scr.sMeta.sub_l2_l1[tid] = make_float2(
            tid ? gm.sub_q_l2[tid] * kRadScale : 0.0f,
            tid ? gm.sub_q_l1[tid] * kRadScale : 0.0f);
        if (tid == 0)
        {
            smem.scr.sMeta.eps_q = (64.0f * 0x1.0p-24f) * gm.sum_q_l2 * kQsaInvSqrt128Hi;
            smem.scr.sMeta.flags = gm.flags;
        }
    }
    __syncthreads();

    // ---- Phase 1: Dynamic live-block FP32 screening + dual-992 histogram flush ----
    const int k_start = (bid * blocks) / active_p1;
    const int k_end = ((bid + 1) * blocks) / active_p1;
    const int kl = tid >> 2;
    const int sub4 = tid & 3;
    const auto *q0_4 = reinterpret_cast<const float4 *>(sQ[0]);
    const auto *q1_4 = reinterpret_cast<const float4 *>(sQ[1]);
    const auto *q2_4 = reinterpret_cast<const float4 *>(sQ[2]);
    const auto *q3_4 = reinterpret_cast<const float4 *>(sQ[3]);
    std::uint32_t zlo = 0u, zhi = 0u;

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 64)
    {
        const int tlen = (k_end - tb < 64) ? (k_end - tb) : 64;
        {
            const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
            uint2 pfK[4];
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                pfK[it] = (pk_l < tlen) ? baseRec[pk_l * 17 + w2] : make_uint2(0u, 0u);
            }
            const uint2 pfKm = (tid < tlen) ? baseRec[tid * 17 + 16] : make_uint2(0u, 0x7c007c00u);
            #pragma unroll
            for (int it = 0; it < 4; ++it)
            {
                const int i = it * 256 + tid;
                const int pk_l = i >> 4;
                const int w2 = i & 15;
                smem.scr.sK[pk_l][w2 * 2 + 0] = pfK[it].x;
                smem.scr.sK[pk_l][w2 * 2 + 1] = pfK[it].y;
            }
            if (tid < 64)
                smem.scr.sKm[tid] = qsaDecodeKeyMeta(pfKm);
        }
        __syncthreads();

        if (kl < tlen)
        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int w_beg = sub4 * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int w = w_beg + j;
                const std::uint32_t kw = smem.scr.sK[kl][w];
                const float k0 = static_cast<float>(static_cast<std::int8_t>(kw & 0xffu));
                const float k1 = static_cast<float>(static_cast<std::int8_t>((kw >> 8) & 0xffu));
                const float k2 = static_cast<float>(static_cast<std::int8_t>((kw >> 16) & 0xffu));
                const float k3 = static_cast<float>(static_cast<std::int8_t>(kw >> 24));
                const float4 q0 = q0_4[w];
                d0 = fmaf(q0.w, k3, fmaf(q0.z, k2, fmaf(q0.y, k1, fmaf(q0.x, k0, d0))));
                const float4 q1 = q1_4[w];
                d1 = fmaf(q1.w, k3, fmaf(q1.z, k2, fmaf(q1.y, k1, fmaf(q1.x, k0, d1))));
                const float4 q2 = q2_4[w];
                d2 = fmaf(q2.w, k3, fmaf(q2.z, k2, fmaf(q2.y, k1, fmaf(q2.x, k0, d2))));
                const float4 q3 = q3_4[w];
                d3 = fmaf(q3.w, k3, fmaf(q3.z, k2, fmaf(q3.y, k1, fmaf(q3.x, k0, d3))));
            }
            d0 += __shfl_xor(d0, 2, kQsaWaveSize);
            d1 += __shfl_xor(d1, 2, kQsaWaveSize);
            d2 += __shfl_xor(d2, 2, kQsaWaveSize);
            d3 += __shfl_xor(d3, 2, kQsaWaveSize);
            d0 += __shfl_xor(d0, 1, kQsaWaveSize);
            d1 += __shfl_xor(d1, 1, kQsaWaveSize);
            d2 += __shfl_xor(d2, 1, kQsaWaveSize);
            d3 += __shfl_xor(d3, 1, kQsaWaveSize);
            if (sub4 == 0)
            {
                const std::uint32_t pv = qsaPackFP32Joint16BF16(smem.scr.sMeta, smem.scr.sKm[kl], d0, d1, d2, d3);
                pk[tb + kl] = pv;
                const std::uint32_t blo = q8Bf16ToBin992(pv & 0xffffu);
                const std::uint32_t bhi = q8Bf16ToBin992(pv >> 16);
                if (blo == 0u) ++zlo; else atomicAdd(&smem.scr.sHLo[blo], 1u);
                if (bhi == 0u) ++zhi; else atomicAdd(&smem.scr.sHHi[bhi], 1u);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
    {
        zlo += __shfl_xor(zlo, off, kQsaWaveSize);
        zhi += __shfl_xor(zhi, off, kQsaWaveSize);
    }
    if (wave_lane == 0)
    {
        if (zlo != 0u) atomicAdd(&smem.scr.sHLo[0], zlo);
        if (zhi != 0u) atomicAdd(&smem.scr.sHHi[0], zhi);
    }
    __syncthreads();

    auto *gHLo = reinterpret_cast<std::uint32_t *>(sel_row);
    auto *gHHi = gHLo + 992;
    for (int i = tid; i < 992; i += 256)
    {
        const std::uint32_t vlo = smem.scr.sHLo[i];
        const std::uint32_t vhi = smem.scr.sHHi[i];
        if (vlo != 0u) atomicAdd(&gHLo[i], vlo);
        if (vhi != 0u) atomicAdd(&gHHi[i], vhi);
    }

    // ---- Phase 2 dynamic live-block geometry & Barrier 0 ----
    const int p_try = (active_p1 < 16) ? active_p1 : 16;
    const int p_live_raw = (blocks + 63) / 64;
    const int p_live_try = (p_live_raw < p_try) ? p_live_raw : p_try;
    const int max_slice_try = (blocks + p_live_try - 1) / p_live_try;
    const int dst_stride_try = (2 * max_slice_try < 1024) ? (2 * max_slice_try) : 1024;
    const int disjoint_off = (blocks + 1) & ~1;
    const bool use_disjoint = (disjoint_off + p_live_try * dst_stride_try <= p.block_capacity);
    const int p_cap_raw = p.block_capacity / 1024;
    const int p_cap = (p_cap_raw < p_try) ? p_cap_raw : p_try;
    const int P_live = use_disjoint ? p_live_try : p_cap;
    const int slice_cap_inplace = (p.block_capacity / P_live) & ~1;
    const int out_off = use_disjoint ? disjoint_off : 0;
    const int dst_stride = use_disjoint ? dst_stride_try : slice_cap_inplace;

    const bool active_p2 = (bid < P_live);
    qsaGridArriveWait(reinterpret_cast<std::uint32_t *>(sel_row + 2000), static_cast<unsigned>(active_p1), active_p2);
    if (!active_p2)
        return;

    // ---- Phase 2: P_live-CTA exact 16-lane DPP refinement ----
    const int part = bid;
    const int beg = use_disjoint ? ((part * blocks) / P_live) : (part * slice_cap_inplace);
    const int end = use_disjoint
        ? (((part + 1) * blocks) / P_live)
        : ((part == P_live - 1) ? blocks : ((beg + slice_cap_inplace < blocks) ? (beg + slice_cap_inplace) : blocks));
    const QsaWaveMask prior_wave = (QsaWaveMask{1} << wave_lane) - QsaWaveMask{1};

    if (beg >= blocks)
    {
        if (tid == 0)
            sel_row[1984 + part] = 0;
    }
    else
    {
        if (tid == 0)
        {
            smem.ref.s.obs_compactions = 0ULL;
            smem.ref.s.obs_compacted_keys = 0ULL;
            smem.ref.s.obs_radix_passes = 0ULL;
        }
        if (wave_id < 2)
        {
            const std::uint32_t *hist = (wave_id == 0) ? gHLo : gHHi;
            const bool upper = (wave_id == 1);
            if constexpr (kQsaWaveSize >= 64)
            {
                std::uint32_t tot = 0u;
                struct alignas(4) QsaU32x4 { std::uint32_t x, y, z, w; };
                QsaU32x4 b0{}, b1{}, b2{}, b3{};
                if (wave_lane < 62)
                {
                    const auto *h4 = reinterpret_cast<const QsaU32x4 *>(hist + wave_lane * 16);
                    b0 = h4[0]; b1 = h4[1]; b2 = h4[2]; b3 = h4[3];
                    tot = (b0.x + b0.y + b0.z + b0.w) + (b1.x + b1.y + b1.z + b1.w) +
                          (b2.x + b2.y + b2.z + b2.w) + (b3.x + b3.y + b3.z + b3.w);
                }
                std::uint32_t suf = tot;
                #pragma unroll
                for (int d = 1; d <= 32; d <<= 1)
                {
                    const auto o = __shfl_down(suf, d, 64);
                    if (wave_lane + d < 64)
                        suf += o;
                }
                const auto parent_total = __shfl(suf, 0, 64);
                require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
                std::uint32_t gt = suf - tot;
                if (gt < static_cast<std::uint32_t>(QwenSparseBlocks) &&
                    static_cast<std::uint32_t>(QwenSparseBlocks) <= suf)
                {
                    const std::uint32_t arr[16] = {
                        b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w,
                        b2.x, b2.y, b2.z, b2.w, b3.x, b3.y, b3.z, b3.w};
                    int sel = -1;
                    for (int i = 15; i >= 0; --i)
                    {
                        if (sel < 0)
                        {
                            if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + arr[i])
                                sel = i;
                            else
                                gt += arr[i];
                        }
                    }
                    require(sel >= 0);
                    const int bin = wave_lane * 16 + sel;
                    const int val = upper
                        ? ((bin >= 991) ? 0x7f80 : (0x3b80 + (bin << 1) + 1))
                        : ((bin <= 0) ? 0x0000 : (0x3b80 + (bin << 1)));
                    if (upper) smem.ref.s.rank = val; else smem.ref.s.shift = val;
                }
            }
            else
            {
                std::uint32_t tot = 0u;
                for (int i = 0; i < 31; ++i)
                    tot += hist[wave_lane * 31 + i];
                std::uint32_t suf = tot;
                #pragma unroll
                for (int d = 1; d <= 16; d <<= 1)
                {
                    const auto o = __shfl_down(suf, d, 32);
                    if (wave_lane + d < 32)
                        suf += o;
                }
                const auto parent_total = __shfl(suf, 0, 32);
                require(parent_total >= static_cast<std::uint32_t>(QwenSparseBlocks));
                std::uint32_t gt = suf - tot;
                if (gt < static_cast<std::uint32_t>(QwenSparseBlocks) &&
                    static_cast<std::uint32_t>(QwenSparseBlocks) <= suf)
                {
                    int sel = -1;
                    for (int i = 30; i >= 0; --i)
                    {
                        const std::uint32_t cv = hist[wave_lane * 31 + i];
                        if (sel < 0)
                        {
                            if (static_cast<std::uint32_t>(QwenSparseBlocks) <= gt + cv)
                                sel = i;
                            else
                                gt += cv;
                        }
                    }
                    require(sel >= 0);
                    const int bin = wave_lane * 31 + sel;
                    const int val = upper
                        ? ((bin >= 991) ? 0x7f80 : (0x3b80 + (bin << 1) + 1))
                        : ((bin <= 0) ? 0x0000 : (0x3b80 + (bin << 1)));
                    if (upper) smem.ref.s.rank = val; else smem.ref.s.shift = val;
                }
            }
        }
        __syncthreads();
        std::uint32_t dyn_tL = static_cast<std::uint32_t>(smem.ref.s.shift);
        const std::uint32_t t_H_val = static_cast<std::uint32_t>(smem.ref.s.rank);

        int bank_sz = 0, bank_act = 0, n_buf = 0;
        std::uint64_t min_key = 0ULL;
        int iter = 0;
        for (int base = beg; base < end; base += 256, ++iter)
        {
            const int blk = base + tid;
            const bool v = blk < end;
            const std::uint32_t w = v ? pk[blk] : 0u;
            const bool pass = v && ((w >> 16) >= dyn_tL);
            const bool def_in = pass && ((w & 0xffffu) > t_H_val);
            const QsaWaveMask pm = qsaWaveBallot(pass);
            const int wc_off = (iter & 1) * kQsaWaves256;
            if (wave_lane == 0)
                smem.ref.s.wave_cnt[wc_off + wave_id] = static_cast<std::uint32_t>(qsaWavePopc(pm));
            __syncthreads();
            int before = qsaWavePopc(pm & prior_wave), total = 0;
            #pragma unroll
            for (int wv = 0; wv < kQsaWaves256; ++wv)
            {
                const int wc = static_cast<int>(smem.ref.s.wave_cnt[wc_off + wv]);
                if (wv < wave_id) before += wc;
                total += wc;
            }
            if (total > 0)
            {
                if (n_buf + total > 256)
                    q8FlushRefineBuffer16(p, smem.ref.s, &sQ[0][0], n_buf, bank_sz, bank_act, min_key, dyn_tL);
                if (pass)
                    smem.ref.s.ambig_blk[n_buf + before] = static_cast<std::int32_t>(
                        static_cast<std::uint32_t>(blk) | (def_in ? 0x80000000u : 0u));
                n_buf += total;
            }
        }
        __syncthreads();
        if (n_buf > 0)
            q8FlushRefineBuffer16(p, smem.ref.s, &sQ[0][0], n_buf, bank_sz, bank_act, min_key, dyn_tL);
        if (bank_sz > QwenSparseBlocks)
            q8CompactBank512(smem.ref.s, bank_sz, bank_act, min_key);

        std::uint32_t *dst32 = pk + out_off + part * dst_stride;
        const auto *src64 = smem.ref.s.bank[bank_act];
        for (int i = tid; i < bank_sz; i += 256)
        {
            const std::uint64_t val = src64[i];
            dst32[2 * i + 0] = static_cast<std::uint32_t>(val & 0xffffffffULL);
            dst32[2 * i + 1] = static_cast<std::uint32_t>(val >> 32);
        }
        if (tid == 0)
            sel_row[1984 + part] = bank_sz;
    }

    // ---- Barrier 1 -> CTA 0 merges P_live refined slices into final p.selected ----
    qsaGridArriveWait(reinterpret_cast<std::uint32_t *>(sel_row + 2001), static_cast<unsigned>(P_live), bid == 0);
    if (bid != 0)
        return;

    if (tid < 16)
    {
        const int cnt = (tid < P_live) ? sel_row[1984 + tid] : 0;
        int inc = cnt;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1)
        {
            const int o = __shfl_up(inc, d, 16);
            if (tid >= d)
                inc += o;
        }
        smem.ref.sOff[tid] = inc - cnt;
        if (tid == 15)
            smem.ref.sOff[16] = inc;
    }
    if (tid == 0)
    {
        smem.ref.s.obs_compactions = 0ULL;
        smem.ref.s.obs_compacted_keys = 0ULL;
        smem.ref.s.obs_radix_passes = 0ULL;
    }
    __syncthreads();

    const int N = smem.ref.sOff[P_live];
    struct alignas(4) QsaU32x2 { std::uint32_t lo, hi; };
    auto loadSliceKey = [&](int g) __attribute__((always_inline)) -> std::uint64_t {
        int part_idx = 0;
        if (g >= smem.ref.sOff[part_idx + 8]) part_idx += 8;
        if (g >= smem.ref.sOff[part_idx + 4]) part_idx += 4;
        if (g >= smem.ref.sOff[part_idx + 2]) part_idx += 2;
        if (g >= smem.ref.sOff[part_idx + 1]) part_idx += 1;
        const int loc = g - smem.ref.sOff[part_idx];
        const auto *src64 = reinterpret_cast<const QsaU32x2 *>(pk + out_off + part_idx * dst_stride);
        const QsaU32x2 v = src64[loc];
        return static_cast<std::uint64_t>(v.lo) | (static_cast<std::uint64_t>(v.hi) << 32);
    };

    if (N <= 1024)
    {
        for (int g = tid; g < N; g += 256)
            smem.ref.s.bank[0][g] = loadSliceKey(g);
        bank_sz = N;
        __syncthreads();
    }
    else
    {
        auto *h1024 = reinterpret_cast<std::uint32_t *>(smem.ref.s.bank[1]);
        for (int i = tid; i < 1024; i += 256)
            h1024[i] = 0u;
        __syncthreads();
        std::uint32_t z0 = 0u, zmax = 0u;
        for (int g = tid; g < N; g += 256)
        {
            const std::uint64_t val = loadSliceKey(g);
            const std::uint32_t bin = q8Bf16ToBin1024(static_cast<std::uint32_t>(val >> 48));
            if (bin == 0u) ++z0;
            else if (bin == 1023u) ++zmax;
            else atomicAdd(&h1024[bin], 1u);
        }
        #pragma unroll
        for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
        {
            z0 += __shfl_xor(z0, off, kQsaWaveSize);
            zmax += __shfl_xor(zmax, off, kQsaWaveSize);
        }
        if (wave_lane == 0)
        {
            if (z0 != 0u) atomicAdd(&h1024[0], z0);
            if (zmax != 0u) atomicAdd(&h1024[1023], zmax);
        }
        __syncthreads();
        const std::uint32_t bf16_cut = q8FindHistBF16_1024(h1024, smem.ref.s.shift, false);
        if (tid == 0)
        {
            ++smem.ref.s.obs_compactions;
            smem.ref.s.obs_compacted_keys += static_cast<std::uint64_t>(N);
        }
        const std::uint64_t cut64 = static_cast<std::uint64_t>(bf16_cut) << 48;

        for (int base = 0; base < N; base += 256)
        {
            const int g = base + tid;
            const bool v = g < N;
            const std::uint64_t val = v ? loadSliceKey(g) : 0ULL;
            const bool keep = v && (min_key != 0ULL ? (val > min_key) : (val >= cut64));
            const QsaWaveMask km = qsaWaveBallot(keep);
            if (wave_lane == 0)
                smem.ref.s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(km));
            __syncthreads();
            int kb = qsaWavePopc(km & prior_wave), kt = 0;
            #pragma unroll
            for (int w = 0; w < kQsaWaves256; ++w)
            {
                const int wc = static_cast<int>(smem.ref.s.wave_cnt[w]);
                if (w < wave_id) kb += wc;
                kt += wc;
            }
            if (keep)
            {
                const int dst_idx = bank_sz + kb;
                require(dst_idx < 1024);
                smem.ref.s.bank[bank_act][dst_idx] = val;
            }
            bank_sz += kt;
            __syncthreads();
            if (bank_sz > 768)
                q8CompactBank512(smem.ref.s, bank_sz, bank_act, min_key);
        }
        __syncthreads();
    }
    } // end else (blocks > 1024)

    require(bank_sz >= QwenSparseBlocks);
    if (bank_sz > QwenSparseBlocks)
        q8CompactBank512(smem.ref.s, bank_sz, bank_act, min_key);

    const auto *fb = smem.ref.s.bank[bank_act];
    for (int i = tid; i < QwenSparseBlocks; i += 256)
    {
        const int blk = bounded_selection::originalId(fb[i]);
        #pragma unroll
        for (int member = 0; member < 4; ++member)
            sel_row[i * 4 + member] = blk * 4 + member;
    }
    if (tid < visible % 4)
        sel_row[2048 + tid] = blocks * 4 + tid;
    if (tid == 0)
    {
        p.selected_count[0] = 2048 + visible % 4;
        if (p.selection_observations)
            p.selection_observations[0] = {
                static_cast<std::uint64_t>(blocks),
                smem.ref.s.obs_compactions,
                smem.ref.s.obs_compacted_keys,
                smem.ref.s.obs_radix_passes};
    }
}

// ============================================================================
// Single-CTA per row path for prefill M > 16 (already saturates all 60 CUs)
// ============================================================================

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
    int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
#if defined(__HIP_DEVICE_COMPILE__)
    row = __builtin_amdgcn_readfirstlane(row);
#endif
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
    int visible = r.prefix_tokens + row + 1;
#if defined(__HIP_DEVICE_COMPILE__)
    visible = __builtin_amdgcn_readfirstlane(visible);
#endif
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
    struct alignas(4) QsaU32x4 { std::uint32_t x, y, z, w; };
    const auto *pk4 = reinterpret_cast<const QsaU32x4 *>(pk);
    for (int v = tid; v < n4; v += 256)
    {
        const int idx = (v + rot4 < n4) ? (v + rot4) : (v + rot4 - n4);
        const QsaU32x4 wv = pk4[idx];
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
    zlo += __shfl_xor(zlo, 32, 64); zhi += __shfl_xor(zhi, 32, 64);
    zlo += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zlo), 0x401f));
    zhi += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zhi), 0x401f));
    zlo += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zlo), 0x201f));
    zhi += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zhi), 0x201f));
    zlo += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zlo), 0x101f));
    zhi += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zhi), 0x101f));
    zlo += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zlo), 0x081f));
    zhi += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zhi), 0x081f));
    zlo += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zlo), 0x041f));
    zhi += static_cast<std::uint32_t>(__builtin_amdgcn_ds_swizzle(static_cast<int>(zhi), 0x041f));
#else
    #pragma unroll
    for (int off = kQsaWaveSize >> 1; off > 0; off >>= 1)
    {
        zlo += __shfl_xor(zlo, off, kQsaWaveSize);
        zhi += __shfl_xor(zhi, off, kQsaWaveSize);
    }
#endif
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

    const std::uint32_t t_L = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(
        static_cast<int>(q8FindHistBF16_1024(sHLo, s.shift, false))));
    const std::uint32_t t_H = static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(
        static_cast<int>(q8FindHistBF16_1024(sHHi, s.rank, true))));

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
                // Ensure all prior s.ambig_blk writes (fast 1024-pool path) and s.wave_cnt reads complete before flush.
                __syncthreads();
                std::uint64_t *dbuf = (min_key == 0ULL) ? (s.bank[bank_act] + bank_sz) : s.bank[bank_act ^ 1];
                // Parallel DefIn direct emit + zero-divergence Ambiguous index compaction into s.hist[0..n_amb-1].
                // Scoped temporaries + LDS-cached count keep peak VGPRs <= 84 (0 B spills on gfx906 & gfx1100).
                {
                    const bool ok_t = tid < n_buf;
                    const std::uint32_t tag_t = ok_t ? static_cast<std::uint32_t>(s.ambig_blk[tid]) : 0u;
                    const bool is_amb = ok_t && ((tag_t & 0x80000000u) == 0u);
                    if (ok_t && !is_amb)
                        dbuf[tid] = bounded_selection::key(0x7f800000u, tag_t & 0x7fffffffu);
                    const QsaWaveMask am = qsaWaveBallot(is_amb);
                    if (wave_lane == 0)
                        s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(am));
                    __syncthreads();
                    int ab = qsaWavePopc(am & prior_wave), na = 0;
                    #pragma unroll
                    for (int w = 0; w < kQsaWaves256; ++w)
                    {
                        const int wc = static_cast<int>(s.wave_cnt[w]);
                        if (w < wave_id) ab += wc;
                        na += wc;
                    }
                    if (is_amb)
                        s.hist[ab] = static_cast<std::uint32_t>(tid);
                    if (tid == 0)
                        s.wave_cnt[kQsaWaves256] = static_cast<std::uint32_t>(na);
                    __syncthreads();
                }

                const int n_amb = static_cast<int>(s.wave_cnt[kQsaWaves256]);
                const int lane = int(threadIdx.x) & 15;
                const int sg = int(threadIdx.x) >> 4;
                const float *qA = sQ + lane;
                #pragma unroll 1
                for (int ai = sg; ai < n_amb; ai += 16)
                {
                    const int i = static_cast<int>(s.hist[ai]);
                    const int b = static_cast<int>(static_cast<std::uint32_t>(s.ambig_blk[i]) & 0x7fffffffu);
                    const float *kp = p.pooled_keys + std::size_t(b) * 128 + lane;
                    const float k0 = kp[0],  k1 = kp[32], k2 = kp[64], k3 = kp[96];
                    const float k4 = kp[16], k5 = kp[48], k6 = kp[80], k7 = kp[112];
                    float a0 = fmaf(qA[96],  k3, fmaf(qA[64],  k2, fmaf(qA[32],  k1, fmaf(qA[0],   k0, 0.0f))));
                    float a1 = fmaf(qA[224], k3, fmaf(qA[192], k2, fmaf(qA[160], k1, fmaf(qA[128], k0, 0.0f))));
                    float a2 = fmaf(qA[352], k3, fmaf(qA[320], k2, fmaf(qA[288], k1, fmaf(qA[256], k0, 0.0f))));
                    float a3 = fmaf(qA[480], k3, fmaf(qA[448], k2, fmaf(qA[416], k1, fmaf(qA[384], k0, 0.0f))));
                    a0 += fmaf(qA[112], k7, fmaf(qA[80],  k6, fmaf(qA[48],  k5, fmaf(qA[16],  k4, 0.0f))));
                    a1 += fmaf(qA[240], k7, fmaf(qA[208], k6, fmaf(qA[176], k5, fmaf(qA[144], k4, 0.0f))));
                    a2 += fmaf(qA[368], k7, fmaf(qA[336], k6, fmaf(qA[304], k5, fmaf(qA[272], k4, 0.0f))));
                    a3 += fmaf(qA[496], k7, fmaf(qA[464], k6, fmaf(qA[432], k5, fmaf(qA[400], k4, 0.0f))));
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
            std::uint32_t pd_bits = 0u;
            QsaWaveMask m0 = 0ULL, m1 = 0ULL, m2 = 0ULL, m3 = 0ULL;
            {
                const int b0 = cur_base + (tid << 2);
                std::uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
                if (b0 + 3 < blocks)
                {
                    const QsaU32x4 wv = pk4[(cur_base >> 2) + tid];
                    w0 = wv.x; w1 = wv.y; w2 = wv.z; w3 = wv.w;
                }
                else
                {
                    if (b0 + 0 < blocks) w0 = pk[b0 + 0];
                    if (b0 + 1 < blocks) w1 = pk[b0 + 1];
                    if (b0 + 2 < blocks) w2 = pk[b0 + 2];
                    if (b0 + 3 < blocks) w3 = pk[b0 + 3];
                }
                const bool p0 = (b0 + 0 < blocks) && ((w0 >> 16) >= dyn_tL);
                const bool p1 = (b0 + 1 < blocks) && ((w1 >> 16) >= dyn_tL);
                const bool p2 = (b0 + 2 < blocks) && ((w2 >> 16) >= dyn_tL);
                const bool p3 = (b0 + 3 < blocks) && ((w3 >> 16) >= dyn_tL);
                pd_bits = (p0 ? 1u : 0u) | (p1 ? 2u : 0u) | (p2 ? 4u : 0u) | (p3 ? 8u : 0u)
                        | (((w0 & 0xffffu) > t_H) ? 16u : 0u)
                        | (((w1 & 0xffffu) > t_H) ? 32u : 0u)
                        | (((w2 & 0xffffu) > t_H) ? 64u : 0u)
                        | (((w3 & 0xffffu) > t_H) ? 128u : 0u);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(pd_bits));
#endif
                m0 = qsaWaveBallot(p0);
                m1 = qsaWaveBallot(p1);
                m2 = qsaWaveBallot(p2);
                m3 = qsaWaveBallot(p3);
            }
            const int wc_off = (c_idx & 1) * kQsaWaves256;
            if (wave_lane == 0)
            {
                s.wave_cnt[wc_off + wave_id] = static_cast<std::uint32_t>(
                    qsaWavePopc(m0) + qsaWavePopc(m1) + qsaWavePopc(m2) + qsaWavePopc(m3));
            }
            __syncthreads();
            int w_off = qsaWavePopc(m0 & prior_wave) + qsaWavePopc(m1 & prior_wave)
                      + qsaWavePopc(m2 & prior_wave) + qsaWavePopc(m3 & prior_wave);
            int tot1024 = 0;
            #pragma unroll
            for (int wv = 0; wv < kQsaWaves256; ++wv)
            {
                const int wc = static_cast<int>(s.wave_cnt[wc_off + wv]);
                if (wv < wave_id) w_off += wc;
                tot1024 += wc;
            }
            if (n_buf + tot1024 <= 256)
            {
                if (tot1024 > 0)
                {
                    const int blk0 = cur_base + (tid << 2);
                    int pos = n_buf + w_off;
                    if (pd_bits & 1u) s.ambig_blk[pos++] = static_cast<std::int32_t>(static_cast<std::uint32_t>(blk0 + 0) | ((pd_bits & 16u)  ? 0x80000000u : 0u));
                    if (pd_bits & 2u) s.ambig_blk[pos++] = static_cast<std::int32_t>(static_cast<std::uint32_t>(blk0 + 1) | ((pd_bits & 32u)  ? 0x80000000u : 0u));
                    if (pd_bits & 4u) s.ambig_blk[pos++] = static_cast<std::int32_t>(static_cast<std::uint32_t>(blk0 + 2) | ((pd_bits & 64u)  ? 0x80000000u : 0u));
                    if (pd_bits & 8u) s.ambig_blk[pos++] = static_cast<std::int32_t>(static_cast<std::uint32_t>(blk0 + 3) | ((pd_bits & 128u) ? 0x80000000u : 0u));
                    n_buf += tot1024;
                }
                ++c_idx;
            }
            else if (tot1024 <= 256)
            {
                __syncthreads();
                need_flush = true;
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
    std::int32_t *output = p.selected + std::size_t(row) * QwenSparseSelected;
    const auto *fb = s.bank[bank_act];
    int out_tid = tid;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(out_tid));
#endif
    for (int i = out_tid; i < QwenSparseBlocks; i += 256)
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
