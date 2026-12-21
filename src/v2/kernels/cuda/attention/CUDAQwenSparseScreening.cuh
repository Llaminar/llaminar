/**
 * @file CUDAQwenSparseScreening.cuh
 * @brief Exact per-pool QSA indexer screening (Track 50/53/56 + Track 76 zero-query-error decode).
 *
 * Implements formally verified exact interval screening with directed outward BF16 endpoints,
 * full 16-subset Joint ReLU bounds, dual-cutoff (`t_L`, `t_H`) sound `DefIn` bypass, dynamic
 * `dyn_tL` tightening, and streaming 16-lane exact FP32 `4+5+4+1` refinement:
 * - Multi-CTA `P`-way parallel decode (`M <= 16` or `terminal_row_only`, `block_capacity >= 2048`):
 *   supports zero-query-error `FP32 Q x K8` (`e_q == 0`), `2-Slice Q8` (SM80+ IMMA `m16n8k32` +
 *   `__dp4a` fallback with Track 76 `gamma_3` combine-mass guard), and `1-Slice Q8`, paired with
 *   dual 992-bin (2-BF16-ULP) histograms, sound `DefIn` skip, and `P`-way 16-lane exact refine.
 * - Single-CTA fused prefill (`M > 16` or `block_capacity < 2048`): SM80+ `32x64` IMMA BF16
 *   screener + 2048-bin (1-BF16-ULP) dual-cutoff fused refinement.
 *
 * Output `selected` and `selected_count` are strictly bit-identical (`memcmp == 0`)
 * to the unscreened FP32 `scorePools` + `selectPools` oracle across all finite inputs,
 * score ties, Track 76 nearest-even combine witnesses, and degenerate/overflow edge cases.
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

__device__ __forceinline__ float qsaExactRcp(float x) noexcept
{
    return __fdiv_rn(1.0f, x);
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

/**
 * @brief Exact 16-lane sub-warp sum matching the `8 -> 4 -> 2 -> 1` tail of `scorePools` `4+5+4+1`.
 * @param mask16 Explicit half-warp member mask (`0x0000ffffu` for lanes 0..15, `0xffff0000u` for
 *               lanes 16..31) required on SM70+ whenever the two half-warps diverge on `DefIn`.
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
 * @brief 16-byte-aligned 512 B scratch slice inside `p.selected[row]` for pre-packed 2-slice `q2` codes.
 * @details Used strictly during prefill (`M > 16`) between `prepareQueryQ8Kernel<false, 2, true>` and
 * `screenPools2QImma32x64BF16_PrePack` before `refineAndSelectSingleCTAKernel` writes final `p.selected`.
 * Each row slice is `2051 * 4 = 8,204 B`, so rounding up to 16 B (`<= +12 B`) + `512 B` stays well
 * within the row's exclusive slice while enabling coalesced 16 B `uint4` loads/stores.
 */
__device__ __forceinline__ std::int32_t *qsaPackedQ2RowPtr(std::int32_t *selected, int row) noexcept
{
    const auto addr = reinterpret_cast<std::uintptr_t>(selected + std::size_t(row) * QwenSparseSelected);
    return reinterpret_cast<std::int32_t *>((addr + 15u) & ~std::uintptr_t(15u));
}

/**
 * @brief Quantize each live ranking row's 4 prepared query heads and precompute 16-subset Joint ReLU bounds.
 * @tparam ClearMultiHist When true, also clears `p.selected[row, 0..1983]` for dual 992-bin BF16 histograms.
 * @tparam QueryMode `0 = OneSlice`, `1 = FP32 (e_q == 0)`, `2 = TwoSlice (q = s1*q1 + s2*q2 + e2)`.
 * @tparam PackQ2 When true (requires `QueryMode == 2 && !ClearMultiHist`), also packs `qi2[4][32]` into
 *                the 16 B-aligned prefix of `p.selected[row]` for `screenPools2QImma32x64BF16_PrePack`.
 * @details Launches 1 CTA (128 threads) per admitted ranking row.
 */
template <bool ClearMultiHist, int QueryMode = 0, bool PackQ2 = false>
__device__ __forceinline__ void prepareQueryQ8RowImpl(
    const QwenSparseIndexer &p,
    int row,
    float sQ[4][128])
{
    static_assert(!PackQ2 || (QueryMode == 2 && !ClearMultiHist),
                  "PackQ2 requires QueryMode == 2 and !ClearMultiHist");
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    if (row < 0 || row >= r.live_rows)
        return;
    const int blocks = (r.prefix_tokens + row + 1) / 4;
    if (blocks <= QwenSparseBlocks)
        return;

    const int d = int(threadIdx.x);
    if constexpr (ClearMultiHist)
    {
        auto *hist_dst = p.selected + std::size_t(row) * QwenSparseSelected;
        #pragma unroll
        for (int i = d; i < 1984; i += 128)
            hist_dst[i] = 0;
    }

    constexpr int kWaves128 = 128 / kCudaQsaWaveSize;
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
    if (qsaWaveBallot(any_nf) != 0u && wave_lane == 0)
        atomicOr(&sBad, 1u);
    __syncthreads();

    QwenSparseQueryQ8Meta *meta = p.query_q8_meta + row;
    float qs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float q2s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool bad_q = false;

    if constexpr (QueryMode == 1)
    {
        // Exact FP32 Q x K8: identically zero query quantization error (e_q == 0).
        #pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            float max_abs = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWaves128; ++w)
                max_abs = fmaxf(max_abs, sHeadWave[w][h]);
            if (!isfinite(max_abs) || max_abs > 1.0e18f)
                bad_q = true;
            sE[h][d] = 0.0f;
        }
    }
    else
    {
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
            const std::uint32_t b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 0, 32)));
            const std::uint32_t b1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 1, 32)));
            const std::uint32_t b2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 2, 32)));
            const std::uint32_t b3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi[h], wave_group + 3, 32)));
            if ((d & 3) == 0)
                meta->q_packed[h][d >> 2] = static_cast<std::int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }

        if constexpr (QueryMode == 2)
        {
            // Track 76 second slice on e1: s2 = ||e1||_inf / 127 <= s1 / 254, q2 in [-127, 127].
            __syncthreads();
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const float wmax2 = qsaWaveMax(fabsf(e1[h]));
                if (wave_lane == 0)
                    sHeadWave[wave_id][h] = wmax2;
            }
            __syncthreads();
            int qi2_arr[4]{};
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
                        // Tiny residual safely disables slice 2 while retaining exact 1-slice residual e1.
                        q2s[h] = 0.0f;
                    }
                    else
                    {
                        q2s[h] = s2;
                        const float inv2 = qsaExactRcp(s2);
                        const int qi2 = qsaQuantizeSlice2(qv[h], qi[h], qs[h], inv2);
                        qi2_arr[h] = qi2;
                        e2_val = fmaf(-static_cast<float>(qi2), s2, e1[h]);
                    }
                }
                sE[h][d] = e2_val;
            }
            if constexpr (PackQ2)
            {
                std::int32_t *q2_dst = qsaPackedQ2RowPtr(p.selected, row);
                #pragma unroll
                for (int h = 0; h < 4; ++h)
                {
                    const std::uint32_t b0 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi2_arr[h], wave_group + 0, 32)));
                    const std::uint32_t b1 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi2_arr[h], wave_group + 1, 32)));
                    const std::uint32_t b2 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi2_arr[h], wave_group + 2, 32)));
                    const std::uint32_t b3 = static_cast<std::uint8_t>(static_cast<std::int8_t>(__shfl_sync(0xffffffffu, qi2_arr[h], wave_group + 3, 32)));
                    if ((d & 3) == 0)
                        q2_dst[h * 32 + (d >> 2)] = static_cast<std::int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
            }
        }
        else
        {
            #pragma unroll
            for (int h = 0; h < 4; ++h)
                sE[h][d] = e1[h];
        }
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

    // Evaluate all 15 non-empty subsets in parallel (16 aligned 8-lane groups; 3 shfl_xor steps).
    // Keep all 32 lanes of warp 0 convergent across __shfl_xor_sync(0xffffffffu, ...); gate only the write on m >= 1.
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
            if (m & 1) { const float q = sQ[0][i], e = sE[0][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            if (m & 2) { const float q = sQ[1][i], e = sE[1][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            if (m & 4) { const float q = sQ[2][i], e = sE[2][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
            if (m & 8) { const float q = sQ[3][i], e = sE[3][i]; sq += q; abs_sq += fabsf(q); se += e; abs_se += fabsf(e); }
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
        sum_q2 += __shfl_xor_sync(0xffffffffu, sum_q2, off, 8);
        sum_q1 += __shfl_xor_sync(0xffffffffu, sum_q1, off, 8);
        if constexpr (QueryMode != 1)
        {
            sum_e2 += __shfl_xor_sync(0xffffffffu, sum_e2, off, 8);
            sum_u2 += __shfl_xor_sync(0xffffffffu, sum_u2, off, 8);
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

template <bool ClearMultiHist, int QueryMode = 0, bool PackQ2 = false>
__global__ __launch_bounds__(128, 4) void prepareQueryQ8Kernel(
    const __grid_constant__ QwenSparseIndexer p)
{
    __shared__ float sQ[4][128];
    const auto r = indexerReplay(p);
    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    prepareQueryQ8RowImpl<ClearMultiHist, QueryMode, PackQ2>(p, row, sQ);
}

/**
 * @brief Fused prefill QSA pool preparation + 4-head query preparation + Q8 query quantization.
 *
 * Collapses `preparePools` + `prepareQueries` + `prepareQueryQ8Kernel` into ONE 128-thread
 * cooperative-free launch per QSA layer (`-2` graph nodes × `12` QSA layers = `-24` nodes),
 * preserving exact 0-ULP bit-for-bit parity with the unfused sequence.
 */
template <bool RankingOnly, int QueryMode = 2, bool PackQ2 = true>
__global__ __launch_bounds__(128, 4) void preparePoolsAndQueriesFusedQ8Kernel(
    const __grid_constant__ QwenSparseIndexer p,
    ProjectionRowWork queryWork)
{
    __shared__ float sQ[4][128];
    const int pool_blocks = (p.row_capacity + 6) / 4;
    const int physical_block = int(blockIdx.x);
    if (physical_block < pool_blocks)
    {
        preparePoolBlock(p, physical_block, sQ[0]);
        return;
    }
    const int row = physical_block - pool_blocks;
    if (row >= p.row_capacity)
        return;
    #pragma unroll
    for (int h = 0; h < 4; ++h)
    {
        prepareQueryHead<RankingOnly>(p, queryWork, row * 4 + h, sQ[0]);
        __syncthreads();
    }
    prepareQueryQ8RowImpl<false, QueryMode, PackQ2>(p, row, sQ);
}

/**
 * @brief Compact SMEM-staged per-row metadata for zero-query-error `FP32 Q x K8` Joint-16 BF16 screening (144 B/row).
 * @details Pre-scales the 16 subset `(||sum q_h||_2, ||sum q_h||_1)` pairs by `1.00002f * kQsaInvSqrt128Hi`
 * once per CTA so the inner pool loop performs zero global metadata reads and zero per-pool `1/sqrt(128)` scales.
 */
struct alignas(16) QsaFP32RowMetaSmem final
{
    float eps_q;          ///< `(64 * 2^-24) * sum_q_l2 * kQsaInvSqrt128Hi`.
    std::uint32_t flags;  ///< Non-zero if row query contains non-finite or extreme magnitudes.
    std::uint32_t pad[2]; ///< Align `sub_l2_l1` to 16 B.
    float2 sub_l2_l1[16]; ///< 16-subset `(||sum q_h||_2, ||sum q_h||_1) * 1.00002f * kQsaInvSqrt128Hi`.
};
static_assert(sizeof(QsaFP32RowMetaSmem) == 144u && alignof(QsaFP32RowMetaSmem) == 16u);

/**
 * @brief Track 76 zero-query-error (`e_q == 0`) full 16-subset Joint ReLU outward BF16 interval packer.
 * @details Evaluates `max_{S in 0..15} (c_S - r_S)` and `max_{S in 0..15} (c_S + r_S)` with
 * `r_S = min(||x_S||_2 * kr, 0.5001 * ks * ||x_S||_1)` and `64 * 2^-24` center+native rounding guard.
 * Fail-closed sentinel `0x7f800000u` (`[0, +Inf]`) forces exact FP32 refinement on any non-finite input.
 */
__device__ __forceinline__ std::uint32_t qsaPackFP32Joint16BF16(
    const QsaFP32RowMetaSmem &lm,
    const float4 &pmf,
    float dot0, float dot1, float dot2, float dot3) noexcept
{
    const float ks = pmf.x;
    const float kr = pmf.y;
    const float kpl2 = pmf.z;
    const std::uint32_t bad_k = __float_as_uint(pmf.w);
    const bool bad_row = (lm.flags != 0u);
    if (bad_k == 2u && !bad_row)
        return 0u; // Exact all-zero pool -> exact score +0.0f.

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
 * @brief Compact SMEM-staged per-row metadata for Track 76 `2-Slice Q8` / `1-Slice Q8` Joint-16 BF16 screening (304 B/row).
 */
struct alignas(16) Qsa2QRowMetaSmem final
{
    float qs1[4];         ///< `q_scale[h] * fl(1/sqrt(128))`.
    float qs2[4];         ///< `q2_scale[h] * fl(1/sqrt(128))` (`0` for `OneSlice`).
    float eps_q;          ///< `(48 * 2^-24) * sum_q_l2 * kQsaInvSqrt128Hi`.
    std::uint32_t flags;  ///< Non-zero if row query contains non-finite or out-of-range scales.
    std::uint32_t pad[2]; ///< Align `sub` to 16 B.
    float4 sub[16];       ///< 16-subset `(sub_q_l2, sub_q_l1, sub_u_l2, sub_eq_l2) * 1.00002f * kQsaInvSqrt128Hi`.
};
static_assert(sizeof(Qsa2QRowMetaSmem) == 304u && alignof(Qsa2QRowMetaSmem) == 16u);

/**
 * @brief Track 76 full 16-subset Joint ReLU + mixed-endpoint + `gamma_3` combine-mass BF16 packer.
 * @tparam HasSlice2 When true, combines slice-1 and slice-2 exact int32 dots with explicit cancellation-safe
 *                   `combine_mass = ks * sum_h (|s1_h d1_h| + |s2_h d2_h|)` covering the `0x3f800000` witness.
 */
template <bool HasSlice2>
__device__ __forceinline__ std::uint32_t qsaPack2QJoint16BF16(
    const Qsa2QRowMetaSmem &lm,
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
        return 0u; // Exact all-zero pool -> exact score +0.0f.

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
 * @brief Compact SMEM-staged per-row metadata for branchless prefill 2-Slice BF16 screening (208 B/row).
 * @details Keeps total SMEM for `screenPools2QImma32x64BF16_PrePack` at `48,640 B <= 48 KB` (`2 CTAs/SM`
 * with `cudaSharedmemCarveoutMaxShared`) while enabling single-lookup branchless Joint-ReLU packing.
 */
struct alignas(16) Q8RowMeta2SBranchless final
{
    float qs1[4];         ///< `q_scale[h] * fl(1/sqrt(128))`.
    float qs2[4];         ///< `q2_scale[h] * fl(1/sqrt(128))`.
    float l2[4];          ///< `sub_q_l2[1<<h] * 1.00002f * kQsaInvSqrt128Hi`.
    float eq[4];          ///< `sub_eq_l2[1<<h] * 1.00002f * kQsaInvSqrt128Hi`.
    float eps_q;          ///< `(48 * 2^-24) * sum_q_l2 * kQsaInvSqrt128Hi`.
    std::uint32_t flags;  ///< Non-zero if row query contains non-finite or out-of-range scales.
    std::uint32_t pad[2]; ///< Align `sub_l2_eq` to 16 B.
    float2 sub_l2_eq[16]; ///< 16-subset `(||sum q_h||_2, ||sum e_{q,h}||_2)` pre-scaled.
};
static_assert(sizeof(Q8RowMeta2SBranchless) == 208u && alignof(Q8RowMeta2SBranchless) == 16u);

/**
 * @brief Branchless 1-lookup sound outward-rounded BF16 interval packer for prefill 2-Slice QSA screening.
 * @details Combines exact 2-slice int32 dots with Track 76 cancellation-safe `combine_mass` (`32 * 2^-24`)
 * and fail-closed `0x7f800000u` (`[0, +Inf]`) sentinel on any non-finite input.
 */
__device__ __forceinline__ std::uint32_t q8Pack2SBranchlessBF16(
    const Q8RowMeta2SBranchless &lm,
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
        return 0u; // Exact all-zero pool -> exact score +0.0f.

    const float a0 = lm.qs1[0] * static_cast<float>(d1_0), b0 = lm.qs2[0] * static_cast<float>(d2_0);
    const float a1 = lm.qs1[1] * static_cast<float>(d1_1), b1 = lm.qs2[1] * static_cast<float>(d2_1);
    const float a2 = lm.qs1[2] * static_cast<float>(d1_2), b2 = lm.qs2[2] * static_cast<float>(d2_2);
    const float a3 = lm.qs1[3] * static_cast<float>(d1_3), b3 = lm.qs2[3] * static_cast<float>(d2_3);
    const float c0 = ks * (a0 + b0);
    const float c1 = ks * (a1 + b1);
    const float c2 = ks * (a2 + b2);
    const float c3 = ks * (a3 + b3);
    const float combine_mass = ks * ((fabsf(a0) + fabsf(b0)) + (fabsf(a1) + fabsf(b1))
                                   + (fabsf(a2) + fabsf(b2)) + (fabsf(a3) + fabsf(b3)));

    const float r0 = fmaf(lm.l2[0], kr, lm.eq[0] * kpl2);
    const float r1 = fmaf(lm.l2[1], kr, lm.eq[1] * kpl2);
    const float r2 = fmaf(lm.l2[2], kr, lm.eq[2] * kpl2);
    const float r3 = fmaf(lm.l2[3], kr, lm.eq[3] * kpl2);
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

    const float fp_eps = fmaf(32.0f * 0x1.0p-24f, combine_mass, fmaf(lm.eps_q, kpl2 + kr, 1.0e-30f));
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
 * @brief Native SM80+ pre-packed 2-Slice INT8 Tensor Core (`mma.m16n8k32.s8`) 32x64 BF16 prefill screener.
 * @tparam KChunk Complete pools processed per `blockIdx.y` tile (`256` optimal on SM86).
 * @details
 * - Reads pre-packed 16 B-aligned `q2` codes from L2-hot `qsaPackedQ2RowPtr(p.selected, row)` written by
 *   `prepareQueryQ8Kernel<false, 2, true>`, eliminating `64x` redundant FP32 query reads and re-quantization.
 * - Stages `sQ1[32][4][8]` (16 KB), `sQ2[32][4][8]` (16 KB), `sK[64][8]` (8 KB), `sKm[64]` (1 KB), and
 *   `sMeta[32]` (`Q8RowMeta2SBranchless`, 6.5 KB) = **48,640 B SMEM** (`<= 48 KB`, `2 CTAs/SM` with
 *   `cudaSharedmemCarveoutMaxShared`, `0 B` spills).
 * - Slashes ambiguous pools reaching `refineAndSelectSingleCTAKernel` by eliminating query quantization
 *   residual `e_q` (`~100 us/L` saved in refinement at `M=512, 64K`), preserving strict `0-ULP` bit-exactness.
 */
template <int KChunk>
__global__ __launch_bounds__(256, 2) void screenPools2QImma32x64BF16_PrePack(
    const __grid_constant__ QwenSparseIndexer p)
{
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

    __shared__ __align__(16) uint4 sQ1[32][4][8];            // 16,384 B
    __shared__ __align__(16) uint4 sQ2[32][4][8];            // 16,384 B
    __shared__ __align__(16) uint4 sK[64][8];                //  8,192 B
    __shared__ __align__(16) float4 sKm[64];                 //  1,024 B
    __shared__ __align__(16) Q8RowMeta2SBranchless sMeta[32]; // 6,656 B -> 48,640 B total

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
        const int sw = w4 ^ (rl & 7);
        if (rb > QwenSparseBlocks)
        {
            sQ1[rl][h][sw] = *reinterpret_cast<const uint4 *>(&p.query_q8_meta[row].q_packed[h][w4 * 4]);
            const std::int32_t *q2_row = qsaPackedQ2RowPtr(p.selected, row);
            sQ2[rl][h][sw] = __ldg(reinterpret_cast<const uint4 *>(q2_row + h * 32 + w4 * 4));
        }
        else
        {
            sQ1[rl][h][sw] = make_uint4(0u, 0u, 0u, 0u);
            sQ2[rl][h][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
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
                sMeta[rl].qs1[m] = gm.q_scale[m] * kQsaInvSqrt128;
                sMeta[rl].qs2[m] = gm.q2_scale[m] * kQsaInvSqrt128;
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

    auto loadKRegs = [&](int tb, int tlen, uint2 pfK[4], float4 &pfKm) __attribute__((always_inline)) {
        const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            pfK[it] = (kl < tlen) ? __ldg(baseRec + kl * 17 + w2) : make_uint2(0u, 0u);
        }
        if (tid < 64)
        {
            pfKm = (tid < tlen)
                ? qsaDecodeKeyMeta(__ldg(baseRec + tid * 17 + 16))
                : make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
        }
    };
    auto storeKRegs = [&](const uint2 pfK[4], const float4 &pfKm) __attribute__((always_inline)) {
        #pragma unroll
        for (int it = 0; it < 4; ++it)
        {
            const int i = it * 256 + tid;
            const int kl = i >> 4;
            const int w2 = i & 15;
            uint2 *dst = reinterpret_cast<uint2 *>(&sK[kl][(w2 >> 1) ^ (kl & 7)]) + (w2 & 1);
            *dst = pfK[it];
        }
        if (tid < 64)
            sKm[tid] = pfKm;
    };

    uint2 pfK[4];
    float4 pfKm{};
    {
        const int tl0 = (k_end - k_start < 64) ? (k_end - k_start) : 64;
        loadKRegs(k_start, tl0, pfK, pfKm);
        storeKRegs(pfK, pfKm);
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
        const bool hasNext = (tb + 64 < k_end);
        if (hasNext)
        {
            const int nextLen = (k_end - (tb + 64) < 64) ? (k_end - (tb + 64)) : 64;
            loadKRegs(tb + 64, nextLen, pfK, pfKm);
        }

        std::int32_t d1[4][2][4]{};
        std::int32_t d2[4][2][4]{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll 1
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
                const unsigned pq1 = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sQ1[q_rl][h][(k32 * 2 + q_half) ^ (q_rl & 7)]));
                unsigned af1[4];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(pq1));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d1[h][0][0]), "+r"(d1[h][0][1]), "+r"(d1[h][0][2]), "+r"(d1[h][0][3])
                    : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[0]), "r"(bf[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d1[h][1][0]), "+r"(d1[h][1][1]), "+r"(d1[h][1][2]), "+r"(d1[h][1][3])
                    : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[2]), "r"(bf[3]));
                const unsigned pq2 = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sQ2[q_rl][h][(k32 * 2 + q_half) ^ (q_rl & 7)]));
                unsigned af2[4];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af2[0]), "=r"(af2[1]), "=r"(af2[2]), "=r"(af2[3]) : "r"(pq2));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d2[h][0][0]), "+r"(d2[h][0][1]), "+r"(d2[h][0][2]), "+r"(d2[h][0][3])
                    : "r"(af2[0]), "r"(af2[1]), "r"(af2[2]), "r"(af2[3]), "r"(bf[0]), "r"(bf[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d2[h][1][0]), "+r"(d2[h][1][1]), "+r"(d2[h][1][2]), "+r"(d2[h][1][3])
                    : "r"(af2[0]), "r"(af2[1]), "r"(af2[2]), "r"(af2[3]), "r"(bf[2]), "r"(bf[3]));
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
                const uint4 q1a = sQ1[rl0][h][w4 ^ (rl0 & 7)];
                const uint4 q1b = sQ1[rl1][h][w4 ^ (rl1 & 7)];
                const uint4 q2a = sQ2[rl0][h][w4 ^ (rl0 & 7)];
                const uint4 q2b = sQ2[rl1][h][w4 ^ (rl1 & 7)];
                #pragma unroll
                for (int nh = 0; nh < 2; ++nh)
                {
                    const int k0 = c_off + nh * 8;
                    const int k1 = k0 + 1;
                    const uint4 ka = sK[k0][w4 ^ (k0 & 7)];
                    const uint4 kb = sK[k1][w4 ^ (k1 & 7)];
                    d1[h][nh][0] = qsaSignedDot4(q1a.w, ka.w, qsaSignedDot4(q1a.z, ka.z, qsaSignedDot4(q1a.y, ka.y, qsaSignedDot4(q1a.x, ka.x, d1[h][nh][0]))));
                    d1[h][nh][1] = qsaSignedDot4(q1a.w, kb.w, qsaSignedDot4(q1a.z, kb.z, qsaSignedDot4(q1a.y, kb.y, qsaSignedDot4(q1a.x, kb.x, d1[h][nh][1]))));
                    d1[h][nh][2] = qsaSignedDot4(q1b.w, ka.w, qsaSignedDot4(q1b.z, ka.z, qsaSignedDot4(q1b.y, ka.y, qsaSignedDot4(q1b.x, ka.x, d1[h][nh][2]))));
                    d1[h][nh][3] = qsaSignedDot4(q1b.w, kb.w, qsaSignedDot4(q1b.z, kb.z, qsaSignedDot4(q1b.y, kb.y, qsaSignedDot4(q1b.x, kb.x, d1[h][nh][3]))));
                    d2[h][nh][0] = qsaSignedDot4(q2a.w, ka.w, qsaSignedDot4(q2a.z, ka.z, qsaSignedDot4(q2a.y, ka.y, qsaSignedDot4(q2a.x, ka.x, d2[h][nh][0]))));
                    d2[h][nh][1] = qsaSignedDot4(q2a.w, kb.w, qsaSignedDot4(q2a.z, kb.z, qsaSignedDot4(q2a.y, kb.y, qsaSignedDot4(q2a.x, kb.x, d2[h][nh][1]))));
                    d2[h][nh][2] = qsaSignedDot4(q2b.w, ka.w, qsaSignedDot4(q2b.z, ka.z, qsaSignedDot4(q2b.y, ka.y, qsaSignedDot4(q2b.x, ka.x, d2[h][nh][2]))));
                    d2[h][nh][3] = qsaSignedDot4(q2b.w, kb.w, qsaSignedDot4(q2b.z, kb.z, qsaSignedDot4(q2b.y, kb.y, qsaSignedDot4(q2b.x, kb.x, d2[h][nh][3]))));
                }
            }
        }
#endif

        auto emitRow = [&](int row, int rb, int rsub, const Q8RowMeta2SBranchless &lm) __attribute__((always_inline)) {
            if (rb <= 0)
                return;
            std::uint32_t *dst = packed_out + std::size_t(row) * p.block_capacity + tb + c_off;
            const bool aligned8 = (reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u;
            #pragma unroll
            for (int n = 0; n < 2; ++n)
            {
                const int cb = c_off + n * 8;
                if (cb + 1 < tlen && tb + cb + 1 < rb)
                {
                    const std::uint32_t w0 = q8Pack2SBranchlessBF16(
                        lm, sKm[cb + 0],
                        d1[0][n][rsub], d1[1][n][rsub], d1[2][n][rsub], d1[3][n][rsub],
                        d2[0][n][rsub], d2[1][n][rsub], d2[2][n][rsub], d2[3][n][rsub]);
                    const std::uint32_t w1 = q8Pack2SBranchlessBF16(
                        lm, sKm[cb + 1],
                        d1[0][n][rsub + 1], d1[1][n][rsub + 1], d1[2][n][rsub + 1], d1[3][n][rsub + 1],
                        d2[0][n][rsub + 1], d2[1][n][rsub + 1], d2[2][n][rsub + 1], d2[3][n][rsub + 1]);
                    if (aligned8)
                        *reinterpret_cast<uint2 *>(dst + n * 8) = make_uint2(w0, w1);
                    else
                    {
                        dst[n * 8 + 0] = w0;
                        dst[n * 8 + 1] = w1;
                    }
                }
                else if (cb < tlen && tb + cb < rb)
                {
                    dst[n * 8] = q8Pack2SBranchlessBF16(
                        lm, sKm[cb + 0],
                        d1[0][n][rsub], d1[1][n][rsub], d1[2][n][rsub], d1[3][n][rsub],
                        d2[0][n][rsub], d2[1][n][rsub], d2[2][n][rsub], d2[3][n][rsub]);
                }
            }
        };
        emitRow(row0, rb0, 0, sMeta[rl0]);
        emitRow(row1, rb1, 2, sMeta[rl1]);
        if (hasNext)
        {
            __syncthreads();
            storeKRegs(pfK, pfKm);
            __syncthreads();
        }
    }
}

/**
 * @brief Track 76 single-row zero-query-error `FP32 Q x K8` screener (coalesced `64`-pool tile, 4T/pool).
 * @details Stages `sQ[4][128]` (2 KB), conflict-free `sK[64][33]` (8.4 KB), `sKm[64]` (1 KB), and
 * `sMeta` (144 B) = **11,664 B SMEM** (`6 CTAs/SM` on SM86, `0 B` spills). Launches 1 CTA per 64 pools
 * for full SM saturation across `16K / 32K / 64K / 262K` contexts (`M = 1` or `terminal_row_only`).
 */
__global__ __launch_bounds__(256, 4) void screenPoolsFP32SingleRow256(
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
    const int tb = int(blockIdx.x) * 64;
    if (tb >= blocks)
        return;
    const int tlen = (blocks - tb < 64) ? (blocks - tb) : 64;

    __shared__ __align__(16) float sQ[4][128];         // 2,048 B
    __shared__ __align__(16) std::uint32_t sK[64][33]; // 8,448 B (odd stride -> 0 bank conflicts)
    __shared__ __align__(16) float4 sKm[64];           // 1,024 B
    __shared__ __align__(16) QsaFP32RowMetaSmem sMeta; //   144 B -> 11,664 B total

    const int tid = int(threadIdx.x);
    const float *qb = p.prepared_query + std::size_t(row) * 512;
    reinterpret_cast<float *>(sQ)[tid] = __ldg(qb + tid);
    reinterpret_cast<float *>(sQ)[tid + 256] = __ldg(qb + tid + 256);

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

    const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
    #pragma unroll
    for (int it = 0; it < 4; ++it)
    {
        const int i = it * 256 + tid;
        const int kl = i >> 4;
        const int w2 = i & 15;
        const uint2 v = (kl < tlen) ? __ldg(baseRec + kl * 17 + w2) : make_uint2(0u, 0u);
        sK[kl][w2 * 2 + 0] = v.x;
        sK[kl][w2 * 2 + 1] = v.y;
    }
    if (tid < 64)
    {
        sKm[tid] = (tid < tlen)
            ? qsaDecodeKeyMeta(__ldg(baseRec + tid * 17 + 16))
            : make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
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
    d0 += __shfl_xor_sync(0xffffffffu, d0, 2, 32);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2, 32);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 2, 32);
    d3 += __shfl_xor_sync(0xffffffffu, d3, 2, 32);
    d0 += __shfl_xor_sync(0xffffffffu, d0, 1, 32);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 1, 32);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 1, 32);
    d3 += __shfl_xor_sync(0xffffffffu, d3, 1, 32);

    if (sub4 == 0)
    {
        auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
        packed_out[std::size_t(row) * p.block_capacity + tb + kl] =
            qsaPackFP32Joint16BF16(sMeta, sKm[kl], d0, d1, d2, d3);
    }
}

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
 * @brief Track 76 single-row zero-query-error `FP32 Q x K8` screener with fused dual 992-bin SMEM histogram.
 * @tparam KChunk Pools processed per CTA (`128` amortizes `sQ`/`sMeta` load & histogram flush across 2 tiles).
 * @details Accumulates exact dual 992-bin `(lo16, hi16)` histograms directly into `p.selected[row, 0..1983]`
 * while emitting packed BF16 intervals to `p.scores`, eliminating `histBF16Dual992MultiCTAKernel` (zero
 * global `p.scores` re-read, `19,600 B` SMEM, `3 CTAs/SM` on SM86, `0 B` spills, `0-ULP` bit-exact).
 */
template <int KChunk>
__global__ __launch_bounds__(256, 3) void screenPoolsFP32SingleRow256FusedHist(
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
    const int k_start = int(blockIdx.x) * KChunk;
    if (k_start >= blocks)
        return;
    const int k_end = (k_start + KChunk < blocks) ? (k_start + KChunk) : blocks;

    __shared__ __align__(16) float sQ[4][128];         // 2,048 B
    __shared__ __align__(16) std::uint32_t sK[64][33]; // 8,448 B (odd stride -> 0 bank conflicts)
    __shared__ __align__(16) float4 sKm[64];           // 1,024 B
    __shared__ __align__(16) QsaFP32RowMetaSmem sMeta; //   144 B
    __shared__ std::uint32_t sHLo[992];                // 3,968 B
    __shared__ std::uint32_t sHHi[992];                // 3,968 B -> 19,600 B total

    const int tid = int(threadIdx.x);
    const float *qb = p.prepared_query + std::size_t(row) * 512;
    reinterpret_cast<float *>(sQ)[tid] = __ldg(qb + tid);
    reinterpret_cast<float *>(sQ)[tid + 256] = __ldg(qb + tid + 256);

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
    for (int i = tid; i < 992; i += 256)
    {
        sHLo[i] = 0u;
        sHHi[i] = 0u;
    }
    __syncthreads();

    const int pool_local = tid >> 2;
    const int sub4 = tid & 3;
    const int wave_lane = tid & 31;
    const int w_beg = sub4 * 8;
    const auto *q0_4 = reinterpret_cast<const float4 *>(sQ[0]);
    const auto *q1_4 = reinterpret_cast<const float4 *>(sQ[1]);
    const auto *q2_4 = reinterpret_cast<const float4 *>(sQ[2]);
    const auto *q3_4 = reinterpret_cast<const float4 *>(sQ[3]);
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores) + std::size_t(row) * p.block_capacity;
    std::uint32_t zlo = 0u, zhi = 0u;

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
            const uint2 v = (kl < tlen) ? __ldg(baseRec + kl * 17 + w2) : make_uint2(0u, 0u);
            sK[kl][w2 * 2 + 0] = v.x;
            sK[kl][w2 * 2 + 1] = v.y;
        }
        if (tid < 64)
        {
            sKm[tid] = (tid < tlen)
                ? qsaDecodeKeyMeta(__ldg(baseRec + tid * 17 + 16))
                : make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
        }
        __syncthreads();

        // Keep all 32 lanes convergent across __shfl_xor_sync; gate only the output + histogram write.
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const int w = w_beg + j;
            const std::uint32_t kw = sK[pool_local][w];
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
        d0 += __shfl_xor_sync(0xffffffffu, d0, 2, 32);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 2, 32);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 2, 32);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 2, 32);
        d0 += __shfl_xor_sync(0xffffffffu, d0, 1, 32);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 1, 32);
        d2 += __shfl_xor_sync(0xffffffffu, d2, 1, 32);
        d3 += __shfl_xor_sync(0xffffffffu, d3, 1, 32);

        if (pool_local < tlen && sub4 == 0)
        {
            const std::uint32_t w = qsaPackFP32Joint16BF16(sMeta, sKm[pool_local], d0, d1, d2, d3);
            packed_out[tb + pool_local] = w;
            const std::uint32_t blo = q8Bf16ToBin992(w & 0xffffu);
            const std::uint32_t bhi = q8Bf16ToBin992(w >> 16);
            if (blo == 0u) ++zlo; else atomicAdd(&sHLo[blo], 1u);
            if (bhi == 0u) ++zhi; else atomicAdd(&sHHi[bhi], 1u);
        }
        __syncthreads();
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

    auto *gHLo = reinterpret_cast<std::uint32_t *>(p.selected + std::size_t(row) * QwenSparseSelected);
    auto *gHHi = gHLo + 992;
    for (int i = tid; i < 992; i += 256)
    {
        if (sHLo[i] != 0u) atomicAdd(&gHLo[i], sHLo[i]);
        if (sHHi[i] != 0u) atomicAdd(&gHHi[i], sHHi[i]);
    }
}

/**
 * @brief Track 76 multi-row zero-query-error `FP32 Q x K8` screener (`8 rows x 32 pools`, 0 bank conflicts).
 * @tparam KChunk Pools processed per `blockIdx.y` tile (`64` gives high SM occupancy at 16K..64K).
 * @details Maps each 32-lane warp to 1 row (`rl = tid >> 5`) and 32 consecutive pools (`kl = tid & 31`),
 * yielding 100% uniform warp-broadcast reads from `sQ[rl]` and `sMeta[rl]`, conflict-free `sK[kl][w]`
 * reads, and 128-byte coalesced `p.scores` stores. Uses `22,272 B` SMEM (`4 CTAs/SM` on SM86, `0 B` spills).
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void screenPoolsFP32Tiled8x32(
    const __grid_constant__ QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    const int row_base = int(blockIdx.x) * 8;
    if (row_base >= r.live_rows)
        return;
    const int max_row = (row_base + 7 < r.live_rows - 1) ? (row_base + 7) : (r.live_rows - 1);
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.y) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ __align__(16) float sQ[8][4][128];          // 16,384 B
    __shared__ __align__(16) std::uint32_t sK[32][33];     //  4,224 B (odd stride -> 0 bank conflicts)
    __shared__ __align__(16) float4 sKm[32];               //    512 B
    __shared__ __align__(16) QsaFP32RowMetaSmem sMeta[8];  //  1,152 B -> 22,272 B total

    const int tid = int(threadIdx.x);
    #pragma unroll
    for (int it = 0; it < 4; ++it)
    {
        const int i = it * 256 + tid; // 0..1023 float4 entries across 8 rows x 128 float4
        const int rl = i >> 7;
        const int f4 = i & 127;
        const int row = row_base + rl;
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        reinterpret_cast<float4 *>(sQ[rl])[f4] = (rb > QwenSparseBlocks)
            ? __ldg(reinterpret_cast<const float4 *>(p.prepared_query + std::size_t(row) * 512) + f4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (tid < 128)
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
    __syncthreads();

    const int rl = tid >> 5;
    const int kl = tid & 31;
    const int row = row_base + rl;
    const int raw_b = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
    const int row_blocks = (raw_b > QwenSparseBlocks) ? raw_b : 0;
    const auto *q0_4 = reinterpret_cast<const float4 *>(sQ[rl][0]);
    const auto *q1_4 = reinterpret_cast<const float4 *>(sQ[rl][1]);
    const auto *q2_4 = reinterpret_cast<const float4 *>(sQ[rl][2]);
    const auto *q3_4 = reinterpret_cast<const float4 *>(sQ[rl][3]);
    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);

    #pragma unroll 1
    for (int tb = k_start; tb < k_end; tb += 32)
    {
        const int tlen = (k_end - tb < 32) ? (k_end - tb) : 32;
        const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
        #pragma unroll
        for (int it = 0; it < 2; ++it)
        {
            const int i = it * 256 + tid;
            const int pk_l = i >> 4;
            const int w2 = i & 15;
            const uint2 v = (pk_l < tlen) ? __ldg(baseRec + pk_l * 17 + w2) : make_uint2(0u, 0u);
            sK[pk_l][w2 * 2 + 0] = v.x;
            sK[pk_l][w2 * 2 + 1] = v.y;
        }
        if (tid < 32)
        {
            sKm[tid] = (tid < tlen)
                ? qsaDecodeKeyMeta(__ldg(baseRec + tid * 17 + 16))
                : make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
        }
        __syncthreads();

        const int blk = tb + kl;
        if (row_blocks > 0 && kl < tlen && blk < row_blocks)
        {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll 4
            for (int w = 0; w < 32; ++w)
            {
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
            packed_out[std::size_t(row) * p.block_capacity + blk] =
                qsaPackFP32Joint16BF16(sMeta[rl], sKm[kl], d0, d1, d2, d3);
        }
        __syncthreads();
    }
}

/**
 * @brief Track 76 `2-Slice Q8` SM80+ INT8 Tensor Core (`mma.m16n8k32.s8`) `16x64` decode screener.
 * @tparam KChunk Complete pools processed per `blockIdx.y` tile (`64` maximizes SM occupancy at 16K..64K).
 * @details
 * - Reconstructs slice-2 codes `sQ2[16][4][8]` on-the-fly in the CTA prologue from L2-resident
 *   `p.prepared_query` + `q_packed` + `q_scale` + `q2_scale` via `qsaQuantizeSlice2` (`0 B` extra VRAM).
 * - Stages `sQ1[16][4][8]` (8 KB), `sQ2[16][4][8]` (8 KB), `sK[64][8]` (8 KB), `sKm[64]` (1 KB),
 *   and `sMeta[16]` (4,864 B) = **30,464 B SMEM** (`3 CTAs/SM` on SM86, `0 B` spills).
 * - Splits `64` pools across 8 warps (`1` `N=8` tile/warp), reusing each `ldmatrix.x2` key fragment
 *   across BOTH slice-1 and slice-2 `mma.m16n8k32` chains (`32` total `int32` accumulators/thread).
 * - Falls back to exact compile-time `__dp4a` on pre-SM80 architectures with identical outputs.
 */
template <int KChunk>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 3)
#endif
void screenPools2QImma16x64BF16(
    const __grid_constant__ QwenSparseIndexer p)
{
    const auto r = indexerReplay(p);
    require(!p.transaction_prior || p.transaction_prior->row_capacity == p.row_capacity);
    if (r.live_rows <= 0)
        return;
    if (p.terminal_row_only && blockIdx.x != 0)
        return;
    const int row_base = int(blockIdx.x) * 16;
    if (!p.terminal_row_only && row_base >= r.live_rows)
        return;
    const int max_row = p.terminal_row_only
        ? (r.live_rows - 1)
        : ((row_base + 15 < r.live_rows - 1) ? (row_base + 15) : (r.live_rows - 1));
    const int max_blocks = (r.prefix_tokens + max_row + 1) / 4;
    if (max_blocks <= QwenSparseBlocks)
        return;
    const int k_start = int(blockIdx.y) * KChunk;
    if (k_start >= max_blocks)
        return;
    const int k_end = (k_start + KChunk < max_blocks) ? (k_start + KChunk) : max_blocks;

    __shared__ __align__(16) uint4 sQ1[16][4][8];         //  8,192 B
    __shared__ __align__(16) uint4 sQ2[16][4][8];         //  8,192 B
    __shared__ __align__(16) uint4 sK[64][8];             //  8,192 B
    __shared__ __align__(16) float4 sKm[64];              //  1,024 B
    __shared__ __align__(16) Qsa2QRowMetaSmem sMeta[16];  //  4,864 B -> 30,464 B total

    const int tid = int(threadIdx.x);
    auto mapRow = [&](int rl) noexcept -> int {
        return p.terminal_row_only ? ((rl == 0) ? (r.live_rows - 1) : r.live_rows) : (row_base + rl);
    };

    // Load sQ1 and reconstruct bit-identical sQ2 on-the-fly (4 threads per (row, head), 2 uint4 each).
    {
        const int pair = tid >> 2; // 0..63
        const int rl = pair >> 2;  // 0..15
        const int h = pair & 3;    // 0..3
        const int sub4 = tid & 3;  // 0..3
        const int row = mapRow(rl);
        const int rb = (row < r.live_rows) ? ((r.prefix_tokens + row + 1) / 4) : 0;
        const bool active = (rb > QwenSparseBlocks);
        const float s1 = active ? p.query_q8_meta[row].q_scale[h] : 0.0f;
        const float s2 = active ? p.query_q8_meta[row].q2_scale[h] : 0.0f;
        const bool has_s2 = active && (s2 > 0.0f);
        const float inv_s2 = has_s2 ? qsaExactRcp(s2) : 0.0f;

        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int w4 = sub4 * 2 + j;
            const int sw = w4 ^ (rl & 7);
            if (!active)
            {
                sQ1[rl][h][sw] = make_uint4(0u, 0u, 0u, 0u);
                sQ2[rl][h][sw] = make_uint4(0u, 0u, 0u, 0u);
            }
            else
            {
                const uint4 q1v = *reinterpret_cast<const uint4 *>(&p.query_q8_meta[row].q_packed[h][w4 * 4]);
                sQ1[rl][h][sw] = q1v;
                if (!has_s2)
                {
                    sQ2[rl][h][sw] = make_uint4(0u, 0u, 0u, 0u);
                }
                else
                {
                    const auto *qf4 = reinterpret_cast<const float4 *>(
                        p.prepared_query + std::size_t(row) * 512 + h * 128 + w4 * 16);
                    auto packWord = [&](std::uint32_t q1w, float4 qv4) noexcept -> std::uint32_t {
                        const int i0 = qsaQuantizeSlice2(qv4.x, static_cast<std::int8_t>(q1w & 0xffu), s1, inv_s2);
                        const int i1 = qsaQuantizeSlice2(qv4.y, static_cast<std::int8_t>((q1w >> 8) & 0xffu), s1, inv_s2);
                        const int i2 = qsaQuantizeSlice2(qv4.z, static_cast<std::int8_t>((q1w >> 16) & 0xffu), s1, inv_s2);
                        const int i3 = qsaQuantizeSlice2(qv4.w, static_cast<std::int8_t>(q1w >> 24), s1, inv_s2);
                        return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i0)))
                             | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i1))) << 8)
                             | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i2))) << 16)
                             | (static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(i3))) << 24);
                    };
                    sQ2[rl][h][sw] = make_uint4(
                        packWord(q1v.x, __ldg(qf4 + 0)),
                        packWord(q1v.y, __ldg(qf4 + 1)),
                        packWord(q1v.z, __ldg(qf4 + 2)),
                        packWord(q1v.w, __ldg(qf4 + 3)));
                }
            }
        }
    }

    // Load per-row metadata into sMeta[0..15] (1 thread per (row, subset)).
    {
        const int rl = tid >> 4;
        const int m = tid & 15;
        const int row = mapRow(rl);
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

    const int wk = tid >> 5;  // 0..7 (each warp owns 1 N=8 pool slice: wk*8 .. wk*8+7)
    const int lane = tid & 31;
    const int rl0 = lane >> 2;
    const int rl1 = rl0 + 8;
    const int row0 = mapRow(rl0);
    const int row1 = mapRow(rl1);
    const int raw0 = (row0 < r.live_rows) ? ((r.prefix_tokens + row0 + 1) / 4) : 0;
    const int raw1 = (row1 < r.live_rows) ? ((r.prefix_tokens + row1 + 1) / 4) : 0;
    const int rb0 = (raw0 > QwenSparseBlocks) ? raw0 : 0;
    const int rb1 = (raw1 > QwenSparseBlocks) ? raw1 : 0;

    auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
    const int c_off = wk * 8 + (lane & 3) * 2;
    const int q_rl = lane & 15;
    const int q_half = lane >> 4;
    const int k_kl = wk * 8 + (lane & 7);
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
            sKm[tid] = (tid < tlen)
                ? qsaDecodeKeyMeta(__ldg(baseRec + tid * 17 + 16))
                : make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
        }
        __syncthreads();

        std::int32_t d1[4][4]{};
        std::int32_t d2[4][4]{};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32)
        {
            const unsigned pk = static_cast<unsigned>(
                __cvta_generic_to_shared(&sK[k_kl][(k32 * 2 + k_half) ^ (k_kl & 7)]));
            unsigned bf[2];
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bf[0]), "=r"(bf[1]) : "r"(pk));
            #pragma unroll
            for (int h = 0; h < 4; ++h)
            {
                const unsigned pq1 = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sQ1[q_rl][h][(k32 * 2 + q_half) ^ (q_rl & 7)]));
                unsigned af1[4];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af1[0]), "=r"(af1[1]), "=r"(af1[2]), "=r"(af1[3]) : "r"(pq1));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d1[h][0]), "+r"(d1[h][1]), "+r"(d1[h][2]), "+r"(d1[h][3])
                    : "r"(af1[0]), "r"(af1[1]), "r"(af1[2]), "r"(af1[3]), "r"(bf[0]), "r"(bf[1]));

                const unsigned pq2 = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sQ2[q_rl][h][(k32 * 2 + q_half) ^ (q_rl & 7)]));
                unsigned af2[4];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(af2[0]), "=r"(af2[1]), "=r"(af2[2]), "=r"(af2[3]) : "r"(pq2));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+r"(d2[h][0]), "+r"(d2[h][1]), "+r"(d2[h][2]), "+r"(d2[h][3])
                    : "r"(af2[0]), "r"(af2[1]), "r"(af2[2]), "r"(af2[3]), "r"(bf[0]), "r"(bf[1]));
            }
        }
#else
        (void)q_rl;
        (void)q_half;
        (void)k_kl;
        (void)k_half;
        const int k0 = c_off;
        const int k1 = c_off + 1;
        #pragma unroll
        for (int h = 0; h < 4; ++h)
        {
            #pragma unroll 1
            for (int w4 = 0; w4 < 8; ++w4)
            {
                const uint4 ka = sK[k0][w4 ^ (k0 & 7)];
                const uint4 kb = sK[k1][w4 ^ (k1 & 7)];
                const uint4 q1a = sQ1[rl0][h][w4 ^ (rl0 & 7)];
                const uint4 q1b = sQ1[rl1][h][w4 ^ (rl1 & 7)];
                d1[h][0] = qsaSignedDot4(q1a.w, ka.w, qsaSignedDot4(q1a.z, ka.z, qsaSignedDot4(q1a.y, ka.y, qsaSignedDot4(q1a.x, ka.x, d1[h][0]))));
                d1[h][1] = qsaSignedDot4(q1a.w, kb.w, qsaSignedDot4(q1a.z, kb.z, qsaSignedDot4(q1a.y, kb.y, qsaSignedDot4(q1a.x, kb.x, d1[h][1]))));
                d1[h][2] = qsaSignedDot4(q1b.w, ka.w, qsaSignedDot4(q1b.z, ka.z, qsaSignedDot4(q1b.y, ka.y, qsaSignedDot4(q1b.x, ka.x, d1[h][2]))));
                d1[h][3] = qsaSignedDot4(q1b.w, kb.w, qsaSignedDot4(q1b.z, kb.z, qsaSignedDot4(q1b.y, kb.y, qsaSignedDot4(q1b.x, kb.x, d1[h][3]))));
                const uint4 q2a = sQ2[rl0][h][w4 ^ (rl0 & 7)];
                const uint4 q2b = sQ2[rl1][h][w4 ^ (rl1 & 7)];
                d2[h][0] = qsaSignedDot4(q2a.w, ka.w, qsaSignedDot4(q2a.z, ka.z, qsaSignedDot4(q2a.y, ka.y, qsaSignedDot4(q2a.x, ka.x, d2[h][0]))));
                d2[h][1] = qsaSignedDot4(q2a.w, kb.w, qsaSignedDot4(q2a.z, kb.z, qsaSignedDot4(q2a.y, kb.y, qsaSignedDot4(q2a.x, kb.x, d2[h][1]))));
                d2[h][2] = qsaSignedDot4(q2b.w, ka.w, qsaSignedDot4(q2b.z, ka.z, qsaSignedDot4(q2b.y, ka.y, qsaSignedDot4(q2b.x, ka.x, d2[h][2]))));
                d2[h][3] = qsaSignedDot4(q2b.w, kb.w, qsaSignedDot4(q2b.z, kb.z, qsaSignedDot4(q2b.y, kb.y, qsaSignedDot4(q2b.x, kb.x, d2[h][3]))));
            }
        }
#endif

        auto emitRow = [&](int row, int rb, int rsub, const Qsa2QRowMetaSmem &lm) __attribute__((always_inline)) {
            if (rb <= 0)
                return;
            std::uint32_t *dst = packed_out + std::size_t(row) * p.block_capacity + tb + c_off;
            const bool aligned8 = (reinterpret_cast<std::uintptr_t>(dst) & 7u) == 0u;
            if (c_off + 1 < tlen && tb + c_off + 1 < rb)
            {
                const std::uint32_t w0 = qsaPack2QJoint16BF16<true>(
                    lm, sKm[c_off + 0],
                    d1[0][rsub], d1[1][rsub], d1[2][rsub], d1[3][rsub],
                    d2[0][rsub], d2[1][rsub], d2[2][rsub], d2[3][rsub]);
                const std::uint32_t w1 = qsaPack2QJoint16BF16<true>(
                    lm, sKm[c_off + 1],
                    d1[0][rsub + 1], d1[1][rsub + 1], d1[2][rsub + 1], d1[3][rsub + 1],
                    d2[0][rsub + 1], d2[1][rsub + 1], d2[2][rsub + 1], d2[3][rsub + 1]);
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
                dst[0] = qsaPack2QJoint16BF16<true>(
                    lm, sKm[c_off + 0],
                    d1[0][rsub], d1[1][rsub], d1[2][rsub], d1[3][rsub],
                    d2[0][rsub], d2[1][rsub], d2[2][rsub], d2[3][rsub]);
            }
        };
        emitRow(row0, rb0, 0, sMeta[rl0]);
        emitRow(row1, rb1, 2, sMeta[rl1]);
        __syncthreads();
    }
}

/**
 * @brief Single-row `1-Slice Q8` (`__dp4a`) BF16 Joint-16 screener (coalesced `64`-pool tile, 4T/pool).
 * @details Preserves explicit `OneSlice` mode on the exact same dual-BF16 decode pipeline for ablations.
 */
__global__ __launch_bounds__(256, 4) void screenPools1QSingleRow256BF16(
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
    const int tb = int(blockIdx.x) * 64;
    if (tb >= blocks)
        return;
    const int tlen = (blocks - tb < 64) ? (blocks - tb) : 64;

    __shared__ __align__(16) std::uint32_t sQ[4][32];  //   512 B
    __shared__ __align__(16) std::uint32_t sK[64][33]; // 8,448 B
    __shared__ __align__(16) float4 sKm[64];           // 1,024 B
    __shared__ __align__(16) Qsa2QRowMetaSmem sMeta;   //   304 B -> 10,288 B total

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
    const auto *baseRec = reinterpret_cast<const uint2 *>(p.pooled_keys_q8 + tb);
    #pragma unroll
    for (int it = 0; it < 4; ++it)
    {
        const int i = it * 256 + tid;
        const int kl = i >> 4;
        const int w2 = i & 15;
        const uint2 v = (kl < tlen) ? __ldg(baseRec + kl * 17 + w2) : make_uint2(0u, 0u);
        sK[kl][w2 * 2 + 0] = v.x;
        sK[kl][w2 * 2 + 1] = v.y;
    }
    if (tid < 64)
    {
        sKm[tid] = (tid < tlen)
            ? qsaDecodeKeyMeta(__ldg(baseRec + tid * 17 + 16))
            : make_float4(0.0f, 0.0f, 0.0f, __uint_as_float(1u));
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
        d0 = qsaSignedDot4(sQ[0][w], kw, d0);
        d1 = qsaSignedDot4(sQ[1][w], kw, d1);
        d2 = qsaSignedDot4(sQ[2][w], kw, d2);
        d3 = qsaSignedDot4(sQ[3][w], kw, d3);
    }
    d0 += __shfl_xor_sync(0xffffffffu, d0, 2, 32);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 2, 32);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 2, 32);
    d3 += __shfl_xor_sync(0xffffffffu, d3, 2, 32);
    d0 += __shfl_xor_sync(0xffffffffu, d0, 1, 32);
    d1 += __shfl_xor_sync(0xffffffffu, d1, 1, 32);
    d2 += __shfl_xor_sync(0xffffffffu, d2, 1, 32);
    d3 += __shfl_xor_sync(0xffffffffu, d3, 1, 32);

    if (sub4 == 0)
    {
        auto *packed_out = reinterpret_cast<std::uint32_t *>(p.scores);
        packed_out[std::size_t(row) * p.block_capacity + tb + kl] =
            qsaPack2QJoint16BF16<false>(sMeta, sKm[kl], d0, d1, d2, d3, 0, 0, 0, 0);
    }
}

/**
 * @brief Grouped `16x16` `1-Slice Q8` (`__dp4a`) BF16 Joint-16 screener (`15,424 B` SMEM, 0 shuffles).
 */
template <int KChunk>
__global__ __launch_bounds__(256, 4) void screenPools1QTiled16x16BF16(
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

    __shared__ __align__(16) uint2 sQ[16][4][16];         //  8,192 B
    __shared__ __align__(16) uint2 sK[16 * 17];           //  2,176 B
    __shared__ __align__(16) float4 sKm[16];              //    256 B
    __shared__ __align__(16) Qsa2QRowMetaSmem sMeta[16];  //  4,864 B -> 15,488 B total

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
        sK[tid] = (tid < v) ? __ldg(src + tid) : make_uint2(0u, 0u);
        if (tid < 16)
        {
            sK[256 + tid] = (256 + tid < v) ? __ldg(src + 256 + tid) : make_uint2(0u, 0u);
            sKm[tid] = (tid < tlen)
                ? qsaDecodeKeyMeta(__ldg(src + tid * 17 + 16))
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
                d0 = qsaSignedDot4(q0.y, kv.y, qsaSignedDot4(q0.x, kv.x, d0));
                d1 = qsaSignedDot4(q1.y, kv.y, qsaSignedDot4(q1.x, kv.x, d1));
                d2 = qsaSignedDot4(q2.y, kv.y, qsaSignedDot4(q2.x, kv.x, d2));
                d3 = qsaSignedDot4(q3.y, kv.y, qsaSignedDot4(q3.x, kv.x, d3));
            }
            packed_out[std::size_t(row) * p.block_capacity + blk] =
                qsaPack2QJoint16BF16<false>(sMeta[r0_loc], sKm[k0_loc], d0, d1, d2, d3, 0, 0, 0, 0);
        }
        __syncthreads();
    }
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

/**
 * @brief 32-lane parallel suffix scan over a 992-bin 2-BF16-ULP histogram returning sound cutoff.
 * @param hist992 Global or shared 992-bin uint32 histogram (`32 * 31 = 992`).
 * @param shared_out Shared scalar slot receiving the selected BF16 bit pattern.
 * @param upper False -> sound lower bound `t_L <= exact 512th lo16` (`bin==0 -> 0`);
 *              True  -> sound upper bound `t_H >= exact 512th hi16` (`bin==991 -> 0x7f80`).
 */
__device__ __forceinline__ std::uint32_t q8FindHistBF16_992(
    const std::uint32_t *hist992, int &shared_out, bool upper)
{
    const int tid = int(threadIdx.x);
    if (tid < 32)
    {
        std::uint32_t tot = 0u;
        for (int i = 0; i < 31; ++i)
            tot += hist992[tid * 31 + i];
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
            shared_out = upper
                ? ((bin >= 991) ? 0x7f80 : (0x3b80 + bin * 2 + 1))
                : ((bin <= 0) ? 0 : (0x3b80 + bin * 2));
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

/**
 * @brief 16-lane exact FP32 `4+5+4+1` refinement of `s.ambig_blk[0..n_buf-1]` with `DefIn` bypass
 *        and dynamic `dyn_tL` tightening.
 */
__device__ __forceinline__ void q8FlushRefineBuffer16(
    const QwenSparseIndexer &p, Q8RefineBankStorage &s, const float *sQ,
    int &n_buf, int &bank_sz, int &bank_act, std::uint64_t &min_key, std::uint32_t &dyn_tL)
{
    const int tid = int(threadIdx.x);
    const int sg = tid >> 5;
    const int lane32 = tid & 31;
    const std::uint32_t prior_wave = (1u << lane32) - 1u;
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
    {
        q8CompactBank512<false>(s, bank_sz, bank_act, min_key);
        const std::uint32_t tightened = static_cast<std::uint32_t>(min_key >> 48);
        if (tightened > dyn_tL)
            dyn_tL = tightened;
    }
}

// ============================================================================
// Multi-CTA (P-way parallel per row) path for M <= 16 and terminal_row_only
// ============================================================================

/**
 * @brief Stage M1: P CTAs/row accumulate dual 992-bin (2-BF16-ULP) `lo16` and `hi16` histograms
 *        into `p.selected[row, 0..991]` and `p.selected[row, 992..1983]`.
 */
__global__ __launch_bounds__(256, 4) void histBF16Dual992MultiCTAKernel(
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

    __shared__ std::uint32_t sHLo[992];
    __shared__ std::uint32_t sHHi[992];
    const int tid = int(threadIdx.x);
    const int wave_lane = tid & 31;
    for (int i = tid; i < 992; i += 256)
    {
        sHLo[i] = 0u;
        sHHi[i] = 0u;
    }
    __syncthreads();

    const auto *pk = reinterpret_cast<const std::uint32_t *>(p.scores + std::size_t(row) * p.block_capacity);
    std::uint32_t zlo = 0u, zhi = 0u;
    for (int blk = beg + tid; blk < end; blk += 256)
    {
        const std::uint32_t w = __ldcs(pk + blk);
        const std::uint32_t blo = q8Bf16ToBin992(w & 0xffffu);
        const std::uint32_t bhi = q8Bf16ToBin992(w >> 16);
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

    auto *gHLo = reinterpret_cast<std::uint32_t *>(p.selected + std::size_t(row) * QwenSparseSelected);
    auto *gHHi = gHLo + 992;
    for (int i = tid; i < 992; i += 256)
    {
        if (sHLo[i] != 0u) atomicAdd(&gHLo[i], sHLo[i]);
        if (sHHi[i] != 0u) atomicAdd(&gHHi[i], sHHi[i]);
    }
}

/**
 * @brief Stage M2: P CTAs/row refine ONLY ambiguous pools (`hi16 >= dyn_tL && lo16 <= t_H`) via
 *        16-lane exact FP32 `4+5+4+1`, bypassing `DefIn` (`lo16 > t_H`) without reading `pooled_keys`.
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
    std::uint32_t dyn_tL = q8FindHistBF16_992(gHLo, s.shift, false);
    {
        const std::uint32_t t_H_val = q8FindHistBF16_992(gHHi, s.rank, true);
        if (tid == 0)
            s.wave_cnt[10] = t_H_val;
        __syncthreads();
    }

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
        const std::uint32_t w = v ? __ldcs(pk + blk) : 0u;
        const bool pass = v && ((w >> 16) >= dyn_tL);
        const bool def_in = pass && ((w & 0xffffu) > s.wave_cnt[10]);
        const std::uint32_t pm = qsaWaveBallot(pass);
        if (wave_lane == 0)
            s.wave_cnt[wave_id] = static_cast<std::uint32_t>(qsaWavePopc(pm));
        __syncthreads();
        int before = qsaWavePopc(pm & prior_wave), total = 0;
        #pragma unroll
        for (int wv = 0; wv < kCudaQsaWaves256; ++wv)
        {
            const int wc = static_cast<int>(s.wave_cnt[wv]);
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
        __syncthreads();
    }
    if (n_buf > 0)
        q8FlushRefineBuffer16(p, s, sQ, n_buf, bank_sz, bank_act, min_key, dyn_tL);
    if (bank_sz > QwenSparseBlocks)
        q8CompactBank512<false>(s, bank_sz, bank_act, min_key);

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
            acc += output[1984 + part];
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ >= 1200)
__global__ __launch_bounds__(256, 3)
#else
__global__ __launch_bounds__(256, 4)
#endif
void refineAndSelectSingleCTAKernel(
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
