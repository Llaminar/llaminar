/**
 * @file CUDAQwenSparseFP16Attention.cuh
 * @brief Native CUDA FP16 tiled sparse attention with FP32 online totals.
 *
 * Mirrors ROCmQwenSparseFP16Attention.cuh for backend symmetry on CUDA:
 * - 8-part program (prefill & uniform) shares each 64-token KV tile across 4 heads
 *   (128 threads = 4 warps, 1 warp32 per query head, 2 tokens per lane).
 * - 33-part program (single-request decode & grouped verifier) shares each 64-token
 *   KV tile across 6 heads (192 threads = 6 warps, 1 warp32 per query head) so
 *   every selected tile up to 2051 tokens executes in one single-pass CTA per part.
 *
 * Each warp owns one query head with zero cross-warp softmax or PV barriers:
 * - QK dots reuse each loaded query 128-bit vector across two tokens (lane and
 *   lane + 32) in ascending FP32 FMA order.
 * - Softmax max/sum stay 100% warp-local via 5-step __shfl_xor_sync.
 * - PV splits even and odd token chains into separate half2 accumulators per lane,
 *   widens into FP32 online totals with exact 1/128 probability scaling, and sums
 *   even + odd once at partial publication to preserve the exact parity order.
 * - All storage is caller-owned or static shared memory (~21.5 KB for G6 -> 4 CTAs/SM
 *   on SM86), zero register spills, zero dynamic allocation.
 */
#pragma once

#include <cuda_fp16.h>
#include <cmath>

namespace llaminar2::qwen4exp::cuda_sparse_detail
{
/** @brief Exact online-max rescale multipliers; matches ROCmQwenSparseOnlineRescale.cuh. */
struct SparseHalfOnlineScales
{
    float previous; ///< Scale applied to prior FP32 numerator and denominator totals.
    float tile;     ///< Scale applied to current tile totals.
};

/**
 * @brief Elide only finite zero-difference exponentials while retaining nonfinite behavior.
 * @param maximum Running maximum before this tile.
 * @param tileMaximum Warp-reduced maximum of this tile.
 * @param denominator Running denominator before this tile.
 * @param nextMaximum Caller's fmaxf(maximum, tileMaximum).
 * @return Exact (previous, tile) scale pair.
 */
__device__ __forceinline__ SparseHalfOnlineScales sparseHalfOnlineScales(
    float maximum, float tileMaximum, float denominator, float nextMaximum)
{
    if (isfinite(maximum) && isfinite(tileMaximum))
    {
        if (maximum < tileMaximum)
            return {denominator == 0.0f ? 0.0f : expf(maximum - nextMaximum), 1.0f};
        if (maximum > tileMaximum)
            return {denominator == 0.0f ? 0.0f : 1.0f, expf(tileMaximum - nextMaximum)};
        return {denominator == 0.0f ? 0.0f : 1.0f, 1.0f};
    }
    if (maximum == -INFINITY && denominator == 0.0f && isfinite(tileMaximum))
        return {0.0f, 1.0f};
    return {denominator == 0.0f ? 0.0f : expf(maximum - nextMaximum),
            expf(tileMaximum - nextMaximum)};
}

/** @brief Four naturally aligned packed-half pairs (16 bytes = 8 FP16 values). */
struct alignas(16) SparseHalfVector
{
    half2 pairs[4];
};
static_assert(sizeof(SparseHalfVector) == 16);

/** @brief Two packed-half pairs (8 bytes = 4 FP16 values) for split-half RoPE reads. */
struct alignas(8) SparseHalfDuo
{
    half2 pairs[2];
};
static_assert(sizeof(SparseHalfDuo) == 8);

/**
 * @brief Rotate one native FP16 split-half key pair with exact FP16 rounding boundaries.
 *
 * Uses explicit __fmul_rn / __fadd_rn so --use_fast_math never contracts products
 * across the FP16 rounding boundaries required by the canonical readKey contract.
 */
__device__ __forceinline__ float2 rotateSparseHalfSplitPair(
    const QwenSparseKV& kv, const QwenSparseReplay& r,
    int logical, int coordinate, float low, float high)
{
    float cosine, sine;
    detail::rotaryFactors(kv.key_rotary_source, kv.key_cosine, kv.key_sine,
        r.position_origin + logical, coordinate, 64, kv.key_policy.rope_theta,
        cosine, sine, nullptr, kv.key_negative_log_theta);
    constexpr auto repr = QwenSparseScalar::FP16;
    const float c = detail::roundRepresentation(cosine, repr);
    const float s = detail::roundRepresentation(sine, repr);
    const float first = detail::roundRepresentation(
        __fadd_rn(
            detail::roundRepresentation(__fmul_rn(low, c), repr),
            detail::roundRepresentation(__fmul_rn(-high, s), repr)),
        repr);
    const float second = detail::roundRepresentation(
        __fadd_rn(
            detail::roundRepresentation(__fmul_rn(high, c), repr),
            detail::roundRepresentation(__fmul_rn(low, s), repr)),
        repr);
    return make_float2(first, second);
}

/**
 * @brief Async 16-byte global-to-shared copy (bypassing L1 on SM80+).
 */
__device__ __forceinline__ void sparseCpAsync16(void* dst_smem, const void* src_gmem)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(src_gmem) : "memory");
#else
    *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void sparseCpAsyncCommit()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void sparseCpAsyncWaitAll()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

/** @brief Padded half2 stride for 64-coordinate (32 half2) K panels: 36 half2 = 144 B (16B-aligned, bank-conflict free). */
constexpr int SparseKeyPanelStrideHalf2 = 36;

/** @brief Padded half2 stride for 128-coordinate (64 half2) K panels: 68 half2 = 272 B (16B-aligned, bank-conflict free). */
constexpr int SparseKeyPanel128StrideHalf2 = 68;

/**
 * @brief Cooperatively load and rotate the 64-coordinate (0..63) key panel when Transform == true.
 * @tparam FullPanel True only when the caller proved count == 64.
 * @tparam IdentityAddressing True only when the caller proved sorted identity [begin, begin+count).
 * @tparam Threads CTA thread count (128 for G4, 192 for G6, or 384 for G12).
 */
template<bool FullPanel, bool IdentityAddressing, int Threads>
__device__ __forceinline__ void copySparseHalfKeysTransformPanel0(
    const QwenSparseAttention& p, const QwenSparseReplay& r,
    const std::int32_t* selected, int count, int logicalBegin,
    int kvHead, int origin, int capacity, half2* tile)
{
    static_assert(Threads == 128 || Threads == 192 || Threads == 384, "Closed CUDA cooperative tile-copy geometry");
    for (int vector = int(threadIdx.x); vector < 64 * 8; vector += Threads)
    {
        const int token = vector / 8;
        const int columnVector = vector % 8;
        const int coordinate = columnVector * 4;
        SparseHalfDuo low, high;
#pragma unroll
        for (int item = 0; item < 2; ++item)
        {
            low.pairs[item] = __float2half2_rn(0.0f);
            high.pairs[item] = __float2half2_rn(0.0f);
        }
        if (FullPanel || token < count)
        {
            const int logical = IdentityAddressing ? (logicalBegin + token) : selected[token];
            const int physical = detail::physicalRow(logical, origin, capacity);
            const auto* bytes = static_cast<const unsigned char*>(p.kv.keys.data) +
                std::size_t(physical) * p.kv.keys.token_stride_bytes +
                std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
            const auto rawLow = *reinterpret_cast<const SparseHalfDuo*>(bytes + coordinate * sizeof(half));
            const auto rawHigh = *reinterpret_cast<const SparseHalfDuo*>(bytes + (coordinate + 32) * sizeof(half));
#pragma unroll
            for (int item = 0; item < 2; ++item)
            {
                const float2 x = __half22float2(rawLow.pairs[item]);
                const float2 y = __half22float2(rawHigh.pairs[item]);
                const float2 first = rotateSparseHalfSplitPair(p.kv, r, logical, coordinate + item * 2, x.x, y.x);
                const float2 second = rotateSparseHalfSplitPair(p.kv, r, logical, coordinate + item * 2 + 1, x.y, y.y);
                low.pairs[item] = __floats2half2_rn(first.x, second.x);
                high.pairs[item] = __floats2half2_rn(first.y, second.y);
            }
        }
        *reinterpret_cast<SparseHalfDuo*>(tile + token * SparseKeyPanelStrideHalf2 + coordinate / 2) = low;
        *reinterpret_cast<SparseHalfDuo*>(tile + token * SparseKeyPanelStrideHalf2 + coordinate / 2 + 16) = high;
    }
}

/**
 * @brief Cooperatively issue cp.async for one 64-token x 64-coordinate unrotated FP16 key panel.
 * @tparam Coordinate 0, 64, 128, or 192.
 * @tparam FullPanel True only when the caller proved count == 64.
 * @tparam IdentityAddressing True only when the caller proved sorted identity [begin, begin+count).
 * @tparam Threads CTA thread count (128 for G4, 192 for G6, or 384 for G12).
 */
template<int Coordinate, bool FullPanel, bool IdentityAddressing, int Threads>
__device__ __forceinline__ void copySparseHalfKeysPanel64Async(
    const QwenSparseAttention& p,
    const std::int32_t* selected, int count, int logicalBegin,
    int kvHead, int origin, int capacity, half2* tile)
{
    static_assert(Threads == 128 || Threads == 192 || Threads == 384, "Closed CUDA cooperative tile-copy geometry");
    for (int vector = int(threadIdx.x); vector < 64 * 8; vector += Threads)
    {
        const int token = vector / 8;
        const int pair = (vector % 8) * 4;
        half2* dst = tile + token * SparseKeyPanelStrideHalf2 + pair;
        if (FullPanel || token < count)
        {
            const int logical = IdentityAddressing ? (logicalBegin + token) : selected[token];
            const int physical = detail::physicalRow(logical, origin, capacity);
            const auto* bytes = static_cast<const unsigned char*>(p.kv.keys.data) +
                std::size_t(physical) * p.kv.keys.token_stride_bytes +
                std::size_t(kvHead) * p.kv.keys.head_stride_bytes +
                std::size_t(Coordinate + pair * 2) * sizeof(half);
            sparseCpAsync16(dst, bytes);
        }
        else
        {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/** @brief Dispatch 64-coordinate key-panel copy (async cp.async for unrotated panels, exact RoPE for Transform panel 0). */
template<bool Transform, int Coordinate, bool AllowFullPanel, int Threads>
__device__ __forceinline__ void loadSparseHalfKeys64(
    const QwenSparseAttention& p, const QwenSparseReplay& r,
    const std::int32_t* selected, int count, int logicalBegin, bool allVisible,
    int kvHead, int origin, int capacity, half2* tile)
{
    if constexpr (Transform && Coordinate == 0)
    {
        if constexpr (AllowFullPanel)
        {
            if (allVisible)
            {
                if (count == 64)
                    copySparseHalfKeysTransformPanel0<true, true, Threads>(
                        p, r, selected, count, logicalBegin, kvHead, origin, capacity, tile);
                else
                    copySparseHalfKeysTransformPanel0<false, true, Threads>(
                        p, r, selected, count, logicalBegin, kvHead, origin, capacity, tile);
                return;
            }
            if (count == 64)
            {
                copySparseHalfKeysTransformPanel0<true, false, Threads>(
                    p, r, selected, count, logicalBegin, kvHead, origin, capacity, tile);
                return;
            }
        }
        copySparseHalfKeysTransformPanel0<false, false, Threads>(
            p, r, selected, count, logicalBegin, kvHead, origin, capacity, tile);
        return;
    }
    if constexpr (AllowFullPanel)
    {
        if (allVisible)
        {
            if (count == 64)
                copySparseHalfKeysPanel64Async<Coordinate, true, true, Threads>(
                    p, selected, count, logicalBegin, kvHead, origin, capacity, tile);
            else
                copySparseHalfKeysPanel64Async<Coordinate, false, true, Threads>(
                    p, selected, count, logicalBegin, kvHead, origin, capacity, tile);
            return;
        }
        if (count == 64)
        {
            copySparseHalfKeysPanel64Async<Coordinate, true, false, Threads>(
                p, selected, count, logicalBegin, kvHead, origin, capacity, tile);
            return;
        }
    }
    copySparseHalfKeysPanel64Async<Coordinate, false, false, Threads>(
        p, selected, count, logicalBegin, kvHead, origin, capacity, tile);
}

/**
 * @brief Cooperatively issue cp.async for one 16-token x 256-coordinate native FP16 value panel into SMEM.
 * @tparam FullPanel True only when panel_count == 16.
 * @tparam IdentityAddressing True only when sorted identity addressing is proven.
 * @tparam Threads CTA thread count (128 for G4, 192 for G6, or 384 for G12).
 */
template<bool FullPanel, bool IdentityAddressing, int Threads>
__device__ __forceinline__ void copySparseHalfValuesPanel16Async(
    const QwenSparseAttention& p, const std::int32_t* selected, int panel_count,
    int logicalBegin, int kvHead, int origin, int capacity, half2* tile)
{
    static_assert(Threads == 128 || Threads == 192 || Threads == 384, "Closed CUDA cooperative tile-copy geometry");
    if constexpr (!FullPanel)
    {
        if (panel_count <= 0)
            return;
    }
    for (int vector = int(threadIdx.x); vector < 16 * 32; vector += Threads)
    {
        const int token = vector / 32;
        const int pair = (vector % 32) * 4;
        half2* dst = tile + token * 128 + pair;
        if (FullPanel || token < panel_count)
        {
            const int logical = IdentityAddressing ? (logicalBegin + token) : selected[token];
            const int physical = detail::physicalRow(logical, origin, capacity);
            const auto* bytes = static_cast<const unsigned char*>(p.kv.values.data) +
                std::size_t(physical) * p.kv.values.token_stride_bytes +
                std::size_t(kvHead) * p.kv.values.head_stride_bytes +
                std::size_t(pair) * sizeof(half2);
            sparseCpAsync16(dst, bytes);
        }
        else
        {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/** @brief Dispatch 16-token value-panel async copy with explicit full-panel and identity permissions. */
template<bool AllowFullPanel, int Threads>
__device__ __forceinline__ void loadSparseHalfValues16Async(
    const QwenSparseAttention& p, const std::int32_t* selected, int panel_count,
    int logicalBegin, bool allVisible, int kvHead, int origin, int capacity, half2* tile)
{
    if constexpr (AllowFullPanel)
    {
        if (allVisible)
        {
            if (panel_count == 16)
                copySparseHalfValuesPanel16Async<true, true, Threads>(
                    p, selected, panel_count, logicalBegin, kvHead, origin, capacity, tile);
            else
                copySparseHalfValuesPanel16Async<false, true, Threads>(
                    p, selected, panel_count, logicalBegin, kvHead, origin, capacity, tile);
            return;
        }
        if (panel_count == 16)
        {
            copySparseHalfValuesPanel16Async<true, false, Threads>(
                p, selected, panel_count, logicalBegin, kvHead, origin, capacity, tile);
            return;
        }
    }
    copySparseHalfValuesPanel16Async<false, false, Threads>(
        p, selected, panel_count, logicalBegin, kvHead, origin, capacity, tile);
}

/**
 * @brief Cooperatively issue cp.async for one 64-token x 128-coordinate unrotated FP16 key panel.
 * @tparam Coordinate 0 or 128.
 * @tparam FullPanel True only when count == 64.
 * @tparam IdentityAddressing True only when sorted identity [begin, begin+count) is proven.
 * @tparam Threads CTA thread count (192 for G6 or 384 for G12).
 */
template<int Coordinate, bool FullPanel, bool IdentityAddressing, int Threads>
__device__ __forceinline__ void copySparseHalfKeysPanel128Async(
    const QwenSparseAttention& p,
    const int* s_phys, int count, int logicalBegin,
    int kvHead, int origin, int capacity, half2* tile)
{
    static_assert(Threads == 128 || Threads == 192 || Threads == 384, "Closed CUDA cooperative tile-copy geometry");
    const unsigned char* base_ptr = static_cast<const unsigned char*>(p.kv.keys.data) +
        std::size_t(kvHead) * p.kv.keys.head_stride_bytes +
        std::size_t(Coordinate) * sizeof(half);
    const std::size_t stride = p.kv.keys.token_stride_bytes;
    for (int vector = int(threadIdx.x); vector < 64 * 16; vector += Threads)
    {
        const int token = vector >> 4;
        const int pair = (vector & 15) << 2;
        half2* dst = tile + token * SparseKeyPanel128StrideHalf2 + pair;
        if (FullPanel || token < count)
        {
            const int physical = IdentityAddressing
                ? detail::physicalRow(logicalBegin + token, origin, capacity)
                : s_phys[token];
            sparseCpAsync16(dst, base_ptr + std::size_t(physical) * stride + std::size_t(pair) * sizeof(half2));
        }
        else
        {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template<int Coordinate, int Threads>
__device__ __forceinline__ void loadSparseHalfKeys128Async(
    const QwenSparseAttention& p, const int* s_phys, int count, int logicalBegin,
    bool allVisible, int kvHead, int origin, int capacity, half2* tile)
{
    if (allVisible)
    {
        if (count == 64)
            copySparseHalfKeysPanel128Async<Coordinate, true, true, Threads>(
                p, s_phys, count, logicalBegin, kvHead, origin, capacity, tile);
        else
            copySparseHalfKeysPanel128Async<Coordinate, false, true, Threads>(
                p, s_phys, count, logicalBegin, kvHead, origin, capacity, tile);
        return;
    }
    if (count == 64)
        copySparseHalfKeysPanel128Async<Coordinate, true, false, Threads>(
            p, s_phys, count, logicalBegin, kvHead, origin, capacity, tile);
    else
        copySparseHalfKeysPanel128Async<Coordinate, false, false, Threads>(
            p, s_phys, count, logicalBegin, kvHead, origin, capacity, tile);
}

/**
 * @brief Cooperatively issue cp.async for one 32-token x 256-coordinate native FP16 value panel into SMEM.
 */
template<bool FullPanel, bool IdentityAddressing, int Threads>
__device__ __forceinline__ void copySparseHalfValuesPanel32Async(
    const QwenSparseAttention& p, const int* s_phys_panel, int panel_count,
    int logicalBegin, int kvHead, int origin, int capacity, half2* tile)
{
    static_assert(Threads == 128 || Threads == 192 || Threads == 384, "Closed CUDA cooperative tile-copy geometry");
    if constexpr (!FullPanel)
    {
        if (panel_count <= 0)
            return;
    }
    const unsigned char* base_ptr = static_cast<const unsigned char*>(p.kv.values.data) +
        std::size_t(kvHead) * p.kv.values.head_stride_bytes;
    const std::size_t stride = p.kv.values.token_stride_bytes;
    for (int vector = int(threadIdx.x); vector < 32 * 32; vector += Threads)
    {
        const int token = vector >> 5;
        const int pair = (vector & 31) << 2;
        half2* dst = tile + token * 128 + pair;
        if (FullPanel || token < panel_count)
        {
            const int physical = IdentityAddressing
                ? detail::physicalRow(logicalBegin + token, origin, capacity)
                : s_phys_panel[token];
            sparseCpAsync16(dst, base_ptr + std::size_t(physical) * stride + std::size_t(pair) * sizeof(half2));
        }
        else
        {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template<int Threads>
__device__ __forceinline__ void loadSparseHalfValues32Async(
    const QwenSparseAttention& p, const int* s_phys_panel, int panel_count,
    int logicalBegin, bool allVisible, int kvHead, int origin, int capacity, half2* tile)
{
    if (allVisible)
    {
        if (panel_count == 32)
            copySparseHalfValuesPanel32Async<true, true, Threads>(
                p, s_phys_panel, panel_count, logicalBegin, kvHead, origin, capacity, tile);
        else
            copySparseHalfValuesPanel32Async<false, true, Threads>(
                p, s_phys_panel, panel_count, logicalBegin, kvHead, origin, capacity, tile);
        return;
    }
    if (panel_count == 32)
        copySparseHalfValuesPanel32Async<true, false, Threads>(
            p, s_phys_panel, panel_count, logicalBegin, kvHead, origin, capacity, tile);
    else
        copySparseHalfValuesPanel32Async<false, false, Threads>(
            p, s_phys_panel, panel_count, logicalBegin, kvHead, origin, capacity, tile);
}

/**
 * @brief Accumulate 64-coordinate QK dot product for two tokens reusing 128-bit query vectors.
 * Preserves exact ascending coordinate FP32 FMA order (0-ULP identical to 128-coord panel).
 */
__device__ __forceinline__ void accumulateSparseHalfQKPanel64(
    const half2* q_panel,
    const half2* k0_panel,
    const half2* k1_panel,
    float& score0,
    float& score1)
{
#pragma unroll 4
    for (int vec = 0; vec < 8; ++vec)
    {
        const SparseHalfVector qv = *reinterpret_cast<const SparseHalfVector*>(q_panel + vec * 4);
        const SparseHalfVector k0v = *reinterpret_cast<const SparseHalfVector*>(k0_panel + vec * 4);
        const SparseHalfVector k1v = *reinterpret_cast<const SparseHalfVector*>(k1_panel + vec * 4);
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            const float2 qf = __half22float2(qv.pairs[c]);
            const float2 k0f = __half22float2(k0v.pairs[c]);
            const float2 k1f = __half22float2(k1v.pairs[c]);
            score0 = fmaf(qf.x, k0f.x, score0);
            score0 = fmaf(qf.y, k0f.y, score0);
            score1 = fmaf(qf.x, k1f.x, score1);
            score1 = fmaf(qf.y, k1f.y, score1);
        }
    }
}

/**
 * @brief Accumulate one 16-token FP16 value panel into separate even and odd parity accumulators.
 * Preserves exact ascending even (0,2,...,62) and odd (1,3,...,63) half2 FMA chains (0-ULP identical).
 * @tparam FullTile True only when count == 64 (omits impossible bounds checks).
 */
template<bool FullTile>
__device__ __forceinline__ void accumulateSparseHalfValuePanel16(
    const half* probabilities,
    const half2* tile,
    int panel,
    int lane,
    int count,
    half2 (&weighted_even)[4],
    half2 (&weighted_odd)[4])
{
    const int base = panel * 16;
    if constexpr (!FullTile)
    {
        if (base >= count)
            return;
    }
#pragma unroll 2
    for (int token = 0; token < 8; ++token)
    {
        const int s_even = 2 * token;
        const int s_odd = s_even + 1;
        if (FullTile || base + s_even < count)
        {
            const half2 p_even = __half2half2(probabilities[base + s_even]);
            const SparseHalfVector v_even = *reinterpret_cast<const SparseHalfVector*>(
                tile + s_even * 128 + lane * 4);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                weighted_even[c] = __hfma2(p_even, v_even.pairs[c], weighted_even[c]);
        }
        if (FullTile || base + s_odd < count)
        {
            const half2 p_odd = __half2half2(probabilities[base + s_odd]);
            const SparseHalfVector v_odd = *reinterpret_cast<const SparseHalfVector*>(
                tile + s_odd * 128 + lane * 4);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                weighted_odd[c] = __hfma2(p_odd, v_odd.pairs[c], weighted_odd[c]);
        }
    }
}

/**
 * @brief Produce fixed batch-invariant FP16 tile streams over native sparse KV on CUDA.
 * @tparam Transform Whether selected keys require the declared 64-dim pre-RoPE transform.
 * @tparam Parts Closed arithmetic stream count: 8 (prefill/uniform) or 33 (single-request decode).
 * @tparam TreeMask Whether speculative tree ancestor masking is enabled.
 * @tparam GroupHeads Query heads sharing each 64-token KV tile (4, 6, or 12; divides 12).
 */
template<bool Transform, int Parts = QwenSparsePartitions, bool TreeMask = false,
         int GroupHeads = (Parts == 33 ? 6 : 4)>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__global__ __launch_bounds__(32 * GroupHeads, 2)
#else
__global__ __launch_bounds__(32 * GroupHeads, (GroupHeads == 12 || (Parts == 33 && !Transform && GroupHeads == 6)) ? 2 : 4)
#endif
void selectedAttentionFP16Tiles(
    const __grid_constant__ QwenSparseAttention p,
    const std::uint16_t* spec_ancestor_mask = nullptr,
    bool skip_proven_sparse = false)
{
    static_assert(Parts == 8 || Parts == 33, "Closed FP16 partition program");
    static_assert(GroupHeads == 4 || GroupHeads == 6 || GroupHeads == 12,
                  "Closed CUDA KV-sharing head group width");
    constexpr int Threads = 32 * GroupHeads;
    constexpr bool kWide2Panel = (Parts == 33 && !Transform && (GroupHeads == 6 || GroupHeads == 12));
    constexpr int kTileBufHalf2 = kWide2Panel ? (64 * SparseKeyPanel128StrideHalf2) : (64 * SparseKeyPanelStrideHalf2);
    static_assert(12 % GroupHeads == 0, "Attention groups must not cross a KV head");
    static_assert(Parts != 33 || QwenSparseSelected <= Parts * 64,
                  "The single-pass 33 schedule requires at most 33 selected tiles");

    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    if (skip_proven_sparse &&
        !p.terminal_row_only &&
        p.token_capacity > QwenSparseSelected &&
        r.prefix_tokens >= QwenSparseSelected)
        return;
    const int row = (!Transform && p.terminal_row_only) ? (r.live_rows - 1) : int(blockIdx.x);
    const int wave = int(threadIdx.x) / 32;
    const int lane = int(threadIdx.x) % 32;
    if (row < 0 || row >= r.live_rows) return;

    const int gqa = p.gqa_group_size;
    int group = 0, groupEnd = 0, kvGroup = 0;
    if constexpr (GroupHeads == 4)
    {
        // GroupHeads=4 divides both 12 and 8; avoid runtime division to keep 0 B spills on sm_80/86/89.
        group = ((p.query_head_start >> 2) + int(blockIdx.y)) << 2;
        groupEnd = group + 4;
        kvGroup = (gqa == 8) ? (group >> 3) : (group / 12);
    }
    else if (gqa == 12)
    {
        group = (p.query_head_start / GroupHeads + int(blockIdx.y)) * GroupHeads;
        groupEnd = group + GroupHeads;
        kvGroup = group / 12;
    }
    else
    {
        const int sub = (gqa + GroupHeads - 1) / GroupHeads;
        const int firstSlot = (p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads;
        const int slot = firstSlot + int(blockIdx.y);
        kvGroup = slot / sub;
        group = kvGroup * gqa + (slot % sub) * GroupHeads;
        groupEnd = min(group + GroupHeads, (kvGroup + 1) * gqa);
    }
    const int globalHead = group + wave;
    const int head = globalHead - p.query_head_start;
    const bool owned = (globalHead < groupEnd) && (head >= 0) && (head < p.query_heads);
    const int kvHead = kvGroup - p.kv_head_start;
    const int total = p.selected_count[row];
    require(total > 0 && total <= QwenSparseSelected);

    const int visible = r.prefix_tokens + row + 1;
    const bool allVisible = (!TreeMask) && (Parts == 33) && (total == visible);
    const int first = int(blockIdx.z) * 64;
    if (first >= total)
    {
        if (owned && lane == 0)
        {
            auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = 0;
            partial.value_elements = 0;
        }
        return;
    }

    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    if constexpr (Transform)
        if (p.kv.key_rotary_source == QwenSparseRotarySource::TablePlanes)
            require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    __shared__ __align__(16) half2 queries[GroupHeads][128];
    // Double-buffered SMEM tile:
    // - kWide2Panel (Parts==33 && !Transform): 2 x 17,408 B = 34,816 B (2x 128-coord K + 2x 32-tok V -> 4 barriers instead of 8!)
    // - Parts==8 / Transform: 2 x 9,216 B = 18,432 B (4 CTAs/SM).
    __shared__ __align__(16) half2 tile_buf[2][kTileBufHalf2];
    __shared__ half probabilities[GroupHeads][64];
    __shared__ int s_phys[kWide2Panel ? 64 : 1];

#pragma unroll
    for (int part = 0; part < 4; ++part)
    {
        const int pair = lane + part * 32;
        half2 q = __float2half2_rn(0.0f);
        if (owned)
        {
            const auto* source = p.query + (std::size_t(row) * p.query_heads + head) * 256 + pair * 2;
            q = __floats2half2_rn(source[0] * 0.0625f, source[1] * 0.0625f);
        }
        queries[wave][pair] = q;
    }

    float maximum = -INFINITY;
    float denominator = 0.0f;
    float2 totals_even[4]{};
    float2 totals_odd[4]{};
    int consumed = 0;
    const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;

    const int t0 = lane;
    const int t1 = lane + 32;

    if constexpr (kWide2Panel)
    {
        const int begin = first;
        const int count = min(64, total - begin);
        if (allVisible)
        {
            // Issue K0 (coords 0..127, 256B contiguous/tok) FIRST, overlapping indices[] contract check!
            loadSparseHalfKeys128Async<0, Threads>(
                p, s_phys, count, begin, true, kvHead, origin, capacity, tile_buf[0]);
            sparseCpAsyncCommit();
            if (wave == 0)
            {
                if (t0 < count)
                    require(indices[begin + t0] == begin + t0);
                if (t1 < count)
                    require(indices[begin + t1] == begin + t1);
            }
        }
        else
        {
            if (wave == 0)
            {
                if (t0 < count)
                {
                    const int logical = indices[begin + t0];
                    require(logical >= 0 && logical < visible &&
                            (begin + t0 == 0 || logical > indices[begin + t0 - 1]));
                    s_phys[t0] = detail::physicalRow(logical, origin, capacity);
                }
                if (t1 < count)
                {
                    const int logical = indices[begin + t1];
                    require(logical >= 0 && logical < visible &&
                            (begin + t1 == 0 || logical > indices[begin + t1 - 1]));
                    s_phys[t1] = detail::physicalRow(logical, origin, capacity);
                }
            }
            __syncthreads();
            loadSparseHalfKeys128Async<0, Threads>(
                p, s_phys, count, begin, false, kvHead, origin, capacity, tile_buf[0]);
            sparseCpAsyncCommit();
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // Overlap K1 (coords 128..255) DMA -> tile_buf[1] with QK0 (coords 0..127) on tile_buf[0].
        loadSparseHalfKeys128Async<128, Threads>(
            p, s_phys, count, begin, allVisible, kvHead, origin, capacity, tile_buf[1]);
        sparseCpAsyncCommit();

        float score0 = 0.0f;
        float score1 = 0.0f;
        if (owned)
        {
            const half2* k0_base = tile_buf[0] + t0 * SparseKeyPanel128StrideHalf2;
            const half2* k1_base = tile_buf[0] + t1 * SparseKeyPanel128StrideHalf2;
            accumulateSparseHalfQKPanel64(queries[wave], k0_base, k1_base, score0, score1);
            accumulateSparseHalfQKPanel64(queries[wave] + 32, k0_base + 32, k1_base + 32, score0, score1);
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // Overlap V0 (tokens 0..min(32,count)-1) DMA -> tile_buf[0] with QK1 (coords 128..255) + Softmax!
        const int v0_count = min(32, count);
        loadSparseHalfValues32Async<Threads>(
            p, s_phys, v0_count, begin, allVisible, kvHead, origin, capacity, tile_buf[0]);
        sparseCpAsyncCommit();

        float tileMaximum = 0.0f;
        float tileDenominator = 0.0f;
        if (owned)
        {
            const half2* k0_base = tile_buf[1] + t0 * SparseKeyPanel128StrideHalf2;
            const half2* k1_base = tile_buf[1] + t1 * SparseKeyPanel128StrideHalf2;
            accumulateSparseHalfQKPanel64(queries[wave] + 64, k0_base, k1_base, score0, score1);
            accumulateSparseHalfQKPanel64(queries[wave] + 96, k0_base + 32, k1_base + 32, score0, score1);
            if (t0 >= count) score0 = -INFINITY;
            if (t1 >= count) score1 = -INFINITY;
            if constexpr (TreeMask)
            {
                const std::uint16_t anc_mask = __ldg(spec_ancestor_mask + row);
                if (t0 < count)
                {
                    const int logical0 = indices[begin + t0];
                    if (logical0 >= r.prefix_tokens)
                    {
                        const int spec_idx = logical0 - r.prefix_tokens;
                        if (spec_idx >= 16 || ((anc_mask >> spec_idx) & 1u) == 0u)
                            score0 = -INFINITY;
                    }
                }
                if (t1 < count)
                {
                    const int logical1 = indices[begin + t1];
                    if (logical1 >= r.prefix_tokens)
                    {
                        const int spec_idx = logical1 - r.prefix_tokens;
                        if (spec_idx >= 16 || ((anc_mask >> spec_idx) & 1u) == 0u)
                            score1 = -INFINITY;
                    }
                }
            }
            tileMaximum = fmaxf(score0, score1);
#pragma unroll
            for (int distance = 16; distance > 0; distance >>= 1)
                tileMaximum = fmaxf(tileMaximum, __shfl_xor_sync(0xffffffffu, tileMaximum, distance, 32));
            const float exp0 = (TreeMask ? (t0 < count && isfinite(score0)) : (t0 < count)) ? expf(score0 - tileMaximum) : 0.0f;
            const float exp1 = (TreeMask ? (t1 < count && isfinite(score1)) : (t1 < count)) ? expf(score1 - tileMaximum) : 0.0f;
            probabilities[wave][t0] = __float2half_rn(exp0 * 0x1p-7f);
            probabilities[wave][t1] = __float2half_rn(exp1 * 0x1p-7f);
            tileDenominator = exp0 + exp1;
#pragma unroll
            for (int distance = 16; distance > 0; distance >>= 1)
                tileDenominator += __shfl_xor_sync(0xffffffffu, tileDenominator, distance, 32);
            tileDenominator *= 0x1p-7f;
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // Overlap V1 (tokens 32..count-1) DMA -> tile_buf[1] with PV0 (tokens 0..31) on tile_buf[0]!
        const int v1_count = count - 32;
        if (v1_count > 0)
        {
            loadSparseHalfValues32Async<Threads>(
                p, s_phys + 32, v1_count, begin + 32, allVisible, kvHead, origin, capacity, tile_buf[1]);
            sparseCpAsyncCommit();
        }

        half2 weighted_even[4];
        half2 weighted_odd[4];
        if (owned)
        {
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                weighted_even[c] = __float2half2_rn(0.0f);
                weighted_odd[c] = __float2half2_rn(0.0f);
            }
            if (count == 64)
            {
                accumulateSparseHalfValuePanel16<true>(
                    probabilities[wave], tile_buf[0], 0, lane, 64, weighted_even, weighted_odd);
                accumulateSparseHalfValuePanel16<true>(
                    probabilities[wave], tile_buf[0] + 16 * 128, 1, lane, 64, weighted_even, weighted_odd);
            }
            else
            {
                accumulateSparseHalfValuePanel16<false>(
                    probabilities[wave], tile_buf[0], 0, lane, count, weighted_even, weighted_odd);
                accumulateSparseHalfValuePanel16<false>(
                    probabilities[wave], tile_buf[0] + 16 * 128, 1, lane, count, weighted_even, weighted_odd);
            }
        }
        if (v1_count > 0)
        {
            sparseCpAsyncWaitAll();
            __syncthreads();
            if (owned)
            {
                if (count == 64)
                {
                    accumulateSparseHalfValuePanel16<true>(
                        probabilities[wave], tile_buf[1], 2, lane, 64, weighted_even, weighted_odd);
                    accumulateSparseHalfValuePanel16<true>(
                        probabilities[wave], tile_buf[1] + 16 * 128, 3, lane, 64, weighted_even, weighted_odd);
                }
                else
                {
                    accumulateSparseHalfValuePanel16<false>(
                        probabilities[wave], tile_buf[1], 2, lane, count, weighted_even, weighted_odd);
                    accumulateSparseHalfValuePanel16<false>(
                        probabilities[wave], tile_buf[1] + 16 * 128, 3, lane, count, weighted_even, weighted_odd);
                }
            }
        }
        if (owned)
        {
            const float nextMaximum = fmaxf(maximum, tileMaximum);
            const auto scales = sparseHalfOnlineScales(maximum, tileMaximum, denominator, nextMaximum);
            const float previousScale = scales.previous;
            const float tileScale = scales.tile;
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                const float2 ve = __half22float2(weighted_even[c]);
                const float2 vo = __half22float2(weighted_odd[c]);
                totals_even[c].x = fmaf(totals_even[c].x, previousScale, ve.x * tileScale);
                totals_even[c].y = fmaf(totals_even[c].y, previousScale, ve.y * tileScale);
                totals_odd[c].x = fmaf(totals_odd[c].x, previousScale, vo.x * tileScale);
                totals_odd[c].y = fmaf(totals_odd[c].y, previousScale, vo.y * tileScale);
            }
            denominator = fmaf(denominator, previousScale, tileDenominator * tileScale);
            maximum = nextMaximum;
            consumed += count;
        }
    }
    else
    {
    for (int begin = first, iteration = 0; (Parts == 33) ? (iteration == 0) : (begin < total);
         begin += Parts * 64, ++iteration)
    {
        const int count = min(64, total - begin);
        if (t0 < count)
        {
            const int logical = indices[begin + t0];
            if (allVisible)
                require(logical == begin + t0);
            else
                require(logical >= 0 && logical < visible &&
                        (begin + t0 == 0 || logical > indices[begin + t0 - 1]));
        }
        if (t1 < count)
        {
            const int logical = indices[begin + t1];
            if (allVisible)
                require(logical == begin + t1);
            else
                require(logical >= 0 && logical < visible &&
                        (begin + t1 == 0 || logical > indices[begin + t1 - 1]));
        }

        float score0 = 0.0f;
        float score1 = 0.0f;

        // Stage K0 (coords 0..63) into tile_buf[0].
        loadSparseHalfKeys64<Transform, 0, (Parts == 33), Threads>(
            p, r, indices + begin, count, begin, allVisible, kvHead, origin, capacity, tile_buf[0]);
        if constexpr (!Transform)
        {
            sparseCpAsyncCommit();
            sparseCpAsyncWaitAll();
        }
        __syncthreads();

        // Overlap K1 (coords 64..127) DMA -> tile_buf[1] with QK0 compute on tile_buf[0].
        loadSparseHalfKeys64<false, 64, (Parts == 33), Threads>(
            p, r, indices + begin, count, begin, allVisible, kvHead, origin, capacity, tile_buf[1]);
        sparseCpAsyncCommit();
        if (owned)
        {
            accumulateSparseHalfQKPanel64(
                queries[wave], tile_buf[0] + t0 * SparseKeyPanelStrideHalf2,
                tile_buf[0] + t1 * SparseKeyPanelStrideHalf2, score0, score1);
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // Overlap K2 (coords 128..191) DMA -> tile_buf[0] with QK1 compute on tile_buf[1].
        loadSparseHalfKeys64<false, 128, (Parts == 33), Threads>(
            p, r, indices + begin, count, begin, allVisible, kvHead, origin, capacity, tile_buf[0]);
        sparseCpAsyncCommit();
        if (owned)
        {
            accumulateSparseHalfQKPanel64(
                queries[wave] + 32, tile_buf[1] + t0 * SparseKeyPanelStrideHalf2,
                tile_buf[1] + t1 * SparseKeyPanelStrideHalf2, score0, score1);
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // Overlap K3 (coords 192..255) DMA -> tile_buf[1] with QK2 compute on tile_buf[0].
        loadSparseHalfKeys64<false, 192, (Parts == 33), Threads>(
            p, r, indices + begin, count, begin, allVisible, kvHead, origin, capacity, tile_buf[1]);
        sparseCpAsyncCommit();
        if (owned)
        {
            accumulateSparseHalfQKPanel64(
                queries[wave] + 64, tile_buf[0] + t0 * SparseKeyPanelStrideHalf2,
                tile_buf[0] + t1 * SparseKeyPanelStrideHalf2, score0, score1);
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // Overlap V0 (tokens 0..15) DMA -> tile_buf[0] with QK3 compute + warp-local Softmax!
        {
            const int v0_count = min(16, count);
            loadSparseHalfValues16Async<(Parts == 33), Threads>(
                p, indices + begin, v0_count, begin, allVisible, kvHead, origin, capacity, tile_buf[0]);
            sparseCpAsyncCommit();
        }

        float tileMaximum = 0.0f;
        float tileDenominator = 0.0f;
        if (owned)
        {
            accumulateSparseHalfQKPanel64(
                queries[wave] + 96, tile_buf[1] + t0 * SparseKeyPanelStrideHalf2,
                tile_buf[1] + t1 * SparseKeyPanelStrideHalf2, score0, score1);
            if (t0 >= count) score0 = -INFINITY;
            if (t1 >= count) score1 = -INFINITY;
            if constexpr (TreeMask)
            {
                const std::uint16_t anc_mask = __ldg(spec_ancestor_mask + row);
                if (t0 < count)
                {
                    const int logical0 = indices[begin + t0];
                    if (logical0 >= r.prefix_tokens)
                    {
                        const int spec_idx = logical0 - r.prefix_tokens;
                        if (spec_idx >= 16 || ((anc_mask >> spec_idx) & 1u) == 0u)
                            score0 = -INFINITY;
                    }
                }
                if (t1 < count)
                {
                    const int logical1 = indices[begin + t1];
                    if (logical1 >= r.prefix_tokens)
                    {
                        const int spec_idx = logical1 - r.prefix_tokens;
                        if (spec_idx >= 16 || ((anc_mask >> spec_idx) & 1u) == 0u)
                            score1 = -INFINITY;
                    }
                }
            }
            tileMaximum = fmaxf(score0, score1);
#pragma unroll
            for (int distance = 16; distance > 0; distance >>= 1)
                tileMaximum = fmaxf(tileMaximum, __shfl_xor_sync(0xffffffffu, tileMaximum, distance, 32));
            const float exp0 = (TreeMask ? (t0 < count && isfinite(score0)) : (t0 < count)) ? expf(score0 - tileMaximum) : 0.0f;
            const float exp1 = (TreeMask ? (t1 < count && isfinite(score1)) : (t1 < count)) ? expf(score1 - tileMaximum) : 0.0f;
            probabilities[wave][t0] = __float2half_rn(exp0 * 0x1p-7f);
            probabilities[wave][t1] = __float2half_rn(exp1 * 0x1p-7f);
            tileDenominator = exp0 + exp1;
#pragma unroll
            for (int distance = 16; distance > 0; distance >>= 1)
                tileDenominator += __shfl_xor_sync(0xffffffffu, tileDenominator, distance, 32);
            tileDenominator *= 0x1p-7f;
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        half2 weighted_even[4];
        half2 weighted_odd[4];
        if (owned)
        {
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                weighted_even[c] = __float2half2_rn(0.0f);
                weighted_odd[c] = __float2half2_rn(0.0f);
            }
        }

#pragma unroll 1
        for (int panel = 0; panel < 4; ++panel)
        {
            const int cur = panel & 1;
            const int nxt = cur ^ 1;
            if (panel < 3)
            {
                const int next_offset = min((panel + 1) * 16, count);
                const int next_count = max(0, min(16, count - (panel + 1) * 16));
                loadSparseHalfValues16Async<(Parts == 33), Threads>(
                    p, indices + begin + next_offset, next_count,
                    begin + next_offset, allVisible, kvHead, origin, capacity, tile_buf[nxt]);
                sparseCpAsyncCommit();
            }
            if (owned)
            {
                if constexpr (Parts == 33)
                {
                    if (count == 64)
                        accumulateSparseHalfValuePanel16<true>(
                            probabilities[wave], tile_buf[cur], panel, lane, count, weighted_even, weighted_odd);
                    else
                        accumulateSparseHalfValuePanel16<false>(
                            probabilities[wave], tile_buf[cur], panel, lane, count, weighted_even, weighted_odd);
                }
                else
                {
                    accumulateSparseHalfValuePanel16<false>(
                        probabilities[wave], tile_buf[cur], panel, lane, count, weighted_even, weighted_odd);
                }
            }
            if (panel < 3)
            {
                sparseCpAsyncWaitAll();
                __syncthreads();
            }
        }
        if (owned)
        {
            const float nextMaximum = fmaxf(maximum, tileMaximum);
            const auto scales = sparseHalfOnlineScales(maximum, tileMaximum, denominator, nextMaximum);
            const float previousScale = scales.previous;
            const float tileScale = scales.tile;
#pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                const float2 ve = __half22float2(weighted_even[c]);
                const float2 vo = __half22float2(weighted_odd[c]);
                totals_even[c].x = fmaf(totals_even[c].x, previousScale, ve.x * tileScale);
                totals_even[c].y = fmaf(totals_even[c].y, previousScale, ve.y * tileScale);
                totals_odd[c].x = fmaf(totals_odd[c].x, previousScale, vo.x * tileScale);
                totals_odd[c].y = fmaf(totals_odd[c].y, previousScale, vo.y * tileScale);
            }
            denominator = fmaf(denominator, previousScale, tileDenominator * tileScale);
            maximum = nextMaximum;
            consumed += count;
        }
        if constexpr (Parts != 33)
        {
            if (begin + Parts * 64 < total)
                __syncthreads();
        }
    }
    }

    if (owned)
    {
        auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * Parts + blockIdx.z];
#pragma unroll
        for (int c = 0; c < 4; ++c)
        {
            partial.weighted[(lane * 4 + c) * 2] = totals_even[c].x + totals_odd[c].x;
            partial.weighted[(lane * 4 + c) * 2 + 1] = totals_even[c].y + totals_odd[c].y;
        }
        if (lane == 0)
        {
            partial.maximum = maximum;
            partial.denominator = denominator;
            const bool firstConsumer = group + wave == max(group, p.query_head_start);
            partial.key_elements = firstConsumer ? consumed * 256 : 0;
            partial.value_elements = firstConsumer ? consumed * 256 : 0;
        }
    }
}

/**
 * @brief SM80+ Tensor Core 8-warp wide 2-stage K / 2-stage V single-pass (`Parts = 33`) decode/MTP tile kernel.
 *
 * Processes all up to 12 sibling Q heads of one KV group in a single 256-thread (8-warp) CTA (`1x` KV reads
 * at both `M = 1` and `M = 2..16`), using Ampere `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` for BOTH
 * `QK^T` and FP32-accumulated `PV` with XOR-swizzled bank-conflict-free SMEM (`43,392 B <= 48 KB`,
 * `2 CTAs/SM` with `cudaSharedmemCarveoutMaxShared`, `54` regs, `0 B` spills):
 * - 2-stage 128-coord (`256 B/tok`) `cp.async.cg` double-buffered `sK[2][64][16]` `uint4` (overlaps `K(1)`
 *   with `QK(0)`).
 * - 2-stage 32-token (`16 KB`) `cp.async.cg` double-buffered `sV[2][32][32]` `uint4` (overlaps `V(0..31)` with
 *   Softmax and `V(32..63)` with `PV(0..31)`).
 * - Preserves bit-exact parity (`0-ULP`) across `M = 1 == M = 8 == M = 16`, `cudaQwenSparseAttention` vs
 *   `cudaQwenSparseFP16AttentionG12`, arbitrary TP1..TP8 head slices, and optional `TreeMask` ancestor masking.
 */
template<bool TreeMask = false>
__global__ __launch_bounds__(256, 2)
void selectedAttentionFP16TilesTC33_8W_WIDE(
    const __grid_constant__ QwenSparseAttention p,
    const std::uint16_t* spec_ancestor_mask = nullptr,
    bool skip_proven_sparse = false)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int Parts = 33;
    constexpr int BN = 64;
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    if (skip_proven_sparse &&
        !p.terminal_row_only &&
        p.token_capacity > QwenSparseSelected &&
        r.prefix_tokens >= QwenSparseSelected)
        return;

    const int row = p.terminal_row_only ? (r.live_rows - 1) : int(blockIdx.x);
    if (row < 0 || row >= r.live_rows)
        return;

    const int gqa = p.gqa_group_size;
    const int firstKvGroup = p.query_head_start / gqa;
    const int kvGroup = firstKvGroup + int(blockIdx.y);
    const int kvHead = kvGroup - p.kv_head_start;
    const int grpLo = max(0, kvGroup * gqa - p.query_head_start);
    const int grpHi = min(p.query_heads, (kvGroup + 1) * gqa - p.query_head_start);
    const int gSize = grpHi - grpLo;
    if (gSize <= 0)
        return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int total = p.selected_count[row];
    require(total > 0 && total <= QwenSparseSelected);

    const int begin = int(blockIdx.z) * BN;
    if (begin >= total)
    {
        if (tid < gSize)
        {
            auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (grpLo + tid)) * Parts + blockIdx.z];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = 0;
            partial.value_elements = 0;
        }
        return;
    }

    const int count = min(BN, total - begin);
    const bool full = (count == BN);
    const int visible = r.prefix_tokens + row + 1;
    const bool allVisible = (!TreeMask) && (total == visible);
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));

    struct alignas(16) SharedPVWide
    {
        alignas(16) uint4 sV[2][32][32]; // 32,768 B (sV[0]=0..16384 overlays sS during Softmax)
        alignas(16) uint4 sP[16][8];     //  2,048 B -> 34,816 B
    };
    __shared__ __align__(16) uint4 sQ[16][32]; // 8,192 B (XOR swizzled: c4 ^ (hi & 7))
    __shared__ int sPhys[BN];                  //   256 B
    __shared__ float sMax[16];                 //    64 B
    __shared__ float sDen[16];                 //    64 B
    __shared__ __align__(16) union
    {
        struct { alignas(16) uint4 sK[2][64][16]; } qk; // 32,768 B (XOR swizzled: v16 ^ (tok & 7))
        SharedPVWide pv;                                // 34,816 B -> 43,392 B <= 48 KB
    } u;

    const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;
    if (!allVisible && tid < BN)
    {
        if (tid < count)
        {
            const int logical = indices[begin + tid];
            require(logical >= 0 && logical < visible &&
                    (begin + tid == 0 || logical > indices[begin + tid - 1]));
            sPhys[tid] = detail::physicalRow(logical, origin, capacity);
        }
        else
        {
            sPhys[tid] = 0;
        }
    }

    const bool qAligned16 = (reinterpret_cast<std::uintptr_t>(p.query) & 15u) == 0u;
#pragma unroll
    for (int it = 0; it < 2; ++it)
    {
        const int idx = it * 256 + tid;
        const int hi = idx >> 5;
        const int c4 = idx & 31;
        uint4 pk = make_uint4(0u, 0u, 0u, 0u);
        if (hi < gSize)
        {
            const float* src = p.query + (std::size_t(row) * p.query_heads + (grpLo + hi)) * 256 + c4 * 8;
            auto* hp = reinterpret_cast<half2*>(&pk);
            if (qAligned16)
            {
                const float4 a = *reinterpret_cast<const float4*>(src);
                const float4 b = *reinterpret_cast<const float4*>(src + 4);
                hp[0] = __floats2half2_rn(a.x * 0.0625f, a.y * 0.0625f);
                hp[1] = __floats2half2_rn(a.z * 0.0625f, a.w * 0.0625f);
                hp[2] = __floats2half2_rn(b.x * 0.0625f, b.y * 0.0625f);
                hp[3] = __floats2half2_rn(b.z * 0.0625f, b.w * 0.0625f);
            }
            else
            {
                hp[0] = __floats2half2_rn(src[0] * 0.0625f, src[1] * 0.0625f);
                hp[1] = __floats2half2_rn(src[2] * 0.0625f, src[3] * 0.0625f);
                hp[2] = __floats2half2_rn(src[4] * 0.0625f, src[5] * 0.0625f);
                hp[3] = __floats2half2_rn(src[6] * 0.0625f, src[7] * 0.0625f);
            }
        }
        sQ[hi][c4 ^ (hi & 7)] = pk;
    }
    __syncthreads();

    const auto* keyHeadBase = static_cast<const unsigned char*>(p.kv.keys.data) +
                              std::size_t(kvHead) * p.kv.keys.head_stride_bytes;
    const auto* valHeadBase = static_cast<const unsigned char*>(p.kv.values.data) +
                              std::size_t(kvHead) * p.kv.values.head_stride_bytes;
    const std::size_t keyTokStride = p.kv.keys.token_stride_bytes;
    const std::size_t valTokStride = p.kv.values.token_stride_bytes;

    auto physOf = [&](int tok) __attribute__((always_inline)) -> int {
        return allVisible ? detail::physicalRow(begin + tok, origin, capacity) : sPhys[tok];
    };
    auto issueK256 = [&](int buf, int half_d) __attribute__((always_inline)) {
        const std::size_t byteBase = std::size_t(half_d) * 256u;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 4;
            const int v16 = idx & 15;
            uint4* dst = &u.qk.sK[buf][tok][v16 ^ (tok & 7)];
            if (full || tok < count)
            {
                sparseCpAsync16(
                    dst,
                    keyHeadBase + std::size_t(physOf(tok)) * keyTokStride + byteBase + std::size_t(v16) * 16u);
            }
            else
            {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sparseCpAsyncCommit();
    };

    issueK256(0, 0);
    if (allVisible && tid < count)
        require(indices[begin + tid] == begin + tid);
    sparseCpAsyncWaitAll();
    __syncthreads();

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int q_ar = lane & 15;
    const int q_ac = lane >> 4;
    const int k_br = warp * 8 + (lane & 7);
    const int k_bc = (lane >> 3) & 1;

    float sc[4]{};
    issueK256(1, 1);
#pragma unroll
    for (int kh = 0; kh < 8; ++kh)
    {
        const unsigned pq = static_cast<unsigned>(
            __cvta_generic_to_shared(&sQ[q_ar][(kh * 2 + q_ac) ^ (q_ar & 7)]));
        const unsigned pk = static_cast<unsigned>(
            __cvta_generic_to_shared(&u.qk.sK[0][k_br][(kh * 2 + k_bc) ^ (k_br & 7)]));
        unsigned qf[4], kf[2];
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(qf[0]), "=r"(qf[1]), "=r"(qf[2]), "=r"(qf[3]) : "r"(pq));
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(kf[0]), "=r"(kf[1]) : "r"(pk));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3])
            : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[0]), "r"(kf[1]));
    }
    sparseCpAsyncWaitAll();
    __syncthreads();

#pragma unroll
    for (int kh = 0; kh < 8; ++kh)
    {
        const unsigned pq = static_cast<unsigned>(
            __cvta_generic_to_shared(&sQ[q_ar][(16 + kh * 2 + q_ac) ^ (q_ar & 7)]));
        const unsigned pk = static_cast<unsigned>(
            __cvta_generic_to_shared(&u.qk.sK[1][k_br][(kh * 2 + k_bc) ^ (k_br & 7)]));
        unsigned qf[4], kf[2];
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(qf[0]), "=r"(qf[1]), "=r"(qf[2]), "=r"(qf[3]) : "r"(pq));
        asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(kf[0]), "=r"(kf[1]) : "r"(pk));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3])
            : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[0]), "r"(kf[1]));
    }
    __syncthreads();

    // Publish QK^T scores into sV[0] (0..4,352 B) while issuing V(0..31) DMA into disjoint sV[1] (16,384..32,768 B).
    auto* sS = reinterpret_cast<float (*)[68]>(&u.pv.sV[0][0][0]);
    {
        const int c0 = warp * 8 + (lane & 3) * 2;
        sS[r0][c0 + 0] = sc[0];
        sS[r0][c0 + 1] = sc[1];
        sS[r1][c0 + 0] = sc[2];
        sS[r1][c0 + 1] = sc[3];
    }
    auto issueV32 = [&](int buf, int tc) __attribute__((always_inline)) {
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 5;
            const int vec = idx & 31;
            uint4* dst = &u.pv.sV[buf][tok][vec ^ (tok & 7)];
            if (full || tc + tok < count)
            {
                sparseCpAsync16(
                    dst,
                    valHeadBase + std::size_t(physOf(tc + tok)) * valTokStride + std::size_t(vec) * 16u);
            }
            else
            {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sparseCpAsyncCommit();
    };
    issueV32(1, 0);
    __syncthreads();

    {
        const int st0 = lane * 2;
        const int st1 = st0 + 1;
        auto doH = [&](int hi) __attribute__((always_inline)) {
            half2 packed = __float2half2_rn(0.0f);
            if (hi < gSize)
            {
                float v0 = (full || st0 < count) ? sS[hi][st0] : -INFINITY;
                float v1 = (full || st1 < count) ? sS[hi][st1] : -INFINITY;
                if constexpr (TreeMask)
                {
                    const std::uint16_t anc_mask = __ldg(spec_ancestor_mask + row);
                    if (st0 < count)
                    {
                        const int logical0 = indices[begin + st0];
                        if (logical0 >= r.prefix_tokens)
                        {
                            const int spec_idx = logical0 - r.prefix_tokens;
                            if (spec_idx >= 16 || ((anc_mask >> spec_idx) & 1u) == 0u)
                                v0 = -INFINITY;
                        }
                    }
                    if (st1 < count)
                    {
                        const int logical1 = indices[begin + st1];
                        if (logical1 >= r.prefix_tokens)
                        {
                            const int spec_idx = logical1 - r.prefix_tokens;
                            if (spec_idx >= 16 || ((anc_mask >> spec_idx) & 1u) == 0u)
                                v1 = -INFINITY;
                        }
                    }
                }
                float tm = fmaxf(v0, v1);
#pragma unroll
                for (int d = 16; d > 0; d >>= 1)
                    tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, d, 32));
                const float e0 = (TreeMask ? (st0 < count && isfinite(v0)) : (full || st0 < count))
                                     ? expf(v0 - tm)
                                     : 0.0f;
                const float e1 = (TreeMask ? (st1 < count && isfinite(v1)) : (full || st1 < count))
                                     ? expf(v1 - tm)
                                     : 0.0f;
                packed = __floats2half2_rn(e0, e1);
                float td = e0 + e1;
#pragma unroll
                for (int d = 16; d > 0; d >>= 1)
                    td += __shfl_xor_sync(0xffffffffu, td, d, 32);
                if (lane == 0)
                {
                    sMax[hi] = tm;
                    sDen[hi] = td;
                }
            }
            reinterpret_cast<half2*>(&u.pv.sP[hi][(lane >> 2) ^ (hi & 7)])[lane & 3] = packed;
        };
        doH(warp);
        if (warp < 4)
            doH(warp + 8);
        else
            reinterpret_cast<half2*>(&u.pv.sP[warp + 8][(lane >> 2) ^ ((warp + 8) & 7)])[lane & 3] =
                __float2half2_rn(0.0f);
    }
    sparseCpAsyncWaitAll();
    __syncthreads();

    float O[4][4]{};
    const int v_vr = lane & 15;
    const int v_vc = lane >> 4;
    auto runV32 = [&](int buf, int tc_base) __attribute__((always_inline)) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub)
        {
            const int tc = tc_base + sub * 16;
            const unsigned pp = static_cast<unsigned>(
                __cvta_generic_to_shared(&u.pv.sP[q_ar][((tc >> 3) + q_ac) ^ (q_ar & 7)]));
            unsigned pf[4];
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(pf[0]), "=r"(pf[1]), "=r"(pf[2]), "=r"(pf[3]) : "r"(pp));
#pragma unroll
            for (int pair = 0; pair < 2; ++pair)
            {
                const int col = warp * 4 + pair * 2 + v_vc;
                const int vr = sub * 16 + v_vr;
                const unsigned pv_addr = static_cast<unsigned>(
                    __cvta_generic_to_shared(&u.pv.sV[buf][vr][col ^ (vr & 7)]));
                unsigned vf[4];
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3]) : "r"(pv_addr));
                const int n0 = pair * 2;
                const int n1 = n0 + 1;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(O[n0][0]), "+f"(O[n0][1]), "+f"(O[n0][2]), "+f"(O[n0][3])
                    : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[0]), "r"(vf[1]));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(O[n1][0]), "+f"(O[n1][1]), "+f"(O[n1][2]), "+f"(O[n1][3])
                    : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[2]), "r"(vf[3]));
            }
        }
    };

    if (count > 32)
        issueV32(0, 32);
    runV32(1, 0);
    if (count > 32)
    {
        sparseCpAsyncWaitAll();
        __syncthreads();
        runV32(0, 32);
    }

    const int colPair = (lane & 3) * 2;
#pragma unroll
    for (int ri = 0; ri < 2; ++ri)
    {
        const int hi = (ri == 0) ? r0 : r1;
        if (hi < gSize)
        {
            auto& partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (grpLo + hi)) * Parts + blockIdx.z];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const int d = warp * 32 + nt * 8 + colPair;
                partial.weighted[d] = O[nt][ri * 2 + 0];
                partial.weighted[d + 1] = O[nt][ri * 2 + 1];
            }
            if (warp == 0 && colPair == 0)
            {
                partial.maximum = sMax[hi];
                partial.denominator = sDen[hi];
                partial.key_elements = (hi == 0) ? count * 256 : 0;
                partial.value_elements = (hi == 0) ? count * 256 : 0;
            }
        }
    }
#else
    (void)p;
    (void)spec_ancestor_mask;
    (void)skip_proven_sparse;
    require(false);
#endif
}

/**
 * @brief Dedicated SM80+ Tensor Core 8-warp 1-row/CTA all-prefix (`prefix_tokens >= 0`) FP16 FA2 prefill kernel.
 *
 * Uses native Ampere `mma.sync.aligned.m16n8k16` for BOTH `QK^T` and `PV` with full 256B-K / 32-tok-V
 * wide double-buffered XOR-swizzled SMEM + dedicated `sS[12][68]` (`47,120 B <= 48 KB`, `2 CTAs/SM` with
 * `cudaSharedmemCarveoutMaxShared`, `256` threads = `8` warps, `0 B` spills) and cross-tile software pipelining:
 * - Grid: `dim3(numKvGroups, fullRows + (p.row_capacity - fullRows) * splitK, 1)` when `SplitTail == true`
 *   (or `dim3(numKvGroups, p.row_capacity, 1)` when `splitK == 1`). Tail splitting activates dynamically
 *   only for long prefixes (`r.prefix_tokens >= 1024`), folding `splitK`-way (`2..4`) via
 *   `reduceAttentionPartitionsSparseTail<false>`; shorter prefixes schedule longest causal rows first
 *   and write directly to `p.output` with zero skipped-tile launches.
 * - Shares every 64-token selected KV tile across all up to 12 sibling Q heads of one KV group (`1x` KV reads).
 * - Dedicated `sS[12][68]` eliminates the pre-store barrier every tile (32 fewer barriers/CTA at 2051 tokens)
 *   and single-pass 16-lane all-12-head softmax writes `sP[16][8]` in one shot.
 * - Cross-tile overlaps `K(next, half 0)` into `sK[1]` with `PV(32..63)` on `sV[0]`, overlaps `K(half 1)` into
 *   `sK[0]` with `QK(half 0)` on `sK[1]`, overlaps `V(0..31)` into `sV[1]` with `QK(half 1)` + Softmax, and
 *   overlaps `V(32..63)` into `sV[0]` with `PV(0..31)` on `sV[1]`.
 * - Overflow-safe no-cutoff local-max online softmax (`m_old - 64.0f` anchor clamp + `any_nz` ballot).
 * - Direct single-pass (`Parts = 1`) output for full-wave rows (and exact 8-part partials for split tail rows)
 *   with optional sigmoid gate and exact `firstConsumer` traffic observations.
 */
template<bool SplitTail = true>
__global__ __launch_bounds__(256, 2)
void selectedAttentionFP16PrefillFA2Sparse1RowTC(
    const __grid_constant__ QwenSparseAttention p, int fullRows = 0, int splitK = 1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = 64;
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    if (p.terminal_row_only)
        return;

    const int gqa = p.gqa_group_size;
    const int firstKvGroup = p.query_head_start / gqa;
    const int kvGroup = firstKvGroup + int(blockIdx.x);
    const int kvHead = kvGroup - p.kv_head_start;
    const int grpLo = max(0, kvGroup * gqa - p.query_head_start);
    const int grpHi = min(p.query_heads, (kvGroup + 1) * gqa - p.query_head_start);
    const int gSize = grpHi - grpLo;

    const bool enableSplit = SplitTail && (splitK > 1) && (r.prefix_tokens >= 1024);
    const int bid = int(blockIdx.y);
    int row = bid;
    int partIdx = 0;
    bool isSplit = false;
    if (enableSplit)
    {
        if (bid >= fullRows)
        {
            const int t = bid - fullRows;
            row = fullRows + (t / splitK);
            partIdx = t % splitK;
            isSplit = true;
        }
        else if (bid < r.live_rows)
        {
            const int span = min(fullRows, r.live_rows);
            row = span - 1 - bid;
        }
    }
    else
    {
        if (bid >= p.row_capacity)
            return;
        if (bid < r.live_rows)
            row = r.live_rows - 1 - bid;
    }
    if (gSize <= 0 || row >= p.row_capacity)
        return;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (row >= r.live_rows)
    {
        // Split tail rows have their observations zeroed by reduceAttentionPartitionsSparseTail (no split race).
        if (!isSplit && p.observations && tid < gSize)
            p.observations[row * p.query_heads + (grpLo + tid)] = {};
        return;
    }

    const int total = p.selected_count[row];
    require(total > 0 && total <= QwenSparseSelected);
    int tileBeg = 0;
    int tileEnd = total;
    if constexpr (SplitTail)
    {
        if (isSplit)
        {
            const int nTiles = (total + BN - 1) / BN;
            const int baseTiles = nTiles / splitK;
            const int remTiles = nTiles % splitK;
            const int myStartTile = partIdx * baseTiles + min(partIdx, remTiles);
            const int myEndTile = myStartTile + baseTiles + (partIdx < remTiles ? 1 : 0);
            tileBeg = myStartTile * BN;
            tileEnd = min(total, myEndTile * BN);
            if (tileBeg >= tileEnd)
            {
                if (tid < gSize)
                {
                    auto& pt = p.gpu_partials[(std::size_t(row) * p.query_heads + (grpLo + tid)) * 8 + partIdx];
                    pt.maximum = -INFINITY;
                    pt.denominator = 0.0f;
                    pt.key_elements = 0u;
                    pt.value_elements = 0u;
                }
                return;
            }
        }
    }

    __shared__ int sMap[8]; // {origin, capacity, visible, splitPart, splitTokens, allVisible, ...} -> frees live regs across tile loop
    if (tid == 0)
    {
        int origin = 0, capacity = 0;
        require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
        sMap[0] = origin;
        sMap[1] = capacity;
        sMap[2] = r.prefix_tokens + row + 1;
        sMap[3] = isSplit ? partIdx : -1;
        sMap[4] = tileEnd - tileBeg;
        sMap[5] = (total == r.prefix_tokens + row + 1) ? 1 : 0;
    }

    struct alignas(16) SharedPVWide
    {
        alignas(16) uint4 sV[2][32][32]; // 32,768 B
        alignas(16) uint4 sP[16][8];     //  2,048 B -> 34,816 B
    };
    __shared__ __align__(16) uint4 sQ[16][32]; //  8,192 B (XOR swizzled: c4 ^ (hi & 7))
    __shared__ int sPhys[2][BN];               //    512 B (double-buffered for next-tile K0 prefetch)
    __shared__ float sS[12][68];               //  3,264 B (dedicated score bank -> eliminates 32 barriers/CTA)
    __shared__ float sM_old[16];               //     64 B
    __shared__ float sML[16][4];               //    256 B
    __shared__ __align__(16) union
    {
        struct { alignas(16) uint4 sK[2][64][16]; } qk; // 32,768 B (sK[0]=sV[0], sK[1]=sV[1])
        SharedPVWide pv;                                // 34,816 B -> 47,120 B <= 48 KB
    } u;

    if (tid < 16)
    {
        sM_old[tid] = -INFINITY;
        sML[tid][0] = -INFINITY;
        sML[tid][1] = 0.0f;
        sML[tid][2] = 1.0f;
        sML[tid][3] = 1.0f;
    }
    const bool qAligned16 = (reinterpret_cast<std::uintptr_t>(p.query) & 15u) == 0u;
#pragma unroll
    for (int it = 0; it < 2; ++it)
    {
        const int idx = it * 256 + tid;
        const int hi = idx >> 5;
        const int c4 = idx & 31;
        uint4 pk = make_uint4(0u, 0u, 0u, 0u);
        if (hi < gSize)
        {
            const float* src = p.query + (std::size_t(row) * p.query_heads + (grpLo + hi)) * 256 + c4 * 8;
            auto* hp = reinterpret_cast<half2*>(&pk);
            if (qAligned16)
            {
                const float4 a = *reinterpret_cast<const float4*>(src);
                const float4 b = *reinterpret_cast<const float4*>(src + 4);
                hp[0] = __floats2half2_rn(a.x * 0.0625f, a.y * 0.0625f);
                hp[1] = __floats2half2_rn(a.z * 0.0625f, a.w * 0.0625f);
                hp[2] = __floats2half2_rn(b.x * 0.0625f, b.y * 0.0625f);
                hp[3] = __floats2half2_rn(b.z * 0.0625f, b.w * 0.0625f);
            }
            else
            {
                hp[0] = __floats2half2_rn(src[0] * 0.0625f, src[1] * 0.0625f);
                hp[1] = __floats2half2_rn(src[2] * 0.0625f, src[3] * 0.0625f);
                hp[2] = __floats2half2_rn(src[4] * 0.0625f, src[5] * 0.0625f);
                hp[3] = __floats2half2_rn(src[6] * 0.0625f, src[7] * 0.0625f);
            }
        }
        sQ[hi][c4 ^ (hi & 7)] = pk;
    }
    __syncthreads();

    if (tid < BN)
    {
        const int c0 = min(BN, tileEnd - tileBeg);
        if (tid < c0)
        {
            const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;
            const int pos = tileBeg + tid;
            const int logical = sMap[5] ? pos : indices[pos];
            if (!sMap[5])
                require(logical >= 0 && logical < sMap[2] && (pos == 0 || logical > indices[pos - 1]));
            else
                require(indices[pos] == pos);
            sPhys[0][tid] = detail::physicalRow(logical, sMap[0], sMap[1]);
        }
        else
        {
            sPhys[0][tid] = 0;
        }
    }
    __syncthreads();

    auto issueK256 = [&](int buf, int half_d, int pb, int cnt, bool fl) __attribute__((always_inline)) {
        const auto* keyHeadBase = static_cast<const unsigned char*>(p.kv.keys.data) +
                                  std::size_t(kvHead) * p.kv.keys.head_stride_bytes +
                                  std::size_t(half_d) * 256u;
        const std::size_t keyTokStride = p.kv.keys.token_stride_bytes;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 4;
            const int v16 = idx & 15;
            uint4* dst = &u.qk.sK[buf][tok][v16 ^ (tok & 7)];
            if (fl || tok < cnt)
            {
                sparseCpAsync16(
                    dst,
                    keyHeadBase + std::size_t(sPhys[pb][tok]) * keyTokStride + std::size_t(v16) * 16u);
            }
            else
            {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sparseCpAsyncCommit();
    };
    auto issueV32 = [&](int buf, int tc, int pb, int cnt, bool fl) __attribute__((always_inline)) {
        const auto* valHeadBase = static_cast<const unsigned char*>(p.kv.values.data) +
                                  std::size_t(kvHead) * p.kv.values.head_stride_bytes;
        const std::size_t valTokStride = p.kv.values.token_stride_bytes;
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 5;
            const int vec = idx & 31;
            uint4* dst = &u.pv.sV[buf][tok][vec ^ (tok & 7)];
            if (fl || tc + tok < cnt)
            {
                sparseCpAsync16(
                    dst,
                    valHeadBase + std::size_t(sPhys[pb][tc + tok]) * valTokStride + std::size_t(vec) * 16u);
            }
            else
            {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sparseCpAsyncCommit();
    };

    // Warp owns 32 output columns (4 x m16n8 tiles); thread holds rows r0=lane>>2 and r1=r0+8.
    float O[4][4]{};
    float rowM[2] = {-INFINITY, -INFINITY};
    float rowL[2] = {0.0f, 0.0f};
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;

    // Issue tile 0's K(half 0) into sK[1] (16,384..32,768 B) so every tile begins with K(half 0) in sK[1].
    {
        const int c0 = min(BN, tileEnd - tileBeg);
        issueK256(1, 0, 0, c0, c0 == BN);
    }

    int ti = 0;
#pragma unroll 1
    for (int begin = tileBeg; begin < tileEnd; begin += BN, ++ti)
    {
        const int pb = ti & 1;
        const int count = min(BN, tileEnd - begin);
        const bool full = (count == BN);
        const bool hasNext = (begin + BN < tileEnd);
        const int nextCnt = hasNext ? min(BN, tileEnd - (begin + BN)) : 0;

        sparseCpAsyncWaitAll();
        __syncthreads();

        // K(half 0) is ready in sK[1]; overlap K(half 1) -> sK[0] with QK(half 0) + next-tile sPhys prefetch.
        issueK256(0, 1, pb, count, full);
        float sc[4]{};
        {
            const int q_ar = lane & 15;
            const int q_ac = lane >> 4;
            const int k_br = warp * 8 + (lane & 7);
            const int k_bc = (lane >> 3) & 1;
#pragma unroll 4
            for (int kh = 0; kh < 8; ++kh)
            {
                const unsigned pq = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sQ[q_ar][(kh * 2 + q_ac) ^ (q_ar & 7)]));
                const unsigned pk = static_cast<unsigned>(
                    __cvta_generic_to_shared(&u.qk.sK[1][k_br][(kh * 2 + k_bc) ^ (k_br & 7)]));
                unsigned qf[4], kf[2];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(qf[0]), "=r"(qf[1]), "=r"(qf[2]), "=r"(qf[3]) : "r"(pq));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(kf[0]), "=r"(kf[1]) : "r"(pk));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3])
                    : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[0]), "r"(kf[1]));
            }
        }
        if (hasNext && tid < BN)
        {
            if (tid < nextCnt)
            {
                const auto* indices = p.selected + std::size_t(row) * QwenSparseSelected;
                const int pos = begin + BN + tid;
                const int logical = sMap[5] ? pos : indices[pos];
                if (!sMap[5])
                    require(logical >= 0 && logical < sMap[2] && logical > indices[pos - 1]);
                else
                    require(indices[pos] == pos);
                sPhys[pb ^ 1][tid] = detail::physicalRow(logical, sMap[0], sMap[1]);
            }
            else
            {
                sPhys[pb ^ 1][tid] = 0;
            }
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // K(half 1) is in sK[0] (0..16,384 B); sK[1] (= sV[1]) is dead -> issue V(0..31) overlapped with QK(half 1) + Softmax.
        issueV32(1, 0, pb, count, full);
        {
            const int q_ar = lane & 15;
            const int q_ac = lane >> 4;
            const int k_br = warp * 8 + (lane & 7);
            const int k_bc = (lane >> 3) & 1;
#pragma unroll 4
            for (int kh = 0; kh < 8; ++kh)
            {
                const unsigned pq = static_cast<unsigned>(
                    __cvta_generic_to_shared(&sQ[q_ar][(16 + kh * 2 + q_ac) ^ (q_ar & 7)]));
                const unsigned pk = static_cast<unsigned>(
                    __cvta_generic_to_shared(&u.qk.sK[0][k_br][(kh * 2 + k_bc) ^ (k_br & 7)]));
                unsigned qf[4], kf[2];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(qf[0]), "=r"(qf[1]), "=r"(qf[2]), "=r"(qf[3]) : "r"(pq));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(kf[0]), "=r"(kf[1]) : "r"(pk));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                    : "+f"(sc[0]), "+f"(sc[1]), "+f"(sc[2]), "+f"(sc[3])
                    : "r"(qf[0]), "r"(qf[1]), "r"(qf[2]), "r"(qf[3]), "r"(kf[0]), "r"(kf[1]));
            }
        }

        // Dedicated sS[12][68] does not alias u.qk.sK[0], eliminating the pre-store barrier every tile.
        {
            const int c0 = warp * 8 + (lane & 3) * 2;
            if (r0 < 12)
            {
                sS[r0][c0 + 0] = sc[0];
                sS[r0][c0 + 1] = sc[1];
            }
            if (r1 < 12)
            {
                sS[r1][c0 + 0] = sc[2];
                sS[r1][c0 + 1] = sc[3];
            }
        }
        __syncthreads();

        // Single-pass 16-lane all-12-head exact no-cutoff local-max online softmax -> XOR-swizzled sP[16][8] uint4.
        {
            const int hi = tid >> 4;
            const int l16 = tid & 15;
            const int t0 = l16 * 4;
            const std::uint32_t hmask = ((tid & 16) != 0) ? 0xffff0000u : 0x0000ffffu;
            half2 pk0 = __float2half2_rn(0.0f);
            half2 pk1 = __float2half2_rn(0.0f);
            if (hi < gSize)
            {
                const float v0 = (full || t0 + 0 < count) ? sS[hi][t0 + 0] : -INFINITY;
                const float v1 = (full || t0 + 1 < count) ? sS[hi][t0 + 1] : -INFINITY;
                const float v2 = (full || t0 + 2 < count) ? sS[hi][t0 + 2] : -INFINITY;
                const float v3 = (full || t0 + 3 < count) ? sS[hi][t0 + 3] : -INFINITY;
                float tm = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
#pragma unroll
                for (int d = 8; d > 0; d >>= 1)
                    tm = fmaxf(tm, __shfl_xor_sync(hmask, tm, d, 16));
                const float m_old = sM_old[hi];
                if (isfinite(m_old) && tm < m_old)
                {
                    const float eff_tm = fmaxf(tm, m_old - 64.0f);
                    const float e0 = (full || t0 + 0 < count) ? expf(v0 - eff_tm) : 0.0f;
                    const float e1 = (full || t0 + 1 < count) ? expf(v1 - eff_tm) : 0.0f;
                    const float e2 = (full || t0 + 2 < count) ? expf(v2 - eff_tm) : 0.0f;
                    const float e3 = (full || t0 + 3 < count) ? expf(v3 - eff_tm) : 0.0f;
                    const half h0 = __float2half_rn(e0);
                    const half h1 = __float2half_rn(e1);
                    const half h2 = __float2half_rn(e2);
                    const half h3 = __float2half_rn(e3);
                    pk0 = __halves2half2(h0, h1);
                    pk1 = __halves2half2(h2, h3);
                    const unsigned any_nz = __ballot_sync(
                        hmask,
                        (__half_as_ushort(h0) | __half_as_ushort(h1) |
                         __half_as_ushort(h2) | __half_as_ushort(h3)) != 0u);
                    float td = (e0 + e1) + (e2 + e3);
#pragma unroll
                    for (int d = 8; d > 0; d >>= 1)
                        td += __shfl_xor_sync(hmask, td, d, 16);
                    if (l16 == 0)
                    {
                        if (any_nz != 0u)
                        {
                            sML[hi][0] = eff_tm;
                            sML[hi][1] = td;
                            sML[hi][2] = expf(eff_tm - m_old);
                            sML[hi][3] = expf(m_old - eff_tm);
                        }
                        else
                        {
                            sML[hi][0] = m_old;
                            sML[hi][1] = 0.0f;
                            sML[hi][2] = 1.0f;
                            sML[hi][3] = 1.0f;
                        }
                    }
                }
                else
                {
                    const float e0 = (full || t0 + 0 < count) ? expf(v0 - tm) : 0.0f;
                    const float e1 = (full || t0 + 1 < count) ? expf(v1 - tm) : 0.0f;
                    const float e2 = (full || t0 + 2 < count) ? expf(v2 - tm) : 0.0f;
                    const float e3 = (full || t0 + 3 < count) ? expf(v3 - tm) : 0.0f;
                    pk0 = __floats2half2_rn(e0, e1);
                    pk1 = __floats2half2_rn(e2, e3);
                    float td = (e0 + e1) + (e2 + e3);
#pragma unroll
                    for (int d = 8; d > 0; d >>= 1)
                        td += __shfl_xor_sync(hmask, td, d, 16);
                    if (l16 == 0)
                    {
                        sML[hi][0] = tm;
                        sML[hi][1] = td;
                        sML[hi][2] = (isfinite(m_old) && tm > m_old) ? expf(m_old - tm) : 1.0f;
                        sML[hi][3] = 1.0f;
                        sM_old[hi] = fmaxf(m_old, tm);
                    }
                }
            }
            else if (hi < 12 && l16 == 0)
            {
                sML[hi][0] = -INFINITY;
                sML[hi][1] = 0.0f;
                sML[hi][2] = 1.0f;
                sML[hi][3] = 1.0f;
            }
            auto* pDst = reinterpret_cast<half2*>(&u.pv.sP[hi][(l16 >> 1) ^ (hi & 7)]);
            pDst[(l16 & 1) * 2 + 0] = pk0;
            pDst[(l16 & 1) * 2 + 1] = pk1;
        }
        sparseCpAsyncWaitAll();
        __syncthreads();

        // Overlap V(32..63) -> sV[0] with rescale + PV(0..31) on sV[1].
        if (count > 32)
            issueV32(0, 32, pb, count, full);

        // Rescale O[4][4] & rowL[2] for the incoming tile.
#pragma unroll
        for (int ri = 0; ri < 2; ++ri)
        {
            const int hi = (ri == 0) ? r0 : r1;
            const float tm = sML[hi][0];
            const float td = sML[hi][1];
            if (td > 0.0f)
            {
                if (rowL[ri] <= 0.0f)
                {
                    rowM[ri] = tm;
                    rowL[ri] = td;
                }
                else if (tm == rowM[ri])
                {
                    rowL[ri] += td;
                }
                else if (tm > rowM[ri])
                {
                    const float prev_sc = sML[hi][2];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                    {
                        O[nt][ri * 2 + 0] *= prev_sc;
                        O[nt][ri * 2 + 1] *= prev_sc;
                    }
                    rowL[ri] = fmaf(rowL[ri], prev_sc, td);
                    rowM[ri] = tm;
                }
                else
                {
                    const float up_sc = sML[hi][3];
                    const float dn_sc = sML[hi][2];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                    {
                        O[nt][ri * 2 + 0] *= up_sc;
                        O[nt][ri * 2 + 1] *= up_sc;
                    }
                    rowL[ri] = fmaf(td, dn_sc, rowL[ri]);
                }
            }
        }

        auto runV32 = [&](int buf, int tc_base) __attribute__((always_inline)) {
            const int q_ar = lane & 15;
            const int q_ac = lane >> 4;
            const int v_vr = lane & 15;
            const int v_vc = lane >> 4;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub)
            {
                const int tc = tc_base + sub * 16;
                const unsigned pp = static_cast<unsigned>(
                    __cvta_generic_to_shared(&u.pv.sP[q_ar][((tc >> 3) + q_ac) ^ (q_ar & 7)]));
                unsigned pf[4];
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(pf[0]), "=r"(pf[1]), "=r"(pf[2]), "=r"(pf[3]) : "r"(pp));
#pragma unroll
                for (int pair = 0; pair < 2; ++pair)
                {
                    const int col = warp * 4 + pair * 2 + v_vc;
                    const int vr = sub * 16 + v_vr;
                    const unsigned pv_addr = static_cast<unsigned>(
                        __cvta_generic_to_shared(&u.pv.sV[buf][vr][col ^ (vr & 7)]));
                    unsigned vf[4];
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vf[0]), "=r"(vf[1]), "=r"(vf[2]), "=r"(vf[3]) : "r"(pv_addr));
                    const int n0 = pair * 2;
                    const int n1 = n0 + 1;
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(O[n0][0]), "+f"(O[n0][1]), "+f"(O[n0][2]), "+f"(O[n0][3])
                        : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[0]), "r"(vf[1]));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(O[n1][0]), "+f"(O[n1][1]), "+f"(O[n1][2]), "+f"(O[n1][3])
                        : "r"(pf[0]), "r"(pf[1]), "r"(pf[2]), "r"(pf[3]), "r"(vf[2]), "r"(vf[3]));
                }
            }
        };

        runV32(1, 0);
        if (count > 32)
        {
            sparseCpAsyncWaitAll();
            __syncthreads();
            if (hasNext)
                issueK256(1, 0, pb ^ 1, nextCnt, nextCnt == BN);
            runV32(0, 32);
        }
        else if (hasNext)
        {
            __syncthreads();
            issueK256(1, 0, pb ^ 1, nextCnt, nextCnt == BN);
        }

        // Restore any cold-tile lifted accumulators back to rowM scale.
#pragma unroll
        for (int ri = 0; ri < 2; ++ri)
        {
            const int hi = (ri == 0) ? r0 : r1;
            if (sML[hi][1] > 0.0f && sML[hi][0] < rowM[ri])
            {
                const float dn_sc = sML[hi][2];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    O[nt][ri * 2 + 0] *= dn_sc;
                    O[nt][ri * 2 + 1] *= dn_sc;
                }
            }
        }
    }

    // --- Phase 4: Direct FP32 output store (or 8-way split partial publish) + optional sigmoid gate + observations ---
    const int colPair = (lane & 3) * 2;
#pragma unroll
    for (int ri = 0; ri < 2; ++ri)
    {
        const int hi = (ri == 0) ? r0 : r1;
        if (hi < gSize)
        {
            const int dstHead = grpLo + hi;
            require(isfinite(rowL[ri]) && rowL[ri] > 0.0f);
            if constexpr (SplitTail)
            {
                const int splitPart = sMap[3];
                if (splitPart >= 0)
                {
                    auto& pt = p.gpu_partials[(std::size_t(row) * p.query_heads + dstHead) * 8 + splitPart];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                    {
                        const int d = warp * 32 + nt * 8 + colPair;
                        pt.weighted[d] = O[nt][ri * 2 + 0];
                        pt.weighted[d + 1] = O[nt][ri * 2 + 1];
                    }
                    if (warp == 0 && colPair == 0)
                    {
                        pt.maximum = rowM[ri];
                        pt.denominator = rowL[ri];
                        const std::uint32_t elems = static_cast<std::uint32_t>(sMap[4]) * 256u;
                        pt.key_elements = (hi == 0) ? elems : 0u;
                        pt.value_elements = (hi == 0) ? elems : 0u;
                    }
                    continue;
                }
            }
            const std::size_t rowHeadBase = (std::size_t(row) * p.query_heads + dstHead) * 256;
            float* outRow = p.output + rowHeadBase;
            const float* gateRow = p.gate ? (p.gate + rowHeadBase) : nullptr;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const int d = warp * 32 + nt * 8 + colPair;
                float v0 = O[nt][ri * 2 + 0] / rowL[ri];
                float v1 = O[nt][ri * 2 + 1] / rowL[ri];
                if (gateRow)
                {
                    v0 *= 1.0f / (1.0f + expf(-gateRow[d]));
                    v1 *= 1.0f / (1.0f + expf(-gateRow[d + 1]));
                }
                outRow[d] = v0;
                outRow[d + 1] = v1;
            }
            if (warp == 0 && colPair == 0 && p.observations)
            {
                QwenSparseAttentionObservation obs{};
                obs.selected_tokens = static_cast<std::uint32_t>(total);
                obs.key_elements = (hi == 0) ? static_cast<std::uint64_t>(total) * 256u : 0u;
                obs.value_elements = (hi == 0) ? static_cast<std::uint64_t>(total) * 256u : 0u;
                p.observations[row * p.query_heads + dstHead] = obs;
            }
        }
    }
#else
    (void)p;
    (void)fullRows;
    (void)splitK;
    require(false);
#endif
}
} // namespace llaminar2::qwen4exp::cuda_sparse_detail
