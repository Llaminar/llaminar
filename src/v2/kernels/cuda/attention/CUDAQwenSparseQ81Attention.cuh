/**
 * @file CUDAQwenSparseQ81Attention.cuh
 * @brief Strict 0-ULP CUDA FixedFP32 selected-attention kernels specialized for native Q8_1 KV caches.
 *
 * Eliminates the 12x redundant KV HBM traffic and scalar per-coordinate decode bottleneck of generic
 * `selectedAttentionPartitions<Q8_1, Q8_1>` while preserving strict 0-ULP (`bitDiffs == 0`,
 * `memcmp == 0` across `M=1` serial and `M=2..512` grouped/prefill) parity:
 * - **Zero-barrier QK with `float4` head-packed `sQ4[NumH4][8][32]` (`LDS.128`)**: 4x fewer shared
 *   memory loads per token and zero intra-QK CTA barriers.
 * - **Fused single-read 64-dim PreRotary (`CanonicalEngineTheta` & `TablePlanes`)**: hoists the
 *   loop-invariant exponential inverse frequency `expf(neg_log_theta * (2*lane / 64.0f))` once per
 *   thread outside the 257-token loop, pairs `step=0` (`lane`) and `step=1` (`lane+32`) in registers
 *   without rereading partner blocks, and preserves the exact `FMUL(val, cos) + FFMA(other, sin, ...)`
 *   contraction order of `detail::readKey` on CUDA (`0-ULP`).
 * - **Coalesced 4-token register-prefetched PV with 16-byte aligned `sLogits[G][260]` (`LDS.128`)**:
 *   streams contiguous 32-byte `Q8_1Block::qs` payloads across warp lanes in exact ascending token
 *   order (`0-ULP`).
 * - **Zero memory spills (`0B` stack/spill on `sm_86`)** across every specialization, using inline
 *   PTX `shfl.sync` to avoid `-rdc=true` warp-shuffle ABI call stubs.
 */
#pragma once

#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include <cuda_fp16.h>
#include <cstdint>

namespace llaminar2::qwen4exp::cuda_sparse_detail
{

/** @brief Full-warp `shfl.sync.down.b32` without `-rdc=true` slowpath ABI call stubs. */
__device__ __forceinline__ float q81ShflDown32(float v, int dist)
{
    float r;
    asm("shfl.sync.down.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v), "r"(dist));
    return r;
}

/** @brief Full-warp lane-0 broadcast via `shfl.sync.idx.b32` without `-rdc=true` ABI stubs. */
__device__ __forceinline__ float q81ShflBcast0(float v)
{
    float r;
    asm("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;" : "=f"(r) : "f"(v));
    return r;
}

/**
 * @brief Exact 0-ULP 64-dim PreRotary transform on register-resident `Q8_1` partner pair `(k0, k1)`.
 * @details Matches `detail::readKey` SASS on CUDA (`FMUL(value, cos)` followed by
 * `FFMA(other, sin, prod)`) for both `CanonicalEngineTheta` (loop-invariant `invFreq` + `::__sincosf`)
 * and `TablePlanes` (`__ldg(key_cosine/key_sine)`).
 */
template <bool CanonicalTheta>
__device__ __forceinline__ void applyQ81Rotary64ExactCUDA(
    float &k0,
    float &k1,
    int pos,
    int lane,
    float invFreq,
    const float *keyCos,
    const float *keySin)
{
    float c, s;
    if constexpr (CanonicalTheta)
    {
        ::__sincosf(static_cast<float>(pos) * invFreq, &s, &c);
    }
    else
    {
        const std::size_t off = std::size_t(pos) * 32u + std::size_t(lane);
        c = __ldg(keyCos + off);
        s = __ldg(keySin + off);
    }
    const float v0 = k0;
    const float v1 = k1;
    k0 = fmaf(-v1, s, __fmul_rn(v0, c));
    k1 = fmaf(v0, s, __fmul_rn(v1, c));
}

/**
 * @brief Strict 0-ULP `Q8_1` `GroupHeads=1` register-Q kernel for `M=1` decode & small head shards.
 * @details Launches `dim3(row_capacity, query_heads, 8)` × `256` threads (`<= 50` regs, `0B` spills).
 * Holds the single query head permanently in 8 FP32 registers (zero `sQ` SMEM, zero QK barriers)
 * and uses 16-byte aligned `sLogits[260]` (`LDS.128`) + 4-token coalesced PV streaming.
 */
template <bool TransformKeys, bool CanonicalTheta>
__global__ __launch_bounds__(256, 4)
void selectedAttentionQ81RegQ1(const __grid_constant__ QwenSparseAttention p)
{
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int d = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int kv_head = (p.query_head_start + head) / 12 - p.kv_head_start;
    const int total_count = p.selected_count[row];
    require(total_count > 0 && total_count <= QwenSparseSelected);
    const int begin = int(blockIdx.z) * QwenSparsePartitionTokens;
    const int count = max(0, min(QwenSparsePartitionTokens, total_count - begin));
    auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + head) * QwenSparsePartitions + blockIdx.z];
    if (count == 0)
    {
        if (d == 0)
        {
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = partial.value_elements = 0;
        }
        return;
    }

    const auto *selected = p.selected + std::size_t(row) * QwenSparseSelected + begin;
    const bool all_visible = (total_count == r.prefix_tokens + row + 1);
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    if constexpr (TransformKeys && !CanonicalTheta)
        require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    if (!all_visible || blockIdx.y == 0)
    {
        for (int i = d; i < count; i += 256)
        {
            const int token = __ldg(selected + i);
            require(all_visible
                ? (token == begin + i)
                : (token >= 0 && token < r.prefix_tokens + row + 1 &&
                   (begin + i == 0 || token > __ldg(selected + i - 1))));
        }
    }

    const int subgroup = d >> 5;
    const int lane = d & 31;
    __shared__ __align__(16) float sLogits[260];

    const auto *kBase = static_cast<const unsigned char *>(p.kv.keys.data) +
                        std::size_t(kv_head) * p.kv.keys.head_stride_bytes;
    const std::size_t kStride = p.kv.keys.token_stride_bytes;
    const float invFreq = (TransformKeys && CanonicalTheta)
        ? ::expf(p.kv.key_negative_log_theta * (static_cast<float>(2 * lane) / 64.0f))
        : 0.0f;

    {
        float qReg[8];
        const float *qp = p.query + (std::size_t(row) * p.query_heads + head) * 256;
#pragma unroll
        for (int step = 0; step < 8; ++step) qReg[step] = __ldg(qp + lane + step * 32);
        if (p.kv.keys.q81_hadamard_basis != kv_hadamard::KVHadamardBasis::None)
        {
            kv_hadamard::applyForwardHadamardWarpRegs<8>(
                qReg, lane, p.kv.keys.q81_hadamard_basis, p.kv.keys.q81_hadamard_rotary_dim);
        }

        for (int index = subgroup; index < count; index += 8)
        {
            const int logical = all_visible ? (begin + index) : __ldg(selected + index);
            const int physical = detail::physicalRow(logical, origin, capacity);
            const auto *tokBlocks = reinterpret_cast<const Q8_1Block *>(kBase + std::size_t(physical) * kStride);
            float key[8];
#pragma unroll
            for (int step = 0; step < 8; ++step)
            {
                key[step] = __half2float(__ushort_as_half(__ldg(&tokBlocks[step].d))) *
                            static_cast<float>(__ldg(&tokBlocks[step].qs[lane]));
            }
            if constexpr (TransformKeys)
            {
                applyQ81Rotary64ExactCUDA<CanonicalTheta>(
                    key[0], key[1], r.position_origin + logical, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
            }
            float score = 0.0f;
#pragma unroll
            for (int step = 0; step < 8; ++step) score = fmaf(qReg[step], key[step], score);
#pragma unroll
            for (int dist = 16; dist > 0; dist >>= 1) score += q81ShflDown32(score, dist);
            if (lane == 0) sLogits[index] = score * 0.0625f;
        }
    }
    __syncthreads();

    if (subgroup == 0)
    {
        float m = -INFINITY;
        for (int index = lane; index < count; index += 32) m = fmaxf(m, sLogits[index]);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) m = fmaxf(m, q81ShflDown32(m, dist));
        const float maximum = q81ShflBcast0(m);
        float e[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            const int j = lane + k * 32;
            float v = 0.0f;
            if (j < count) { v = expf(sLogits[j] - maximum); sLogits[j] = v; }
            if (k == 0 && j == 0 && count > 256)
            {
                const float v256 = expf(sLogits[256] - maximum);
                sLogits[256] = v256;
                v += v256;
            }
            e[k] = v;
        }
        e[0] += e[4]; e[1] += e[5]; e[2] += e[6]; e[3] += e[7];
        e[0] += e[2]; e[1] += e[3];
        float sum = e[0] + e[1];
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) sum += q81ShflDown32(sum, dist);
        if (lane == 0)
        {
            require(isfinite(sum) && sum > 0.0f);
            partial.maximum = maximum;
            partial.denominator = sum;
            if (p.observations)
            {
                partial.key_elements = static_cast<std::uint32_t>(
                    count * (256 + (TransformKeys ? p.kv.key_rotary_dim : 0)));
                partial.value_elements = static_cast<std::uint32_t>(count * 256);
            }
        }
    }
    __syncthreads();

    const auto *vBase = static_cast<const unsigned char *>(p.kv.values.data) +
                        std::size_t(kv_head) * p.kv.values.head_stride_bytes;
    const std::size_t vStride = p.kv.values.token_stride_bytes;
    float acc = 0.0f;
    int index = 0;
    const int count4 = count & ~3;
    for (; index < count4; index += 4)
    {
        float vs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int lk = all_visible ? (begin + index + k) : __ldg(selected + index + k);
            const auto *bk = reinterpret_cast<const Q8_1Block *>(
                vBase + std::size_t(detail::physicalRow(lk, origin, capacity)) * vStride) + subgroup;
            vs[k] = __half2float(__ushort_as_half(__ldg(&bk->d))) * static_cast<float>(__ldg(&bk->qs[lane]));
        }
        const float4 w = *reinterpret_cast<const float4 *>(&sLogits[index]);
        acc = fmaf(w.x, vs[0], acc);
        acc = fmaf(w.y, vs[1], acc);
        acc = fmaf(w.z, vs[2], acc);
        acc = fmaf(w.w, vs[3], acc);
    }
    for (; index < count; ++index)
    {
        const int lk = all_visible ? (begin + index) : __ldg(selected + index);
        const auto *bk = reinterpret_cast<const Q8_1Block *>(
            vBase + std::size_t(detail::physicalRow(lk, origin, capacity)) * vStride) + subgroup;
        const float v0 = __half2float(__ushort_as_half(__ldg(&bk->d))) * static_cast<float>(__ldg(&bk->qs[lane]));
        acc = fmaf(sLogits[index], v0, acc);
    }
    partial.weighted[d] = acc;
}

/**
 * @brief Strict 0-ULP 256-thread zero-barrier `sQ4` (`LDS.128`) `Q8_1` SharedKV kernel (`G=6` or `G=12`).
 * @details Optimal for grouped decode (`M=2..8` with `G=6` at 3 CTAs/SM; `M=9..16` with `G=12`) and
 * TP=4 prefill (`query_heads == 6`). Grid is `dim3(row_capacity, headGroups, 8)` × `256` threads.
 */
template <bool TransformKeys, bool CanonicalTheta, int GroupHeads>
__global__ __launch_bounds__(256, GroupHeads == 6 ? 3 : 2)
void selectedAttentionQ81SQ4_256T(const __grid_constant__ QwenSparseAttention p)
{
    static_assert(GroupHeads == 6 || GroupHeads == 12, "GroupHeads must divide 12");
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = int(blockIdx.x);
    const int d = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int aligned_global_start = (p.query_head_start / GroupHeads) * GroupHeads;
    const int g0 = aligned_global_start + int(blockIdx.y) * GroupHeads;
    const int g1 = g0 + GroupHeads;
    const int kv_head = g0 / 12 - p.kv_head_start;
    const int head_begin = max(0, g0 - p.query_head_start);
    const int head_end = min(p.query_heads, g1 - p.query_head_start);
    const int group_heads = head_end - head_begin;
    if (group_heads <= 0) return;

    const int total_count = p.selected_count[row];
    require(total_count > 0 && total_count <= QwenSparseSelected);
    const int begin = int(blockIdx.z) * QwenSparsePartitionTokens;
    const int count = max(0, min(QwenSparsePartitionTokens, total_count - begin));
    if (count == 0)
    {
        if (d < group_heads)
        {
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + d)) * QwenSparsePartitions + blockIdx.z];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = partial.value_elements = 0;
        }
        return;
    }

    const auto *selected = p.selected + std::size_t(row) * QwenSparseSelected + begin;
    const bool all_visible = (total_count == r.prefix_tokens + row + 1);
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    if constexpr (TransformKeys && !CanonicalTheta)
        require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    if (!all_visible || blockIdx.y == 0)
    {
        for (int i = d; i < count; i += 256)
        {
            const int token = __ldg(selected + i);
            require(all_visible
                ? (token == begin + i)
                : (token >= 0 && token < r.prefix_tokens + row + 1 &&
                   (begin + i == 0 || token > __ldg(selected + i - 1))));
        }
    }

    constexpr int NumH4 = (GroupHeads + 3) / 4; // G6: 2, G12: 3
    __shared__ __align__(16) float4 sQ4[NumH4][8][32];
    __shared__ __align__(16) float sLogits[GroupHeads][260];

    const int subgroup = d >> 5;
    const int lane = d & 31;

    const auto q81_k_basis = p.kv.keys.q81_hadamard_basis;
    const int q81_k_rotary = p.kv.keys.q81_hadamard_rotary_dim;
#pragma unroll
    for (int h4 = 0; h4 < NumH4; ++h4)
    {
        const int hb = h4 * 4;
        float q0 = (hb + 0 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 0)) * 256 + d) : 0.0f;
        float q1 = (hb + 1 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 1)) * 256 + d) : 0.0f;
        float q2 = (hb + 2 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 2)) * 256 + d) : 0.0f;
        float q3 = (hb + 3 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 3)) * 256 + d) : 0.0f;
        if (q81_k_basis != kv_hadamard::KVHadamardBasis::None)
        {
            if (hb + 0 < group_heads) q0 = kv_hadamard::applyForwardHadamardBlockCoop(q0, sLogits[0], d, 256, q81_k_basis, q81_k_rotary);
            if (hb + 1 < group_heads) q1 = kv_hadamard::applyForwardHadamardBlockCoop(q1, sLogits[0], d, 256, q81_k_basis, q81_k_rotary);
            if (hb + 2 < group_heads) q2 = kv_hadamard::applyForwardHadamardBlockCoop(q2, sLogits[0], d, 256, q81_k_basis, q81_k_rotary);
            if (hb + 3 < group_heads) q3 = kv_hadamard::applyForwardHadamardBlockCoop(q3, sLogits[0], d, 256, q81_k_basis, q81_k_rotary);
        }
        sQ4[h4][subgroup][lane] = make_float4(q0, q1, q2, q3);
    }
    __syncthreads();

    const auto *kBase = static_cast<const unsigned char *>(p.kv.keys.data) +
                        std::size_t(kv_head) * p.kv.keys.head_stride_bytes;
    const std::size_t kStride = p.kv.keys.token_stride_bytes;
    const float invFreq = (TransformKeys && CanonicalTheta)
        ? ::expf(p.kv.key_negative_log_theta * (static_cast<float>(2 * lane) / 64.0f))
        : 0.0f;

#pragma unroll 1
    for (int idx = subgroup; idx < count; idx += 8)
    {
        const int lA = all_visible ? (begin + idx) : __ldg(selected + idx);
        const auto *tbA = reinterpret_cast<const Q8_1Block *>(
            kBase + std::size_t(detail::physicalRow(lA, origin, capacity)) * kStride);
        float kA[8];
#pragma unroll
        for (int step = 0; step < 8; ++step)
        {
            kA[step] = __half2float(__ushort_as_half(__ldg(&tbA[step].d))) *
                       static_cast<float>(__ldg(&tbA[step].qs[lane]));
        }
        if constexpr (TransformKeys)
        {
            applyQ81Rotary64ExactCUDA<CanonicalTheta>(
                kA[0], kA[1], r.position_origin + lA, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
        }
#pragma unroll 1
        for (int h4 = 0; h4 < NumH4; ++h4)
        {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int step = 0; step < 8; ++step)
            {
                const float4 qv = sQ4[h4][step][lane];
                const float va = kA[step];
                s0 = fmaf(qv.x, va, s0);
                s1 = fmaf(qv.y, va, s1);
                s2 = fmaf(qv.z, va, s2);
                s3 = fmaf(qv.w, va, s3);
            }
#pragma unroll
            for (int dist = 16; dist > 0; dist >>= 1)
            {
                s0 += q81ShflDown32(s0, dist);
                s1 += q81ShflDown32(s1, dist);
                s2 += q81ShflDown32(s2, dist);
                s3 += q81ShflDown32(s3, dist);
            }
            if (lane == 0)
            {
                const int hb = h4 * 4;
                if (hb + 0 < group_heads) sLogits[hb + 0][idx] = s0 * 0.0625f;
                if (hb + 1 < group_heads) sLogits[hb + 1][idx] = s1 * 0.0625f;
                if (hb + 2 < group_heads) sLogits[hb + 2][idx] = s2 * 0.0625f;
                if (hb + 3 < group_heads) sLogits[hb + 3][idx] = s3 * 0.0625f;
            }
        }
    }
    __syncthreads();

    for (int h = subgroup; h < group_heads; h += 8)
    {
        float m = -INFINITY;
        for (int index = lane; index < count; index += 32) m = fmaxf(m, sLogits[h][index]);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) m = fmaxf(m, q81ShflDown32(m, dist));
        const float maximum = q81ShflBcast0(m);
        float e[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            const int j = lane + k * 32;
            float v = 0.0f;
            if (j < count) { v = expf(sLogits[h][j] - maximum); sLogits[h][j] = v; }
            if (k == 0 && j == 0 && count > 256)
            {
                const float v256 = expf(sLogits[h][256] - maximum);
                sLogits[h][256] = v256;
                v += v256;
            }
            e[k] = v;
        }
        e[0] += e[4]; e[1] += e[5]; e[2] += e[6]; e[3] += e[7];
        e[0] += e[2]; e[1] += e[3];
        float sum = e[0] + e[1];
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) sum += q81ShflDown32(sum, dist);
        if (lane == 0)
        {
            require(isfinite(sum) && sum > 0.0f);
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + h)) * QwenSparsePartitions + blockIdx.z];
            partial.maximum = maximum;
            partial.denominator = sum;
            if (p.observations)
            {
                partial.key_elements = static_cast<std::uint32_t>(
                    count * (256 + (TransformKeys ? p.kv.key_rotary_dim : 0)));
                partial.value_elements = static_cast<std::uint32_t>(count * 256);
            }
        }
    }
    __syncthreads();

    const auto *vBase = static_cast<const unsigned char *>(p.kv.values.data) +
                        std::size_t(kv_head) * p.kv.values.head_stride_bytes;
    const std::size_t vStride = p.kv.values.token_stride_bytes;
    float acc[GroupHeads]{};
    int index = 0;
    const int count4 = count & ~3;
    for (; index < count4; index += 4)
    {
        float vs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int lk = all_visible ? (begin + index + k) : __ldg(selected + index + k);
            const auto *bk = reinterpret_cast<const Q8_1Block *>(
                vBase + std::size_t(detail::physicalRow(lk, origin, capacity)) * vStride) + subgroup;
            vs[k] = __half2float(__ushort_as_half(__ldg(&bk->d))) * static_cast<float>(__ldg(&bk->qs[lane]));
        }
#pragma unroll
        for (int h = 0; h < GroupHeads; ++h)
        {
            if (h < group_heads)
            {
                const float4 w = *reinterpret_cast<const float4 *>(&sLogits[h][index]);
                float a = acc[h];
                a = fmaf(w.x, vs[0], a);
                a = fmaf(w.y, vs[1], a);
                a = fmaf(w.z, vs[2], a);
                a = fmaf(w.w, vs[3], a);
                acc[h] = a;
            }
        }
    }
    for (; index < count; ++index)
    {
        const int lk = all_visible ? (begin + index) : __ldg(selected + index);
        const auto *bk = reinterpret_cast<const Q8_1Block *>(
            vBase + std::size_t(detail::physicalRow(lk, origin, capacity)) * vStride) + subgroup;
        const float v0 = __half2float(__ushort_as_half(__ldg(&bk->d))) * static_cast<float>(__ldg(&bk->qs[lane]));
#pragma unroll
        for (int h = 0; h < GroupHeads; ++h)
        {
            if (h < group_heads) acc[h] = fmaf(sLogits[h][index], v0, acc[h]);
        }
    }
#pragma unroll
    for (int h = 0; h < GroupHeads; ++h)
    {
        if (h < group_heads)
        {
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + h)) * QwenSparsePartitions + blockIdx.z];
            partial.weighted[d] = acc[h];
        }
    }
}

/**
 * @brief Strict 0-ULP 128-thread 2-token-prefetched zero-barrier `sQ4` + 2-dim/thread PV `Q8_1` prefill kernel.
 * @details Launches `dim3(row_capacity, headGroups, 8)` × `128` threads (`120` regs, `0B` spills,
 * `24,768 B` SMEM -> `4 CTAs/SM` with 100 KB carveout on `sm_86`). Amortizes every `sQ4` `LDS.128`
 * across 2 tokens in QK (8 FMAs / `LDS.128`) and every `sLogits` `LDS.128` across 2 V dims in PV
 * (`11.80x` faster than `selectedAttentionPartitions` at `M=512`, `0-ULP`).
 */
template <bool TransformKeys, bool CanonicalTheta>
__global__ __launch_bounds__(128, 4)
void selectedAttentionQ81SQ4_128T_G12(const __grid_constant__ QwenSparseAttention p)
{
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int aligned_global_start = (p.query_head_start / 12) * 12;
    const int g0 = aligned_global_start + int(blockIdx.y) * 12;
    const int g1 = g0 + 12;
    const int kv_head = g0 / 12 - p.kv_head_start;
    const int head_begin = max(0, g0 - p.query_head_start);
    const int head_end = min(p.query_heads, g1 - p.query_head_start);
    const int group_heads = head_end - head_begin;
    if (group_heads <= 0) return;

    const int total_count = p.selected_count[row];
    require(total_count > 0 && total_count <= QwenSparseSelected);
    const int begin = int(blockIdx.z) * QwenSparsePartitionTokens;
    const int count = max(0, min(QwenSparsePartitionTokens, total_count - begin));
    if (count == 0)
    {
        if (tid < group_heads)
        {
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + tid)) * QwenSparsePartitions + blockIdx.z];
            partial.maximum = -INFINITY;
            partial.denominator = 0.0f;
            partial.key_elements = partial.value_elements = 0;
        }
        return;
    }

    const auto *selected = p.selected + std::size_t(row) * QwenSparseSelected + begin;
    const bool all_visible = (total_count == r.prefix_tokens + row + 1);
    int origin = 0, capacity = 0;
    require(detail::resolveMapping(p.kv, r, row, p.token_capacity, origin, capacity));
    if constexpr (TransformKeys && !CanonicalTheta)
        require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    if (!all_visible || blockIdx.y == 0)
    {
        for (int i = tid; i < count; i += 128)
        {
            const int token = __ldg(selected + i);
            require(all_visible
                ? (token == begin + i)
                : (token >= 0 && token < r.prefix_tokens + row + 1 &&
                   (begin + i == 0 || token > __ldg(selected + i - 1))));
        }
    }

    __shared__ __align__(16) float4 sQ4[3][8][32];
    __shared__ __align__(16) float sLogits[12][260];

    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto q81_k_basis = p.kv.keys.q81_hadamard_basis;
    const int q81_k_rotary = p.kv.keys.q81_hadamard_rotary_dim;
    if (q81_k_basis != kv_hadamard::KVHadamardBasis::None)
    {
        for (int h = warp; h < group_heads; h += 4)
        {
            const float *qp = p.query + (std::size_t(row) * p.query_heads + (head_begin + h)) * 256;
            float q_reg[8];
#pragma unroll
            for (int step = 0; step < 8; ++step) q_reg[step] = __ldg(qp + lane + step * 32);
            kv_hadamard::applyForwardHadamardWarpRegs<8>(q_reg, lane, q81_k_basis, q81_k_rotary);
#pragma unroll
            for (int step = 0; step < 8; ++step) sLogits[h][lane + step * 32] = q_reg[step];
        }
        __syncthreads();
#pragma unroll
        for (int h4 = 0; h4 < 3; ++h4)
        {
            const int hb = h4 * 4;
#pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                const int dim = half * 128 + tid;
                const float q0 = (hb + 0 < group_heads) ? sLogits[hb + 0][dim] : 0.0f;
                const float q1 = (hb + 1 < group_heads) ? sLogits[hb + 1][dim] : 0.0f;
                const float q2 = (hb + 2 < group_heads) ? sLogits[hb + 2][dim] : 0.0f;
                const float q3 = (hb + 3 < group_heads) ? sLogits[hb + 3][dim] : 0.0f;
                sQ4[h4][half * 4 + warp][lane] = make_float4(q0, q1, q2, q3);
            }
        }
    }
    else
    {
#pragma unroll
        for (int h4 = 0; h4 < 3; ++h4)
        {
            const int hb = h4 * 4;
#pragma unroll
            for (int half = 0; half < 2; ++half)
            {
                const int dim = half * 128 + tid;
                const float q0 = (hb + 0 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 0)) * 256 + dim) : 0.0f;
                const float q1 = (hb + 1 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 1)) * 256 + dim) : 0.0f;
                const float q2 = (hb + 2 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 2)) * 256 + dim) : 0.0f;
                const float q3 = (hb + 3 < group_heads) ? __ldg(p.query + (std::size_t(row) * p.query_heads + (head_begin + hb + 3)) * 256 + dim) : 0.0f;
                sQ4[h4][half * 4 + warp][lane] = make_float4(q0, q1, q2, q3);
            }
        }
    }
    __syncthreads();

    const auto *kBase = static_cast<const unsigned char *>(p.kv.keys.data) +
                        std::size_t(kv_head) * p.kv.keys.head_stride_bytes;
    const std::size_t kStride = p.kv.keys.token_stride_bytes;
    const float invFreq = (TransformKeys && CanonicalTheta)
        ? ::expf(p.kv.key_negative_log_theta * (static_cast<float>(2 * lane) / 64.0f))
        : 0.0f;

    int idx = warp;
    for (; idx + 4 < count; idx += 8)
    {
        const int lA = all_visible ? (begin + idx) : __ldg(selected + idx);
        const int lB = all_visible ? (begin + idx + 4) : __ldg(selected + idx + 4);
        const auto *tbA = reinterpret_cast<const Q8_1Block *>(
            kBase + std::size_t(detail::physicalRow(lA, origin, capacity)) * kStride);
        const auto *tbB = reinterpret_cast<const Q8_1Block *>(
            kBase + std::size_t(detail::physicalRow(lB, origin, capacity)) * kStride);
        std::uint16_t dA[8], dB[8];
        std::int8_t qA[8], qB[8];
#pragma unroll
        for (int step = 0; step < 8; ++step)
        {
            dA[step] = __ldg(&tbA[step].d); qA[step] = __ldg(&tbA[step].qs[lane]);
            dB[step] = __ldg(&tbB[step].d); qB[step] = __ldg(&tbB[step].qs[lane]);
        }
        float kA[8], kB[8];
#pragma unroll
        for (int step = 0; step < 8; ++step)
        {
            kA[step] = __half2float(__ushort_as_half(dA[step])) * static_cast<float>(qA[step]);
            kB[step] = __half2float(__ushort_as_half(dB[step])) * static_cast<float>(qB[step]);
        }
        if constexpr (TransformKeys)
        {
            applyQ81Rotary64ExactCUDA<CanonicalTheta>(
                kA[0], kA[1], r.position_origin + lA, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
            applyQ81Rotary64ExactCUDA<CanonicalTheta>(
                kB[0], kB[1], r.position_origin + lB, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
        }
#pragma unroll
        for (int h4 = 0; h4 < 3; ++h4)
        {
            float s0A = 0.0f, s1A = 0.0f, s2A = 0.0f, s3A = 0.0f;
            float s0B = 0.0f, s1B = 0.0f, s2B = 0.0f, s3B = 0.0f;
#pragma unroll
            for (int step = 0; step < 8; ++step)
            {
                const float4 qv = sQ4[h4][step][lane];
                const float va = kA[step], vb = kB[step];
                s0A = fmaf(qv.x, va, s0A); s1A = fmaf(qv.y, va, s1A);
                s2A = fmaf(qv.z, va, s2A); s3A = fmaf(qv.w, va, s3A);
                s0B = fmaf(qv.x, vb, s0B); s1B = fmaf(qv.y, vb, s1B);
                s2B = fmaf(qv.z, vb, s2B); s3B = fmaf(qv.w, vb, s3B);
            }
#pragma unroll
            for (int dist = 16; dist > 0; dist >>= 1)
            {
                s0A += q81ShflDown32(s0A, dist); s1A += q81ShflDown32(s1A, dist);
                s2A += q81ShflDown32(s2A, dist); s3A += q81ShflDown32(s3A, dist);
                s0B += q81ShflDown32(s0B, dist); s1B += q81ShflDown32(s1B, dist);
                s2B += q81ShflDown32(s2B, dist); s3B += q81ShflDown32(s3B, dist);
            }
            if (lane == 0)
            {
                const int hb = h4 * 4;
                if (hb + 0 < group_heads) { sLogits[hb + 0][idx] = s0A * 0.0625f; sLogits[hb + 0][idx + 4] = s0B * 0.0625f; }
                if (hb + 1 < group_heads) { sLogits[hb + 1][idx] = s1A * 0.0625f; sLogits[hb + 1][idx + 4] = s1B * 0.0625f; }
                if (hb + 2 < group_heads) { sLogits[hb + 2][idx] = s2A * 0.0625f; sLogits[hb + 2][idx + 4] = s2B * 0.0625f; }
                if (hb + 3 < group_heads) { sLogits[hb + 3][idx] = s3A * 0.0625f; sLogits[hb + 3][idx + 4] = s3B * 0.0625f; }
            }
        }
    }
    if (idx < count)
    {
        const int lA = all_visible ? (begin + idx) : __ldg(selected + idx);
        const auto *tbA = reinterpret_cast<const Q8_1Block *>(
            kBase + std::size_t(detail::physicalRow(lA, origin, capacity)) * kStride);
        float kA[8];
#pragma unroll
        for (int step = 0; step < 8; ++step)
        {
            kA[step] = __half2float(__ushort_as_half(__ldg(&tbA[step].d))) *
                       static_cast<float>(__ldg(&tbA[step].qs[lane]));
        }
        if constexpr (TransformKeys)
        {
            applyQ81Rotary64ExactCUDA<CanonicalTheta>(
                kA[0], kA[1], r.position_origin + lA, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
        }
#pragma unroll
        for (int h4 = 0; h4 < 3; ++h4)
        {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int step = 0; step < 8; ++step)
            {
                const float4 qv = sQ4[h4][step][lane];
                const float va = kA[step];
                s0 = fmaf(qv.x, va, s0); s1 = fmaf(qv.y, va, s1);
                s2 = fmaf(qv.z, va, s2); s3 = fmaf(qv.w, va, s3);
            }
#pragma unroll
            for (int dist = 16; dist > 0; dist >>= 1)
            {
                s0 += q81ShflDown32(s0, dist); s1 += q81ShflDown32(s1, dist);
                s2 += q81ShflDown32(s2, dist); s3 += q81ShflDown32(s3, dist);
            }
            if (lane == 0)
            {
                const int hb = h4 * 4;
                if (hb + 0 < group_heads) sLogits[hb + 0][idx] = s0 * 0.0625f;
                if (hb + 1 < group_heads) sLogits[hb + 1][idx] = s1 * 0.0625f;
                if (hb + 2 < group_heads) sLogits[hb + 2][idx] = s2 * 0.0625f;
                if (hb + 3 < group_heads) sLogits[hb + 3][idx] = s3 * 0.0625f;
            }
        }
    }
    __syncthreads();

    for (int h = warp; h < group_heads; h += 4)
    {
        float m = -INFINITY;
        for (int index = lane; index < count; index += 32) m = fmaxf(m, sLogits[h][index]);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) m = fmaxf(m, q81ShflDown32(m, dist));
        const float maximum = q81ShflBcast0(m);
        float e[8];
#pragma unroll
        for (int k = 0; k < 8; ++k)
        {
            const int j = lane + k * 32;
            float v = 0.0f;
            if (j < count) { v = expf(sLogits[h][j] - maximum); sLogits[h][j] = v; }
            if (k == 0 && j == 0 && count > 256)
            {
                const float v256 = expf(sLogits[h][256] - maximum);
                sLogits[h][256] = v256;
                v += v256;
            }
            e[k] = v;
        }
        e[0] += e[4]; e[1] += e[5]; e[2] += e[6]; e[3] += e[7];
        e[0] += e[2]; e[1] += e[3];
        float sum = e[0] + e[1];
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) sum += q81ShflDown32(sum, dist);
        if (lane == 0)
        {
            require(isfinite(sum) && sum > 0.0f);
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + h)) * QwenSparsePartitions + blockIdx.z];
            partial.maximum = maximum;
            partial.denominator = sum;
            if (p.observations)
            {
                partial.key_elements = static_cast<std::uint32_t>(
                    count * (256 + (TransformKeys ? p.kv.key_rotary_dim : 0)));
                partial.value_elements = static_cast<std::uint32_t>(count * 256);
            }
        }
    }
    __syncthreads();

    const auto *vBase = static_cast<const unsigned char *>(p.kv.values.data) +
                        std::size_t(kv_head) * p.kv.values.head_stride_bytes;
    const std::size_t vStride = p.kv.values.token_stride_bytes;
    float accA[12]{}, accB[12]{};
    int index = 0;
    const int count4 = count & ~3;
    for (; index < count4; index += 4)
    {
        std::uint16_t dA[4], dB[4];
        std::int8_t qA[4], qB[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int lk = all_visible ? (begin + index + k) : __ldg(selected + index + k);
            const auto *bRow = reinterpret_cast<const Q8_1Block *>(
                vBase + std::size_t(detail::physicalRow(lk, origin, capacity)) * vStride);
            dA[k] = __ldg(&bRow[warp].d);     qA[k] = __ldg(&bRow[warp].qs[lane]);
            dB[k] = __ldg(&bRow[warp + 4].d); qB[k] = __ldg(&bRow[warp + 4].qs[lane]);
        }
        float vA[4], vB[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            vA[k] = __half2float(__ushort_as_half(dA[k])) * static_cast<float>(qA[k]);
            vB[k] = __half2float(__ushort_as_half(dB[k])) * static_cast<float>(qB[k]);
        }
#pragma unroll
        for (int h = 0; h < 12; ++h)
        {
            if (h < group_heads)
            {
                const float4 w = *reinterpret_cast<const float4 *>(&sLogits[h][index]);
                float a = accA[h], b = accB[h];
                a = fmaf(w.x, vA[0], a); b = fmaf(w.x, vB[0], b);
                a = fmaf(w.y, vA[1], a); b = fmaf(w.y, vB[1], b);
                a = fmaf(w.z, vA[2], a); b = fmaf(w.z, vB[2], b);
                a = fmaf(w.w, vA[3], a); b = fmaf(w.w, vB[3], b);
                accA[h] = a; accB[h] = b;
            }
        }
    }
    for (; index < count; ++index)
    {
        const int l0 = all_visible ? (begin + index) : __ldg(selected + index);
        const auto *bRow = reinterpret_cast<const Q8_1Block *>(
            vBase + std::size_t(detail::physicalRow(l0, origin, capacity)) * vStride);
        const float vA = __half2float(__ushort_as_half(__ldg(&bRow[warp].d))) * static_cast<float>(__ldg(&bRow[warp].qs[lane]));
        const float vB = __half2float(__ushort_as_half(__ldg(&bRow[warp + 4].d))) * static_cast<float>(__ldg(&bRow[warp + 4].qs[lane]));
#pragma unroll
        for (int h = 0; h < 12; ++h)
        {
            if (h < group_heads)
            {
                const float w = sLogits[h][index];
                accA[h] = fmaf(w, vA, accA[h]);
                accB[h] = fmaf(w, vB, accB[h]);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < 12; ++h)
    {
        if (h < group_heads)
        {
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + h)) * QwenSparsePartitions + blockIdx.z];
            partial.weighted[tid] = accA[h];
            partial.weighted[tid + 128] = accB[h];
        }
    }
}

} // namespace llaminar2::qwen4exp::cuda_sparse_detail
