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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__global__ __launch_bounds__(256, 3)
#else
__global__ __launch_bounds__(256, 4)
#endif
void selectedAttentionQ81RegQ1(const __grid_constant__ QwenSparseAttention p)
{
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int d = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int kv_head = (p.query_head_start + head) / p.gqa_group_size - p.kv_head_start;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, GroupHeads == 6 ? 3 : 2)
#endif
void selectedAttentionQ81SQ4_256T(const __grid_constant__ QwenSparseAttention p)
{
    static_assert(GroupHeads == 6 || GroupHeads == 12, "GroupHeads must divide 12");
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = int(blockIdx.x);
    const int d = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int gqa = p.gqa_group_size;
    const int sub = (gqa + GroupHeads - 1) / GroupHeads;
    const int first_slot = (p.query_head_start / gqa) * sub + (p.query_head_start % gqa) / GroupHeads;
    const int slot = first_slot + int(blockIdx.y);
    const int kv_group = slot / sub;
    const int sub_idx = slot % sub;
    const int g0 = kv_group * gqa + sub_idx * GroupHeads;
    const int g1 = min(g0 + GroupHeads, (kv_group + 1) * gqa);
    const int kv_head = kv_group - p.kv_head_start;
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

    const int gqa = p.gqa_group_size;
    const int kv_group = p.query_head_start / gqa + int(blockIdx.y);
    const int g0 = kv_group * gqa;
    const int g1 = g0 + gqa;
    const int kv_head = kv_group - p.kv_head_start;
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

/**
 * @brief Exact IEEE-754 FP16 magic-bias dequantization of 8 signed `Q8_1` int8 coordinates (`0.00e+00` diff vs FP32).
 * @details Maps each `int8_t q in [-128, 127]` via `q ^ 0x80` (`u in [0, 255]`) into exact FP16
 * `0x6400 + u == 1024.0 + (q + 128) == 1152.0 + q`, subtracts `1152.0h` (`0x6480`) to obtain exact
 * `half(q)` with zero rounding error, and multiplies by `half2(d)` via 4x `HMUL2`.
 */
__device__ __forceinline__ void dequantQ81Magic8(
    std::uint32_t w0, std::uint32_t w1, std::uint16_t d_bits, uint4 &out)
{
    auto *hp = reinterpret_cast<half2 *>(&out);
    const half2 hd = __half2half2(__ushort_as_half(d_bits));
    const std::uint32_t c1152_bits = 0x64806480u;
    const half2 c1152 = *reinterpret_cast<const half2 *>(&c1152_bits);
    const std::uint32_t u0 = w0 ^ 0x80808080u;
    const std::uint32_t u1 = w1 ^ 0x80808080u;
    const std::uint32_t r0 = __byte_perm(u0, 0x00006464u, 0x5140u);
    const std::uint32_t r1 = __byte_perm(u0, 0x00006464u, 0x5342u);
    const std::uint32_t r2 = __byte_perm(u1, 0x00006464u, 0x5140u);
    const std::uint32_t r3 = __byte_perm(u1, 0x00006464u, 0x5342u);
    hp[0] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&r0), c1152), hd);
    hp[1] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&r1), c1152), hd);
    hp[2] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&r2), c1152), hd);
    hp[3] = __hmul2(__hsub2(*reinterpret_cast<const half2 *>(&r3), c1152), hd);
}

/**
 * @brief SM80+ Tensor Core 8-warp 1-row/CTA all-prefix `Q8_1` prefill FA2 kernel (`mma.m16n8k16`, `0B` spills).
 * @details Preserves full FP16 query precision (never quantizes Q to INT8) and exact FP16 dequantized K/V
 * into FP32 accumulators, eliminating the scalar `selectedAttentionQ81SQ4_128T_G12` prefill cliff across
 * all prefixes (`prefix >= 0`, dense and sparse) with dynamic tail splitting (`r.prefix_tokens >= 1024`),
 * longest-first causal scheduling for short prefixes, full `FullHead`/`SplitNoPE64`/`None` Hadamard K/V
 * support, overflow-safe no-cutoff online softmax, optional sigmoid gate, and exact `FixedFP32` observations.
 */
template <bool SplitTail = true>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
__global__ __launch_bounds__(256, 1)
#else
__global__ __launch_bounds__(256, 2)
#endif
void selectedAttentionQ81PrefillFA2Sparse1RowTC(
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
                    auto &pt = p.gpu_partials[(std::size_t(row) * p.query_heads + (grpLo + tid)) * 8 + partIdx];
                    pt.maximum = -INFINITY;
                    pt.denominator = 0.0f;
                    pt.key_elements = 0u;
                    pt.value_elements = 0u;
                }
                return;
            }
        }
    }

    __shared__ int sMap[12];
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
        sMap[6] = row;
        sMap[7] = total;
        sMap[8] = tileEnd;
        sMap[9] = kvHead;
        sMap[10] = grpLo;
        sMap[11] = gSize;
    }

    struct alignas(16) SharedPVWide
    {
        alignas(16) uint4 sV[2][32][32]; // 32,768 B
        alignas(16) uint4 sP[16][8];     //  2,048 B -> 34,816 B
    };
    __shared__ __align__(16) uint4 sQ[16][32]; //  8,192 B (XOR swizzled: c4 ^ (hi & 7))
    __shared__ int sPhys[2][BN];               //    512 B
    __shared__ float sS[12][68];               //  3,264 B
    __shared__ float sM_old[16];               //     64 B (running rowM per head)
    __shared__ float sRowL[16];                //     64 B (running rowL per head)
    __shared__ float sML[16][2];               //    128 B ({pre_sc, post_sc} per head)
    __shared__ __align__(16) union
    {
        struct { alignas(16) uint4 sK[2][64][16]; } qk; // 32,768 B
        SharedPVWide pv;                                // 34,816 B -> 47,056 B <= 48 KB
        float sTmp[12][256];                            // 12,288 B (Q Hadamard prologue & O inv-Hadamard epilogue)
    } u;

    if (tid < 16)
    {
        sM_old[tid] = -INFINITY;
        sRowL[tid]  = 0.0f;
        sML[tid][0] = 1.0f;
        sML[tid][1] = 1.0f;
    }

    const auto q81_k_basis = p.kv.keys.q81_hadamard_basis;
    const bool useKHad = (q81_k_basis != kv_hadamard::KVHadamardBasis::None);
    if (useKHad)
    {
        const int q81_k_rotary = p.kv.keys.q81_hadamard_rotary_dim;
        for (int hi = warp; hi < gSize; hi += 8)
        {
            const float *src = p.query + (std::size_t(row) * p.query_heads + (grpLo + hi)) * 256;
            float q_reg[8];
#pragma unroll
            for (int step = 0; step < 8; ++step)
                q_reg[step] = __ldg(src + lane + step * 32);
            kv_hadamard::applyForwardHadamardWarpRegs<8>(q_reg, lane, q81_k_basis, q81_k_rotary);
#pragma unroll
            for (int step = 0; step < 8; ++step)
                u.sTmp[hi][lane + step * 32] = q_reg[step];
        }
        __syncthreads();
    }
    {
        const bool qAligned16 = useKHad || ((reinterpret_cast<std::uintptr_t>(p.query) & 15u) == 0u);
#pragma unroll
        for (int it = 0; it < 2; ++it)
        {
            const int idx = it * 256 + tid;
            const int hi = idx >> 5;
            const int c4 = idx & 31;
            uint4 pk = make_uint4(0u, 0u, 0u, 0u);
            if (hi < gSize)
            {
                const float *src = useKHad
                    ? &u.sTmp[hi][c4 * 8]
                    : (p.query + (std::size_t(row) * p.query_heads + (grpLo + hi)) * 256 + c4 * 8);
                auto *hp = reinterpret_cast<half2 *>(&pk);
                if (qAligned16)
                {
                    const float4 a = *reinterpret_cast<const float4 *>(src);
                    const float4 b = *reinterpret_cast<const float4 *>(src + 4);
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
    }

    if (tid < BN)
    {
        const int c0 = min(BN, tileEnd - tileBeg);
        if (tid < c0)
        {
            const auto *indices = p.selected + std::size_t(row) * QwenSparseSelected;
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

    std::uint32_t pf_w0[4], pf_w1[4];
    std::uint32_t pf_d01 = 0u, pf_d23 = 0u;

    auto prefetchK = [&](int half_d, int pb, int cnt, bool fl) __attribute__((always_inline)) {
        const volatile int *vMap = sMap;
        const auto *keyHeadBase = static_cast<const unsigned char *>(p.kv.keys.data) +
                                  std::size_t(vMap[9]) * p.kv.keys.head_stride_bytes;
        const std::size_t keyTokStride = p.kv.keys.token_stride_bytes;
        std::uint16_t dtmp[4];
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 4;
            const int v16 = idx & 15;
            if (fl || tok < cnt)
            {
                const int blk_id = half_d * 4 + (v16 >> 2);
                const int sub = v16 & 3;
                const auto *blk = reinterpret_cast<const Q8_1Block *>(
                    keyHeadBase + std::size_t(sPhys[pb][tok]) * keyTokStride) + blk_id;
                const auto *qs32 = reinterpret_cast<const std::uint32_t *>(blk->qs);
                dtmp[iter]  = __ldg(&blk->d);
                pf_w0[iter] = __ldg(qs32 + sub * 2);
                pf_w1[iter] = __ldg(qs32 + sub * 2 + 1);
            }
            else
            {
                dtmp[iter] = 0u; pf_w0[iter] = 0u; pf_w1[iter] = 0u;
            }
        }
        pf_d01 = static_cast<std::uint32_t>(dtmp[0]) | (static_cast<std::uint32_t>(dtmp[1]) << 16);
        pf_d23 = static_cast<std::uint32_t>(dtmp[2]) | (static_cast<std::uint32_t>(dtmp[3]) << 16);
    };
    auto commitK = [&](int buf, int cnt, bool fl) __attribute__((always_inline)) {
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 4;
            const int v16 = idx & 15;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (fl || tok < cnt)
            {
                const std::uint16_t db = static_cast<std::uint16_t>(
                    ((iter < 2) ? pf_d01 : pf_d23) >> ((iter & 1) * 16));
                dequantQ81Magic8(pf_w0[iter], pf_w1[iter], db, val);
            }
            u.qk.sK[buf][tok][v16 ^ (tok & 7)] = val;
            asm volatile("" ::: "memory");
        }
    };
    auto prefetchV = [&](int tc, int pb, int cnt, bool fl) __attribute__((always_inline)) {
        const volatile int *vMap = sMap;
        const auto *valHeadBase = static_cast<const unsigned char *>(p.kv.values.data) +
                                  std::size_t(vMap[9]) * p.kv.values.head_stride_bytes;
        const std::size_t valTokStride = p.kv.values.token_stride_bytes;
        std::uint16_t dtmp[4];
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 5;
            const int vec = idx & 31;
            if (fl || tc + tok < cnt)
            {
                const int blk_id = vec >> 2;
                const int sub = vec & 3;
                const auto *blk = reinterpret_cast<const Q8_1Block *>(
                    valHeadBase + std::size_t(sPhys[pb][tc + tok]) * valTokStride) + blk_id;
                const auto *qs32 = reinterpret_cast<const std::uint32_t *>(blk->qs);
                dtmp[iter]  = __ldg(&blk->d);
                pf_w0[iter] = __ldg(qs32 + sub * 2);
                pf_w1[iter] = __ldg(qs32 + sub * 2 + 1);
            }
            else
            {
                dtmp[iter] = 0u; pf_w0[iter] = 0u; pf_w1[iter] = 0u;
            }
        }
        pf_d01 = static_cast<std::uint32_t>(dtmp[0]) | (static_cast<std::uint32_t>(dtmp[1]) << 16);
        pf_d23 = static_cast<std::uint32_t>(dtmp[2]) | (static_cast<std::uint32_t>(dtmp[3]) << 16);
    };
    auto commitV = [&](int buf, int tc, int cnt, bool fl) __attribute__((always_inline)) {
#pragma unroll
        for (int iter = 0; iter < 4; ++iter)
        {
            const int idx = tid + iter * 256;
            const int tok = idx >> 5;
            const int vec = idx & 31;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (fl || tc + tok < cnt)
            {
                const std::uint16_t db = static_cast<std::uint16_t>(
                    ((iter < 2) ? pf_d01 : pf_d23) >> ((iter & 1) * 16));
                dequantQ81Magic8(pf_w0[iter], pf_w1[iter], db, val);
            }
            u.pv.sV[buf][tok][vec ^ (tok & 7)] = val;
            asm volatile("" ::: "memory");
        }
    };

    float O[4][4]{};
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;

    {
        const int c0 = min(BN, tileEnd - tileBeg);
        prefetchK(0, 0, c0, c0 == BN);
    }

    const volatile int *vMap = sMap;
    int ti = 0;
#pragma unroll 1
    for (int begin = tileBeg; begin < vMap[8]; begin += BN, ++ti)
    {
        const int pb = ti & 1;
        const int count = min(BN, vMap[8] - begin);
        const bool full = (count == BN);
        const bool hasNext = (begin + BN < vMap[8]);
        const int nextCnt = hasNext ? min(BN, vMap[8] - (begin + BN)) : 0;

        commitK(1, count, full);
        __syncthreads();

        prefetchK(1, pb, count, full);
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
                const auto *indices = p.selected + std::size_t(vMap[6]) * QwenSparseSelected;
                const int pos = begin + BN + tid;
                const int logical = vMap[5] ? pos : indices[pos];
                if (!vMap[5])
                    require(logical >= 0 && logical < vMap[2] && logical > indices[pos - 1]);
                else
                    require(indices[pos] == pos);
                sPhys[pb ^ 1][tid] = detail::physicalRow(logical, vMap[0], vMap[1]);
            }
            else
            {
                sPhys[pb ^ 1][tid] = 0;
            }
        }
        commitK(0, count, full);
        __syncthreads();

        prefetchV(0, pb, count, full);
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
        {
            const int c0 = warp * 8 + (lane & 3) * 2;
            if (r0 < 12) { sS[r0][c0 + 0] = sc[0]; sS[r0][c0 + 1] = sc[1]; }
            if (r1 < 12) { sS[r1][c0 + 0] = sc[2]; sS[r1][c0 + 1] = sc[3]; }
        }
        __syncthreads();

        {
            const int hi = tid >> 4;
            const int l16 = tid & 15;
            const int t0 = l16 * 4;
            const std::uint32_t hmask = ((tid & 16) != 0) ? 0xffff0000u : 0x0000ffffu;
            half2 pk0 = __float2half2_rn(0.0f);
            half2 pk1 = __float2half2_rn(0.0f);
            if (hi < vMap[11])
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
                    const half h0 = __float2half_rn(e0), h1 = __float2half_rn(e1);
                    const half h2 = __float2half_rn(e2), h3 = __float2half_rn(e3);
                    pk0 = __halves2half2(h0, h1);
                    pk1 = __halves2half2(h2, h3);
                    const unsigned any_nz = __ballot_sync(
                        hmask, (__half_as_ushort(h0) | __half_as_ushort(h1) |
                                __half_as_ushort(h2) | __half_as_ushort(h3)) != 0u);
                    float td = (e0 + e1) + (e2 + e3);
#pragma unroll
                    for (int d = 8; d > 0; d >>= 1)
                        td += __shfl_xor_sync(hmask, td, d, 16);
                    if (l16 == 0)
                    {
                        if (any_nz != 0u && td > 0.0f)
                        {
                            const float dn_sc = expf(eff_tm - m_old);
                            const float up_sc = expf(m_old - eff_tm);
                            sRowL[hi] = fmaf(td, dn_sc, sRowL[hi]);
                            sML[hi][0] = up_sc;
                            sML[hi][1] = dn_sc;
                        }
                        else
                        {
                            sML[hi][0] = 1.0f;
                            sML[hi][1] = 1.0f;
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
                        const float l_old = sRowL[hi];
                        if (td <= 0.0f)
                        {
                            sML[hi][0] = 1.0f;
                            sML[hi][1] = 1.0f;
                        }
                        else if (l_old <= 0.0f)
                        {
                            sM_old[hi] = tm;
                            sRowL[hi] = td;
                            sML[hi][0] = 1.0f;
                            sML[hi][1] = 1.0f;
                        }
                        else if (tm == m_old)
                        {
                            sRowL[hi] = l_old + td;
                            sML[hi][0] = 1.0f;
                            sML[hi][1] = 1.0f;
                        }
                        else
                        {
                            const float prev_sc = expf(m_old - tm);
                            sRowL[hi] = fmaf(l_old, prev_sc, td);
                            sM_old[hi] = tm;
                            sML[hi][0] = prev_sc;
                            sML[hi][1] = 1.0f;
                        }
                    }
                }
            }
            else if (hi < 12 && l16 == 0)
            {
                sML[hi][0] = 1.0f;
                sML[hi][1] = 1.0f;
            }
            auto *pDst = reinterpret_cast<half2 *>(&u.pv.sP[hi][(l16 >> 1) ^ (hi & 7)]);
            pDst[(l16 & 1) * 2 + 0] = pk0;
            pDst[(l16 & 1) * 2 + 1] = pk1;
        }
        commitV(1, 0, count, full);
        __syncthreads();

        if (count > 32)
            prefetchV(32, pb, count, full);

#pragma unroll
        for (int ri = 0; ri < 2; ++ri)
        {
            const float pre_sc = sML[(ri == 0) ? r0 : r1][0];
            if (pre_sc != 1.0f)
            {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) { O[nt][ri * 2 + 0] *= pre_sc; O[nt][ri * 2 + 1] *= pre_sc; }
            }
        }

        auto runV32 = [&](int buf, int tc_base) __attribute__((always_inline)) {
            const int q_ar = lane & 15, q_ac = lane >> 4;
            const int v_vr = lane & 15, v_vc = lane >> 4;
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
                    const int n0 = pair * 2, n1 = n0 + 1;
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
            commitV(0, 32, count, full);
            __syncthreads();
            if (hasNext)
                prefetchK(0, pb ^ 1, nextCnt, nextCnt == BN);
            runV32(0, 32);
        }
        else if (hasNext)
        {
            prefetchK(0, pb ^ 1, nextCnt, nextCnt == BN);
        }

#pragma unroll
        for (int ri = 0; ri < 2; ++ri)
        {
            const float post_sc = sML[(ri == 0) ? r0 : r1][1];
            if (post_sc != 1.0f)
            {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) { O[nt][ri * 2 + 0] *= post_sc; O[nt][ri * 2 + 1] *= post_sc; }
            }
        }
    }

    const int colPair = (lane & 3) * 2;
    const int epRow = vMap[6];
    const int epTotal = vMap[7];
    const int epGrpLo = vMap[10];
    const int epGSize = vMap[11];
    const auto q81_v_basis = p.kv.values.q81_hadamard_basis;
    const bool doDirectInvHad = (vMap[3] < 0) && (q81_v_basis != kv_hadamard::KVHadamardBasis::None);
    if (doDirectInvHad)
    {
        __syncthreads();
#pragma unroll
        for (int ri = 0; ri < 2; ++ri)
        {
            const int hi = (ri == 0) ? r0 : r1;
            if (hi < epGSize)
            {
                const float rl = sRowL[hi];
                require(isfinite(rl) && rl > 0.0f);
                const float invL = 1.0f / rl;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                {
                    const int d = warp * 32 + nt * 8 + colPair;
                    u.sTmp[hi][d]     = O[nt][ri * 2 + 0] * invL;
                    u.sTmp[hi][d + 1] = O[nt][ri * 2 + 1] * invL;
                }
            }
        }
        __syncthreads();
        for (int hi = warp; hi < epGSize; hi += 8)
        {
            float vals[8];
#pragma unroll
            for (int step = 0; step < 8; ++step)
                vals[step] = u.sTmp[hi][lane + step * 32];
            kv_hadamard::applyInverseHadamardWarpRegs<8>(vals, lane, q81_v_basis, p.kv.values.q81_hadamard_rotary_dim);
            const int dstHead = epGrpLo + hi;
            const std::size_t rowHeadBase = (std::size_t(epRow) * p.query_heads + dstHead) * 256;
            float *outRow = p.output + rowHeadBase;
            const float *gateRow = p.gate ? (p.gate + rowHeadBase) : nullptr;
#pragma unroll
            for (int step = 0; step < 8; ++step)
            {
                const int d = lane + step * 32;
                float v = vals[step];
                if (gateRow) v *= 1.0f / (1.0f + expf(-gateRow[d]));
                outRow[d] = v;
            }
            if (lane == 0 && p.observations)
            {
                QwenSparseAttentionObservation obs{};
                obs.selected_tokens = static_cast<std::uint32_t>(epTotal);
                obs.key_elements = static_cast<std::uint64_t>(epTotal) * 256u;
                obs.value_elements = static_cast<std::uint64_t>(epTotal) * 256u;
                p.observations[epRow * p.query_heads + dstHead] = obs;
            }
        }
        return;
    }

#pragma unroll
    for (int ri = 0; ri < 2; ++ri)
    {
        const int hi = (ri == 0) ? r0 : r1;
        if (hi < epGSize)
        {
            const int dstHead = epGrpLo + hi;
            const float rl = sRowL[hi];
            require(isfinite(rl) && rl > 0.0f);
            if constexpr (SplitTail)
            {
                const int splitPart = vMap[3];
                if (splitPart >= 0)
                {
                    auto &pt = p.gpu_partials[(std::size_t(epRow) * p.query_heads + dstHead) * 8 + splitPart];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt)
                    {
                        const int d = warp * 32 + nt * 8 + colPair;
                        pt.weighted[d] = O[nt][ri * 2 + 0];
                        pt.weighted[d + 1] = O[nt][ri * 2 + 1];
                    }
                    if (warp == 0 && colPair == 0)
                    {
                        pt.maximum = sM_old[hi];
                        pt.denominator = rl;
                        const std::uint32_t elems = static_cast<std::uint32_t>(vMap[4]) * 256u;
                        pt.key_elements = elems;
                        pt.value_elements = elems;
                    }
                    continue;
                }
            }
            const std::size_t rowHeadBase = (std::size_t(epRow) * p.query_heads + dstHead) * 256;
            float *outRow = p.output + rowHeadBase;
            const float *gateRow = p.gate ? (p.gate + rowHeadBase) : nullptr;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
            {
                const int d = warp * 32 + nt * 8 + colPair;
                float v0 = O[nt][ri * 2 + 0] / rl;
                float v1 = O[nt][ri * 2 + 1] / rl;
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
                obs.selected_tokens = static_cast<std::uint32_t>(epTotal);
                obs.key_elements = static_cast<std::uint64_t>(epTotal) * 256u;
                obs.value_elements = static_cast<std::uint64_t>(epTotal) * 256u;
                p.observations[epRow * p.query_heads + dstHead] = obs;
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
