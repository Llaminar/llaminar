/**
 * @file ROCmQwenSparseQ81Attention.cuh
 * @brief Strict 0-ULP ROCm FixedFP32 selected-attention kernels specialized for native Q8_1 KV caches.
 *
 * Eliminates the 6x..12x redundant KV HBM2 traffic and uncoalesced scalar decode bottleneck of
 * generic `selectedAttentionPartitions<Q8_1, Q8_1>` while preserving strict 0-ULP (`bitDiffs == 0`,
 * `memcmp == 0` across `M=1` serial and `M=2..512` grouped/prefill) parity on both `gfx906` and `gfx1100`:
 * - **Zero-barrier 2-token QK with `float4` head-packed `sQ4[NumH4][8][32]` (`ds_read_b128`)**:
 *   amortizes each `ds_read_b128` across 2 tokens (8 FMAs / `ds_read_b128`) with zero intra-QK barriers
 *   and `#pragma unroll 1` over `h4` to keep VGPR usage at `57` (`gfx906`) / `76..80` (`gfx1100`) with `0B` spills.
 * - **Fused single-read 64-dim PreRotary (`CanonicalEngineTheta` & `TablePlanes`)**: hoists the
 *   loop-invariant `invFreq = expf(neg_log_theta * (2*lane / 64.0f))` once outside the 257-token loop,
 *   rotates `(k0, k1)` in-place under `#pragma clang fp contract(off)` matching `detail::readKey` bit-for-bit.
 * - **SGPR-uniform 4-token coalesced PV with 16-byte aligned `sLogits[G][260]` (`ds_read_b128`)**:
 *   keeps every token's row base pointer in wave-uniform SGPRs (`global_load_{ushort,sbyte} v, v_off, s_base`)
 *   and accumulates in exact ascending token order (`0-ULP`).
 */
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "kernels/qwen4exp/QwenSparseGPU.cuh"
#include <cstdint>

namespace llaminar2::qwen4exp::rocm_sparse_detail
{

/** @brief Preserve global address space (`addrspace(1)`) while hoisting wave-uniform 64-bit base pointers into SGPRs. */
template <typename Ptr>
__device__ __forceinline__ const unsigned char __attribute__((address_space(1))) *
q81UniformGlobalPtrROCm(Ptr ptr) noexcept
{
    const std::uint64_t addr = reinterpret_cast<std::uint64_t>(ptr);
    const std::uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(addr & 0xffffffffull));
    const std::uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(addr >> 32));
    return reinterpret_cast<const unsigned char __attribute__((address_space(1))) *>(
        std::uint64_t(lo) | (std::uint64_t(hi) << 32));
}

/**
 * @brief Exact 0-ULP non-contracted FP32 64-dim PreRotary matching `detail::readKey` on ROCm.
 * @details Preserves `#pragma clang fp contract(off)` and exact `::__cosf`/`::__sinf`
 * (`CanonicalEngineTheta`) or `TablePlanes` loads.
 */
template <bool CanonicalTheta>
__device__ __forceinline__ void applyQ81Rotary64ExactROCm(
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
        const float angle = static_cast<float>(pos) * invFreq;
        c = ::__cosf(angle);
        s = ::__sinf(angle);
    }
    else
    {
        const std::size_t off = std::size_t(pos) * 32u + std::size_t(lane);
        c = keyCos[off];
        s = keySin[off];
    }
    {
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
        const float r0 = (k0 * c) + ((-k1) * s);
        const float r1 = (k1 * c) + (k0 * s);
        k0 = r0;
        k1 = r1;
    }
}

/**
 * @brief Strict 0-ULP 256-thread register-Q `Q8_1` kernel (`GroupHeads = 1` or `2`) for `M=1..8` & small shards.
 * @details Holds `GroupHeads` query heads permanently in `8 * GroupHeads` VGPRs (zero `sQ` LDS,
 * `42..51` VGPRs, `0B` spills on `gfx906`/`gfx1100`), runs 8 logical 32-lane subgroups in QK,
 * and uses SGPR-base 4-token coalesced PV with `ds_read_b128` aligned `sLogits`.
 */
template <bool TransformKeys, bool CanonicalTheta, int GroupHeads>
__global__ __launch_bounds__(256, 3)
void selectedAttentionQ81RegQSmallROCm(QwenSparseAttention p)
{
    static_assert(GroupHeads == 1 || GroupHeads == 2, "Small-group ROCm Q8_1 supports GroupHeads 1 or 2");
    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int tid = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int aligned_global_start = (p.query_head_start / GroupHeads) * GroupHeads;
    const int g0 = __builtin_amdgcn_readfirstlane(aligned_global_start + int(blockIdx.y) * GroupHeads);
    const int g1 = g0 + GroupHeads;
    const int kv_head = __builtin_amdgcn_readfirstlane(g0 / 12 - p.kv_head_start);
    const int head_begin = __builtin_amdgcn_readfirstlane(max(0, g0 - p.query_head_start));
    const int head_end = __builtin_amdgcn_readfirstlane(min(p.query_heads, g1 - p.query_head_start));
    const int group_heads = __builtin_amdgcn_readfirstlane(head_end - head_begin);
    if (group_heads <= 0) return;

    const int total_count = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
    require(total_count > 0 && total_count <= QwenSparseSelected);
    const int part = __builtin_amdgcn_readfirstlane(int(blockIdx.z));
    const int begin = part * QwenSparsePartitionTokens;
    const int count = __builtin_amdgcn_readfirstlane(max(0, min(QwenSparsePartitionTokens, total_count - begin)));
    if (count == 0)
    {
        if (tid < group_heads)
        {
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + tid)) * QwenSparsePartitions + part];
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
    origin = __builtin_amdgcn_readfirstlane(origin);
    capacity = __builtin_amdgcn_readfirstlane(capacity);
    if constexpr (TransformKeys && !CanonicalTheta)
        require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    if (!all_visible || blockIdx.y == 0)
    {
        for (int i = tid; i < count; i += 256)
        {
            const int token = selected[i];
            require(all_visible
                ? (token == begin + i)
                : (token >= 0 && token < r.prefix_tokens + row + 1 &&
                   (begin + i == 0 || token > selected[i - 1])));
        }
    }

    const int subgroup = tid >> 5;
    const int lane = tid & 31;
    __shared__ __align__(16) float sLogits[GroupHeads][260];

    const auto *kBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.keys.data) +
        std::size_t(kv_head) * p.kv.keys.head_stride_bytes);
    const std::size_t kStride = p.kv.keys.token_stride_bytes;
    const float invFreq = (TransformKeys && CanonicalTheta)
        ? ::expf(p.kv.key_negative_log_theta * (static_cast<float>(2 * lane) / 64.0f))
        : 0.0f;

    {
        float qReg[GroupHeads][8];
#pragma unroll
        for (int h = 0; h < GroupHeads; ++h)
        {
            if (h < group_heads)
            {
                const float *qp = p.query + (std::size_t(row) * p.query_heads + (head_begin + h)) * 256;
#pragma unroll
                for (int step = 0; step < 8; ++step) qReg[h][step] = qp[lane + step * 32];
                if (p.kv.keys.q81_hadamard_basis != kv_hadamard::KVHadamardBasis::None)
                {
                    kv_hadamard::applyForwardHadamardWarpRegs<8>(
                        qReg[h], lane, p.kv.keys.q81_hadamard_basis, p.kv.keys.q81_hadamard_rotary_dim);
                }
            }
            else
            {
#pragma unroll
                for (int step = 0; step < 8; ++step) qReg[h][step] = 0.0f;
            }
        }

        for (int index = subgroup; index < count; index += 8)
        {
            const int logical = all_visible ? (begin + index) : selected[index];
            const int physical = detail::physicalRow(logical, origin, capacity);
            const auto *tokBlocks = reinterpret_cast<const Q8_1Block __attribute__((address_space(1))) *>(kBase + std::size_t(physical) * kStride);
            std::uint16_t ds[8];
            std::int8_t qs[8];
#pragma unroll
            for (int step = 0; step < 8; ++step)
            {
                ds[step] = tokBlocks[step].d;
                qs[step] = tokBlocks[step].qs[lane];
            }
            float key[8];
#pragma unroll
            for (int step = 0; step < 8; ++step)
                key[step] = __half2float(__ushort_as_half(ds[step])) * static_cast<float>(qs[step]);
            if constexpr (TransformKeys)
            {
                applyQ81Rotary64ExactROCm<CanonicalTheta>(
                    key[0], key[1], r.position_origin + logical, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
            }
#pragma unroll
            for (int h = 0; h < GroupHeads; ++h)
            {
                if (h < group_heads)
                {
                    float score = 0.0f;
#pragma unroll
                    for (int step = 0; step < 8; ++step) score = fmaf(qReg[h][step], key[step], score);
                    score = reduce32ExactLane0(score);
                    if (lane == 0) sLogits[h][index] = score * 0.0625f;
                }
            }
        }
    }
    __syncthreads();

    for (int h = subgroup; h < group_heads; h += 8)
    {
        float m = -INFINITY;
        for (int index = lane; index < count; index += 32) m = fmaxf(m, sLogits[h][index]);
#pragma unroll
        for (int dist = 16; dist > 0; dist >>= 1) m = fmaxf(m, shuffleDown(m, dist));
        const float maximum = __shfl(m, 0, 32);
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
        sum = reduce32ExactLane0(sum);
        if (lane == 0)
        {
            require(isfinite(sum) && sum > 0.0f);
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + h)) * QwenSparsePartitions + part];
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

    const auto *vBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.values.data) +
        std::size_t(kv_head) * p.kv.values.head_stride_bytes);
    const std::size_t vStride = p.kv.values.token_stride_bytes;
    const std::uint32_t dOff = static_cast<std::uint32_t>(subgroup * sizeof(Q8_1Block));
    const std::uint32_t qOff = dOff + 4u + static_cast<std::uint32_t>(lane);

    float acc[GroupHeads]{};
    int index = 0;
    const int count4 = count & ~3;
    for (; index < count4; index += 4)
    {
        std::uint16_t ds[4];
        std::int8_t qs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int lk = __builtin_amdgcn_readfirstlane(all_visible ? (begin + index + k) : selected[index + k]);
            const int ph = __builtin_amdgcn_readfirstlane(detail::physicalRow(lk, origin, capacity));
            const auto *vRow = q81UniformGlobalPtrROCm(vBase + std::size_t(ph) * vStride);
            ds[k] = *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(vRow + dOff);
            qs[k] = *reinterpret_cast<const std::int8_t __attribute__((address_space(1))) *>(vRow + qOff);
        }
        float vs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) vs[k] = __half2float(__ushort_as_half(ds[k])) * static_cast<float>(qs[k]);
#pragma unroll
        for (int h = 0; h < GroupHeads; ++h)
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
    for (; index < count; ++index)
    {
        const int lk = __builtin_amdgcn_readfirstlane(all_visible ? (begin + index) : selected[index]);
        const int ph = __builtin_amdgcn_readfirstlane(detail::physicalRow(lk, origin, capacity));
        const auto *vRow = q81UniformGlobalPtrROCm(vBase + std::size_t(ph) * vStride);
        const float v0 = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(vRow + dOff))) *
                         static_cast<float>(*reinterpret_cast<const std::int8_t __attribute__((address_space(1))) *>(vRow + qOff));
#pragma unroll
        for (int h = 0; h < GroupHeads; ++h)
            acc[h] = fmaf(sLogits[h][index], v0, acc[h]);
    }
    auto *partialBase = p.gpu_partials + (std::size_t(row) * p.query_heads + head_begin) * QwenSparsePartitions + part;
#pragma unroll
    for (int h = 0; h < GroupHeads; ++h)
    {
        if (h < group_heads)
            partialBase[std::size_t(h) * QwenSparsePartitions].weighted[tid] = acc[h];
    }
}

/**
 * @brief Strict 0-ULP 256-thread zero-barrier 2-token `sQ4` (`ds_read_b128`) + SGPR-base PV `Q8_1` kernel (`G=6` or `G=12`).
 * @details Achieves `57` VGPRs (`gfx906`) / `76..80` VGPRs (`gfx1100`), `0B` spills on both architectures.
 * Grid is `dim3(row_capacity, headGroups, 8)` × `256` threads (`4` wave64s = `8` logical 32-lane subgroups).
 */
template <bool TransformKeys, bool CanonicalTheta, int GroupHeads>
__global__ __launch_bounds__(256, 2)
void selectedAttentionQ81SQ4_256T_ROCm(QwenSparseAttention p)
{
    static_assert(GroupHeads == 6 || GroupHeads == 12, "GroupHeads must divide 12");
    constexpr int NumH4 = (GroupHeads + 3) / 4; // G6: 2, G12: 3

    const auto r = replay(p.replay, p.row_capacity, p.token_capacity);
    const int row = __builtin_amdgcn_readfirstlane(int(blockIdx.x));
    const int tid = int(threadIdx.x);
    if (row >= r.live_rows) return;

    const int aligned_global_start = (p.query_head_start / GroupHeads) * GroupHeads;
    const int g0 = __builtin_amdgcn_readfirstlane(aligned_global_start + int(blockIdx.y) * GroupHeads);
    const int g1 = g0 + GroupHeads;
    const int kv_head = __builtin_amdgcn_readfirstlane(g0 / 12 - p.kv_head_start);
    const int head_begin = __builtin_amdgcn_readfirstlane(max(0, g0 - p.query_head_start));
    const int head_end = __builtin_amdgcn_readfirstlane(min(p.query_heads, g1 - p.query_head_start));
    const int group_heads = __builtin_amdgcn_readfirstlane(head_end - head_begin);
    if (group_heads <= 0) return;

    const int total_count = __builtin_amdgcn_readfirstlane(p.selected_count[row]);
    require(total_count > 0 && total_count <= QwenSparseSelected);
    const int part = __builtin_amdgcn_readfirstlane(int(blockIdx.z));
    const int begin = part * QwenSparsePartitionTokens;
    const int count = __builtin_amdgcn_readfirstlane(max(0, min(QwenSparsePartitionTokens, total_count - begin)));
    if (count == 0)
    {
        if (tid < group_heads)
        {
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + tid)) * QwenSparsePartitions + part];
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
    origin = __builtin_amdgcn_readfirstlane(origin);
    capacity = __builtin_amdgcn_readfirstlane(capacity);
    if constexpr (TransformKeys && !CanonicalTheta)
        require(static_cast<long long>(r.position_origin) + r.prefix_tokens + row < p.kv.key_position_capacity);

    if (!all_visible || blockIdx.y == 0)
    {
        for (int i = tid; i < count; i += 256)
        {
            const int token = selected[i];
            require(all_visible
                ? (token == begin + i)
                : (token >= 0 && token < r.prefix_tokens + row + 1 &&
                   (begin + i == 0 || token > selected[i - 1])));
        }
    }

    __shared__ __align__(16) float4 sQ4[NumH4][8][32];
    __shared__ __align__(16) float sLogits[GroupHeads][260];

    const int subgroup = tid >> 5;
    const int lane = tid & 31;

    const float *qRow = p.query + (std::size_t(row) * p.query_heads + head_begin) * 256 + tid;
    const auto q81_k_basis = p.kv.keys.q81_hadamard_basis;
    const int q81_k_rotary = p.kv.keys.q81_hadamard_rotary_dim;
#pragma unroll 1
    for (int h4 = 0; h4 < NumH4; ++h4)
    {
        const int hb = h4 * 4;
        float q0 = (hb + 0 < group_heads) ? qRow[std::size_t(hb + 0) * 256] : 0.0f;
        float q1 = (hb + 1 < group_heads) ? qRow[std::size_t(hb + 1) * 256] : 0.0f;
        float q2 = (hb + 2 < group_heads) ? qRow[std::size_t(hb + 2) * 256] : 0.0f;
        float q3 = (hb + 3 < group_heads) ? qRow[std::size_t(hb + 3) * 256] : 0.0f;
        if (q81_k_basis != kv_hadamard::KVHadamardBasis::None)
        {
            if (hb + 0 < group_heads) q0 = kv_hadamard::applyForwardHadamardBlockCoop(q0, sLogits[0], tid, 256, q81_k_basis, q81_k_rotary);
            if (hb + 1 < group_heads) q1 = kv_hadamard::applyForwardHadamardBlockCoop(q1, sLogits[0], tid, 256, q81_k_basis, q81_k_rotary);
            if (hb + 2 < group_heads) q2 = kv_hadamard::applyForwardHadamardBlockCoop(q2, sLogits[0], tid, 256, q81_k_basis, q81_k_rotary);
            if (hb + 3 < group_heads) q3 = kv_hadamard::applyForwardHadamardBlockCoop(q3, sLogits[0], tid, 256, q81_k_basis, q81_k_rotary);
        }
        sQ4[h4][subgroup][lane] = make_float4(q0, q1, q2, q3);
    }
    __syncthreads();

    const auto *kBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.keys.data) +
        std::size_t(kv_head) * p.kv.keys.head_stride_bytes);
    const std::size_t kStride = p.kv.keys.token_stride_bytes;
    const float invFreq = (TransformKeys && CanonicalTheta)
        ? ::expf(p.kv.key_negative_log_theta * (static_cast<float>(2 * lane) / 64.0f))
        : 0.0f;

    int idx = subgroup;
    for (; idx + 8 < count; idx += 16)
    {
        const int lA = all_visible ? (begin + idx) : selected[idx];
        const int lB = all_visible ? (begin + idx + 8) : selected[idx + 8];
        const auto *tbA = reinterpret_cast<const Q8_1Block __attribute__((address_space(1))) *>(
            kBase + std::size_t(detail::physicalRow(lA, origin, capacity)) * kStride);
        const auto *tbB = reinterpret_cast<const Q8_1Block __attribute__((address_space(1))) *>(
            kBase + std::size_t(detail::physicalRow(lB, origin, capacity)) * kStride);
        std::uint16_t dA[8], dB[8];
        std::int8_t qA[8], qB[8];
#pragma unroll
        for (int step = 0; step < 8; ++step)
        {
            dA[step] = tbA[step].d; qA[step] = tbA[step].qs[lane];
            dB[step] = tbB[step].d; qB[step] = tbB[step].qs[lane];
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
            applyQ81Rotary64ExactROCm<CanonicalTheta>(
                kA[0], kA[1], r.position_origin + lA, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
            applyQ81Rotary64ExactROCm<CanonicalTheta>(
                kB[0], kB[1], r.position_origin + lB, lane, invFreq, p.kv.key_cosine, p.kv.key_sine);
        }
#pragma unroll 1
        for (int h4 = 0; h4 < NumH4; ++h4)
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
            s0A = reduce32ExactLane0(s0A); s1A = reduce32ExactLane0(s1A);
            s2A = reduce32ExactLane0(s2A); s3A = reduce32ExactLane0(s3A);
            s0B = reduce32ExactLane0(s0B); s1B = reduce32ExactLane0(s1B);
            s2B = reduce32ExactLane0(s2B); s3B = reduce32ExactLane0(s3B);
            if (lane == 0)
            {
                const int hb = h4 * 4;
                if (hb + 0 < group_heads) { sLogits[hb + 0][idx] = s0A * 0.0625f; sLogits[hb + 0][idx + 8] = s0B * 0.0625f; }
                if (hb + 1 < group_heads) { sLogits[hb + 1][idx] = s1A * 0.0625f; sLogits[hb + 1][idx + 8] = s1B * 0.0625f; }
                if (hb + 2 < group_heads) { sLogits[hb + 2][idx] = s2A * 0.0625f; sLogits[hb + 2][idx + 8] = s2B * 0.0625f; }
                if (hb + 3 < group_heads) { sLogits[hb + 3][idx] = s3A * 0.0625f; sLogits[hb + 3][idx + 8] = s3B * 0.0625f; }
            }
        }
    }
    if (idx < count)
    {
        const int lA = all_visible ? (begin + idx) : selected[idx];
        const auto *tbA = reinterpret_cast<const Q8_1Block __attribute__((address_space(1))) *>(
            kBase + std::size_t(detail::physicalRow(lA, origin, capacity)) * kStride);
        std::uint16_t dA[8];
        std::int8_t qA[8];
#pragma unroll
        for (int step = 0; step < 8; ++step)
        {
            dA[step] = tbA[step].d;
            qA[step] = tbA[step].qs[lane];
        }
        float kA[8];
#pragma unroll
        for (int step = 0; step < 8; ++step)
            kA[step] = __half2float(__ushort_as_half(dA[step])) * static_cast<float>(qA[step]);
        if constexpr (TransformKeys)
        {
            applyQ81Rotary64ExactROCm<CanonicalTheta>(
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
                s0 = fmaf(qv.x, va, s0); s1 = fmaf(qv.y, va, s1);
                s2 = fmaf(qv.z, va, s2); s3 = fmaf(qv.w, va, s3);
            }
            s0 = reduce32ExactLane0(s0); s1 = reduce32ExactLane0(s1);
            s2 = reduce32ExactLane0(s2); s3 = reduce32ExactLane0(s3);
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
        for (int dist = 16; dist > 0; dist >>= 1) m = fmaxf(m, shuffleDown(m, dist));
        const float maximum = __shfl(m, 0, 32);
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
        sum = reduce32ExactLane0(sum);
        if (lane == 0)
        {
            require(isfinite(sum) && sum > 0.0f);
            auto &partial = p.gpu_partials[(std::size_t(row) * p.query_heads + (head_begin + h)) * QwenSparsePartitions + part];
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

    const auto *vBase = q81UniformGlobalPtrROCm(
        static_cast<const unsigned char *>(p.kv.values.data) +
        std::size_t(kv_head) * p.kv.values.head_stride_bytes);
    const std::size_t vStride = p.kv.values.token_stride_bytes;
    const std::uint32_t dOff = static_cast<std::uint32_t>(subgroup * sizeof(Q8_1Block));
    const std::uint32_t qOff = dOff + 4u + static_cast<std::uint32_t>(lane);

    float acc[GroupHeads]{};
    int index = 0;
    const int count4 = count & ~3;
    for (; index < count4; index += 4)
    {
        std::uint16_t ds[4];
        std::int8_t qs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int lk = __builtin_amdgcn_readfirstlane(all_visible ? (begin + index + k) : selected[index + k]);
            const int ph = __builtin_amdgcn_readfirstlane(detail::physicalRow(lk, origin, capacity));
            const auto *vRow = q81UniformGlobalPtrROCm(vBase + std::size_t(ph) * vStride);
            ds[k] = *reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(vRow + dOff);
            qs[k] = *reinterpret_cast<const std::int8_t __attribute__((address_space(1))) *>(vRow + qOff);
        }
        float vs[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) vs[k] = __half2float(__ushort_as_half(ds[k])) * static_cast<float>(qs[k]);
#pragma unroll
        for (int h = 0; h < GroupHeads; ++h)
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
    for (; index < count; ++index)
    {
        const int lk = __builtin_amdgcn_readfirstlane(all_visible ? (begin + index) : selected[index]);
        const int ph = __builtin_amdgcn_readfirstlane(detail::physicalRow(lk, origin, capacity));
        const auto *vRow = q81UniformGlobalPtrROCm(vBase + std::size_t(ph) * vStride);
        const float v0 = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t __attribute__((address_space(1))) *>(vRow + dOff))) *
                         static_cast<float>(*reinterpret_cast<const std::int8_t __attribute__((address_space(1))) *>(vRow + qOff));
#pragma unroll
        for (int h = 0; h < GroupHeads; ++h)
            acc[h] = fmaf(sLogits[h][index], v0, acc[h]);
    }
    auto *partialBase = p.gpu_partials + (std::size_t(row) * p.query_heads + head_begin) * QwenSparsePartitions + part;
#pragma unroll
    for (int h = 0; h < GroupHeads; ++h)
    {
        if (h < group_heads)
            partialBase[std::size_t(h) * QwenSparsePartitions].weighted[tid] = acc[h];
    }
}

} // namespace llaminar2::qwen4exp::rocm_sparse_detail
