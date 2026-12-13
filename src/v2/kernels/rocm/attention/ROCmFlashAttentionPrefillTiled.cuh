/**
 * @file ROCmFlashAttentionPrefillTiled.cuh
 * @brief Vectorized KV staging and wave64 register-tiled ROCm FA2 prefill helpers.
 *
 * Keeps `ROCmFlashAttentionKernels.hip` well below the 7,000-line translation-unit
 * ceiling while providing:
 *   1. Vectorized 128-bit/256-bit cooperative KV tile loaders for all four native
 *      cache encodings (`FP32`, `FP16`, `BF16`, `Q8_1`) across `HD={64, 128, 256}`
 *      with exact `0-ULP` conversion equivalence to scalar `load_fa2_kv_element_as_half`.
 *   2. Wave64 register-tiled `64×32` (`HD=128`) and `64×64` (`HD=64`) prefill bodies
 *      using double-buffered `s_K`/`s_V` inside the policy-admitted dynamic LDS,
 *      zero-bank-conflict `4×2` / `4×4` `v_dot2_f32_f16` `QK`, 16-lane warp-shuffle
 *      softmax (eliminating redundant `v_exp_f32`), and `16×2` / `16×1` `v_readlane_b32`
 *      exact-FP32 `P @ V` with canonical 256-key partition merge (`0-ULP` `direct ==
 *      context_parallel == linear == ring`, `0B` spills on `gfx906`/`gfx1100`).
 */

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include "../../../tensors/BlockStructures.h"
#include "ROCmFlashAttentionLaunchPolicy.h"

namespace llaminar2::rocm::fa2_prefill_detail
{
    using Half2F16 = _Float16 __attribute__((ext_vector_type(2)));
    using U32x8 = unsigned int __attribute__((ext_vector_type(8), aligned(16)));
    using U32x4 = unsigned int __attribute__((ext_vector_type(4), aligned(16)));
    using U32x2 = unsigned int __attribute__((ext_vector_type(2), aligned(8)));
    using UnalignedU32x8 = unsigned int __attribute__((ext_vector_type(8), aligned(4)));
    using UnalignedU32x4 = unsigned int __attribute__((ext_vector_type(4), aligned(4)));
    using UnalignedFloat4 = float __attribute__((ext_vector_type(4), aligned(4)));
    using LocalU32x8 = U32x8 __attribute__((address_space(3)));
    using LocalU32x4 = U32x4 __attribute__((address_space(3)));
    using LocalU32x2 = U32x2 __attribute__((address_space(3)));
    using LocalU32 = unsigned int __attribute__((address_space(3)));
    using LocalU16 = unsigned short __attribute__((address_space(3)));

    __device__ __forceinline__ float readlaneF32(float v, int src_lane)
    {
        return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), src_lane));
    }

    __device__ __forceinline__ unsigned int readlaneU32(unsigned int v, int src_lane)
    {
        return static_cast<unsigned int>(__builtin_amdgcn_readlane(static_cast<int>(v), src_lane));
    }

    __device__ __forceinline__ unsigned int packHalfPairFromFloats(float a, float b)
    {
        const __half2 h2 = __halves2half2(__float2half(a), __float2half(b));
        return __builtin_bit_cast(unsigned int, h2);
    }

    __device__ __forceinline__ unsigned int packHalfPairFromFloat2RN(float a, float b)
    {
        const __half2 h2 = __float22half2_rn(make_float2(a, b));
        return __builtin_bit_cast(unsigned int, h2);
    }

    __device__ __forceinline__ unsigned physicalKVRow(
        int logical_row, int ring_origin, int ring_capacity)
    {
        if (ring_capacity <= 0)
            return static_cast<unsigned>(logical_row);
        const unsigned row = static_cast<unsigned>(ring_origin) +
                             static_cast<unsigned>(logical_row);
        const unsigned capacity = static_cast<unsigned>(ring_capacity);
        return row >= capacity ? row - capacity : row;
    }

    /**
     * @brief Vectorized cooperative loader for one native K or V plane into LDS.
     *
     * Supports all four native KV formats (`FP32=0`, `FP16=1`, `BF16=2`, `Q8_1=3`)
     * across `HD = 64, 128, 256` with exact `0-ULP` element-conversion equivalence
     * to scalar `load_fa2_kv_element_as_half` / `load_fa2_kv_pair_as_half2`.
     *
     * @tparam KV_KIND 0=FP32, 1=FP16, 2=BF16, 3=Q8_1 (matches anonymous KVTypeTag).
     * @tparam HD Compiled head dimension (64, 128, or 256).
     * @tparam SWIZZLE True to apply 8-half XOR bank-conflict swizzle `(col ^ ((row & 7) << 3))`.
     */
    template <int KV_KIND, int HD, bool SWIZZLE>
    __device__ __forceinline__ void loadFA2KVPlaneVectorized(
        const void *__restrict__ source,
        __half *__restrict__ destination,
        size_t request_offset,
        int first_row,
        int live_rows,
        int n_kv_heads,
        int kv_head,
        int lds_stride,
        int ring_origin,
        int ring_capacity,
        int tid)
    {
        static_assert(HD == 64 || HD == 128 || HD == 256,
                      "Vectorized FA2 KV plane loader requires HD in {64, 128, 256}");
        constexpr int threads = llaminar2::rocm::fa2_policy::kROCmFA2ThreadsPerBlock;

        if constexpr (KV_KIND == 1) // FP16
        {
            if constexpr (SWIZZLE)
            {
                constexpr int chunks_per_row = HD / 8;
                const int total_chunks = live_rows * chunks_per_row;
                for (int idx = tid; idx < total_chunks; idx += threads)
                {
                    const int row = idx / chunks_per_row;
                    const int col = (idx % chunks_per_row) * 8;
                    const unsigned physical = physicalKVRow(first_row + row, ring_origin, ring_capacity);
                    const size_t element = request_offset +
                        (static_cast<size_t>(physical) * n_kv_heads + kv_head) * HD + col;
                    const U32x4 out = *reinterpret_cast<const U32x4 *>(
                        static_cast<const __half *>(source) + element);
                    *(LocalU32x4 *)(destination + row * lds_stride + (col ^ ((row & 7) << 3))) = out;
                }
            }
            else
            {
                constexpr int chunks_per_row = HD / 16;
                const int total_chunks = live_rows * chunks_per_row;
                for (int idx = tid; idx < total_chunks; idx += threads)
                {
                    const int row = idx / chunks_per_row;
                    const int col = (idx % chunks_per_row) * 16;
                    const unsigned physical = physicalKVRow(first_row + row, ring_origin, ring_capacity);
                    const size_t element = request_offset +
                        (static_cast<size_t>(physical) * n_kv_heads + kv_head) * HD + col;
                    const U32x8 out = *reinterpret_cast<const U32x8 *>(
                        static_cast<const __half *>(source) + element);
                    *(LocalU32x8 *)(destination + row * lds_stride + col) = out;
                }
            }
        }
        else if constexpr (KV_KIND == 3) // Q8_1
        {
            constexpr int blocks_per_row = HD / 32;
            constexpr int half_blocks_per_row = HD / 16;
            const auto *blocks = static_cast<const llaminar2::Q8_1Block *>(source);
            const size_t request_block_offset = request_offset >> 5;
            const int total_hb = live_rows * half_blocks_per_row;
            for (int idx = tid; idx < total_hb; idx += threads)
            {
                const int row = idx / half_blocks_per_row;
                const int hb = idx % half_blocks_per_row;
                const int bi = hb >> 1;
                const int hsel = hb & 1;
                const unsigned physical = physicalKVRow(first_row + row, ring_origin, ring_capacity);
                const size_t blk_idx = request_block_offset +
                    (static_cast<size_t>(physical) * n_kv_heads + kv_head) * blocks_per_row + bi;
                const llaminar2::Q8_1Block &blk = blocks[blk_idx];
                const float scale = __half2float(*reinterpret_cast<const __half *>(&blk.d));
                const UnalignedU32x4 qw = *reinterpret_cast<const UnalignedU32x4 *>(blk.qs + hsel * 16);
                auto unpack4 = [&](unsigned int w) -> uint2 {
                    return make_uint2(
                        packHalfPairFromFloats(
                            scale * static_cast<float>(static_cast<int8_t>(w & 0xFFu)),
                            scale * static_cast<float>(static_cast<int8_t>((w >> 8) & 0xFFu))),
                        packHalfPairFromFloats(
                            scale * static_cast<float>(static_cast<int8_t>((w >> 16) & 0xFFu)),
                            scale * static_cast<float>(static_cast<int8_t>((w >> 24) & 0xFFu))));
                };
                const uint2 p01 = unpack4(static_cast<unsigned int>(qw[0]));
                const uint2 p23 = unpack4(static_cast<unsigned int>(qw[1]));
                const uint2 p45 = unpack4(static_cast<unsigned int>(qw[2]));
                const uint2 p67 = unpack4(static_cast<unsigned int>(qw[3]));
                const U32x4 out0{p01.x, p01.y, p23.x, p23.y};
                const U32x4 out1{p45.x, p45.y, p67.x, p67.y};
                const int col = hb * 16;
                if constexpr (SWIZZLE)
                {
                    *(LocalU32x4 *)(destination + row * lds_stride + (col ^ ((row & 7) << 3))) = out0;
                    *(LocalU32x4 *)(destination + row * lds_stride + ((col + 8) ^ ((row & 7) << 3))) = out1;
                }
                else
                {
                    *(LocalU32x4 *)(destination + row * lds_stride + col) = out0;
                    *(LocalU32x4 *)(destination + row * lds_stride + col + 8) = out1;
                }
            }
        }
        else if constexpr (KV_KIND == 2) // BF16
        {
            constexpr int chunks_per_row = HD / 8;
            const int total_chunks = live_rows * chunks_per_row;
            for (int idx = tid; idx < total_chunks; idx += threads)
            {
                const int row = idx / chunks_per_row;
                const int col = (idx % chunks_per_row) * 8;
                const unsigned physical = physicalKVRow(first_row + row, ring_origin, ring_capacity);
                const size_t element = request_offset +
                    (static_cast<size_t>(physical) * n_kv_heads + kv_head) * HD + col;
                const U32x4 bw = *reinterpret_cast<const U32x4 *>(
                    static_cast<const hip_bfloat16 *>(source) + element);
                auto bf2h2 = [](unsigned int w) -> unsigned int {
                    const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
                    const uint16_t hi = static_cast<uint16_t>(w >> 16);
                    const float f0 = static_cast<float>(__builtin_bit_cast(hip_bfloat16, lo));
                    const float f1 = static_cast<float>(__builtin_bit_cast(hip_bfloat16, hi));
                    return packHalfPairFromFloats(f0, f1);
                };
                const U32x4 out{
                    bf2h2(static_cast<unsigned int>(bw[0])),
                    bf2h2(static_cast<unsigned int>(bw[1])),
                    bf2h2(static_cast<unsigned int>(bw[2])),
                    bf2h2(static_cast<unsigned int>(bw[3]))};
                const int dst_col = SWIZZLE ? (col ^ ((row & 7) << 3)) : col;
                *(LocalU32x4 *)(destination + row * lds_stride + dst_col) = out;
            }
        }
        else // FP32 (KV_KIND == 0)
        {
            constexpr int chunks_per_row = HD / 8;
            const int total_chunks = live_rows * chunks_per_row;
            for (int idx = tid; idx < total_chunks; idx += threads)
            {
                const int row = idx / chunks_per_row;
                const int col = (idx % chunks_per_row) * 8;
                const unsigned physical = physicalKVRow(first_row + row, ring_origin, ring_capacity);
                const size_t element = request_offset +
                    (static_cast<size_t>(physical) * n_kv_heads + kv_head) * HD + col;
                const float *fp = static_cast<const float *>(source) + element;
                const float4 a = *reinterpret_cast<const float4 *>(fp);
                const float4 b = *reinterpret_cast<const float4 *>(fp + 4);
                const U32x4 out{
                    packHalfPairFromFloat2RN(a.x, a.y),
                    packHalfPairFromFloat2RN(a.z, a.w),
                    packHalfPairFromFloat2RN(b.x, b.y),
                    packHalfPairFromFloat2RN(b.z, b.w)};
                const int dst_col = SWIZZLE ? (col ^ ((row & 7) << 3)) : col;
                *(LocalU32x4 *)(destination + row * lds_stride + dst_col) = out;
            }
        }
    }

    __device__ __forceinline__ float fastExpPrefill(float x)
    {
        constexpr float kLog2E = 1.4426950408889634074f;
        return exp2f(x * kLog2E);
    }

    __device__ __forceinline__ float mergeScaledTermsPrefill(
        float previous, float previous_scale, float partition, float partition_scale)
    {
        const float scaled_previous = previous * previous_scale;
        return fmaf(partition, partition_scale, scaled_previous);
    }

    /**
     * @brief Wave64 register-tiled double-buffered prefill body for `HD=128 (64×32)` and `HD=64 (64×64)`.
     *
     * Operates directly inside the policy-admitted dynamic `smem` (`60,672 B` for `HD=128`,
     * `62,720 B` for `HD=64`) using `s_Q[64][HD]` (XOR-swizzled) + 2-stage double-buffered
     * `s_K[2][TILE_KV][HD]` (XOR-swizzled) and `s_V[2][TILE_KV][HD]` (linear) = `49,664 B` / `41,472 B`,
     * requiring only ONE `__syncthreads()` per KV tile while keeping zero bank conflicts in QK,
     * zero LDS score matrix traffic, 4× fewer `v_exp_f32` via 16-lane warp-shuffle softmax,
     * and `16×2` / `16×1` `v_readlane_b32` exact-FP32 `P @ V`.
     *
     * Both `WRITE_CONTEXT_PARTIAL == false` (direct) and `WRITE_CONTEXT_PARTIAL == true`
     * (context-parallel) execute the exact same 256-key canonical partition arithmetic and
     * `mergeScaledTermsPrefill`, guaranteeing `0-ULP` bitwise identity (`direct == context_parallel
     * == linear == ring`).
     */
    template <int KV_KIND, int HD, int TILE_Q, int TILE_KV, bool WRITE_CONTEXT_PARTIAL>
    __device__ __forceinline__ void fa2Wave64NarrowHeadBody(
        char *__restrict__ smem,
        const float *__restrict__ Q,
        const void *__restrict__ K,
        const void *__restrict__ V,
        float *__restrict__ O,
        int batch_idx,
        int seq_len,
        int kv_len_runtime,
        int kv_stride,
        int n_heads,
        int n_kv_heads,
        int kv_head_idx,
        int head_idx,
        int q_block_start,
        int q_tile_rows,
        float softmax_scale,
        bool causal,
        int window_size,
        int position_offset_runtime,
        const float *__restrict__ mask,
        int mask_stride,
        int ring_row_origin,
        int ring_row_capacity,
        float *__restrict__ O_partial,
        float *__restrict__ m_partial,
        float *__restrict__ l_partial,
        int max_context_partitions,
        int first_context_partition,
        int live_context_partitions,
        int context_partition_stride,
        int tid,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        int rotary_dim = 0)
    {
        static_assert((HD == 128 && TILE_Q == 64 && TILE_KV == 32) ||
                      (HD == 64 && TILE_Q == 64 && TILE_KV == 64));
        constexpr int kCanonicalPartitionKeys =
            llaminar2::rocm::fa2_policy::kROCmFA2CanonicalContextPartitionKeys;
        constexpr int kThreads = llaminar2::rocm::fa2_policy::kROCmFA2ThreadsPerBlock;
        constexpr int kKStrides = TILE_KV / 16; // 2 for HD=128 (TILE_KV=32), 4 for HD=64 (TILE_KV=64)
        constexpr int kDimsPerLane = HD / 64;   // 2 for HD=128, 1 for HD=64

        // Dynamic LDS partition (48 KB for HD=128 <= 60,672 B; 40 KB for HD=64 <= 62,720 B):
        __half *s_Q = reinterpret_cast<__half *>(smem);
        __half *s_K0 = s_Q + TILE_Q * HD;
        __half *s_V0 = s_K0 + TILE_KV * HD;
        __half *s_K1 = s_V0 + TILE_KV * HD;
        __half *s_V1 = s_K1 + TILE_KV * HD;
        // 512 B scratch tail (64 rows × 2 floats) keeps merged_m/merged_l out of inner-loop VGPRs!
        float *s_merged_m = reinterpret_cast<float *>(s_V1 + TILE_KV * HD);
        float *s_merged_l = s_merged_m + TILE_Q;

        const float *Q_batch = Q + static_cast<size_t>(batch_idx) * seq_len * n_heads * HD;
        const size_t request_element_offset =
            static_cast<size_t>(batch_idx) * static_cast<size_t>(kv_stride) *
            static_cast<size_t>(n_kv_heads) * static_cast<size_t>(HD);

        // Load Q [q_tile_rows, HD] FP32 -> FP16 into s_Q with 8-half XOR swizzle
        {
            constexpr int q_chunks_per_row = HD / 8;
            int q_copy_tid = tid;
            asm volatile("" : "+v"(q_copy_tid));
            if constexpr (!WRITE_CONTEXT_PARTIAL)
            {
                if (q_copy_tid < TILE_Q)
                {
                    s_merged_m[q_copy_tid] = -FLT_MAX;
                    s_merged_l[q_copy_tid] = 0.0f;
                }
            }
            if constexpr (KV_KIND == 3)
            {
                if (k_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
                {
                    float *had_smem = reinterpret_cast<float *>(s_K0);
                    for (int r = 0; r < q_tile_rows; ++r)
                    {
                        const float *qp = Q_batch +
                            (static_cast<size_t>(q_block_start + r) * n_heads + head_idx) * HD;
                        float val = (tid < HD) ? qp[tid] : 0.0f;
                        val = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            val, had_smem, tid, HD, k_basis, rotary_dim);
                        if (tid < HD)
                            s_Q[r * HD + (tid ^ ((r & 7) << 3))] = __float2half_rn(val);
                    }
                }
                else
                {
                    const int total_chunks = q_tile_rows * q_chunks_per_row;
                    for (int idx = q_copy_tid; idx < total_chunks; idx += kThreads)
                    {
                        const int r = idx / q_chunks_per_row;
                        const int c = (idx % q_chunks_per_row) * 8;
                        const float *qp = Q_batch +
                            (static_cast<size_t>(q_block_start + r) * n_heads + head_idx) * HD + c;
                        const UnalignedFloat4 a = *reinterpret_cast<const UnalignedFloat4 *>(qp);
                        const UnalignedFloat4 b = *reinterpret_cast<const UnalignedFloat4 *>(qp + 4);
                        const U32x4 pack{
                            packHalfPairFromFloat2RN(a[0], a[1]),
                            packHalfPairFromFloat2RN(a[2], a[3]),
                            packHalfPairFromFloat2RN(b[0], b[1]),
                            packHalfPairFromFloat2RN(b[2], b[3])};
                        *(LocalU32x4 *)(s_Q + r * HD + (c ^ ((r & 7) << 3))) = pack;
                    }
                }
            }
            else
            {
                const int total_chunks = q_tile_rows * q_chunks_per_row;
                for (int idx = q_copy_tid; idx < total_chunks; idx += kThreads)
                {
                    const int r = idx / q_chunks_per_row;
                    const int c = (idx % q_chunks_per_row) * 8;
                    const float *qp = Q_batch +
                        (static_cast<size_t>(q_block_start + r) * n_heads + head_idx) * HD + c;
                    const UnalignedFloat4 a = *reinterpret_cast<const UnalignedFloat4 *>(qp);
                    const UnalignedFloat4 b = *reinterpret_cast<const UnalignedFloat4 *>(qp + 4);
                    const U32x4 pack{
                        packHalfPairFromFloat2RN(a[0], a[1]),
                        packHalfPairFromFloat2RN(a[2], a[3]),
                        packHalfPairFromFloat2RN(b[0], b[1]),
                        packHalfPairFromFloat2RN(b[2], b[3])};
                    *(LocalU32x4 *)(s_Q + r * HD + (c ^ ((r & 7) << 3))) = pack;
                }
            }
        }
        __syncthreads();

        const int wave = tid >> 6;   // 0..3 -> owns 16 Q rows [wave*16 .. wave*16 + 15]
        const int lane = tid & 63;   // 0..63
        const int rb = lane >> 4;    // 0..3 -> 4 Q rows [wave*16 + rb*4 + 0..3]
        const int kl = lane & 15;    // 0..15 -> keys {kl + 16*ks}
        const int q0_row = wave * 16 + rb * 4;
        const int kx = (kl & 7) << 3;

        for (int context_partition = first_context_partition;
             context_partition < live_context_partitions;
             context_partition += context_partition_stride)
        {
            float O_acc[16][kDimsPerLane];
            #pragma unroll
            for (int r = 0; r < 16; ++r)
                #pragma unroll
                for (int d = 0; d < kDimsPerLane; ++d)
                    O_acc[r][d] = 0.0f;

            float m_i[4];
            float l_i[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                m_i[r] = -FLT_MAX;
                l_i[r] = 0.0f;
            }

            const int kv_partition_begin = WRITE_CONTEXT_PARTIAL
                ? context_partition * kCanonicalPartitionKeys : 0;
            const int kv_partition_end = WRITE_CONTEXT_PARTIAL
                ? min(kv_partition_begin + kCanonicalPartitionKeys, kv_len_runtime)
                : kv_len_runtime;
            const int partition_kv_len = max(0, kv_partition_end - kv_partition_begin);
            const int num_kv_tiles = (partition_kv_len + TILE_KV - 1) / TILE_KV;

            // Prologue: stage tile 0 K & V into stage 0
            if (num_kv_tiles > 0)
            {
                const int live0 = min(TILE_KV, kv_partition_end - kv_partition_begin);
                loadFA2KVPlaneVectorized<KV_KIND, HD, true>(
                    K, s_K0, request_element_offset, kv_partition_begin, live0,
                    n_kv_heads, kv_head_idx, HD, ring_row_origin, ring_row_capacity, tid);
                loadFA2KVPlaneVectorized<KV_KIND, HD, false>(
                    V, s_V0, request_element_offset, kv_partition_begin, live0,
                    n_kv_heads, kv_head_idx, HD, ring_row_origin, ring_row_capacity, tid);
            }
            __syncthreads();

            for (int kv_tile_iter = 0; kv_tile_iter < num_kv_tiles; ++kv_tile_iter)
            {
                const int kv_start = kv_partition_begin + kv_tile_iter * TILE_KV;
                const int kv_end = min(kv_start + TILE_KV, kv_partition_end);
                const int actual_kv_len = kv_end - kv_start;

                if (causal && kv_start > (q_block_start + TILE_Q - 1) + position_offset_runtime)
                    break;

                const int cur_stage = kv_tile_iter & 1;
                __half *K_cur = cur_stage ? s_K1 : s_K0;
                __half *V_cur = cur_stage ? s_V1 : s_V0;
                __half *K_nxt = cur_stage ? s_K0 : s_K1;
                __half *V_nxt = cur_stage ? s_V0 : s_V1;

                const int maximum_visible_key =
                    q_block_start + TILE_Q - 1 + position_offset_runtime;
                const bool next_tile_is_causally_empty = causal && kv_end > maximum_visible_key;
                if (kv_tile_iter + 1 < num_kv_tiles && !next_tile_is_causally_empty)
                {
                    const int next_start = kv_start + TILE_KV;
                    const int next_rows = min(TILE_KV, kv_partition_end - next_start);
                    loadFA2KVPlaneVectorized<KV_KIND, HD, true>(
                        K, K_nxt, request_element_offset, next_start, next_rows,
                        n_kv_heads, kv_head_idx, HD, ring_row_origin, ring_row_capacity, tid);
                    loadFA2KVPlaneVectorized<KV_KIND, HD, false>(
                        V, V_nxt, request_element_offset, next_start, next_rows,
                        n_kv_heads, kv_head_idx, HD, ring_row_origin, ring_row_capacity, tid);
                }

                // Phase 1: Register-tiled 4x{2,4} QK (hoist qv[4] & kv[kKStrides] once per d
                // with 2x unroll -> 2x-4x fewer ds_read_b128s and full LDS latency hiding!).
                float acc[4][kKStrides];
                #pragma unroll
                for (int r = 0; r < 4; ++r)
                    #pragma unroll
                    for (int ks = 0; ks < kKStrides; ++ks)
                        acc[r][ks] = 0.0f;

                #pragma unroll 2
                for (int d = 0; d < HD; d += 8)
                {
                    U32x4 qv[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const int qr = q0_row + r;
                        qv[r] = *(const LocalU32x4 *)(s_Q + qr * HD + (d ^ ((qr & 7) << 3)));
                    }
                    U32x4 kv[kKStrides];
                    #pragma unroll
                    for (int ks = 0; ks < kKStrides; ++ks)
                        kv[ks] = *(const LocalU32x4 *)(K_cur + (kl + ks * 16) * HD + (d ^ kx));
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        #pragma unroll
                        for (int ks = 0; ks < kKStrides; ++ks)
                        {
                            #pragma unroll
                            for (int u = 0; u < 4; ++u)
                            {
                                acc[r][ks] = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(Half2F16, static_cast<unsigned int>(qv[r][u])),
                                    __builtin_bit_cast(Half2F16, static_cast<unsigned int>(kv[ks][u])),
                                    acc[r][ks], false);
                            }
                        }
                    }
                }

                // Phase 2: 16-lane warp-shuffle online softmax; pack all contrib bits into ONE VGPR!
                float prob[4][kKStrides];
                float alpha_arr[4];
                unsigned int contrib_bits = 0U;
                const bool fast_unmasked =
                    (mask == nullptr) && (window_size <= 0) &&
                    (!causal || (kv_start + actual_kv_len - 1) <= (q_block_start + wave * 16 + position_offset_runtime)) &&
                    (wave * 16 + 15 < q_tile_rows) && (actual_kv_len == TILE_KV);

                #pragma unroll
                for (int r = 0; r < 4; ++r)
                {
                    const int local_row = q0_row + r;
                    const int global_q_row = q_block_start + local_row;
                    const int q_pos = global_q_row + position_offset_runtime;
                    const bool row_live = (local_row < q_tile_rows);

                    float sc[kKStrides];
                    float rmax = -FLT_MAX;
                    #pragma unroll
                    for (int ks = 0; ks < kKStrides; ++ks)
                    {
                        const int j = ks * 16 + kl;
                        if (fast_unmasked)
                        {
                            sc[ks] = acc[r][ks] * softmax_scale;
                            contrib_bits |= (1U << (r * kKStrides + ks));
                            rmax = fmaxf(rmax, sc[ks]);
                        }
                        else
                        {
                            float s = -FLT_MAX;
                            if (row_live && j < actual_kv_len)
                            {
                                s = acc[r][ks] * softmax_scale;
                                const int kv_pos = kv_start + j;
                                bool masked = causal && kv_pos > q_pos;
                                if (window_size > 0 &&
                                    (kv_pos < q_pos - window_size || kv_pos > q_pos + window_size))
                                    masked = true;
                                if (mask)
                                {
                                    const float mv = mask[
                                        (static_cast<size_t>(batch_idx) * seq_len + global_q_row) *
                                        mask_stride + kv_pos];
                                    if (mv <= -1.0e20f) masked = true;
                                    else s += mv;
                                }
                                if (masked) s = -FLT_MAX;
                                if (s > -FLT_MAX / 2)
                                    contrib_bits |= (1U << (r * kKStrides + ks));
                            }
                            sc[ks] = s;
                            rmax = fmaxf(rmax, s);
                        }
                    }

                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1)
                        rmax = fmaxf(rmax, __shfl_xor(rmax, sh, 16));
                    const float m_new = fmaxf(m_i[r], rmax);
                    const float scale_old = fastExpPrefill(m_i[r] - m_new);
                    float l_tile = 0.0f;
                    #pragma unroll
                    for (int ks = 0; ks < kKStrides; ++ks)
                    {
                        const bool ok = ((contrib_bits >> (r * kKStrides + ks)) & 1U) != 0U;
                        const float p = ok ? fastExpPrefill(sc[ks] - m_new) : 0.0f;
                        prob[r][ks] = p;
                        l_tile += p;
                    }
                    #pragma unroll
                    for (int sh = 8; sh > 0; sh >>= 1)
                        l_tile += __shfl_xor(l_tile, sh, 16);
                    l_i[r] = l_i[r] * scale_old + l_tile;
                    m_i[r] = m_new;
                    alpha_arr[r] = scale_old;
                }

                // Rescale all 16 Q rows of O_acc using 1-cycle SALU v_readlane_b32!
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                    {
                        const float a = readlaneF32(alpha_arr[r], g * 16);
                        #pragma unroll
                        for (int d = 0; d < kDimsPerLane; ++d)
                            O_acc[g * 4 + r][d] *= a;
                    }

                // Phase 3: Wave64 16×kDimsPerLane v_readlane_b32 exact-FP32 PV!
                if (fast_unmasked)
                {
                    #pragma unroll
                    for (int ks = 0; ks < kKStrides; ++ks)
                    {
                        #pragma unroll 4
                        for (int j_sub = 0; j_sub < 16; ++j_sub)
                        {
                            const int j = ks * 16 + j_sub;
                            if constexpr (kDimsPerLane == 2)
                            {
                                const unsigned int vw = *(const LocalU32 *)(V_cur + j * HD + lane * 2);
                                const __half2 hv = __builtin_bit_cast(__half2, vw);
                                const float v0 = __low2float(hv);
                                const float v1 = __high2float(hv);
                                #pragma unroll
                                for (int g = 0; g < 4; ++g)
                                    #pragma unroll
                                    for (int r = 0; r < 4; ++r)
                                    {
                                        const float p = readlaneF32(prob[r][ks], g * 16 + j_sub);
                                        O_acc[g * 4 + r][0] += p * v0;
                                        O_acc[g * 4 + r][1] += p * v1;
                                    }
                            }
                            else
                            {
                                const unsigned short vh_raw = *(const LocalU16 *)(V_cur + j * HD + lane);
                                const float v0 = __half2float(__builtin_bit_cast(__half, vh_raw));
                                #pragma unroll
                                for (int g = 0; g < 4; ++g)
                                    #pragma unroll
                                    for (int r = 0; r < 4; ++r)
                                    {
                                        const float p = readlaneF32(prob[r][ks], g * 16 + j_sub);
                                        O_acc[g * 4 + r][0] += p * v0;
                                    }
                            }
                        }
                    }
                }
                else
                {
                    for (int ks = 0; ks < kKStrides; ++ks)
                    {
                        for (int j_sub = 0; j_sub < 16; ++j_sub)
                        {
                            const int j = ks * 16 + j_sub;
                            if (j >= actual_kv_len)
                                break;
                            if constexpr (kDimsPerLane == 2)
                            {
                                const unsigned int vw = *(const LocalU32 *)(V_cur + j * HD + lane * 2);
                                const __half2 hv = __builtin_bit_cast(__half2, vw);
                                const float v0 = __low2float(hv);
                                const float v1 = __high2float(hv);
                                #pragma unroll
                                for (int g = 0; g < 4; ++g)
                                {
                                    const unsigned int cb = readlaneU32(contrib_bits, g * 16 + j_sub);
                                    #pragma unroll
                                    for (int r = 0; r < 4; ++r)
                                    {
                                        if ((cb >> (r * kKStrides + ks)) & 1U)
                                        {
                                            const float p = readlaneF32(prob[r][ks], g * 16 + j_sub);
                                            O_acc[g * 4 + r][0] += p * v0;
                                            O_acc[g * 4 + r][1] += p * v1;
                                        }
                                    }
                                }
                            }
                            else
                            {
                                const unsigned short vh_raw = *(const LocalU16 *)(V_cur + j * HD + lane);
                                const float v0 = __half2float(__builtin_bit_cast(__half, vh_raw));
                                #pragma unroll
                                for (int g = 0; g < 4; ++g)
                                {
                                    const unsigned int cb = readlaneU32(contrib_bits, g * 16 + j_sub);
                                    #pragma unroll
                                    for (int r = 0; r < 4; ++r)
                                    {
                                        if ((cb >> (r * kKStrides + ks)) & 1U)
                                        {
                                            const float p = readlaneF32(prob[r][ks], g * 16 + j_sub);
                                            O_acc[g * 4 + r][0] += p * v0;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Canonical 256-key partition close for direct schedule (0-ULP == context_parallel!)
                if constexpr (!WRITE_CONTEXT_PARTIAL)
                {
                    const bool closes_canonical_partition = (kv_end % kCanonicalPartitionKeys == 0);
                    const bool closes_scan = (kv_tile_iter + 1 == num_kv_tiles) || next_tile_is_causally_empty;
                    if (closes_canonical_partition || closes_scan)
                    {
                        int pm_q_start = q_block_start;
                        int pm_batch = batch_idx;
                        int pm_head = head_idx;
                        int pm_tid = tid;
                        asm volatile("" : "+s"(pm_q_start), "+s"(pm_batch), "+s"(pm_head), "+v"(pm_tid));
                        const int pm_wave = pm_tid >> 6;
                        const int pm_lane = pm_tid & 63;

                        for (int g = 0; g < 4; ++g)
                        {
                            for (int r = 0; r < 4; ++r)
                            {
                                const int row_in_wave = g * 4 + r;
                                const int local_row = pm_wave * 16 + row_in_wave;
                                if (local_row < q_tile_rows)
                                {
                                    const float l_r = readlaneF32(l_i[r], g * 16);
                                    if (l_r > 0.0f)
                                    {
                                        const float m_r = readlaneF32(m_i[r], g * 16);
                                        const float ml_r = s_merged_l[local_row];
                                        const float mm_r = s_merged_m[local_row];
                                        float *O_row = O +
                                            ((static_cast<size_t>(pm_batch) * seq_len +
                                              (pm_q_start + local_row)) * n_heads + pm_head) * HD;
                                        if (!(ml_r > 0.0f))
                                        {
                                            if constexpr (kDimsPerLane == 2)
                                            {
                                                *reinterpret_cast<float2 *>(O_row + pm_lane * 2) =
                                                    make_float2(O_acc[row_in_wave][0], O_acc[row_in_wave][1]);
                                            }
                                            else
                                            {
                                                O_row[pm_lane] = O_acc[row_in_wave][0];
                                            }
                                            if (pm_lane == 0)
                                            {
                                                s_merged_m[local_row] = m_r;
                                                s_merged_l[local_row] = l_r;
                                            }
                                        }
                                        else
                                        {
                                            const float next_m = fmaxf(mm_r, m_r);
                                            const float prev_s = fastExpPrefill(mm_r - next_m);
                                            const float part_s = fastExpPrefill(m_r - next_m);
                                            if constexpr (kDimsPerLane == 2)
                                            {
                                                const float2 prev = *reinterpret_cast<const float2 *>(O_row + pm_lane * 2);
                                                *reinterpret_cast<float2 *>(O_row + pm_lane * 2) = make_float2(
                                                    mergeScaledTermsPrefill(prev.x, prev_s, O_acc[row_in_wave][0], part_s),
                                                    mergeScaledTermsPrefill(prev.y, prev_s, O_acc[row_in_wave][1], part_s));
                                            }
                                            else
                                            {
                                                O_row[pm_lane] = mergeScaledTermsPrefill(
                                                    O_row[pm_lane], prev_s, O_acc[row_in_wave][0], part_s);
                                            }
                                            if (pm_lane == 0)
                                            {
                                                s_merged_l[local_row] = mergeScaledTermsPrefill(ml_r, prev_s, l_r, part_s);
                                                s_merged_m[local_row] = next_m;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (!closes_scan)
                        {
                            #pragma unroll
                            for (int r = 0; r < 4; ++r)
                            {
                                m_i[r] = -FLT_MAX;
                                l_i[r] = 0.0f;
                            }
                            #pragma unroll
                            for (int row_w = 0; row_w < 16; ++row_w)
                                #pragma unroll
                                for (int d = 0; d < kDimsPerLane; ++d)
                                    O_acc[row_w][d] = 0.0f;
                        }
                    }
                }

                // Single barrier per KV tile: retires K_cur/V_cur readers AND publishes K_nxt/V_nxt!
                __syncthreads();
                if (next_tile_is_causally_empty)
                    break;
            }

            // Publish canonical context summary OR final normalized direct output
            int out_q_start = q_block_start;
            int out_batch = batch_idx;
            int out_head = head_idx;
            int out_tid = tid;
            asm volatile("" : "+s"(out_q_start), "+s"(out_batch), "+s"(out_head), "+v"(out_tid));
            const int out_wave = out_tid >> 6;
            const int out_lane = out_tid & 63;

            if constexpr (WRITE_CONTEXT_PARTIAL)
            {
                int out_cap = max_context_partitions;
                asm volatile("" : "+s"(out_cap));
                for (int g = 0; g < 4; ++g)
                {
                    for (int r = 0; r < 4; ++r)
                    {
                        const int row_in_wave = g * 4 + r;
                        const int local_row = out_wave * 16 + row_in_wave;
                        if (local_row < q_tile_rows)
                        {
                            const size_t summary_index =
                                ((static_cast<size_t>(static_cast<unsigned>(out_batch)) * seq_len +
                                  static_cast<unsigned>(out_q_start + local_row)) * n_heads +
                                 static_cast<unsigned>(out_head)) *
                                    static_cast<unsigned>(out_cap) +
                                context_partition;
                            float *O_summary = O_partial + summary_index * static_cast<size_t>(HD);
                            if constexpr (kDimsPerLane == 2)
                            {
                                *reinterpret_cast<float2 *>(O_summary + out_lane * 2) =
                                    make_float2(O_acc[row_in_wave][0], O_acc[row_in_wave][1]);
                            }
                            else
                            {
                                O_summary[out_lane] = O_acc[row_in_wave][0];
                            }
                            const float m_r = readlaneF32(m_i[r], g * 16);
                            const float l_r = readlaneF32(l_i[r], g * 16);
                            if (out_lane == 0)
                            {
                                m_partial[summary_index] = m_r;
                                l_partial[summary_index] = l_r;
                            }
                        }
                    }
                }
                __syncthreads();
            }
            else
            {
                for (int row_in_wave = 0; row_in_wave < 16; ++row_in_wave)
                {
                    const int local_row = out_wave * 16 + row_in_wave;
                    if (local_row < q_tile_rows)
                    {
                        const float ml_r = s_merged_l[local_row];
                        float *O_row = O +
                            ((static_cast<size_t>(out_batch) * seq_len +
                              (out_q_start + local_row)) * n_heads + out_head) * HD;
                        if (ml_r > 0.0f)
                        {
                            const float inv_l = 1.0f / ml_r;
                            if constexpr (kDimsPerLane == 2)
                            {
                                const float2 cur = *reinterpret_cast<const float2 *>(O_row + out_lane * 2);
                                *reinterpret_cast<float2 *>(O_row + out_lane * 2) =
                                    make_float2(cur.x * inv_l, cur.y * inv_l);
                            }
                            else
                            {
                                O_row[out_lane] *= inv_l;
                            }
                        }
                        else
                        {
                            if constexpr (kDimsPerLane == 2)
                                *reinterpret_cast<float2 *>(O_row + out_lane * 2) = make_float2(0.0f, 0.0f);
                            else
                                O_row[out_lane] = 0.0f;
                        }
                    }
                }
            }
        }
    }
} // namespace llaminar2::rocm::fa2_prefill_detail
